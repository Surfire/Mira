use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use chrono::Utc;
use mira::arbiter::Arbiter;
use mira::catalog::CatalogStore;
use mira::colab::ColabClient;
use mira::config::{MiraConfig, expand_tilde};
use mira::gateway::{AppState, InteractivePriorityGate, VisionByteCache, build_router};
use mira::jobs::JobRegistry;
use mira::ledger::{JobRecord, Ledger, RemoteFetchHandle};
use mira::mac_mlx::MacMlxRunner;
use mira::nodes;
use mira::telemetry::TelemetryHub;
use mira::voice::VoiceManager;
use mira::wsl::WslRunner;
use rusqlite::Connection;
use serde_json::Value;
use uuid::Uuid;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn assert_str(obj: &Value, key: &str, ctx: &str) {
    assert!(
        obj.get(key).is_some_and(Value::is_string),
        "{ctx}: expected string field '{key}', got {:?}",
        obj.get(key)
    );
}

fn assert_num(obj: &Value, key: &str, ctx: &str) {
    assert!(
        obj.get(key).is_some_and(Value::is_number),
        "{ctx}: expected number field '{key}', got {:?}",
        obj.get(key)
    );
}

fn assert_bool(obj: &Value, key: &str, ctx: &str) {
    assert!(
        obj.get(key).is_some_and(Value::is_boolean),
        "{ctx}: expected bool field '{key}', got {:?}",
        obj.get(key)
    );
}

fn assert_array<'a>(obj: &'a Value, key: &str, ctx: &str) -> &'a Vec<Value> {
    obj.get(key).and_then(Value::as_array).unwrap_or_else(|| {
        panic!(
            "{ctx}: expected array field '{key}', got {:?}",
            obj.get(key)
        )
    })
}

fn assert_object<'a>(obj: &'a Value, key: &str, ctx: &str) -> &'a Value {
    let val = obj
        .get(key)
        .unwrap_or_else(|| panic!("{ctx}: missing object field '{key}'"));
    assert!(
        val.is_object(),
        "{ctx}: expected object field '{key}', got {val:?}"
    );
    val
}

fn assert_mac_telemetry_contract(mac: &Value, ctx: &str) {
    assert_num(mac, "total_gb", ctx);
    assert_num(mac, "used_gb", ctx);
    assert_num(mac, "wired_gb", ctx);
    assert_num(mac, "compressed_gb", ctx);
    assert_num(mac, "free_gb", ctx);
    assert_str(mac, "thermal_state", ctx);
    assert_str(mac, "memory_pressure", ctx);
}

fn assert_wsl_telemetry_contract(wsl: &Value, ctx: &str) {
    assert_bool(wsl, "enabled", ctx);
    assert_bool(wsl, "reachable", ctx);
    assert_num(wsl, "vram_used_mb", ctx);
    assert_num(wsl, "vram_total_mb", ctx);
    assert_num(wsl, "gpu_util_pct", ctx);
    assert_num(wsl, "temp_c", ctx);
    assert_num(wsl, "power_w", ctx);
}

fn assert_colab_telemetry_contract(colab: &Value, ctx: &str) {
    assert_bool(colab, "enabled", ctx);
    assert_str(colab, "state", ctx);
}

fn assert_media_counts_contract(mc: &Value, ctx: &str) {
    assert_num(mc, "image", ctx);
    assert_num(mc, "video", ctx);
    assert_num(mc, "music", ctx);
    assert_num(mc, "voice", ctx);
}

fn assert_active_job_required_fields(job: &Value, ctx: &str) {
    assert_str(job, "id", ctx);
    assert_str(job, "modality", ctx);
    assert_str(job, "node", ctx);
    assert_str(job, "model", ctx);
    assert_str(job, "status", ctx);
    assert_str(job, "created_at", ctx);
}

fn write_valid_png(path: &Path) {
    // Minimal 1x1 RGB PNG (valid signature + IHDR + IDAT + IEND)
    const PNG_1X1: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    std::fs::write(path, PNG_1X1).expect("write PNG fixture");
}

fn write_valid_mp4_header(path: &Path) {
    // Minimal ISO BMFF ftyp box so magic-byte media validation accepts it as MP4.
    const MP4_FTYP: &[u8] = &[
        0x00, 0x00, 0x00, 0x18, b'f', b't', b'y', b'p', b'i', b's', b'o', b'm', 0x00, 0x00, 0x02,
        0x00, b'i', b's', b'o', b'm', b'm', b'p', b'4', b'1',
    ];
    std::fs::write(path, MP4_FTYP).expect("write MP4 fixture");
}

fn write_valid_wav(path: &Path) {
    let num_samples: u32 = 160;
    let data_size = num_samples * 2;
    let riff_size = 36 + data_size;
    let mut buf = Vec::with_capacity(44 + data_size as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&16000u32.to_le_bytes());
    buf.extend_from_slice(&32000u32.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());
    buf.resize(44 + data_size as usize, 0);
    std::fs::write(path, buf).expect("write WAV fixture");
}

fn make_contract_state(dir: &Path, cfg: MiraConfig, cfg_path: PathBuf) -> Arc<AppState> {
    let outputs_dir = expand_tilde(&cfg.storage.outputs_dir);
    std::fs::create_dir_all(&outputs_dir).expect("create outputs dir");
    let ledger = Ledger::open(dir.join("mira.db")).expect("open ledger");
    let arbiter = Arbiter::new(cfg.llm.clone());
    arbiter.set_logs_dir(dir.join("logs"));
    let live_config = Arc::new(RwLock::new(cfg.clone()));
    let wsl_enabled = nodes::has_enabled_remote_ssh(&cfg);
    let colab_enabled = nodes::has_enabled_colab_gate(&cfg);
    let telemetry = TelemetryHub::new(
        Arc::clone(&arbiter),
        Arc::clone(&ledger),
        wsl_enabled,
        colab_enabled,
    );
    let jobs = JobRegistry::new();
    let voice = VoiceManager::new(Arc::clone(&live_config), Arc::clone(&ledger));
    let wsl = WslRunner::new(
        Arc::clone(&live_config),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
        Arc::clone(&telemetry),
    );
    let mac_mlx = MacMlxRunner::new(
        Arc::clone(&live_config),
        Arc::clone(&arbiter),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
    );
    let colab = ColabClient::new(
        Arc::clone(&live_config),
        Arc::clone(&telemetry),
        Arc::clone(&jobs),
        Arc::clone(&ledger),
        outputs_dir.clone(),
    );
    let catalog = CatalogStore::new(dir.join("models.json"), dir.join("mac-mlx"));
    Arc::new(AppState {
        config_path: cfg_path,
        config: live_config,
        config_write_lock: Arc::new(tokio::sync::Mutex::new(())),
        session_token: AppState::new_session_token(),
        outputs_dir,
        arbiter,
        ledger,
        telemetry,
        jobs,
        voice,
        wsl,
        mac_mlx,
        colab,
        catalog,
        update_cache: Arc::new(tokio::sync::RwLock::new(None)),
        transcode_locks: Arc::new(parking_lot::Mutex::new(HashMap::new())),
        fetch_inflight: Arc::new(parking_lot::Mutex::new(HashSet::new())),
        vision_cache: Arc::new(VisionByteCache::default()),
        priority_gate: Arc::new(InteractivePriorityGate::new()),
        hub_cache: Arc::new(mira::hub_search::HubSearchCache::default()),
    })
}

#[tokio::test]
async fn legacy_20_col_db_migrates_idempotently_and_stays_v021_read_safe() {
    let guard = TempDirGuard::new("mira-contract-migration");
    let db_path = guard.path().join("mira.db");
    let now = Utc::now().to_rfc3339();

    // 1. Create exact v0.2.1 20-column `jobs` schema and seed legacy rows.
    {
        let conn = Connection::open(&db_path).expect("create legacy sqlite db");
        conn.execute_batch(
            "CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                modality TEXT NOT NULL,
                node TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                duration_ms INTEGER,
                ttft_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                tok_per_sec REAL,
                rtf REAL,
                peak_vram_mb REAL,
                avg_power_w REAL,
                gpu_seconds REAL,
                estimated_cu REAL,
                artifact_path TEXT,
                summary TEXT,
                error TEXT
            );",
        )
        .expect("create legacy 20-col jobs table");

        conn.execute(
            "INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb,
                avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
            rusqlite::params![
                "mus-legacy-01",
                "music",
                "mac_local",
                "mlx-community/ACE-Step-v1.5-8bit",
                "succeeded",
                now,
                now,
                42_000i64,
                Option::<i64>::None,
                Option::<i64>::None,
                Option::<i64>::None,
                Option::<f64>::None,
                Option::<f64>::None,
                Option::<f64>::None,
                Option::<f64>::None,
                42.0f64,
                Option::<f64>::None,
                "metadata.json",
                "legacy music row",
                Option::<String>::None,
            ],
        )
        .expect("seed legacy music row");

        conn.execute(
            "INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb,
                avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
            rusqlite::params![
                "tts-legacy-02",
                "tts",
                "mac_local",
                "Qwen3-TTS-1.7B",
                "succeeded",
                now,
                now,
                1_800i64,
                Option::<i64>::None,
                Option::<i64>::None,
                500i64,
                Option::<f64>::None,
                0.35f64,
                Option::<f64>::None,
                Option::<f64>::None,
                1.8f64,
                Option::<f64>::None,
                "/api/artifacts/tts-legacy-02/speech.wav",
                "legacy tts with completion_tokens=500",
                Option::<String>::None,
            ],
        )
        .expect("seed legacy tts row");

        conn.execute(
            "INSERT INTO jobs (
                id, modality, node, model, status, created_at, finished_at, duration_ms,
                ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb,
                avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
            rusqlite::params![
                "llm-legacy-03",
                "chat",
                "mac_local",
                "incoai/Qwen4-35B-A3B-Splash",
                "succeeded",
                now,
                now,
                950i64,
                120i64,
                80i64,
                123i64,
                92.4f64,
                Option::<f64>::None,
                Option::<f64>::None,
                Option::<f64>::None,
                0.95f64,
                Option::<f64>::None,
                Option::<String>::None,
                "legacy chat row",
                Option::<String>::None,
            ],
        )
        .expect("seed legacy chat row");
    }

    // 2. First open migrates 20 -> 26 columns.
    let ledger1 = Ledger::open(&db_path).expect("first Ledger::open migration");
    {
        let conn = Connection::open(&db_path).expect("inspect migrated schema");
        let mut stmt = conn.prepare("PRAGMA table_info(jobs)").unwrap();
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(
            cols.len(),
            26,
            "expected 26 columns after migration: {cols:?}"
        );
        for expected in [
            "delivery_state",
            "remote_handle",
            "request_mode",
            "queue_load_ms",
            "first_visible_ms",
            "output_chars",
        ] {
            assert!(
                cols.iter().any(|c| c == expected),
                "missing migrated column '{expected}'"
            );
        }
    }
    ledger1.shutdown().await;
    drop(ledger1);

    // 3. Second open must be idempotent and preserve all legacy rows intact.
    let ledger2 = Ledger::open(&db_path).expect("second Ledger::open idempotency");
    let mus = ledger2
        .get_job("mus-legacy-01")
        .expect("read legacy music row")
        .expect("legacy music row exists");
    assert_eq!(mus.artifact_path.as_deref(), Some("metadata.json"));
    assert_eq!(mus.status, "succeeded");
    assert_eq!(mus.delivery_state, None);

    let tts = ledger2
        .get_job("tts-legacy-02")
        .expect("read legacy tts row")
        .expect("legacy tts row exists");
    assert_eq!(tts.completion_tokens, Some(500));
    assert_eq!(tts.modality, "tts");

    let chat = ledger2
        .get_job("llm-legacy-03")
        .expect("read legacy chat row")
        .expect("legacy chat row exists");
    assert_eq!(chat.completion_tokens, Some(123));

    // Voice-token separation: legacy tts completion_tokens=500 must NOT inflate LLM token count.
    let today = ledger2
        .overview_bundle_async(10)
        .await
        .expect("overview bundle");
    assert_eq!(
        today.today.tokens, 123,
        "today.tokens must include chat (123) and exclude legacy tts (500)"
    );

    // 4. Write a new Wave 1-3 row populating all 6 new columns.
    let wave_row = JobRecord {
        id: "vid-wave3-04".to_string(),
        modality: "video".to_string(),
        node: "wsl_cuda".to_string(),
        model: "wsl/minimax-h3-video".to_string(),
        status: "failed".to_string(),
        created_at: now.clone(),
        finished_at: Some(now.clone()),
        duration_ms: Some(18_400),
        ttft_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        tok_per_sec: None,
        rtf: None,
        peak_vram_mb: Some(12_800.0),
        avg_power_w: Some(210.0),
        gpu_seconds: Some(18.4),
        estimated_cu: None,
        artifact_path: None,
        summary: Some("wave3 remote recovery row".to_string()),
        error: Some("remote scp timeout".to_string()),
        delivery_state: Some("fetch_failed".to_string()),
        remote_handle: RemoteFetchHandle::WslTmp {
            node_id: "wsl_cuda".to_string(),
            job_id: "vid-wave3-04".to_string(),
        }
        .to_json_string(),
        request_mode: Some("async".to_string()),
        queue_load_ms: Some(320),
        first_visible_ms: Some(1_150),
        output_chars: Some(0),
    };
    ledger2
        .record_job_commit(wave_row)
        .await
        .expect("commit wave3 row");
    ledger2.shutdown().await;
    drop(ledger2);

    // 5. Rollback read safety: exact v0.2.1 20-column SELECT still scans every row cleanly.
    let conn = Connection::open(&db_path).expect("open db for v0.2.1 rollback query");
    let mut stmt = conn
        .prepare(
            "SELECT id, modality, node, model, status, created_at, finished_at, duration_ms, \
             ttft_ms, prompt_tokens, completion_tokens, tok_per_sec, rtf, peak_vram_mb, \
             avg_power_w, gpu_seconds, estimated_cu, artifact_path, summary, error \
             FROM jobs ORDER BY id",
        )
        .expect("prepare v0.2.1 20-col SELECT");

    let rows: Vec<(String, String, Option<i64>, Option<String>)> = stmt
        .query_map([], |row| {
            let id: String = row.get(0)?;
            let modality: String = row.get(1)?;
            let _node: String = row.get(2)?;
            let _model: String = row.get(3)?;
            let _status: String = row.get(4)?;
            let _created_at: String = row.get(5)?;
            let _finished_at: Option<String> = row.get(6)?;
            let _duration_ms: Option<i64> = row.get(7)?;
            let _ttft_ms: Option<i64> = row.get(8)?;
            let _prompt_tokens: Option<i64> = row.get(9)?;
            let completion_tokens: Option<i64> = row.get(10)?;
            let _tok_per_sec: Option<f64> = row.get(11)?;
            let _rtf: Option<f64> = row.get(12)?;
            let _peak_vram_mb: Option<f64> = row.get(13)?;
            let _avg_power_w: Option<f64> = row.get(14)?;
            let _gpu_seconds: Option<f64> = row.get(15)?;
            let _estimated_cu: Option<f64> = row.get(16)?;
            let artifact_path: Option<String> = row.get(17)?;
            let _summary: Option<String> = row.get(18)?;
            let _error: Option<String> = row.get(19)?;
            Ok((id, modality, completion_tokens, artifact_path))
        })
        .expect("execute v0.2.1 20-col SELECT")
        .map(|r| r.expect("scan v0.2.1 row"))
        .collect();

    assert_eq!(
        rows.len(),
        4,
        "all 3 legacy + 1 wave3 rows readable by v0.2.1 query"
    );
    assert!(
        rows.iter()
            .any(|r| r.0 == "mus-legacy-01" && r.3.as_deref() == Some("metadata.json"))
    );
    assert!(
        rows.iter()
            .any(|r| r.0 == "tts-legacy-02" && r.2 == Some(500))
    );
    assert!(
        rows.iter()
            .any(|r| r.0 == "llm-legacy-03" && r.2 == Some(123))
    );
    assert!(rows.iter().any(|r| r.0 == "vid-wave3-04" && r.1 == "video"));
}

#[tokio::test]
async fn golden_rust_to_swift_codable_contract_backward_and_current() {
    let guard = TempDirGuard::new("mira-contract-api");
    let outputs_dir = guard.path().join("outputs");
    std::fs::create_dir_all(&outputs_dir).expect("create outputs dir");
    let cfg_path = guard.path().join("mira.toml");
    std::fs::write(&cfg_path, include_str!("../mira.example.toml")).expect("write mira.toml");

    let mut cfg = MiraConfig::load_or_default(&cfg_path).expect("load config");
    cfg.server.api_key = "contract-test-key".to_string();
    cfg.storage.data_dir = guard.path().to_string_lossy().into_owned();
    cfg.storage.outputs_dir = outputs_dir.to_string_lossy().into_owned();
    cfg.storage.voices_dir = guard.path().join("voices").to_string_lossy().into_owned();
    cfg.storage.ledger_db = guard.path().join("mira.db").to_string_lossy().into_owned();
    cfg.llm.models_root = guard
        .path()
        .join("empty-models")
        .to_string_lossy()
        .into_owned();
    cfg.llm.hf_cache = guard.path().join("empty-hf").to_string_lossy().into_owned();

    let state = make_contract_state(guard.path(), cfg.clone(), cfg_path.clone());
    let now = Utc::now().to_rfc3339();

    // Seed real artifact files for image, video, and music jobs so /api/gallery returns them.
    let img_dir = outputs_dir.join("img-contract-1");
    std::fs::create_dir_all(&img_dir).unwrap();
    write_valid_png(&img_dir.join("output.png"));
    std::fs::write(
        img_dir.join("metadata.json"),
        r#"{"prompt":"warm sunlit desk","width":1,"height":1}"#,
    )
    .unwrap();

    let vid_dir = outputs_dir.join("vid-contract-2");
    std::fs::create_dir_all(&vid_dir).unwrap();
    write_valid_mp4_header(&vid_dir.join("output.mp4"));
    std::fs::write(
        vid_dir.join("metadata.json"),
        r#"{"prompt":"calm ocean wave","fps":24}"#,
    )
    .unwrap();

    let mus_dir = outputs_dir.join("mus-contract-3");
    std::fs::create_dir_all(&mus_dir).unwrap();
    write_valid_wav(&mus_dir.join("music.wav"));

    let seed_records = vec![
        JobRecord {
            id: "img-contract-1".to_string(),
            modality: "image".to_string(),
            node: "wsl_cuda".to_string(),
            model: "wsl/minimax-h3-image".to_string(),
            status: "succeeded".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(4_200),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: Some(9_500.0),
            avg_power_w: Some(180.0),
            gpu_seconds: Some(4.2),
            estimated_cu: None,
            artifact_path: Some("/api/artifacts/img-contract-1/output.png".to_string()),
            summary: Some("image ok".to_string()),
            error: None,
            delivery_state: Some("local".to_string()),
            remote_handle: None,
            request_mode: Some("async".to_string()),
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        },
        JobRecord {
            id: "vid-contract-2".to_string(),
            modality: "video".to_string(),
            node: "wsl_cuda".to_string(),
            model: "wsl/minimax-h3-video".to_string(),
            status: "succeeded".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(12_000),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: Some(14_000.0),
            avg_power_w: Some(220.0),
            gpu_seconds: Some(12.0),
            estimated_cu: None,
            artifact_path: Some("/api/artifacts/vid-contract-2/output.mp4".to_string()),
            summary: Some("video ok".to_string()),
            error: None,
            delivery_state: Some("local".to_string()),
            remote_handle: None,
            request_mode: Some("async".to_string()),
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        },
        JobRecord {
            id: "mus-contract-3".to_string(),
            modality: "music".to_string(),
            node: "mac_local".to_string(),
            model: "mlx-community/ACE-Step-v1.5-8bit".to_string(),
            status: "succeeded".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(9_000),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(9.0),
            estimated_cu: None,
            artifact_path: Some("/api/artifacts/mus-contract-3/music.wav".to_string()),
            summary: Some("music ok".to_string()),
            error: None,
            delivery_state: Some("local".to_string()),
            remote_handle: None,
            request_mode: Some("async".to_string()),
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        },
        JobRecord {
            id: "llm-contract-4".to_string(),
            modality: "chat".to_string(),
            node: "mac_local".to_string(),
            model: "incoai/Qwen4-35B-A3B-Splash".to_string(),
            status: "succeeded".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(850),
            ttft_ms: Some(110),
            prompt_tokens: Some(45),
            completion_tokens: Some(240),
            tok_per_sec: Some(95.0),
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(0.85),
            estimated_cu: None,
            artifact_path: None,
            summary: Some("chat ok".to_string()),
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: Some("stream".to_string()),
            queue_load_ms: Some(12),
            first_visible_ms: Some(110),
            output_chars: Some(960),
        },
        JobRecord {
            id: "tts-contract-5".to_string(),
            modality: "tts".to_string(),
            node: "mac_local".to_string(),
            model: "Qwen3-TTS-1.7B".to_string(),
            status: "succeeded".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(1_100),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: Some(500),
            tok_per_sec: None,
            rtf: Some(0.3),
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(1.1),
            estimated_cu: None,
            artifact_path: None,
            summary: Some("tts ok".to_string()),
            error: None,
            delivery_state: None,
            remote_handle: None,
            request_mode: None,
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: Some(180),
        },
        JobRecord {
            id: "vid-ledger-fallback-6".to_string(),
            modality: "video".to_string(),
            node: "wsl_cuda".to_string(),
            model: "wsl/minimax-h3-video".to_string(),
            status: "failed".to_string(),
            created_at: now.clone(),
            finished_at: Some(now.clone()),
            duration_ms: Some(15_000),
            ttft_ms: None,
            prompt_tokens: None,
            completion_tokens: None,
            tok_per_sec: None,
            rtf: None,
            peak_vram_mb: None,
            avg_power_w: None,
            gpu_seconds: Some(15.0),
            estimated_cu: None,
            artifact_path: None,
            summary: Some("remote fetch pending".to_string()),
            error: Some("scp connection reset".to_string()),
            delivery_state: Some("fetch_failed".to_string()),
            remote_handle: RemoteFetchHandle::WslTmp {
                node_id: "wsl_cuda".to_string(),
                job_id: "vid-ledger-fallback-6".to_string(),
            }
            .to_json_string(),
            request_mode: Some("async".to_string()),
            queue_load_ms: None,
            first_visible_ms: None,
            output_chars: None,
        },
    ];
    for rec in seed_records {
        state
            .ledger
            .record_job_commit(rec)
            .await
            .expect("commit seed job");
    }

    // Seed one running job and one already-finished job in JobRegistry to verify strict active filtering.
    let running_job_id = "img-active-running-1".to_string();
    let _cancel_rx = state.jobs.create_job(
        running_job_id.clone(),
        "image".to_string(),
        "wsl_cuda".to_string(),
        "wsl/minimax-h3-image".to_string(),
    );
    state
        .jobs
        .set_status(&running_job_id, "running", "rendering frame".to_string());

    let finished_mem_job_id = "mus-finished-mem-2".to_string();
    let _cancel_rx2 = state.jobs.create_job(
        finished_mem_job_id.clone(),
        "music".to_string(),
        "mac_local".to_string(),
        "mlx-community/ACE-Step-v1.5-8bit".to_string(),
    );
    state
        .jobs
        .finish_job(&finished_mem_job_id, "succeeded", vec![], None);

    let telemetry_for_widget = Arc::clone(&state.telemetry);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();
    let app = build_router(state);
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://{addr}");
    let key = &cfg.server.api_key;

    // --- 1. /api/version ---
    let version: Value = client
        .get(format!("{base}/api/version"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    for field in [
        "name",
        "version",
        "slogan_zh",
        "slogan_en",
        "repo",
        "license",
        "git_commit",
        "web_hash",
        "build_time",
    ] {
        assert_str(&version, field, "/api/version");
    }

    // --- 2. /api/overview ---
    let overview: Value = client
        .get(format!("{base}/api/overview"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_num(&overview, "max_hot", "/api/overview");
    let telem = assert_object(&overview, "telemetry", "/api/overview");
    assert_str(telem, "ts", "/api/overview.telemetry");
    assert_mac_telemetry_contract(
        assert_object(telem, "mac", "/api/overview.telemetry"),
        "/api/overview.telemetry.mac",
    );
    let _models = assert_array(telem, "models", "/api/overview.telemetry");
    assert_wsl_telemetry_contract(
        assert_object(telem, "wsl", "/api/overview.telemetry"),
        "/api/overview.telemetry.wsl",
    );
    assert_colab_telemetry_contract(
        assert_object(telem, "colab", "/api/overview.telemetry"),
        "/api/overview.telemetry.colab",
    );

    let ov_active = assert_array(&overview, "active_jobs", "/api/overview");
    assert_eq!(
        ov_active.len(),
        1,
        "/api/overview active_jobs must exclude finished in-memory jobs"
    );
    assert_eq!(ov_active[0]["id"], running_job_id);
    assert_active_job_required_fields(&ov_active[0], "/api/overview.active_jobs[0]");

    let today = assert_object(&overview, "today", "/api/overview");
    assert_num(today, "jobs", "/api/overview.today");
    assert_num(today, "tokens", "/api/overview.today");
    assert_eq!(
        today["tokens"].as_i64(),
        Some(240),
        "today.tokens must count chat (240) and exclude tts (500)"
    );
    assert_media_counts_contract(
        assert_object(today, "media_counts", "/api/overview.today"),
        "/api/overview.today.media_counts",
    );

    let summary = assert_object(&overview, "summary", "/api/overview");
    assert_num(summary, "total_jobs", "/api/overview.summary");
    assert_num(summary, "total_completion_tokens", "/api/overview.summary");
    let _by_mod = assert_array(summary, "by_modality", "/api/overview.summary");

    // --- 3. /api/jobs ---
    let jobs_resp: Value = client
        .get(format!("{base}/api/jobs"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let active_list = assert_array(&jobs_resp, "active", "/api/jobs");
    assert_eq!(
        active_list.len(),
        1,
        "/api/jobs.active must contain strictly active jobs"
    );
    assert_eq!(active_list[0]["id"], running_job_id);
    assert_active_job_required_fields(&active_list[0], "/api/jobs.active[0]");

    let history_list = assert_array(&jobs_resp, "history", "/api/jobs");
    assert!(
        history_list.len() >= 6,
        "/api/jobs.history should include seeded jobs"
    );
    assert_active_job_required_fields(&history_list[0], "/api/jobs.history[0]");

    // --- 4. /api/jobs/{id} (in-memory active + SQLite fallback) ---
    let active_detail: Value = client
        .get(format!("{base}/api/jobs/{running_job_id}"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_active_job_required_fields(&active_detail, "/api/jobs/{active_id}");

    let fallback_detail: Value = client
        .get(format!("{base}/api/jobs/vid-ledger-fallback-6"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_active_job_required_fields(&fallback_detail, "/api/jobs/{ledger_fallback_id}");
    assert_str(&fallback_detail, "delivery_state", "/api/jobs/{fallback}");
    assert_bool(&fallback_detail, "fetch_retryable", "/api/jobs/{fallback}");
    assert_eq!(fallback_detail["delivery_state"], "fetch_failed");
    assert_eq!(fallback_detail["fetch_retryable"], true);

    // --- 5. /api/nodes ---
    let nodes_resp: Value = client
        .get(format!("{base}/api/nodes"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let node_list = assert_array(&nodes_resp, "nodes", "/api/nodes");
    assert!(
        !node_list.is_empty(),
        "/api/nodes must return at least mac_local"
    );
    for node in node_list {
        assert_str(node, "id", "/api/nodes[]");
        assert_str(node, "kind", "/api/nodes[]");
        assert_bool(node, "enabled", "/api/nodes[]");
        let caps = assert_object(node, "media_capabilities", "/api/nodes[]");
        let _img_caps = assert_object(caps, "image", "/api/nodes[].media_capabilities");
        let _vid_caps = assert_object(caps, "video", "/api/nodes[].media_capabilities");
    }

    // --- 6. /api/gallery ---
    let gallery_resp: Value = client
        .get(format!("{base}/api/gallery"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let items = assert_array(&gallery_resp, "items", "/api/gallery");
    let img_item = items
        .iter()
        .find(|i| i["job_id"] == "img-contract-1")
        .expect("seeded image item in /api/gallery");
    assert_str(img_item, "media_url", "/api/gallery[image]");
    assert_str(img_item, "thumb_url", "/api/gallery[image]");
    assert!(
        img_item["thumb_url"]
            .as_str()
            .unwrap()
            .ends_with("?thumb=1")
    );

    let vid_item = items
        .iter()
        .find(|i| i["job_id"] == "vid-contract-2")
        .expect("seeded video item in /api/gallery");
    assert_str(vid_item, "media_url", "/api/gallery[video]");
    assert_str(vid_item, "thumb_url", "/api/gallery[video]");
    assert!(
        vid_item["thumb_url"]
            .as_str()
            .unwrap()
            .ends_with("?thumb=1")
    );

    let mus_item = items
        .iter()
        .find(|i| i["job_id"] == "mus-contract-3")
        .expect("seeded music item in /api/gallery");
    assert_str(mus_item, "media_url", "/api/gallery[music]");
    assert!(
        mus_item.get("thumb_url").is_none(),
        "audio/music gallery items should not emit thumb_url"
    );

    // --- 7. widget-snapshot.json ---
    let snap = telemetry_for_widget.collect_once().await;
    let widget_path = guard.path().join("widget-snapshot.json");
    telemetry_for_widget
        .write_widget_snapshot_to(&snap, &widget_path)
        .expect("write widget-snapshot.json");
    let widget_raw = std::fs::read_to_string(&widget_path).expect("read widget-snapshot.json");
    let widget: Value = serde_json::from_str(&widget_raw).expect("parse widget-snapshot.json");

    assert_str(&widget, "updated_at", "widget-snapshot.json");
    assert_mac_telemetry_contract(
        assert_object(&widget, "mac", "widget-snapshot.json"),
        "widget-snapshot.json.mac",
    );
    assert_wsl_telemetry_contract(
        assert_object(&widget, "wsl", "widget-snapshot.json"),
        "widget-snapshot.json.wsl",
    );
    assert_colab_telemetry_contract(
        assert_object(&widget, "colab", "widget-snapshot.json"),
        "widget-snapshot.json.colab",
    );
    let _loaded_models = assert_array(&widget, "loaded_models", "widget-snapshot.json");
    assert_num(&widget, "today_jobs", "widget-snapshot.json");
    assert_num(&widget, "today_tokens", "widget-snapshot.json");
    assert_eq!(widget["today_tokens"].as_i64(), Some(240));
    assert_media_counts_contract(
        assert_object(&widget, "media_counts", "widget-snapshot.json"),
        "widget-snapshot.json.media_counts",
    );
    assert_media_counts_contract(
        assert_object(&widget, "all_time_media_counts", "widget-snapshot.json"),
        "widget-snapshot.json.all_time_media_counts",
    );
    let _recent_jobs = assert_array(&widget, "recent_jobs", "widget-snapshot.json");

    // --- 8. /api/models + /api/llm/gpu-share (Energy Mode contract) ---
    let models_resp: Value = client
        .get(format!("{base}/api/models"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_resp["gpu_share"].as_u64(), Some(100));

    let gpu_get: Value = client
        .get(format!("{base}/api/llm/gpu-share"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gpu_get["ok"], Value::Bool(true));
    assert_eq!(gpu_get["gpu_share"].as_u64(), Some(100));

    let bad_low = client
        .post(format!("{base}/api/llm/gpu-share"))
        .bearer_auth(key)
        .json(&serde_json::json!({ "gpu_share": 49 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_low.status(), reqwest::StatusCode::BAD_REQUEST);

    let bad_high = client
        .post(format!("{base}/api/llm/gpu-share"))
        .bearer_auth(key)
        .json(&serde_json::json!({ "gpu_share": 101 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_high.status(), reqwest::StatusCode::BAD_REQUEST);

    let gpu_set: Value = client
        .post(format!("{base}/api/llm/gpu-share"))
        .bearer_auth(key)
        .json(&serde_json::json!({ "gpu_share": 75 }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(gpu_set["ok"], Value::Bool(true));
    assert_eq!(gpu_set["gpu_share"].as_u64(), Some(75));
    assert_array(&gpu_set, "applied", "POST /api/llm/gpu-share");
    assert_array(&gpu_set, "skipped", "POST /api/llm/gpu-share");
    assert_array(&gpu_set, "failed", "POST /api/llm/gpu-share");
    assert_eq!(gpu_set["persisted"], Value::Bool(true));

    let models_after: Value = client
        .get(format!("{base}/api/models"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_after["gpu_share"].as_u64(), Some(75));

    let persisted_cfg = MiraConfig::load_or_default(&cfg_path).expect("reload mira.toml");
    assert_eq!(persisted_cfg.llm.gpu_share, Some(75));

    server.abort();
}

#[tokio::test]
async fn catalog_search_inspect_and_job_transfer_progress_contracts() {
    let guard = TempDirGuard::new("mira-contract-hub-progress");
    let key = "contract-hub-key";
    let mut cfg = MiraConfig::default();
    cfg.server.api_key = key.to_string();
    let cfg_path = guard.path().join("mira.toml");
    let state = make_contract_state(guard.path(), cfg, cfg_path);
    let app = build_router(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. Auth guard on /api/catalog/search & /api/catalog/inspect
    let unauth = client
        .get(format!("{base}/api/catalog/search?q=qwen"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 2. Empty search query returns valid 200 structure without hitting upstream
    let search_empty: Value = client
        .get(format!(
            "{base}/api/catalog/search?q=&modality=chat&node=mac_local"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(search_empty["node"].as_str(), Some("mac_local"));
    assert_eq!(search_empty["modality"].as_str(), Some("chat"));
    assert_array(&search_empty, "results", "GET /api/catalog/search");

    // 3. /api/catalog/inspect rejects missing or traversal repo IDs
    let inspect_missing = client
        .get(format!("{base}/api/catalog/inspect"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(inspect_missing.status(), reqwest::StatusCode::BAD_REQUEST);

    let inspect_bad = client
        .get(format!("{base}/api/catalog/inspect?repo=../etc/passwd"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(inspect_bad.status(), reqwest::StatusCode::BAD_REQUEST);

    // 4. Active download job exposes transfer progress via GET /api/jobs/{id} & SSE /api/jobs/{id}/events
    let _cancel_rx = state.jobs.create_job(
        "dl-contract-1".into(),
        "download".into(),
        "mac_local".into(),
        "Qwen/Qwen3-8B-MLX-4bit".into(),
    );
    state.jobs.set_progress_with_transfer(
        "dl-contract-1",
        50.0,
        "downloading Qwen/Qwen3-8B-MLX-4bit".into(),
        mira::jobs::TransferProgress {
            downloaded_bytes: Some(2_500_000_000),
            total_size_bytes: Some(5_000_000_000),
            bytes_per_second: Some(50_000_000.0),
            eta_seconds: Some(50.0),
        },
    );

    let job_json: Value = client
        .get(format!("{base}/api/jobs/dl-contract-1"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(job_json["downloaded_bytes"].as_u64(), Some(2_500_000_000));
    assert_eq!(job_json["total_size_bytes"].as_u64(), Some(5_000_000_000));
    assert_eq!(job_json["bytes_per_second"].as_f64(), Some(50_000_000.0));
    assert_eq!(job_json["eta_seconds"].as_f64(), Some(50.0));

    // Verify SSE initial snapshot event includes transfer progress fields
    let mut sse_resp = client
        .get(format!("{base}/api/jobs/dl-contract-1/events"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let first_chunk = sse_resp
        .chunk()
        .await
        .unwrap()
        .expect("must emit initial SSE snapshot");
    let sse_text = String::from_utf8_lossy(&first_chunk);
    assert!(
        sse_text.contains("downloaded_bytes"),
        "SSE snapshot missing downloaded_bytes: {sse_text}"
    );
    assert!(
        sse_text.contains("total_size_bytes"),
        "SSE snapshot missing total_size_bytes: {sse_text}"
    );
    assert!(
        sse_text.contains("bytes_per_second"),
        "SSE snapshot missing bytes_per_second: {sse_text}"
    );
    assert!(
        sse_text.contains("eta_seconds"),
        "SSE snapshot missing eta_seconds: {sse_text}"
    );

    server.abort();
}
