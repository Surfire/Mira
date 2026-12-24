use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use mira::arbiter::Arbiter;
use mira::catalog::{CatalogStore, CustomModelEntry};
use mira::colab::ColabClient;
use mira::config::{MiraConfig, expand_tilde};
use mira::gateway::{AppState, InteractivePriorityGate, VisionByteCache, build_router};
use mira::jobs::JobRegistry;
use mira::ledger::Ledger;
use mira::mac_mlx::MacMlxRunner;
use mira::nodes;
use mira::telemetry::TelemetryHub;
use mira::voice::VoiceManager;
use mira::wsl::WslRunner;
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

fn make_test_state(dir: &Path, cfg: MiraConfig, cfg_path: PathBuf) -> Arc<AppState> {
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
        vision_cache: Arc::new(VisionByteCache::new()),
        priority_gate: Arc::new(InteractivePriorityGate::new()),
    })
}

fn build_test_config(guard: &TempDirGuard) -> (MiraConfig, PathBuf) {
    let cfg_path = guard.path().join("mira.toml");
    std::fs::write(&cfg_path, include_str!("../mira.example.toml")).unwrap();
    let mut cfg = MiraConfig::load_or_default(&cfg_path).unwrap();
    cfg.server.api_key = "offload-test-key".to_string();
    cfg.storage.data_dir = guard.path().to_string_lossy().into_owned();
    cfg.storage.outputs_dir = guard.path().join("outputs").to_string_lossy().into_owned();
    cfg.storage.voices_dir = guard.path().join("voices").to_string_lossy().into_owned();
    cfg.storage.ledger_db = guard.path().join("mira.db").to_string_lossy().into_owned();
    cfg.llm.models_root = guard
        .path()
        .join("empty-models")
        .to_string_lossy()
        .into_owned();
    cfg.llm.hf_cache = guard.path().join("empty-hf").to_string_lossy().into_owned();
    (cfg, cfg_path)
}

fn seed_voices(voices_dir: &Path, voice_count: usize, styles_per_voice: usize) {
    std::fs::create_dir_all(voices_dir).unwrap();
    for v in 0..voice_count {
        let vdir = voices_dir.join(format!("voice-{v:03}"));
        let styles_dir = vdir.join("styles");
        std::fs::create_dir_all(&styles_dir).unwrap();
        let mut styles_json = Vec::with_capacity(styles_per_voice);
        for s in 0..styles_per_voice {
            let rel = format!("styles/style_{s}.wav");
            std::fs::write(vdir.join(&rel), b"RIFF0000WAVE").unwrap();
            styles_json.push(serde_json::json!({
                "id": format!("style_{s}"),
                "label": format!("Style {s}"),
                "mood": "natural",
                "ref_audio": rel,
                "ref_text": format!("Reference transcript text for voice {v} style {s}."),
                "temperature": 0.7,
                "duration_sec": 3.2,
                "warnings": []
            }));
        }
        let profile = serde_json::json!({
            "name": format!("Voice {v}"),
            "language": "chinese",
            "description": format!("Synthetic voice {v}"),
            "default_style": "style_0",
            "default_temperature": 0.7,
            "styles": styles_json
        });
        std::fs::write(
            vdir.join("profile.json"),
            serde_json::to_string_pretty(&profile).unwrap(),
        )
        .unwrap();
    }
}

fn seed_large_mlx_cache(cache_root: &Path, model_id: &str, file_count: usize) -> PathBuf {
    let parts: Vec<&str> = model_id.split('/').collect();
    let model_dir = cache_root
        .join("hf")
        .join("hub")
        .join(format!("models--{}--{}", parts[0], parts[1]));
    std::fs::create_dir_all(&model_dir).unwrap();
    let subdirs = 20;
    for d in 0..subdirs {
        std::fs::create_dir_all(model_dir.join(format!("shard_{d:02}"))).unwrap();
    }
    let payload = [0u8; 128];
    for i in 0..file_count {
        let p = model_dir
            .join(format!("shard_{:02}", i % subdirs))
            .join(format!("file_{i:05}.bin"));
        std::fs::write(p, payload).unwrap();
    }
    model_dir
}

#[tokio::test]
async fn overview_voices_and_catalog_delete_preserve_exact_response_and_symlink_safety() {
    let guard = TempDirGuard::new("mira-offload-parity");
    let (cfg, cfg_path) = build_test_config(&guard);
    let voices_dir = PathBuf::from(&cfg.storage.voices_dir);

    // Seed multi-style voice + legacy ref.wav-only voice + 0-style voice
    seed_voices(&voices_dir, 2, 2);
    let legacy_dir = voices_dir.join("legacy-ref-only");
    std::fs::create_dir_all(&legacy_dir).unwrap();
    std::fs::write(legacy_dir.join("ref.wav"), b"RIFF0000WAVE").unwrap();

    let empty_multi = voices_dir.join("empty-multi");
    std::fs::create_dir_all(&empty_multi).unwrap();
    std::fs::write(
        empty_multi.join("profile.json"),
        serde_json::json!({ "name": "Empty Multi", "styles": [] }).to_string(),
    )
    .unwrap();

    let state = make_test_state(guard.path(), cfg.clone(), cfg_path);
    let _ = state.telemetry.collect_once().await;

    // Seed a custom catalog entry + real mac_local MLX cache directory
    state
        .catalog
        .upsert_custom(CustomModelEntry {
            id: "mlx-community/Parity-Model".to_string(),
            name: "Parity Model".to_string(),
            node: "mac_local".to_string(),
            modality: "llm".to_string(),
            repo_or_url: "mlx-community/Parity-Model".to_string(),
            default_steps: None,
            default_guidance: None,
            added_at: "2026-01-01T00:00:00Z".to_string(),
            source: None,
            managed_path: None,
            endpoint_url: None,
            format: None,
            quantization: None,
        })
        .unwrap();
    let model_dir = seed_large_mlx_cache(
        state.catalog.mac_mlx_cache_dir(),
        "mlx-community/Parity-Model",
        10,
    );
    assert!(model_dir.exists());

    // Seed a symlink inside mac_mlx cache pointing outside the cache root
    let outside_dir = guard.path().join("outside-secret");
    std::fs::create_dir_all(&outside_dir).unwrap();
    std::fs::write(outside_dir.join("secret.txt"), "do not delete").unwrap();
    #[cfg(unix)]
    {
        let hub_dir = state.catalog.mac_mlx_cache_dir().join("hf").join("hub");
        std::fs::create_dir_all(&hub_dir).unwrap();
        std::os::unix::fs::symlink(&outside_dir, hub_dir.join("models--evil--escape")).unwrap();
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://{addr}");
    let key = &cfg.server.api_key;

    // 1) GET /api/voices and GET /api/overview voices_count exact parity
    let voices_resp: Value = client
        .get(format!("{base}/api/voices"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(voices_resp["tts_enabled"].is_boolean());
    assert!(voices_resp["asr_enabled"].is_boolean());
    assert!(voices_resp["moss_enabled"].is_boolean());
    assert!(voices_resp["default_model"].is_string());
    assert!(voices_resp["default_temperature"].is_number());
    assert!(voices_resp["prompt_cards"].is_array());
    let voices_arr = voices_resp["voices"].as_array().unwrap();
    assert!(
        voices_arr.iter().any(|v| v["id"] == "legacy-ref-only"),
        "legacy ref.wav-only profile must appear in GET /api/voices"
    );

    let overview_resp: Value = client
        .get(format!("{base}/api/overview"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        overview_resp["voices_count"].as_u64(),
        Some(voices_arr.len() as u64),
        "/api/overview voices_count must equal /api/voices voices.len()"
    );

    // 2) Disk remains single source of truth: adding a voice dir is immediately visible
    let added_dir = voices_dir.join("added-live");
    std::fs::create_dir_all(&added_dir).unwrap();
    std::fs::write(added_dir.join("ref.wav"), b"RIFF0000WAVE").unwrap();

    let overview_after: Value = client
        .get(format!("{base}/api/overview"))
        .bearer_auth(key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        overview_after["voices_count"].as_u64(),
        Some((voices_arr.len() + 1) as u64),
        "new voice directory on disk must be reflected immediately without stale cache"
    );

    // 3) DELETE /api/catalog/item rejects delete_files=true with 400 and preserves files on disk
    let del_physical = client
        .delete(format!(
            "{base}/api/catalog/item?node=mac_local&id=mlx-community/Parity-Model&delete_files=true"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(del_physical.status(), reqwest::StatusCode::BAD_REQUEST);
    assert!(
        model_dir.exists(),
        "mac_local cache dir must not be deleted by legacy DELETE /api/catalog/item"
    );

    // 4) DELETE /api/catalog/item unregisters custom entry without deleting physical files
    let del_ok = client
        .delete(format!(
            "{base}/api/catalog/item?node=mac_local&id=mlx-community/Parity-Model"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(del_ok.status(), reqwest::StatusCode::OK);
    let del_body: Value = del_ok.json().await.unwrap();
    assert_eq!(del_body["removed_custom"], Value::Bool(true));
    assert_eq!(del_body["deleted_files"], Value::Bool(false));
    assert!(
        model_dir.exists(),
        "unregistering via DELETE /api/catalog/item must preserve physical cache dir"
    );

    // 5) DELETE /api/catalog/item rejects symlink escape / delete_files=true with 400 and preserves external files
    #[cfg(unix)]
    {
        let del_symlink = client
            .delete(format!(
                "{base}/api/catalog/item?node=mac_local&id=evil/escape&delete_files=true"
            ))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(del_symlink.status(), reqwest::StatusCode::BAD_REQUEST);
        assert!(
            outside_dir.join("secret.txt").is_file(),
            "symlink target outside cache root must never be deleted"
        );
    }

    // 6) DELETE /api/catalog/item rejects path traversal id with 400
    let del_traversal = client
        .delete(format!(
            "{base}/api/catalog/item?node=mac_local&id=../../outside-secret"
        ))
        .bearer_auth(key)
        .send()
        .await
        .unwrap();
    assert_eq!(del_traversal.status(), reqwest::StatusCode::BAD_REQUEST);

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_runtime_timer_stays_responsive_during_cache_delete_and_overview_polling() {
    let guard = TempDirGuard::new("mira-offload-jitter");
    let (cfg, cfg_path) = build_test_config(&guard);
    let voices_dir = PathBuf::from(&cfg.storage.voices_dir);
    seed_voices(&voices_dir, 50, 10);

    let state = make_test_state(guard.path(), cfg.clone(), cfg_path);
    let _ = state.telemetry.collect_once().await;

    state
        .catalog
        .upsert_custom(CustomModelEntry {
            id: "mlx-community/Jitter-Model".to_string(),
            name: "Jitter Model".to_string(),
            node: "mac_local".to_string(),
            modality: "llm".to_string(),
            repo_or_url: "mlx-community/Jitter-Model".to_string(),
            default_steps: None,
            default_guidance: None,
            added_at: "2026-01-01T00:00:00Z".to_string(),
            source: None,
            managed_path: None,
            endpoint_url: None,
            format: None,
            quantization: None,
        })
        .unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let stop = Arc::new(AtomicBool::new(false));
    let max_lag_us = Arc::new(AtomicU64::new(0));
    let ticks = Arc::new(AtomicU64::new(0));
    let stop_t = Arc::clone(&stop);
    let max_lag_t = Arc::clone(&max_lag_us);
    let ticks_t = Arc::clone(&ticks);

    let timer = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(5));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        interval.tick().await;
        let mut prev = Instant::now();
        while !stop_t.load(Ordering::Relaxed) {
            interval.tick().await;
            let now = Instant::now();
            let elapsed = now.duration_since(prev);
            prev = now;
            let lag_us = elapsed.saturating_sub(Duration::from_millis(5)).as_micros() as u64;
            max_lag_t.fetch_max(lag_us, Ordering::Relaxed);
            ticks_t.fetch_add(1, Ordering::Relaxed);
        }
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://{addr}");
    let key = cfg.server.api_key.clone();

    let mut handles = Vec::new();
    // Unregister a custom catalog entry concurrently with overview + voice list requests
    {
        let c = client.clone();
        let b = base.clone();
        let k = key.clone();
        handles.push(tokio::spawn(async move {
            let resp = c
                .delete(format!(
                    "{b}/api/catalog/item?node=mac_local&id=mlx-community/Jitter-Model"
                ))
                .bearer_auth(&k)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let body: Value = resp.json().await.unwrap();
            assert_eq!(body["removed_custom"], Value::Bool(true));
            assert_eq!(body["deleted_files"], Value::Bool(false));
        }));
    }
    for _ in 0..3 {
        let c = client.clone();
        let b = base.clone();
        let k = key.clone();
        handles.push(tokio::spawn(async move {
            for _ in 0..3 {
                let r1 = c
                    .get(format!("{b}/api/overview"))
                    .bearer_auth(&k)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(r1.status(), reqwest::StatusCode::OK);
            }
            let r2 = c
                .get(format!("{b}/api/voices"))
                .bearer_auth(&k)
                .send()
                .await
                .unwrap();
            assert_eq!(r2.status(), reqwest::StatusCode::OK);
        }));
    }

    for h in handles {
        h.await.unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    timer.await.unwrap();
    server.abort();

    let max_lag_ms = max_lag_us.load(Ordering::Relaxed) as f64 / 1000.0;
    assert!(
        ticks.load(Ordering::Relaxed) >= 1,
        "5ms periodic timer should have ticked at least once"
    );
    assert!(
        max_lag_ms < 100.0,
        "Tokio worker thread stalled during blocking fs operations: max 5ms timer lag = {max_lag_ms:.2} ms"
    );
}
