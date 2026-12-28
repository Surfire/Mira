mod cache;
mod loras;
mod runner;
mod ssh;

pub(crate) use cache::WSL_MIN_FREE_DISK_GB;
pub use cache::{WslCacheEntry, WslCacheReport};
pub use loras::{
    LoraSpec, MAX_CUSTOM_LORAS, RemoteLoraEntry, RemoteLoraReport, format_lora_summary,
    matches_model_scope, normalize_requested_loras,
};
pub(crate) use runner::resolve_wsl_image_defaults;
pub use runner::{
    ArtifactRef, ImageGenRequest, VideoGenRequest, WorkflowInputFile, WorkflowRunRequest,
    WslRemoteFetchError, WslRunner, is_ref2v_model, is_wsl_h3_model, post_idle_probe_delay_secs,
};
pub use ssh::{parse_nvidia_smi_csv, shell_quote, ssh_base_args};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::{Arc, RwLock};

    use uuid::Uuid;

    use super::runner::{resolve_wsl_image_defaults, resolve_wsl_video_defaults};
    use super::ssh::{parse_df_avail_gb, resolve_sandboxed_input_path, sanitize_remote_filename};
    use super::*;
    use crate::arbiter::Arbiter;
    use crate::config::{MiraConfig, NodeConfig};
    use crate::jobs::JobRegistry;
    use crate::ledger::Ledger;
    use crate::nodes::KIND_REMOTE_SSH;
    use crate::telemetry::TelemetryHub;

    #[test]
    fn parses_nvidia_smi_csv_output() {
        let line = "NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 612, 42, 58, 185.40";
        let snap = parse_nvidia_smi_csv(line, Some("img-1234".into()));
        assert!(snap.reachable);
        assert_eq!(
            snap.gpu_name.as_deref(),
            Some("NVIDIA GeForce RTX 4070 Ti SUPER")
        );
        assert_eq!(snap.vram_total_mb, 16376.0);
        assert_eq!(snap.vram_used_mb, 612.0);
        assert_eq!(snap.gpu_util_pct, 42.0);
        assert_eq!(snap.temp_c, 58.0);
        assert_eq!(snap.power_w, 185.4);
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        assert_eq!(shell_quote("a'b"), "'a'\"'\"'b'");
    }

    #[test]
    fn detects_wsl_h3_and_sulphur_models() {
        assert!(is_wsl_h3_model("wsl/minimax-h3-image"));
        assert!(is_wsl_h3_model("wsl/minimax-h3-video"));
        assert!(is_wsl_h3_model("wsl/sulphur-3"));
        assert!(!is_wsl_h3_model("Tongyi-MAI/Z-Image-Turbo"));
        assert!(!is_wsl_h3_model("Wan-AI/Wan2.2-TI2V-5B-Diffusers"));
    }

    #[test]
    fn resolves_model_specific_wsl_defaults_without_overriding_explicit_args() {
        assert_eq!(resolve_wsl_image_defaults("wsl/minimax-h3-image", None), 6);
        assert_eq!(
            resolve_wsl_image_defaults("wsl/minimax-h3-image", Some(10)),
            10
        );
        assert_eq!(
            resolve_wsl_image_defaults("Tongyi-MAI/Z-Image-Turbo", None),
            8
        );
        assert_eq!(
            resolve_wsl_video_defaults("wsl/minimax-h3-video", None, None, None, None),
            (832, 480, 73, 8)
        );
        assert_eq!(
            resolve_wsl_video_defaults(
                "wsl/minimax-h3-video",
                Some(960),
                Some(544),
                Some(90),
                Some(12)
            ),
            (960, 544, 90, 12)
        );
        assert_eq!(
            resolve_wsl_video_defaults("wsl/minimax-h3-ref2v", None, None, None, None),
            (832, 480, 73, 4)
        );
        assert_eq!(
            resolve_wsl_video_defaults("Wan-AI/Wan2.2-TI2V-5B-Diffusers", None, None, None, None),
            (1280, 704, 49, 40)
        );
    }

    #[test]
    fn computes_post_idle_probe_delay_with_floor_and_grace() {
        assert_eq!(post_idle_probe_delay_secs(Some("10m"), 300, 60), 615);
        assert_eq!(post_idle_probe_delay_secs(Some("10s"), 300, 60), 75);
        assert_eq!(post_idle_probe_delay_secs(None, 180, 30), 195);
        assert_eq!(post_idle_probe_delay_secs(Some(""), 300, 60), 315);
    }

    #[test]
    fn enforces_workflow_input_filename_and_sandbox_boundaries() {
        assert_eq!(
            sanitize_remote_filename("frame_01.png").unwrap(),
            "frame_01.png"
        );
        assert!(sanitize_remote_filename("foo;id").is_err());
        assert!(sanitize_remote_filename(".hidden").is_err());
        assert!(sanitize_remote_filename("-opt").is_err());

        let root = std::env::temp_dir().join(format!("mira-wsl-sandbox-{}", Uuid::new_v4()));
        let out_dir = root.join("outputs");
        let voices_dir = root.join("voices");
        let secret_dir = root.join("secrets");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&voices_dir).unwrap();
        fs::create_dir_all(&secret_dir).unwrap();

        let ok_file = out_dir.join("ok.png");
        let secret_file = secret_dir.join("id_ed25519");
        fs::write(&ok_file, b"png").unwrap();
        fs::write(&secret_file, b"PRIVATE").unwrap();

        assert!(
            resolve_sandboxed_input_path(ok_file.to_str().unwrap(), &out_dir, &voices_dir).is_ok()
        );
        assert!(
            resolve_sandboxed_input_path(secret_file.to_str().unwrap(), &out_dir, &voices_dir)
                .is_err()
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ssh_base_args_enables_controlmaster_and_option_separator() {
        let args = ssh_base_args("my-wsl-gpu", 7);
        assert!(args.windows(2).any(|w| w == ["-o", "BatchMode=yes"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ConnectTimeout=7"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ControlMaster=auto"]));
        assert!(args.windows(2).any(|w| w == ["-o", "ControlPersist=120"]));
        let sep_idx = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(
            args.get(sep_idx + 1).map(String::as_str),
            Some("my-wsl-gpu")
        );
    }

    #[test]
    fn parses_df_available_gb_output() {
        assert_eq!(parse_df_avail_gb("42\n"), Some(42));
        assert_eq!(parse_df_avail_gb("  15G \n"), Some(15));
        assert_eq!(parse_df_avail_gb(""), None);
    }

    #[tokio::test]
    async fn per_node_gpu_locks_allow_parallel_multi_ssh_nodes() {
        let dir = std::env::temp_dir().join(format!("mira-wsl-locks-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = MiraConfig::default();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.nodes.insert(
            "wsl_cuda".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("box-a".to_string()),
                ..Default::default()
            },
        );
        cfg.nodes.insert(
            "rtx_lab".to_string(),
            NodeConfig {
                enabled: true,
                kind: KIND_REMOTE_SSH.to_string(),
                ssh_host: Some("box-b".to_string()),
                ..Default::default()
            },
        );

        let ledger = Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), true, false);
        let jobs = JobRegistry::new();
        let runner = WslRunner::new(Arc::new(RwLock::new(cfg)), jobs, ledger, telemetry);

        // Multi-SSH config resolution targets exact requested node instead of hardcoding wsl_cuda
        let (id_a, _, host_a) = runner.require_cfg_for(Some("wsl_cuda")).unwrap();
        let (id_b, _, host_b) = runner.require_cfg_for(Some("rtx_lab")).unwrap();
        assert_eq!((id_a.as_str(), host_a.as_str()), ("wsl_cuda", "box-a"));
        assert_eq!((id_b.as_str(), host_b.as_str()), ("rtx_lab", "box-b"));

        // Holding GPU lock on wsl_cuda does NOT block rtx_lab
        let lock_a = runner.node_gpu_lock("wsl_cuda");
        let lock_b = runner.node_gpu_lock("rtx_lab");
        let _guard_a = lock_a.lock().await;
        assert!(lock_a.try_lock().is_err(), "same node lock must serialize");
        assert!(
            lock_b.try_lock().is_ok(),
            "different remote_ssh node must acquire its own lock concurrently"
        );

        let guard = runner.begin_cache_prune("wsl_cuda", None).unwrap();
        assert!(runner.begin_cache_prune("rtx_lab", None).is_ok());
        assert!(runner.begin_cache_prune("wsl_cuda", None).is_err());
        let _transfer = runner.jobs.create_job(
            "dl".into(),
            "download".into(),
            "wsl_cuda".into(),
            "hf:test/model".into(),
        );
        let wait = runner.wait_for_cache_maintenance("wsl_cuda");
        tokio::pin!(wait);
        assert!(futures_util::poll!(&mut wait).is_pending());
        drop(guard);
        wait.await;
        assert!(runner.begin_cache_prune("wsl_cuda", None).is_err());
        assert!(runner.begin_cache_prune("wsl_cuda", Some("dl")).is_ok());
        let _task = runner.jobs.create_job(
            "img".into(),
            "image".into(),
            "wsl_cuda".into(),
            "test/other".into(),
        );
        assert!(runner.begin_cache_prune("wsl_cuda", Some("dl")).is_err());
        runner.jobs.finish_job("img", "succeeded", vec![], None);
        assert!(runner.jobs.cancel_job("dl"));
        assert!(runner.begin_cache_prune("wsl_cuda", Some("dl")).is_err());
        runner
            .jobs
            .finish_job_with_cleanup("dl", "cancelled", vec![], None, false);
        assert!(runner.begin_cache_prune("wsl_cuda", None).is_err());
        assert!(runner.begin_cache_prune("rtx_lab", None).is_ok());

        // If the original node goes away, a prune must not follow the WSL
        // alias to the other host. Hold its lock to keep this test offline.
        runner.config.write().unwrap().nodes.remove("wsl_cuda");
        let _other = runner.begin_cache_prune("rtx_lab", None).unwrap();
        let err = runner
            .inspect_cache_for_node(Some("wsl_cuda"), true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("fallback node"));

        let _ = fs::remove_dir_all(&dir);
    }
}
