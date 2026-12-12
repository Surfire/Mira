mod client;
mod comfy_graph;
mod media;
mod vlm;

pub use client::{
    ColabClient, ColabExposedModel, ColabRuntimeCache, ColabStatusDetail, ColabWakeOptions,
    colab_gpu_cu_per_hour, estimate_colab_cu, parse_colab_usage_balance,
};
pub use comfy_graph::{
    COLAB_IMAGE_DEFAULT_MODEL, COLAB_SULPHUR3_MODEL, COLAB_VIDEO_DEFAULT_MODEL,
    ComfyImageGraphParams, ComfyVideoGraphParams, H3_AUDIO_VAE, H3_CLIP_INT8, H3_CLIP_NVFP4,
    H3_IMAGE_UNET, H3_IMAGE_VAE, H3_VIDEO_TURBO_LORA, H3_VIDEO_UNET, H3_VIDEO_VAE_INT8,
    SULPHUR3_VIDEO_UNET, align_32, build_comfy_image_graph, build_comfy_video_graph,
    extract_comfy_saved_output, is_sulphur3_model, normalize_colab_image_model,
    normalize_colab_video_model, quantize_h3_frames, resolve_h3_encoder,
};
pub(crate) use media::atomic_write_bytes_async;
pub use media::{
    ColabViewFetchError, decode_base64_image, discover_colab_prepare_command,
    discover_colab_prepare_command_async,
};

#[cfg(test)]
mod tests {
    use std::sync::{Arc, RwLock};

    use super::client::format_colab_boot_failure;
    use super::media::find_declarative_workflow_endpoint;
    use super::*;
    use crate::config::{MiraConfig, NodeConfig};
    use crate::jobs::JobRegistry;
    use crate::telemetry::TelemetryHub;

    #[test]
    fn parses_colab_usage_output() {
        let out = "Current balance: 2500.47 compute units\nUsage rate: 0.00/hr\n";
        assert_eq!(parse_colab_usage_balance(out), Some(2500.47));
    }

    #[test]
    fn exposed_vlm_models_always_visible_when_enabled_with_on_demand_flag() {
        let mut cfg = MiraConfig::default();
        cfg.nodes.insert(
            "colab".to_string(),
            NodeConfig {
                enabled: true,
                kind: "colab_gate".to_string(),
                base_url: Some("http://127.0.0.1:18788".to_string()),
                ..Default::default()
            },
        );
        let dir = std::env::temp_dir().join(format!("mira-colab-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ledger = crate::ledger::Ledger::open(dir.join("mira.db")).unwrap();
        let arbiter = crate::arbiter::Arbiter::new(cfg.llm.clone());
        let telemetry = TelemetryHub::new(arbiter, Arc::clone(&ledger), false, true);
        let jobs = JobRegistry::new();
        let shared = Arc::new(RwLock::new(cfg));
        let client = ColabClient::new(
            Arc::clone(&shared),
            telemetry,
            jobs,
            ledger,
            dir.join("outputs"),
        );

        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: true,
            }]
        );
        let sleeping_status = serde_json::json!({
            "state": "sleeping",
            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "unloaded" }
        });
        client.update_runtime_from_status(true, "sleeping", Some(&sleeping_status), None);
        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: true,
            }]
        );
        assert!(client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        let ready_status = serde_json::json!({
            "state": "ready",
            "vlm": { "model": "qwen3.8-27b-heretic", "context": 131072, "state": "ready" }
        });
        client.update_runtime_from_status(
            true,
            "ready",
            Some(&ready_status),
            Some(vec!["qwen3.8-27b-heretic".to_string()]),
        );
        assert_eq!(
            client.exposed_vlm_models(),
            vec![ColabExposedModel {
                id: "colab/qwen3.8-27b-heretic".to_string(),
                max_model_len: Some(131072),
                on_demand: false,
            }]
        );

        shared
            .write()
            .unwrap()
            .nodes
            .get_mut("colab")
            .unwrap()
            .enabled = false;
        assert!(client.exposed_vlm_models().is_empty());
        assert!(!client.matches_unprefixed_vlm_model("qwen3.8-27b-heretic"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_h3_clip_encoder_for_g4_nvfp4_and_a100_int8() {
        let g4_clips = vec![
            "t5xxl_fp16.safetensors".to_string(),
            H3_CLIP_NVFP4.to_string(),
        ];
        assert_eq!(resolve_h3_encoder(Some(&g4_clips)), H3_CLIP_NVFP4);

        let a100_clips = vec![
            "t5xxl_fp16.safetensors".to_string(),
            H3_CLIP_INT8.to_string(),
        ];
        assert_eq!(resolve_h3_encoder(Some(&a100_clips)), H3_CLIP_INT8);

        assert_eq!(resolve_h3_encoder(None), H3_CLIP_NVFP4);
        assert_eq!(resolve_h3_encoder(Some(&[])), H3_CLIP_NVFP4);
    }

    #[test]
    fn builds_valid_comfy_image_t2i_and_i2i_edit_graphs() {
        let t2i_params = ComfyImageGraphParams {
            prompt: "warm editorial ceramic vase".to_string(),
            width: 1024,
            height: 768,
            explicit_size: true,
            steps: 6,
            seed: 42,
            clip_name: H3_CLIP_INT8.to_string(),
            remote_input_image: None,
        };
        let (t2i, targets) = build_comfy_image_graph(&t2i_params);
        assert_eq!(targets, vec!["9"]);
        assert_eq!(t2i["23:1"]["inputs"]["unet_name"], H3_IMAGE_UNET);
        assert_eq!(t2i["23:2"]["inputs"]["clip_name"], H3_CLIP_INT8);
        assert_eq!(
            t2i["23:24"]["inputs"]["value"],
            "warm editorial ceramic vase"
        );
        assert_eq!(t2i["23:5"]["inputs"]["width"], 1024);
        assert_eq!(t2i["23:5"]["inputs"]["height"], 768);
        assert_eq!(t2i["23:7"]["inputs"]["steps"], 6);
        assert_eq!(t2i["23:7"]["inputs"]["seed"], 42);

        let edit_params = ComfyImageGraphParams {
            prompt: "turn the vase cobalt blue".to_string(),
            width: 1024,
            height: 1024,
            explicit_size: true,
            steps: 6,
            seed: 99,
            clip_name: H3_CLIP_NVFP4.to_string(),
            remote_input_image: Some("mira_abcdef0123456789.png".to_string()),
        };
        let (edit, edit_targets) = build_comfy_image_graph(&edit_params);
        assert_eq!(edit_targets, vec!["9"]);
        assert_eq!(edit["30"]["inputs"]["clip_name"], H3_CLIP_NVFP4);
        assert_eq!(edit["45"]["inputs"]["image"], "mira_abcdef0123456789.png");
        assert_eq!(
            edit["32"]["inputs"]["images.image_1"],
            serde_json::json!(["48", 0])
        );
        assert_eq!(edit["32"]["inputs"]["width"], 1024);
        assert_eq!(edit["32"]["inputs"]["height"], 1024);
        assert_eq!(edit["43"]["inputs"]["value"], "turn the vase cobalt blue");
    }

    #[test]
    fn builds_valid_comfy_video_graphs_for_h3_sulphur3_and_i2v() {
        let h3_params = ComfyVideoGraphParams {
            prompt: "rain on neon window with soft thunder".to_string(),
            model: COLAB_VIDEO_DEFAULT_MODEL.to_string(),
            width: 1280,
            height: 704,
            num_frames: 121,
            fps: 24,
            steps: 8,
            seed: 7,
            clip_name: H3_CLIP_INT8.to_string(),
            remote_first_frame: None,
            lora: None,
            lora_scale: 1.0,
        };
        let (graph, targets, q_frames, steps, turbo) = build_comfy_video_graph(&h3_params);
        assert_eq!(targets, vec!["92"]);
        assert_eq!(q_frames, 124);
        assert_eq!(steps, 8);
        assert!(turbo);
        assert_eq!(graph["140:127"]["inputs"]["unet_name"], H3_VIDEO_UNET);
        assert_eq!(graph["140:128"]["inputs"]["clip_name"], H3_CLIP_INT8);
        assert_eq!(graph["140:139"]["inputs"]["value"], true);
        assert!(graph.get("first_frame").is_none());

        let s3_params = ComfyVideoGraphParams {
            prompt: "camera pans across dusk harbour".to_string(),
            model: COLAB_SULPHUR3_MODEL.to_string(),
            width: 832,
            height: 480,
            num_frames: 90,
            fps: 24,
            steps: 20,
            seed: 123,
            clip_name: H3_CLIP_NVFP4.to_string(),
            remote_first_frame: Some("mira_firstframe.png".to_string()),
            lora: Some("h3-realism-people-t2v-i2v-r2v".to_string()),
            lora_scale: 0.6,
        };
        let (s3_graph, s3_targets, s3_frames, s3_steps, s3_turbo) =
            build_comfy_video_graph(&s3_params);
        assert_eq!(s3_targets, vec!["92"]);
        assert_eq!(s3_frames, 90);
        assert_eq!(s3_steps, 20);
        assert!(!s3_turbo);
        assert_eq!(
            s3_graph["140:127"]["inputs"]["unet_name"],
            SULPHUR3_VIDEO_UNET
        );
        assert_eq!(s3_graph["140:128"]["inputs"]["clip_name"], H3_CLIP_NVFP4);
        assert_eq!(s3_graph["140:139"]["inputs"]["value"], false);
        assert_eq!(
            s3_graph["first_frame"]["inputs"]["image"],
            "mira_firstframe.png"
        );
        assert_eq!(
            s3_graph["140:131"]["inputs"]["first_frame"],
            serde_json::json!(["first_frame_scaled", 0])
        );
        assert_eq!(
            s3_graph["custom_lora_0"]["inputs"]["lora_name"],
            "h3-realism-people-t2v-i2v-r2v.safetensors"
        );
        assert_eq!(
            s3_graph["140:126"]["inputs"]["model"],
            serde_json::json!(["custom_lora_0", 0])
        );
    }

    #[test]
    fn decodes_base64_and_data_urls_cleanly() {
        let plain = decode_base64_image("SGVsbG8gTWlyYQ==").unwrap();
        assert_eq!(plain, b"Hello Mira");
        let data_url = decode_base64_image("data:image/png;base64,iVBORw0KGgo=").unwrap();
        assert_eq!(&data_url[..4], b"\x89PNG");
        assert!(decode_base64_image("!!!invalid!!!").is_err());
    }

    #[test]
    fn formats_colab_boot_failure_with_concrete_log_detail() {
        let lines = vec![
            "allocating Colab A100 VM (1/1, timeout=600s) …".to_string(),
            "boot error: colab new failed (1): [colab] Creating session 'vpipe'...".to_string(),
            "[colab] Backend returned HTTP 503 while allocating A100. capacity temporarily unavailable".to_string(),
        ];
        let msg = format_colab_boot_failure("sleeping", "boot failed; see setup log", &lines);
        assert!(msg.contains("HTTP 503"), "got: {msg}");
        assert!(msg.contains("A100"), "got: {msg}");
        assert!(msg.contains("多卡回退"), "got: {msg}");

        let fallback = format_colab_boot_failure("failed", "kernel timeout", &[]);
        assert!(fallback.contains("kernel timeout"), "got: {fallback}");
    }

    #[test]
    fn estimates_colab_cu_from_gpu_tier_and_prefers_observed_delta() {
        assert_eq!(colab_gpu_cu_per_hour(Some("H100")), 13.5);
        assert_eq!(colab_gpu_cu_per_hour(Some("A100")), 11.8);
        assert_eq!(colab_gpu_cu_per_hour(Some("G4")), 8.0);
        assert_eq!(colab_gpu_cu_per_hour(Some("L4")), 4.8);
        assert_eq!(colab_gpu_cu_per_hour(Some("T4")), 1.96);
        assert_eq!(colab_gpu_cu_per_hour(None), 6.0);

        assert_eq!(estimate_colab_cu(Some("G4"), 180.0, None), 0.4);
        assert_eq!(estimate_colab_cu(Some("A100"), 180.0, None), 0.59);
        assert_eq!(estimate_colab_cu(Some("H100"), 3600.0, None), 13.5);
        assert_eq!(estimate_colab_cu(Some("A100"), 180.0, Some(0.3219)), 0.322);
        assert_eq!(estimate_colab_cu(Some("T4"), 0.0, None), 0.0);
        assert_eq!(estimate_colab_cu(Some("T4"), -5.0, None), 0.0);
    }

    #[test]
    fn detects_declarative_profile_endpoints_and_falls_back_when_absent() {
        let legacy = serde_json::json!({
            "profiles": [{
                "id": "minimax-h3-studio",
                "workflows": [{ "id": "image-t2i", "title": "MiniMax H3 Image" }]
            }]
        });
        assert_eq!(
            find_declarative_workflow_endpoint(&legacy, "image-t2i"),
            None
        );

        let declarative = serde_json::json!({
            "profiles": [{
                "id": "minimax-h3-studio",
                "workflows": [
                    { "id": "image-t2i", "execute_url": "/_gate/run/image-t2i" },
                    { "id": "video-t2v", "declarative": true }
                ]
            }]
        });
        assert_eq!(
            find_declarative_workflow_endpoint(&declarative, "image-t2i").as_deref(),
            Some("/_gate/run/image-t2i")
        );
        assert_eq!(
            find_declarative_workflow_endpoint(&declarative, "video-t2v").as_deref(),
            Some("/_gate/workflows/video-t2v/run")
        );
    }

    #[test]
    fn comfy_video_graph_honors_custom_fps_in_create_video_and_length_expression() {
        for custom_fps in [16u32, 30u32] {
            let params = ComfyVideoGraphParams {
                prompt: "cinematic ocean waves".to_string(),
                model: COLAB_VIDEO_DEFAULT_MODEL.to_string(),
                width: 832,
                height: 480,
                num_frames: 73,
                fps: custom_fps,
                steps: 8,
                seed: 42,
                clip_name: H3_CLIP_NVFP4.to_string(),
                remote_first_frame: None,
                lora: None,
                lora_scale: 1.0,
            };
            let (graph, _, q_frames, _, _) = build_comfy_video_graph(&params);
            assert_eq!(q_frames, 73);
            assert_eq!(graph["140:130"]["inputs"]["fps"], custom_fps);
            let expr = graph["140:132"]["inputs"]["expression"]
                .as_str()
                .expect("expression string");
            assert!(
                expr.contains(&format!("round(a * {custom_fps})")),
                "expected custom fps {custom_fps} in ComfyMathExpression, got: {expr}"
            );
            let seconds = graph["140:133"]["inputs"]["value"].as_f64().unwrap();
            let expected_secs = (73.0 / custom_fps as f64 * 10000.0).round() / 10000.0;
            assert!((seconds - expected_secs).abs() < 1e-6);
        }
    }
}
