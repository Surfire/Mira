use anyhow::{Result, anyhow};

pub const COLAB_IMAGE_DEFAULT_MODEL: &str = "colab/minimax-h3-image";
pub const COLAB_VIDEO_DEFAULT_MODEL: &str = "colab/minimax-h3-video";
pub const COLAB_SULPHUR3_MODEL: &str = "colab/sulphur-3";

pub const H3_CLIP_NVFP4: &str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
pub const H3_CLIP_INT8: &str = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
pub const H3_IMAGE_UNET: &str = "minimax_h3_image_pruned_int8_convrot.safetensors";
pub const H3_IMAGE_VAE: &str = "minimax_h3_image_vae_fp16.safetensors";
pub const H3_VIDEO_UNET: &str = "minimax_h3_fl2va_pruned_int8_convrot.safetensors";
pub const SULPHUR3_VIDEO_UNET: &str = "s3.safetensors";
pub const H3_VIDEO_VAE_INT8: &str = "minimax_h3_video_vae_int8_convrot.safetensors";
pub const H3_AUDIO_VAE: &str = "minimax_h3_audio_vae_fp32.safetensors";
pub const H3_VIDEO_TURBO_LORA: &str = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors";

/// Auto-select an available H3 CLIP encoder from ComfyUI `/object_info/CLIPLoader`.
/// Works seamlessly on both Blackwell G4 (`nvfp4_awq`) and A100/H100 (`int8_convrot`).
pub fn resolve_h3_encoder(available_clips: Option<&[String]>) -> String {
    if let Some(choices) = available_clips {
        for preferred in [H3_CLIP_NVFP4, H3_CLIP_INT8] {
            if choices.iter().any(|c| c == preferred) {
                return preferred.to_string();
            }
        }
        if let Some(matched) = choices
            .iter()
            .find(|c| c.contains("qwen3vl_32b_minimax_h3"))
        {
            return matched.clone();
        }
    }
    H3_CLIP_NVFP4.to_string()
}

/// Quantize requested video frames to MiniMax H3's native `17k + 5` temporal latent grid.
pub fn quantize_h3_frames(requested: u32) -> u32 {
    let n = requested.clamp(22, 362);
    n + (5 + 17 - (n % 17)) % 17
}

pub fn align_32(val: u32, min_val: u32, max_val: u32) -> u32 {
    let clamped = val.clamp(min_val, max_val);
    (((clamped + 16) / 32) * 32).clamp(min_val, max_val)
}

pub fn normalize_colab_image_model(raw: Option<&str>) -> String {
    let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return COLAB_IMAGE_DEFAULT_MODEL.to_string();
    };
    let lower = m.to_ascii_lowercase();
    if lower.starts_with("colab/") {
        m.to_string()
    } else if lower.contains("minimax") || lower.contains("h3") {
        COLAB_IMAGE_DEFAULT_MODEL.to_string()
    } else {
        format!("colab/{m}")
    }
}

pub fn normalize_colab_video_model(raw: Option<&str>) -> String {
    let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return COLAB_VIDEO_DEFAULT_MODEL.to_string();
    };
    let lower = m.to_ascii_lowercase();
    if lower.contains("sulphur") || lower == "s3" || lower == "colab/s3" {
        COLAB_SULPHUR3_MODEL.to_string()
    } else if lower.contains("minimax") || lower.contains("h3") {
        COLAB_VIDEO_DEFAULT_MODEL.to_string()
    } else if lower.starts_with("colab/") {
        m.to_string()
    } else {
        format!("colab/{m}")
    }
}

pub fn is_sulphur3_model(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("sulphur") || m == "s3" || m == "colab/s3" || m.ends_with("/s3.safetensors")
}

#[derive(Debug, Clone)]
pub struct ComfyImageGraphParams {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub explicit_size: bool,
    pub steps: u32,
    pub seed: u64,
    pub clip_name: String,
    pub remote_input_image: Option<String>,
}

/// Build an exact ComfyUI API graph for `MiniMax-H3-Image` (`image-t2i` or `image-edit` I2I).
pub fn build_comfy_image_graph(params: &ComfyImageGraphParams) -> (serde_json::Value, Vec<String>) {
    let steps = if params.steps == 0 {
        6
    } else {
        params.steps.clamp(1, 50)
    };
    let width = align_32(params.width, 512, 4096);
    let height = align_32(params.height, 512, 4096);
    if let Some(ref remote_image) = params.remote_input_image {
        let mut graph = serde_json::json!({
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": "mira/edit",
                    "images": ["42", 0]
                }
            },
            "29": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": H3_IMAGE_UNET,
                    "weight_dtype": "default"
                }
            },
            "30": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": params.clip_name,
                    "type": "minimax",
                    "device": "default"
                }
            },
            "31": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": H3_IMAGE_VAE
                }
            },
            "45": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": remote_image
                }
            },
            "48": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "resize_type": "scale to multiple",
                    "resize_type.multiple": 32,
                    "scale_method": "area",
                    "input": ["45", 0]
                }
            },
            "43": {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {
                    "value": params.prompt
                }
            },
            "32": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "prompt": ["43", 0],
                    "width": width,
                    "height": height,
                    "clip": ["30", 0],
                    "vae": ["31", 0],
                    "images.image_1": ["48", 0]
                }
            },
            "33": {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["32", 0]
                }
            },
            "38": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": params.seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["29", 0],
                    "positive": ["32", 0],
                    "negative": ["33", 0],
                    "latent_image": ["32", 1]
                }
            },
            "42": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["38", 0],
                    "vae": ["31", 0]
                }
            }
        });
        // Only fall back to GetImageSize when caller did not resolve explicit or upscaled dims.
        if !params.explicit_size
            && let Some(root) = graph.as_object_mut()
        {
            root.insert(
                "50".to_string(),
                serde_json::json!({
                    "class_type": "GetImageSize",
                    "inputs": {
                        "image": ["48", 0]
                    }
                }),
            );
            if let Some(cond_inputs) = root
                .get_mut("32")
                .and_then(|n| n.get_mut("inputs"))
                .and_then(|v| v.as_object_mut())
            {
                cond_inputs.insert("width".to_string(), serde_json::json!(["50", 0]));
                cond_inputs.insert("height".to_string(), serde_json::json!(["50", 1]));
            }
        }
        (graph, vec!["9".to_string()])
    } else {
        let graph = serde_json::json!({
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": "mira/image",
                    "images": ["23:8", 0]
                }
            },
            "23:1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": H3_IMAGE_UNET,
                    "weight_dtype": "default"
                }
            },
            "23:2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": params.clip_name,
                    "type": "minimax",
                    "device": "default"
                }
            },
            "23:3": {
                "class_type": "VAELoader",
                "inputs": {
                    "vae_name": H3_IMAGE_VAE
                }
            },
            "23:24": {
                "class_type": "PrimitiveStringMultiline",
                "inputs": {
                    "value": params.prompt
                }
            },
            "23:5": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "prompt": ["23:24", 0],
                    "width": width,
                    "height": height,
                    "clip": ["23:2", 0],
                    "vae": ["23:3", 0]
                }
            },
            "23:6": {
                "class_type": "ConditioningZeroOut",
                "inputs": {
                    "conditioning": ["23:5", 0]
                }
            },
            "23:7": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": params.seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                    "model": ["23:1", 0],
                    "positive": ["23:5", 0],
                    "negative": ["23:6", 0],
                    "latent_image": ["23:5", 1]
                }
            },
            "23:8": {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": ["23:7", 0],
                    "vae": ["23:3", 0]
                }
            }
        });
        (graph, vec!["9".to_string()])
    }
}

#[derive(Debug, Clone)]
pub struct ComfyVideoGraphParams {
    pub prompt: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub seed: u64,
    pub clip_name: String,
    pub remote_first_frame: Option<String>,
    pub lora: Option<String>,
    pub lora_scale: f32,
}

/// Build an exact ComfyUI API graph for `MiniMax-H3-Video` (`video-t2v`/`video-i2v`) or
/// community `Sulphur-3` (`s3.safetensors` + optional 8-step Turbo LoRA), with synchronized stereo audio.
/// Returns `(graph, targets, quantized_frames, effective_steps, turbo_enabled)`.
pub fn build_comfy_video_graph(
    params: &ComfyVideoGraphParams,
) -> (serde_json::Value, Vec<String>, u32, u32, bool) {
    let width = align_32(params.width, 320, 1280);
    let height = align_32(params.height, 320, 1280);
    let fps = if params.fps == 0 {
        24
    } else {
        params.fps.clamp(1, 120)
    };
    let q_frames = quantize_h3_frames(params.num_frames);
    let seconds = (q_frames as f64 / fps as f64 * 10000.0).round() / 10000.0;
    let length_expr =
        format!("max(5, round(a * {fps})) + (5 - (max(5, round(a * {fps})) % 17)) % 17");

    let unet_name = if is_sulphur3_model(&params.model) {
        SULPHUR3_VIDEO_UNET
    } else {
        H3_VIDEO_UNET
    };

    let use_turbo = params.steps == 0 || params.steps == 40 || params.steps <= 12;
    let turbo_steps = if params.steps == 0 || params.steps == 40 {
        8
    } else {
        params.steps.clamp(4, 12)
    };
    let full_steps = if use_turbo {
        20
    } else {
        params.steps.clamp(13, 50)
    };
    let effective_steps = if use_turbo { turbo_steps } else { full_steps };

    let mut graph = serde_json::json!({
        "92": {
            "class_type": "SaveVideo",
            "inputs": {
                "filename_prefix": "mira/video",
                "format": "auto",
                "format.codec": "auto",
                "codec": "auto",
                "video": ["140:130", 0]
            }
        },
        "140:119": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": H3_VIDEO_VAE_INT8
            }
        },
        "140:120": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": H3_AUDIO_VAE
            }
        },
        "140:121": {
            "class_type": "VAEDecodeAudio",
            "inputs": {
                "samples": ["140:125", 0],
                "vae": ["140:120", 0]
            }
        },
        "140:122": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["140:125", 0],
                "vae": ["140:119", 0]
            }
        },
        "140:123": {
            "class_type": "KSamplerSelect",
            "inputs": {
                "sampler_name": "res_multistep"
            }
        },
        "140:124": {
            "class_type": "BasicScheduler",
            "inputs": {
                "scheduler": "simple",
                "steps": ["140:136", 0],
                "denoise": 1,
                "model": ["140:135", 0]
            }
        },
        "140:125": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["140:129", 0],
                "guider": ["140:126", 0],
                "sampler": ["140:123", 0],
                "sigmas": ["140:124", 0],
                "latent_image": ["140:131", 1]
            }
        },
        "140:126": {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["140:135", 0],
                "conditioning": ["140:131", 0]
            }
        },
        "140:127": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": unet_name,
                "weight_dtype": "default"
            }
        },
        "140:128": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": params.clip_name,
                "type": "minimax",
                "device": "default"
            }
        },
        "140:129": {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": params.seed
            }
        },
        "140:130": {
            "class_type": "CreateVideo",
            "inputs": {
                "fps": fps,
                "bit_depth": 8,
                "color_space": "sRGB",
                "codec": "none",
                "images": ["140:122", 0],
                "audio": ["140:121", 0]
            }
        },
        "140:131": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "prompt": params.prompt,
                "width": width,
                "height": height,
                "length": ["140:132", 1],
                "clip": ["140:128", 0],
                "vae": ["140:119", 0]
            }
        },
        "140:132": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": length_expr,
                "values.a": ["140:133", 0]
            }
        },
        "140:133": {
            "class_type": "PrimitiveFloat",
            "inputs": {
                "value": seconds
            }
        },
        "140:134": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": H3_VIDEO_TURBO_LORA,
                "strength_model": 1,
                "model": ["140:127", 0]
            }
        },
        "140:135": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:127", 0],
                "on_true": ["140:134", 0]
            }
        },
        "140:136": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "switch": ["140:139", 0],
                "on_false": ["140:137", 0],
                "on_true": ["140:138", 0]
            }
        },
        "140:137": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": full_steps
            }
        },
        "140:138": {
            "class_type": "PrimitiveInt",
            "inputs": {
                "value": turbo_steps
            }
        },
        "140:139": {
            "class_type": "PrimitiveBoolean",
            "inputs": {
                "value": use_turbo
            }
        }
    });

    if let Some(ref remote_first) = params.remote_first_frame
        && let Some(root) = graph.as_object_mut()
    {
        root.insert(
            "first_frame".to_string(),
            serde_json::json!({
                "class_type": "LoadImage",
                "inputs": { "image": remote_first }
            }),
        );
        root.insert(
            "first_frame_scaled".to_string(),
            serde_json::json!({
                "class_type": "ImageScale",
                "inputs": {
                    "image": ["first_frame", 0],
                    "upscale_method": "lanczos",
                    "width": width,
                    "height": height,
                    "crop": "center"
                }
            }),
        );
        if let Some(cond_inputs) = root
            .get_mut("140:131")
            .and_then(|n| n.get_mut("inputs"))
            .and_then(|v| v.as_object_mut())
        {
            cond_inputs.insert(
                "first_frame".to_string(),
                serde_json::json!(["first_frame_scaled", 0]),
            );
        }
    }

    if let Some(ref custom_lora) = params.lora
        && !custom_lora.trim().is_empty()
        && let Some(root) = graph.as_object_mut()
    {
        let lora_name = if custom_lora.contains('.') {
            custom_lora.trim().to_string()
        } else {
            format!("{}.safetensors", custom_lora.trim())
        };
        let strength = if params.lora_scale.is_finite() {
            params.lora_scale.clamp(-2.0, 2.0)
        } else {
            1.0
        };
        root.insert(
            "custom_lora_0".to_string(),
            serde_json::json!({
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["140:135", 0],
                    "lora_name": lora_name,
                    "strength_model": strength
                }
            }),
        );
        for consumer in ["140:124", "140:126"] {
            if let Some(inp) = root
                .get_mut(consumer)
                .and_then(|n| n.get_mut("inputs"))
                .and_then(|v| v.as_object_mut())
            {
                inp.insert("model".to_string(), serde_json::json!(["custom_lora_0", 0]));
            }
        }
    }

    (
        graph,
        vec!["92".to_string()],
        q_frames,
        effective_steps,
        use_turbo,
    )
}

pub fn extract_comfy_saved_output(
    record: &serde_json::Value,
    targets: &[String],
    expected_ext: &str,
) -> Result<(String, String, String)> {
    let ext_lower = expected_ext.to_ascii_lowercase();
    let outputs = record
        .get("outputs")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("ComfyUI history record has no outputs"))?;

    let mut fallback: Option<(String, String, String)> = None;
    for nid in targets {
        let Some(node_out) = outputs.get(nid).and_then(|v| v.as_object()) else {
            continue;
        };
        for items in node_out.values() {
            let Some(arr) = items.as_array() else {
                continue;
            };
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) != Some("output") {
                    continue;
                }
                let Some(fname) = item
                    .get("filename")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let subfolder = item
                    .get("subfolder")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if fname.to_ascii_lowercase().ends_with(&ext_lower) {
                    return Ok((fname.to_string(), subfolder, "output".to_string()));
                }
                if fallback.is_none() {
                    fallback = Some((fname.to_string(), subfolder, "output".to_string()));
                }
            }
        }
    }

    fallback.ok_or_else(|| {
        anyhow!(
            "ComfyUI history produced no saved '{expected_ext}' output from nodes {:?}",
            targets
        )
    })
}
