use std::collections::HashMap;
use std::time::{Duration, Instant};

use parking_lot::RwLock;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::catalog::validate_repo_or_url;
use crate::telemetry::{MacMemoryTelemetry, WslGpuTelemetry};

pub const HUB_UPSTREAM_TIMEOUT_SECS: u64 = 8;
pub const HUB_CACHE_TTL_SECS: u64 = 120;
const HUB_CACHE_MAX_ENTRIES: usize = 128;
const DEFAULT_MODELSCOPE_BASE: &str = "https://www.modelscope.cn";
const BYTES_PER_GB: f64 = 1024.0 * 1024.0 * 1024.0;
const RUNTIME_OVERHEAD_MULTIPLIER: f64 = 1.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareFitStatus {
    Fits,
    Tight,
    TooLarge,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareFit {
    pub status: HardwareFitStatus,
    pub node: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_gb: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelVariant {
    pub filename: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    pub size_bytes: u64,
    pub estimated_memory_gb: f64,
    pub fit: HardwareFit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubSearchItem {
    pub repo_id: String,
    pub name: String,
    pub source: String, // "modelscope" | "huggingface" | "direct_url"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modality_hint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_memory_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub downloads: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub likes: Option<u64>,
    pub fit: HardwareFit,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<ModelVariant>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubSearchResponse {
    pub query: String,
    pub node: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modality: Option<String>,
    pub source: String,
    pub cached: bool,
    pub degraded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub results: Vec<HubSearchItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubInspectResponse {
    pub repo_or_url: String,
    pub node: String,
    pub cached: bool,
    pub degraded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub item: HubSearchItem,
}

pub struct HubSearchCache {
    ttl: Duration,
    entries: RwLock<HashMap<String, (Instant, serde_json::Value)>>,
}

impl Default for HubSearchCache {
    fn default() -> Self {
        Self::new(Duration::from_secs(HUB_CACHE_TTL_SECS))
    }
}

impl HubSearchCache {
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: RwLock::new(HashMap::new()),
        }
    }

    pub fn get<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Option<T> {
        let guard = self.entries.read();
        let (ts, val) = guard.get(key)?;
        if ts.elapsed() > self.ttl {
            return None;
        }
        serde_json::from_value(val.clone()).ok()
    }

    pub fn put<T: Serialize>(&self, key: String, value: &T) {
        let Ok(json_val) = serde_json::to_value(value) else {
            return;
        };
        let mut guard = self.entries.write();
        if guard.len() >= HUB_CACHE_MAX_ENTRIES {
            let now = Instant::now();
            guard.retain(|_, (ts, _)| now.saturating_duration_since(*ts) <= self.ttl);
            if guard.len() >= HUB_CACHE_MAX_ENTRIES
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, (ts, _))| *ts)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(key, (Instant::now(), json_val));
    }
}

#[derive(Debug, Clone)]
pub struct HardwareContext<'a> {
    pub node: &'a str,
    pub is_remote_ssh: bool,
    pub mac: Option<&'a MacMemoryTelemetry>,
    pub wsl: Option<&'a WslGpuTelemetry>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn estimate_runtime_memory_gb(total_size_bytes: u64) -> f64 {
    let weight_gb = (total_size_bytes as f64) / BYTES_PER_GB;
    round2((weight_gb * RUNTIME_OVERHEAD_MULTIPLIER).max(weight_gb + 0.2))
}

pub fn evaluate_hardware_fit(
    total_size_bytes: Option<u64>,
    hw: &HardwareContext<'_>,
) -> HardwareFit {
    let Some(bytes) = total_size_bytes.filter(|&b| b > 0) else {
        return HardwareFit {
            status: HardwareFitStatus::Unknown,
            node: hw.node.to_string(),
            estimated_gb: None,
            available_gb: None,
            total_gb: None,
            reason: "weight size unavailable".to_string(),
        };
    };

    let estimated_gb = estimate_runtime_memory_gb(bytes);

    if hw.node == "mac_local" {
        let Some(mac) = hw.mac.filter(|m| m.total_gb > 0.0) else {
            return HardwareFit {
                status: HardwareFitStatus::Unknown,
                node: hw.node.to_string(),
                estimated_gb: Some(estimated_gb),
                available_gb: None,
                total_gb: None,
                reason: "Mac memory telemetry unavailable".to_string(),
            };
        };
        let total = round2(mac.total_gb);
        let free = round2(mac.free_gb.max(0.0));
        let status = if estimated_gb <= free * 0.85 && estimated_gb <= total * 0.70 {
            HardwareFitStatus::Fits
        } else if estimated_gb <= total * 0.85 {
            HardwareFitStatus::Tight
        } else {
            HardwareFitStatus::TooLarge
        };
        let reason =
            format!("~{estimated_gb:.1} GB est. ({free:.1} GB free / {total:.1} GB unified)");
        return HardwareFit {
            status,
            node: hw.node.to_string(),
            estimated_gb: Some(estimated_gb),
            available_gb: Some(free),
            total_gb: Some(total),
            reason,
        };
    }

    if hw.node == "wsl_cuda" || hw.is_remote_ssh {
        let Some(wsl) = hw.wsl.filter(|w| w.vram_total_mb > 0.0) else {
            return HardwareFit {
                status: HardwareFitStatus::Unknown,
                node: hw.node.to_string(),
                estimated_gb: Some(estimated_gb),
                available_gb: None,
                total_gb: None,
                reason: "GPU VRAM telemetry unavailable".to_string(),
            };
        };
        let total = round2(wsl.vram_total_mb / 1024.0);
        let free = round2((wsl.vram_total_mb - wsl.vram_used_mb).max(0.0) / 1024.0);
        let status = if estimated_gb <= total * 0.80 {
            HardwareFitStatus::Fits
        } else if estimated_gb <= total * 0.95 {
            HardwareFitStatus::Tight
        } else {
            HardwareFitStatus::TooLarge
        };
        let reason = format!("~{estimated_gb:.1} GB est. / {total:.1} GB VRAM");
        return HardwareFit {
            status,
            node: hw.node.to_string(),
            estimated_gb: Some(estimated_gb),
            available_gb: Some(free),
            total_gb: Some(total),
            reason,
        };
    }

    HardwareFit {
        status: HardwareFitStatus::Unknown,
        node: hw.node.to_string(),
        estimated_gb: Some(estimated_gb),
        available_gb: None,
        total_gb: None,
        reason: format!("~{estimated_gb:.1} GB est. (cloud/remote budget)"),
    }
}

pub fn detect_quantization(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let patterns: &[(&str, &str)] = &[
        ("q2_k", "Q2_K"),
        ("q3_k_s", "Q3_K_S"),
        ("q3_k_m", "Q3_K_M"),
        ("q3_k_l", "Q3_K_L"),
        ("q4_k_s", "Q4_K_S"),
        ("q4_k_m", "Q4_K_M"),
        ("q4_0", "Q4_0"),
        ("q5_k_s", "Q5_K_S"),
        ("q5_k_m", "Q5_K_M"),
        ("q6_k", "Q6_K"),
        ("q8_0", "Q8_0"),
        ("iq4_xs", "IQ4_XS"),
        ("iq4_nl", "IQ4_NL"),
        ("mlx-4bit", "MLX-4bit"),
        ("mlx-6bit", "MLX-6bit"),
        ("mlx-8bit", "MLX-8bit"),
        ("4bit", "4bit"),
        ("6bit", "6bit"),
        ("8bit", "8bit"),
        ("int4", "INT4"),
        ("int8", "INT8"),
        ("awq", "AWQ"),
        ("gptq", "GPTQ"),
        ("fp8", "FP8"),
        ("bf16", "BF16"),
        ("fp16", "FP16"),
        ("f16", "FP16"),
        ("gguf", "GGUF"),
    ];
    for (needle, label) in patterns {
        if lower.contains(needle) {
            return Some((*label).to_string());
        }
    }
    None
}

fn infer_modality_hint(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    requested: Option<&str>,
) -> Option<String> {
    if let Some(tag) = pipeline_tag {
        let t = tag.to_ascii_lowercase();
        if t.contains("text-generation")
            || t.contains("conversational")
            || t.contains("image-text-to-text")
        {
            return Some("chat".to_string());
        }
        if t.contains("text-to-image") || t.contains("image-to-image") {
            return Some("image".to_string());
        }
        if t.contains("text-to-video") || t.contains("image-to-video") {
            return Some("video".to_string());
        }
        if t.contains("text-to-audio") || t.contains("music") {
            return Some("music".to_string());
        }
    }
    let lower = repo_id.to_ascii_lowercase();
    if lower.contains("music") || lower.contains("ace-step") {
        return Some("music".to_string());
    }
    if lower.contains("wan2")
        || lower.contains("video")
        || lower.contains("t2v")
        || lower.contains("i2v")
    {
        return Some("video".to_string());
    }
    if lower.contains("flux")
        || lower.contains("z-image")
        || lower.contains("sdxl")
        || lower.contains("diffusers")
        || lower.contains("image")
    {
        return Some("image".to_string());
    }
    requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn is_weight_file(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.ends_with(".safetensors")
        || lower.ends_with(".gguf")
        || lower.ends_with(".bin")
        || lower.ends_with(".npz")
        || lower.ends_with(".pt")
        || lower.ends_with(".pth")
        || lower.ends_with(".ckpt")
        || lower.ends_with(".onnx")
}

fn build_http_client() -> reqwest::Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(HUB_UPSTREAM_TIMEOUT_SECS))
        .user_agent("Mira/0.2")
        .build()
}

fn normalize_base_url(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn display_name_from_repo(repo_id: &str) -> String {
    repo_id
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(repo_id)
        .to_string()
}

fn build_variants_and_total(
    files: &[(String, u64)],
    hw: &HardwareContext<'_>,
) -> (Option<u64>, Vec<ModelVariant>) {
    let gguf_files: Vec<&(String, u64)> = files
        .iter()
        .filter(|(name, size)| *size > 0 && name.to_ascii_lowercase().ends_with(".gguf"))
        .collect();

    if !gguf_files.is_empty() {
        let mut variants: Vec<ModelVariant> = gguf_files
            .iter()
            .take(8)
            .map(|(name, size)| ModelVariant {
                filename: name.clone(),
                quantization: detect_quantization(name),
                size_bytes: *size,
                estimated_memory_gb: estimate_runtime_memory_gb(*size),
                fit: evaluate_hardware_fit(Some(*size), hw),
            })
            .collect();
        variants.sort_by_key(|v| v.size_bytes);
        // For multi-quant GGUF repos, pick a representative middle/Q4 variant size as the default preview.
        let representative = variants
            .iter()
            .find(|v| {
                v.quantization
                    .as_deref()
                    .is_some_and(|q| q.starts_with("Q4"))
            })
            .or_else(|| variants.first())
            .map(|v| v.size_bytes);
        return (representative, variants);
    }

    let weight_sum: u64 = files
        .iter()
        .filter(|(name, size)| *size > 0 && is_weight_file(name))
        .map(|(_, size)| *size)
        .sum();
    if weight_sum > 0 {
        return (Some(weight_sum), Vec::new());
    }

    let total_sum: u64 = files.iter().map(|(_, size)| *size).sum();
    if total_sum > 0 {
        (Some(total_sum), Vec::new())
    } else {
        (None, Vec::new())
    }
}

#[derive(Debug, Clone)]
struct RawHubEntry {
    repo_id: String,
    source: String,
    pipeline_tag: Option<String>,
    downloads: Option<u64>,
    likes: Option<u64>,
    total_size_bytes: Option<u64>,
    files: Vec<(String, u64)>,
}

async fn search_modelscope(
    client: &Client,
    ms_base: &str,
    query: &str,
    limit: usize,
) -> anyhow::Result<Vec<RawHubEntry>> {
    let url = format!("{ms_base}/api/v1/dolphin/models");
    let body = serde_json::json!({
        "PageSize": limit,
        "PageNumber": 1,
        "Name": query,
        "SortBy": "Default",
    });
    let resp = client.put(&url).json(&body).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("modelscope search HTTP {}", resp.status());
    }
    let val: serde_json::Value = resp.json().await?;
    let models = val
        .pointer("/Data/Model/Models")
        .or_else(|| val.pointer("/Data/Models"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::new();
    for item in models.into_iter().take(limit) {
        let owner = item.get("Path").and_then(|v| v.as_str()).unwrap_or("");
        let name = item.get("Name").and_then(|v| v.as_str()).unwrap_or("");
        let repo_id = if !owner.is_empty() && !name.is_empty() {
            format!("{owner}/{name}")
        } else if let Some(id) = item.get("Id").and_then(|v| v.as_str()) {
            id.to_string()
        } else {
            continue;
        };
        let downloads = item.get("Downloads").and_then(|v| v.as_u64());
        let likes = item
            .get("Stars")
            .or_else(|| item.get("Likes"))
            .and_then(|v| v.as_u64());
        let total_size_bytes = item
            .get("ModelSize")
            .and_then(|v| v.as_u64())
            .filter(|&s| s > 0);
        let pipeline_tag = item
            .get("Tasks")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .and_then(|t| t.get("Name").and_then(|n| n.as_str()))
            .map(ToString::to_string);

        out.push(RawHubEntry {
            repo_id,
            source: "modelscope".to_string(),
            pipeline_tag,
            downloads,
            likes,
            total_size_bytes,
            files: Vec::new(),
        });
    }
    Ok(out)
}

async fn fetch_modelscope_files(
    client: &Client,
    ms_base: &str,
    repo_id: &str,
) -> anyhow::Result<Vec<(String, u64)>> {
    let url = format!("{ms_base}/api/v1/models/{repo_id}/repo/files?Recursive=True");
    let resp = client.get(&url).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("modelscope files HTTP {}", resp.status());
    }
    let val: serde_json::Value = resp.json().await?;
    let files = val
        .pointer("/Data/Files")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for f in files {
        let kind = f.get("Type").and_then(|v| v.as_str()).unwrap_or("blob");
        if kind != "blob" && !kind.is_empty() {
            continue;
        }
        let path = f
            .get("Path")
            .or_else(|| f.get("Name"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let size = f.get("Size").and_then(|v| v.as_u64()).unwrap_or(0);
        if !path.is_empty() && size > 0 {
            out.push((path.to_string(), size));
        }
    }
    Ok(out)
}

fn hf_pipeline_filter(modality: Option<&str>) -> Option<&'static str> {
    match modality.map(str::trim).unwrap_or("") {
        "chat" => Some("text-generation"),
        "image" => Some("text-to-image"),
        "video" => Some("text-to-video"),
        "music" => Some("text-to-audio"),
        _ => None,
    }
}

async fn search_huggingface(
    client: &Client,
    hf_base: &str,
    query: &str,
    modality: Option<&str>,
    limit: usize,
) -> anyhow::Result<Vec<RawHubEntry>> {
    let mut params: Vec<(&str, String)> = vec![
        ("search", query.to_string()),
        ("limit", limit.to_string()),
        ("full", "true".to_string()),
        ("sort", "downloads".to_string()),
        ("direction", "-1".to_string()),
    ];
    if let Some(pipe) = hf_pipeline_filter(modality) {
        params.push(("pipeline_tag", pipe.to_string()));
    }
    let url = format!("{hf_base}/api/models");
    let resp = client.get(&url).query(&params).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("hf search HTTP {}", resp.status());
    }
    let arr: Vec<serde_json::Value> = resp.json().await?;
    let mut out = Vec::new();
    for item in arr.into_iter().take(limit) {
        let Some(repo_id) = item
            .get("id")
            .or_else(|| item.get("modelId"))
            .and_then(|v| v.as_str())
            .filter(|s| s.contains('/'))
            .map(ToString::to_string)
        else {
            continue;
        };
        let downloads = item.get("downloads").and_then(|v| v.as_u64());
        let likes = item.get("likes").and_then(|v| v.as_u64());
        let pipeline_tag = item
            .get("pipeline_tag")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let files = extract_hf_siblings(&item);
        let safetensors_total = item
            .pointer("/safetensors/total")
            .and_then(|v| v.as_u64())
            .filter(|&s| s > 0);
        out.push(RawHubEntry {
            repo_id,
            source: "huggingface".to_string(),
            pipeline_tag,
            downloads,
            likes,
            total_size_bytes: safetensors_total,
            files,
        });
    }
    Ok(out)
}

fn extract_hf_siblings(val: &serde_json::Value) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    if let Some(siblings) = val.get("siblings").and_then(|v| v.as_array()) {
        for sib in siblings {
            let name = sib
                .get("rfilename")
                .or_else(|| sib.get("path"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let size = sib
                .get("size")
                .and_then(|v| v.as_u64())
                .or_else(|| sib.pointer("/lfs/size").and_then(|v| v.as_u64()))
                .unwrap_or(0);
            if !name.is_empty() && size > 0 {
                out.push((name.to_string(), size));
            }
        }
    }
    out
}

async fn fetch_hf_model_detail(
    client: &Client,
    hf_base: &str,
    repo_id: &str,
) -> anyhow::Result<RawHubEntry> {
    let url = format!("{hf_base}/api/models/{repo_id}?blobs=true");
    let resp = client.get(&url).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("hf inspect HTTP {}", resp.status());
    }
    let val: serde_json::Value = resp.json().await?;
    let downloads = val.get("downloads").and_then(|v| v.as_u64());
    let likes = val.get("likes").and_then(|v| v.as_u64());
    let pipeline_tag = val
        .get("pipeline_tag")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);
    let files = extract_hf_siblings(&val);
    let safetensors_total = val
        .pointer("/safetensors/total")
        .and_then(|v| v.as_u64())
        .filter(|&s| s > 0);
    Ok(RawHubEntry {
        repo_id: repo_id.to_string(),
        source: "huggingface".to_string(),
        pipeline_tag,
        downloads,
        likes,
        total_size_bytes: safetensors_total,
        files,
    })
}

fn finalize_item(
    entry: RawHubEntry,
    requested_modality: Option<&str>,
    hw: &HardwareContext<'_>,
) -> HubSearchItem {
    let (files_total, variants) = build_variants_and_total(&entry.files, hw);
    let total_size_bytes = files_total.or(entry.total_size_bytes);
    let estimated_memory_gb = total_size_bytes.map(estimate_runtime_memory_gb);
    let fit = evaluate_hardware_fit(total_size_bytes, hw);
    let quantization = detect_quantization(&entry.repo_id)
        .or_else(|| variants.first().and_then(|v| v.quantization.clone()));
    let modality_hint = infer_modality_hint(
        &entry.repo_id,
        entry.pipeline_tag.as_deref(),
        requested_modality,
    );
    let name = display_name_from_repo(&entry.repo_id);

    HubSearchItem {
        repo_id: entry.repo_id,
        name,
        source: entry.source,
        modality_hint,
        quantization,
        total_size_bytes,
        estimated_memory_gb,
        downloads: entry.downloads,
        likes: entry.likes,
        fit,
        variants,
    }
}

pub async fn search_hub(
    cache: &HubSearchCache,
    query: &str,
    modality: Option<&str>,
    limit: usize,
    hf_endpoint: &str,
    hw: &HardwareContext<'_>,
) -> HubSearchResponse {
    search_hub_with_bases(
        cache,
        query,
        modality,
        limit,
        DEFAULT_MODELSCOPE_BASE,
        hf_endpoint,
        hw,
    )
    .await
}

pub async fn search_hub_with_bases(
    cache: &HubSearchCache,
    query: &str,
    modality: Option<&str>,
    limit: usize,
    modelscope_base: &str,
    hf_endpoint: &str,
    hw: &HardwareContext<'_>,
) -> HubSearchResponse {
    let q = query.trim();
    let clamped_limit = limit.clamp(1, 20);
    let ms_base = normalize_base_url(modelscope_base, DEFAULT_MODELSCOPE_BASE);
    let hf_base = normalize_base_url(hf_endpoint, "https://hf-mirror.com");
    let mod_clean = modality
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    if q.is_empty() {
        return HubSearchResponse {
            query: String::new(),
            node: hw.node.to_string(),
            modality: mod_clean,
            source: "none".to_string(),
            cached: false,
            degraded: false,
            warning: None,
            results: Vec::new(),
        };
    }

    let cache_key = format!(
        "search:{}:{}:{}:{}:{}",
        q.to_ascii_lowercase(),
        mod_clean.as_deref().unwrap_or(""),
        clamped_limit,
        ms_base,
        hf_base
    );

    if let Some(mut cached_entries) = cache.get::<(String, Vec<RawHubEntryCached>)>(&cache_key) {
        let results = cached_entries
            .1
            .drain(..)
            .map(|e| finalize_item(e.into(), mod_clean.as_deref(), hw))
            .collect();
        return HubSearchResponse {
            query: q.to_string(),
            node: hw.node.to_string(),
            modality: mod_clean,
            source: cached_entries.0,
            cached: true,
            degraded: false,
            warning: None,
            results,
        };
    }

    let client = match build_http_client() {
        Ok(c) => c,
        Err(err) => {
            return HubSearchResponse {
                query: q.to_string(),
                node: hw.node.to_string(),
                modality: mod_clean,
                source: "offline".to_string(),
                cached: false,
                degraded: true,
                warning: Some(format!("HTTP client error: {err}")),
                results: Vec::new(),
            };
        }
    };

    let mut warnings = Vec::new();
    let mut entries: Vec<RawHubEntry> = Vec::new();
    let mut active_source = String::new();

    // 1. ModelScope-first resolution
    match search_modelscope(&client, &ms_base, q, clamped_limit).await {
        Ok(ms_entries) if !ms_entries.is_empty() => {
            entries = ms_entries;
            active_source = "modelscope".to_string();
        }
        Ok(_) => {}
        Err(err) => {
            warnings.push(format!("ModelScope: {err}"));
        }
    }

    // 2. Fallback to configured hf_endpoint
    if entries.is_empty() {
        match search_huggingface(&client, &hf_base, q, mod_clean.as_deref(), clamped_limit).await {
            Ok(hf_entries) => {
                entries = hf_entries;
                active_source = "huggingface".to_string();
            }
            Err(err) => {
                warnings.push(format!("HF ({hf_base}): {err}"));
            }
        }
    }

    if entries.is_empty() && !warnings.is_empty() {
        return HubSearchResponse {
            query: q.to_string(),
            node: hw.node.to_string(),
            modality: mod_clean,
            source: "offline".to_string(),
            cached: false,
            degraded: true,
            warning: Some(warnings.join("; ")),
            results: Vec::new(),
        };
    }

    // Enrich top results missing file-size metadata concurrently (up to 6 entries)
    let enrich_count = entries.len().min(6);
    let enrich_futs: Vec<_> = entries[..enrich_count]
        .iter()
        .enumerate()
        .filter(|(_, e)| e.files.is_empty() && e.total_size_bytes.is_none())
        .map(|(idx, e)| {
            let client = client.clone();
            let repo_id = e.repo_id.clone();
            let src = e.source.clone();
            let ms_base = ms_base.clone();
            let hf_base = hf_base.clone();
            async move {
                let files = if src == "modelscope" {
                    fetch_modelscope_files(&client, &ms_base, &repo_id)
                        .await
                        .ok()
                } else {
                    fetch_hf_model_detail(&client, &hf_base, &repo_id)
                        .await
                        .ok()
                        .map(|d| d.files)
                };
                (idx, files)
            }
        })
        .collect();

    for (idx, files_opt) in futures_util::future::join_all(enrich_futs).await {
        if let Some(files) = files_opt
            && !files.is_empty()
        {
            entries[idx].files = files;
        }
    }

    let to_cache: Vec<RawHubEntryCached> = entries.iter().cloned().map(Into::into).collect();
    cache.put(cache_key, &(active_source.clone(), to_cache));

    let results = entries
        .into_iter()
        .map(|e| finalize_item(e, mod_clean.as_deref(), hw))
        .collect();

    HubSearchResponse {
        query: q.to_string(),
        node: hw.node.to_string(),
        modality: mod_clean,
        source: active_source,
        cached: false,
        degraded: false,
        warning: None,
        results,
    }
}

pub async fn inspect_hub(
    cache: &HubSearchCache,
    repo_or_url: &str,
    modality: Option<&str>,
    hf_endpoint: &str,
    hw: &HardwareContext<'_>,
) -> anyhow::Result<HubInspectResponse> {
    inspect_hub_with_bases(
        cache,
        repo_or_url,
        modality,
        DEFAULT_MODELSCOPE_BASE,
        hf_endpoint,
        hw,
    )
    .await
}

pub async fn inspect_hub_with_bases(
    cache: &HubSearchCache,
    repo_or_url: &str,
    modality: Option<&str>,
    modelscope_base: &str,
    hf_endpoint: &str,
    hw: &HardwareContext<'_>,
) -> anyhow::Result<HubInspectResponse> {
    let validated = validate_repo_or_url(repo_or_url)?;
    let ms_base = normalize_base_url(modelscope_base, DEFAULT_MODELSCOPE_BASE);
    let hf_base = normalize_base_url(hf_endpoint, "https://hf-mirror.com");
    let mod_clean = modality.map(str::trim).filter(|s| !s.is_empty());

    let cache_key = format!("inspect:{validated}:{ms_base}:{hf_base}");
    if let Some(cached_entry) = cache.get::<RawHubEntryCached>(&cache_key) {
        return Ok(HubInspectResponse {
            repo_or_url: validated,
            node: hw.node.to_string(),
            cached: true,
            degraded: false,
            warning: None,
            item: finalize_item(cached_entry.into(), mod_clean, hw),
        });
    }

    let client = build_http_client()?;

    // Direct HTTPS URL: issue HEAD to read Content-Length
    if validated.starts_with("https://") {
        let (size_opt, warning) = match client.head(&validated).send().await {
            Ok(resp) if resp.status().is_success() => {
                let len = resp
                    .headers()
                    .get(reqwest::header::CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|&n| n > 0);
                (len, None)
            }
            Ok(resp) => (None, Some(format!("HEAD returned HTTP {}", resp.status()))),
            Err(err) => (None, Some(format!("metadata probe failed: {err}"))),
        };
        let entry = RawHubEntry {
            repo_id: validated.clone(),
            source: "direct_url".to_string(),
            pipeline_tag: None,
            downloads: None,
            likes: None,
            total_size_bytes: size_opt,
            files: Vec::new(),
        };
        if warning.is_none() {
            cache.put(cache_key, &RawHubEntryCached::from(entry.clone()));
        }
        return Ok(HubInspectResponse {
            repo_or_url: validated,
            node: hw.node.to_string(),
            cached: false,
            degraded: warning.is_some(),
            warning,
            item: finalize_item(entry, mod_clean, hw),
        });
    }

    let explicit_hf = validated.starts_with("hf:");
    let repo_id = validated
        .strip_prefix("modelscope:")
        .or_else(|| validated.strip_prefix("hf:"))
        .unwrap_or(&validated);

    let mut warnings = Vec::new();
    let mut resolved: Option<RawHubEntry> = None;

    if !explicit_hf {
        match fetch_modelscope_files(&client, &ms_base, repo_id).await {
            Ok(files) if !files.is_empty() => {
                resolved = Some(RawHubEntry {
                    repo_id: repo_id.to_string(),
                    source: "modelscope".to_string(),
                    pipeline_tag: None,
                    downloads: None,
                    likes: None,
                    total_size_bytes: None,
                    files,
                });
            }
            Ok(_) => {}
            Err(err) => warnings.push(format!("ModelScope: {err}")),
        }
    }

    if resolved.is_none() {
        match fetch_hf_model_detail(&client, &hf_base, repo_id).await {
            Ok(detail) => resolved = Some(detail),
            Err(err) => warnings.push(format!("HF ({hf_base}): {err}")),
        }
    }

    match resolved {
        Some(entry) => {
            cache.put(cache_key, &RawHubEntryCached::from(entry.clone()));
            Ok(HubInspectResponse {
                repo_or_url: validated,
                node: hw.node.to_string(),
                cached: false,
                degraded: false,
                warning: None,
                item: finalize_item(entry, mod_clean, hw),
            })
        }
        None => {
            let fallback_entry = RawHubEntry {
                repo_id: repo_id.to_string(),
                source: if explicit_hf {
                    "huggingface".to_string()
                } else {
                    "modelscope".to_string()
                },
                pipeline_tag: None,
                downloads: None,
                likes: None,
                total_size_bytes: None,
                files: Vec::new(),
            };
            Ok(HubInspectResponse {
                repo_or_url: validated,
                node: hw.node.to_string(),
                cached: false,
                degraded: true,
                warning: Some(warnings.join("; ")),
                item: finalize_item(fallback_entry, mod_clean, hw),
            })
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RawHubEntryCached {
    repo_id: String,
    source: String,
    pipeline_tag: Option<String>,
    downloads: Option<u64>,
    likes: Option<u64>,
    total_size_bytes: Option<u64>,
    files: Vec<(String, u64)>,
}

impl From<RawHubEntry> for RawHubEntryCached {
    fn from(e: RawHubEntry) -> Self {
        Self {
            repo_id: e.repo_id,
            source: e.source,
            pipeline_tag: e.pipeline_tag,
            downloads: e.downloads,
            likes: e.likes,
            total_size_bytes: e.total_size_bytes,
            files: e.files,
        }
    }
}

impl From<RawHubEntryCached> for RawHubEntry {
    fn from(e: RawHubEntryCached) -> Self {
        Self {
            repo_id: e.repo_id,
            source: e.source,
            pipeline_tag: e.pipeline_tag,
            downloads: e.downloads,
            likes: e.likes,
            total_size_bytes: e.total_size_bytes,
            files: e.files,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::routing::{get, put};

    #[test]
    fn evaluates_hardware_fit_for_mac_and_wsl_and_unknown() {
        let mac = MacMemoryTelemetry {
            total_gb: 32.0,
            used_gb: 12.0,
            wired_gb: 4.0,
            compressed_gb: 2.0,
            free_gb: 20.0,
            thermal_state: "nominal".to_string(),
            memory_pressure: "normal".to_string(),
        };
        let hw_mac = HardwareContext {
            node: "mac_local",
            is_remote_ssh: false,
            mac: Some(&mac),
            wsl: None,
        };
        // 5 GB weights -> ~6.0 GB est <= 20*0.85 (17) and <= 32*0.70 (22.4) => Fits
        let fit_small = evaluate_hardware_fit(Some(5 * 1024 * 1024 * 1024), &hw_mac);
        assert_eq!(fit_small.status, HardwareFitStatus::Fits);

        // 20 GB weights -> ~24.0 GB est <= 32*0.85 (27.2) => Tight
        let fit_tight = evaluate_hardware_fit(Some(20 * 1024 * 1024 * 1024), &hw_mac);
        assert_eq!(fit_tight.status, HardwareFitStatus::Tight);

        // 30 GB weights -> ~36.0 GB est > 32*0.85 => TooLarge
        let fit_big = evaluate_hardware_fit(Some(30 * 1024 * 1024 * 1024), &hw_mac);
        assert_eq!(fit_big.status, HardwareFitStatus::TooLarge);

        // Missing size => Unknown
        let fit_unknown = evaluate_hardware_fit(None, &hw_mac);
        assert_eq!(fit_unknown.status, HardwareFitStatus::Unknown);

        // WSL CUDA 16 GB VRAM
        let wsl = WslGpuTelemetry {
            enabled: true,
            reachable: true,
            vram_used_mb: 1024.0,
            vram_total_mb: 16384.0,
            ..Default::default()
        };
        let hw_wsl = HardwareContext {
            node: "wsl_cuda",
            is_remote_ssh: true,
            mac: None,
            wsl: Some(&wsl),
        };
        // 8 GB weights -> ~9.6 GB <= 12.8 GB => Fits
        assert_eq!(
            evaluate_hardware_fit(Some(8 * 1024 * 1024 * 1024), &hw_wsl).status,
            HardwareFitStatus::Fits
        );
        // 12 GB weights -> ~14.4 GB <= 15.2 GB => Tight
        assert_eq!(
            evaluate_hardware_fit(Some(12 * 1024 * 1024 * 1024), &hw_wsl).status,
            HardwareFitStatus::Tight
        );
        // 20 GB weights -> ~24.0 GB > 15.2 GB => TooLarge
        assert_eq!(
            evaluate_hardware_fit(Some(20 * 1024 * 1024 * 1024), &hw_wsl).status,
            HardwareFitStatus::TooLarge
        );
    }

    #[test]
    fn detects_quantization_labels() {
        assert_eq!(
            detect_quantization("Qwen/Qwen3-8B-MLX-4bit").as_deref(),
            Some("MLX-4bit")
        );
        assert_eq!(
            detect_quantization("model-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            detect_quantization("mlx-community/MiniMax-Music3-8bit").as_deref(),
            Some("8bit")
        );
        assert_eq!(detect_quantization("owner/plain-repo"), None);
    }

    #[tokio::test]
    async fn search_falls_back_from_modelscope_to_hf_and_caches_results() {
        let app = Router::new()
            .route(
                "/api/v1/dolphin/models",
                put(|| async { axum::http::StatusCode::SERVICE_UNAVAILABLE }),
            )
            .route(
                "/api/models",
                get(|| async {
                    axum::Json(serde_json::json!([
                        {
                            "id": "Qwen/Qwen3-8B-MLX-4bit",
                            "downloads": 12345,
                            "likes": 99,
                            "pipeline_tag": "text-generation",
                            "siblings": [
                                { "rfilename": "model.safetensors", "size": 4_500_000_000u64 },
                                { "rfilename": "config.json", "size": 1024u64 }
                            ]
                        }
                    ]))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{addr}");
        let cache = HubSearchCache::default();
        let mac = MacMemoryTelemetry {
            total_gb: 32.0,
            free_gb: 22.0,
            ..Default::default()
        };
        let hw = HardwareContext {
            node: "mac_local",
            is_remote_ssh: false,
            mac: Some(&mac),
            wsl: None,
        };

        let first =
            search_hub_with_bases(&cache, "qwen 8b mlx", Some("chat"), 10, &base, &base, &hw).await;
        assert!(!first.cached);
        assert!(!first.degraded);
        assert_eq!(first.source, "huggingface");
        assert_eq!(first.results.len(), 1);
        assert_eq!(first.results[0].repo_id, "Qwen/Qwen3-8B-MLX-4bit");
        assert_eq!(first.results[0].total_size_bytes, Some(4_500_000_000));
        assert_eq!(first.results[0].fit.status, HardwareFitStatus::Fits);
        assert_eq!(first.results[0].quantization.as_deref(), Some("MLX-4bit"));

        // Second call should hit TTL cache
        let second =
            search_hub_with_bases(&cache, "qwen 8b mlx", Some("chat"), 10, &base, &base, &hw).await;
        assert!(second.cached);
        assert_eq!(second.results.len(), 1);

        server.abort();
    }

    #[tokio::test]
    async fn inspect_rejects_invalid_repo_and_handles_gguf_variants() {
        let app = Router::new().route(
            "/api/models/bartowski/Qwen3-8B-GGUF",
            get(|| async {
                axum::Json(serde_json::json!({
                    "id": "bartowski/Qwen3-8B-GGUF",
                    "downloads": 5000,
                    "pipeline_tag": "text-generation",
                    "siblings": [
                        { "rfilename": "Qwen3-8B-Q4_K_M.gguf", "size": 4_900_000_000u64 },
                        { "rfilename": "Qwen3-8B-Q8_0.gguf", "size": 8_500_000_000u64 }
                    ]
                }))
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{addr}");
        let cache = HubSearchCache::default();
        let mac = MacMemoryTelemetry {
            total_gb: 16.0,
            free_gb: 11.0,
            ..Default::default()
        };
        let hw = HardwareContext {
            node: "mac_local",
            is_remote_ssh: false,
            mac: Some(&mac),
            wsl: None,
        };

        // Injection must be rejected via validate_repo_or_url
        assert!(
            inspect_hub_with_bases(&cache, "../etc/passwd", None, &base, &base, &hw)
                .await
                .is_err()
        );

        let res = inspect_hub_with_bases(
            &cache,
            "hf:bartowski/Qwen3-8B-GGUF",
            Some("chat"),
            &base,
            &base,
            &hw,
        )
        .await
        .unwrap();
        assert!(!res.degraded);
        assert_eq!(res.item.variants.len(), 2);
        assert_eq!(res.item.variants[0].quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(res.item.variants[0].fit.status, HardwareFitStatus::Fits);
        assert_eq!(res.item.variants[1].quantization.as_deref(), Some("Q8_0"));
        assert_eq!(res.item.variants[1].fit.status, HardwareFitStatus::Tight);

        server.abort();
    }
}
