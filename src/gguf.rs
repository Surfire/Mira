use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION_3: u32 = 3;
const MAX_FIELDS: u64 = 16_384;
const MAX_ARRAY_ITEMS: u64 = 1_000_000;
const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TENSOR_DIMS: u32 = 4;

/// Minimum file size above which OS-level sparse-hole and safetensors-header completeness checks
/// apply (small files below this threshold may be inline extents or unit-test stubs).
pub(crate) const SPARSE_CHECK_MIN_BYTES: u64 = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufRole {
    TargetModel,
    VisionProjector,
    CompanionDraft,
    CompanionOther,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufHeader {
    pub architecture: Option<String>,
    pub general_type: Option<String>,
    pub name: Option<String>,
    pub basename: Option<String>,
    pub size_label: Option<String>,
    pub file_type: Option<u32>,
    pub embedding_length: Option<u64>,
    pub block_count: Option<u64>,
    pub nextn_predict_layers: u64,
    pub context_length: Option<u64>,
    pub projector_type: Option<String>,
    pub has_vision_encoder: bool,
    pub split_no: Option<u32>,
    pub split_count: Option<u32>,
    pub tensor_count: u64,
}

impl GgufHeader {
    /// Loaded transformer block count excluding MTP (`nextn_predict_layers`).
    pub fn loaded_layers(&self) -> Option<u64> {
        let blocks = self.block_count?;
        (self.nextn_predict_layers < blocks).then_some(blocks - self.nextn_predict_layers)
    }

    pub fn role(&self, filename: &str) -> GgufRole {
        if self.architecture.as_deref() == Some("clip")
            || self.general_type.as_deref() == Some("mmproj")
            || is_projector_filename(filename)
        {
            return GgufRole::VisionProjector;
        }
        if self.architecture.as_deref() == Some("dflash") || is_draft_filename(filename) {
            return GgufRole::CompanionDraft;
        }
        if is_other_companion_filename(filename) {
            return GgufRole::CompanionOther;
        }
        GgufRole::TargetModel
    }

    pub fn quantization_label(&self, filename: &str) -> Option<String> {
        extract_quant_from_filename(filename).or_else(|| {
            self.file_type
                .and_then(gguf_file_type_label)
                .map(String::from)
        })
    }
}

pub fn is_projector_filename(name: &str) -> bool {
    let lower = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(name)
        .to_ascii_lowercase();
    lower.contains("mmproj")
}

pub fn is_draft_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("dflash-") || lower.starts_with("dflash_")
}

pub fn is_other_companion_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mtp-")
        || lower.starts_with("mtp_")
        || lower.starts_with("imatrix")
        || lower.contains("-imatrix")
}

/// Parse split GGUF shard filenames of the form `<base>-00001-of-00003.gguf`.
/// Returns `(base_stem, part_1_based, total_parts)`.
pub fn parse_split_gguf_name(name: &str) -> Option<(String, u32, u32)> {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &name[..name.len() - 5];
    // Suffix format: "-NNNNN-of-MMMMM" (15 bytes)
    if stem.len() <= 15 {
        return None;
    }
    let suffix_start = stem.len() - 15;
    let suffix = &stem[suffix_start..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    let part_str = &suffix[1..6];
    let total_str = &suffix[10..15];
    if !part_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let part: u32 = part_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if part == 0 || total == 0 || part > total {
        return None;
    }
    Some((stem[..suffix_start].to_string(), part, total))
}

/// Strip `.gguf` and optional split shard suffix (`-00001-of-0000N`) from a GGUF filename.
pub fn gguf_target_stem(name: &str) -> String {
    if let Some((base, _, _)) = parse_split_gguf_name(name) {
        return base;
    }
    if name.len() > 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
        name[..name.len() - 5].to_string()
    } else {
        name.to_string()
    }
}

pub fn gguf_file_type_label(ft: u32) -> Option<&'static str> {
    match ft {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4_MOE"),
        _ => None,
    }
}

/// Extract human-readable quantization suffix from a GGUF filename (e.g. `INT4-Q4_K`, `UD-Q4_K_M`, `Q6_K`).
pub fn extract_quant_from_filename(filename: &str) -> Option<String> {
    let stem = gguf_target_stem(filename);
    let upper = stem.to_ascii_uppercase();
    for compound in [
        "INT4-Q4_K_M",
        "INT4-Q4_K_S",
        "INT4-Q4_K",
        "UD-Q8_K_XL",
        "UD-Q6_K_XL",
        "UD-Q5_K_XL",
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q4_K_S",
        "UD-Q3_K_XL",
        "UD-Q2_K_XL",
        "UD-IQ4_XS",
        "UD-IQ3_XXS",
        "UD-IQ2_XXS",
    ] {
        if upper.ends_with(&format!("-{compound}")) || upper.ends_with(&format!(".{compound}")) {
            return Some(compound.to_string());
        }
    }
    let last_token = stem
        .rsplit(['-', '.'])
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let tok_upper = last_token.to_ascii_uppercase();
    let is_quant = tok_upper.starts_with("Q2_")
        || tok_upper.starts_with("Q3_")
        || tok_upper.starts_with("Q4_")
        || tok_upper.starts_with("Q5_")
        || tok_upper.starts_with("Q6_")
        || tok_upper.starts_with("Q8_")
        || tok_upper.starts_with("IQ1_")
        || tok_upper.starts_with("IQ2_")
        || tok_upper.starts_with("IQ3_")
        || tok_upper.starts_with("IQ4_")
        || matches!(
            tok_upper.as_str(),
            "BF16" | "F16" | "F32" | "FP16" | "FP8" | "MXFP4" | "NVFP4" | "INT4" | "INT8"
        );
    is_quant.then_some(tok_upper)
}

/// Detect Splash model family from parsed GGUF header metadata (architecture + dimensions).
pub fn detect_gguf_family(header: &GgufHeader) -> Option<&'static str> {
    let arch = header.architecture.as_deref()?.to_ascii_lowercase();
    let hidden = header.embedding_length;
    let layers = header.loaded_layers();
    match arch.as_str() {
        "muse-glimmer" | "muse_glimmer" if hidden == Some(6656) && layers == Some(52) => {
            Some("Muse-Glimmer-1.5-30B")
        }
        "qwen35" if hidden == Some(5120) && layers == Some(64) => Some("Qwen3.8-27B"),
        "qwen35moe" if hidden == Some(2048) && layers == Some(40) => Some("Qwen3.6-35B-A3B"),
        "qwen35moe" if hidden == Some(3072) && layers == Some(48) => Some("Qwen3.5-122B-A10B"),
        "qwen4exp" => Some("Qwen3.8-Flash-Next"),
        "flint" => Some("Flint"),
        "inkling2_loop" | "inkling2" => Some("Inkling-2-Mini"),
        _ => None,
    }
}

/// Expected `clip.projector_type` / `clip.vision.projector_type` for a Splash model family.
pub fn expected_projector_type(family: &str) -> Option<&'static str> {
    match family {
        "Muse-Glimmer-1.5-30B" => Some("muse-glimmer-1.5"),
        "Qwen4-35B-A3B" | "Qwen3.8-Flash-Next" | "Qwen3.8-27B" | "Qwen3.6-35B-A3B"
        | "Qwen3.5-122B-A10B" => Some("qwen3vl_merger"),
        "Inkling-2-Mini" => Some("inkling2v"),
        "Flint" => None,
        _ => None,
    }
}

/// Deterministic precision priority for selecting among compatible GGUF vision projectors:
/// `BF16` (0) > `F16`/`FP16` (1) > `Q8_0` (2) > `INT4`/`Q4` (3) > other (4).
pub fn mmproj_precision_priority(filename: &str) -> u8 {
    let upper = filename.to_ascii_uppercase();
    if upper.contains("BF16") {
        0
    } else if upper.contains("F16") || upper.contains("FP16") {
        1
    } else if upper.contains("Q8_0") {
        2
    } else if upper.contains("INT4") || upper.contains("Q4") {
        3
    } else {
        4
    }
}

/// Outcome of validating a candidate GGUF file as a vision projector (`--mmproj`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmprojCandidateCheck {
    Compatible {
        projector_type: String,
        size_bytes: u64,
        priority: u8,
    },
    Incomplete(String),
    Incompatible {
        found_projector_type: Option<String>,
    },
    NotProjector,
}

/// Validate whether `path` is a complete, header-verified GGUF vision projector matching `expected_proj`.
pub fn validate_mmproj_candidate(path: &Path, expected_proj: &str) -> MmprojCandidateCheck {
    GgufScan::default().validate_mmproj_candidate(path, expected_proj)
}

/// Share parsed metadata for one discovery pass. Aliases can have distinct download
/// markers and roles, so both are still checked against the original filename.
#[derive(Default)]
pub(crate) struct GgufScan {
    headers: HashMap<(PathBuf, u64, SystemTime), GgufHeader>,
}

impl GgufScan {
    pub(crate) fn header(&mut self, path: &Path) -> Result<GgufHeader, String> {
        let stamp = fs::canonicalize(path).and_then(|canonical| {
            let meta = fs::metadata(&canonical)?;
            Ok((canonical, meta.len(), meta.modified()?))
        });
        let Ok(key) = stamp else {
            return read_gguf_header(path);
        };
        if let Some(header) = self.headers.get(&key) {
            return Ok(header.clone());
        }
        let header = read_gguf_header(&key.0)?;
        self.headers.insert(key, header.clone());
        Ok(header)
    }

    pub(crate) fn validate_mmproj_candidate(
        &mut self,
        path: &Path,
        expected_proj: &str,
    ) -> MmprojCandidateCheck {
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            return MmprojCandidateCheck::NotProjector;
        };
        let is_named_mmproj = is_projector_filename(fname);

        if let Some(reason) = weight_file_incomplete_reason(path) {
            return if is_named_mmproj {
                MmprojCandidateCheck::Incomplete(reason)
            } else {
                MmprojCandidateCheck::NotProjector
            };
        }

        let Ok(hdr) = self.header(path) else {
            return if is_named_mmproj {
                MmprojCandidateCheck::Incomplete("invalid or truncated GGUF header".to_string())
            } else {
                MmprojCandidateCheck::NotProjector
            };
        };
        if hdr.role(fname) != GgufRole::VisionProjector {
            return MmprojCandidateCheck::NotProjector;
        }

        if hdr.projector_type.as_deref() == Some(expected_proj) {
            let size_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            MmprojCandidateCheck::Compatible {
                projector_type: expected_proj.to_string(),
                size_bytes,
                priority: mmproj_precision_priority(fname),
            }
        } else {
            MmprojCandidateCheck::Incompatible {
                found_projector_type: hdr.projector_type,
            }
        }
    }
}

/// Check whether a downloaded weight file appears incomplete (sidecar temp markers, sparse holes
/// from preallocated downloaders such as Rayburst/aria2, or truncated binary structure).
/// Returns `Some(reason)` if incomplete, `None` if complete.
pub fn weight_file_incomplete_reason(path: &Path) -> Option<String> {
    check_weight_file(path, false)
}

pub(crate) fn check_weight_file(path: &Path, staged: bool) -> Option<String> {
    let file_name = path.file_name().and_then(|n| n.to_str())?;
    let lower_name = if staged {
        file_name.strip_suffix(".part").unwrap_or(file_name)
    } else {
        file_name
    }
    .to_ascii_lowercase();
    for bad_ext in [".aria2", ".part", ".tmp", ".incomplete", ".download"] {
        if lower_name.ends_with(bad_ext) {
            return Some(format!("temporary download file ({bad_ext})"));
        }
    }
    if let Some(parent) = path.parent() {
        for suffix in [".aria2", ".part", ".tmp", ".incomplete", ".download"] {
            let marker = parent.join(format!("{file_name}{suffix}"));
            if marker.exists() {
                return Some(format!("incomplete download marker present ({suffix})"));
            }
        }
    }

    let meta = match fs::metadata(path) {
        Ok(m) if m.is_file() => m,
        _ => return Some("weight file missing or unreadable".to_string()),
    };
    let file_len = meta.len();
    if file_len == 0 {
        return Some("empty weight file (0 bytes)".to_string());
    }

    if file_len >= SPARSE_CHECK_MIN_BYTES
        && let Some(reason) = unix_sparse_hole_reason(path, &meta, file_len)
    {
        return Some(reason);
    }

    if lower_name.ends_with(".safetensors")
        && file_len >= SPARSE_CHECK_MIN_BYTES
        && let Err(reason) = validate_safetensors_bounds(path, file_len)
    {
        return Some(reason);
    }

    None
}

#[cfg(unix)]
fn unix_sparse_hole_reason(path: &Path, meta: &fs::Metadata, file_len: u64) -> Option<String> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    let file = File::open(path).ok()?;
    let fd = file.as_raw_fd();
    // On macOS APFS and Linux ext4/xfs/btrfs/tmpfs, SEEK_HOLE returns the offset of the first
    // unallocated sparse hole (or EOF when fully written). Preallocated downloads (aria2/Rayburst)
    // leave unallocated holes until every piece finishes writing.
    let hole_pos = unsafe { libc::lseek(fd, 0, libc::SEEK_HOLE) };
    if hole_pos >= 0 {
        if (hole_pos as u64) < file_len {
            return Some(format!(
                "incomplete download (sparse unallocated hole at byte {hole_pos} of {file_len})"
            ));
        }
        return None;
    }

    // Fallback when filesystem does not support SEEK_HOLE: 0 allocated blocks for a >=64 KiB file.
    if meta.blocks() == 0 {
        return Some("incomplete download (0 allocated disk blocks)".to_string());
    }
    None
}

#[cfg(not(unix))]
fn unix_sparse_hole_reason(_path: &Path, _meta: &fs::Metadata, _file_len: u64) -> Option<String> {
    None
}

fn validate_safetensors_bounds(path: &Path, file_len: u64) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("cannot open safetensors: {e}"))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|_| "truncated safetensors header length".to_string())?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err("invalid safetensors header length".to_string());
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header overflow".to_string())?;
    if data_start > file_len {
        return Err("truncated safetensors header".to_string());
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes)
        .map_err(|_| "truncated safetensors JSON header".to_string())?;
    let val: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|_| "corrupt safetensors JSON header".to_string())?;
    let obj = val
        .as_object()
        .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;
    let data_len = file_len - data_start;
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        if let Some(offsets) = v.get("data_offsets").and_then(|o| o.as_array())
            && offsets.len() == 2
            && let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64())
            && (start > end || end > data_len)
        {
            return Err(format!(
                "truncated safetensors payload (tensor '{k}' ends at {end}, file data has {data_len} bytes)"
            ));
        }
    }
    Ok(())
}

/// Read GGUF v3 header metadata and validate tensor offset bounds without loading tensor weights
/// or materializing huge tokenizer arrays.
pub fn read_gguf_header(path: &Path) -> Result<GgufHeader, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat GGUF: {e}"))?;
    let file_len = meta.len();
    let file = File::open(path).map_err(|e| format!("cannot open GGUF: {e}"))?;
    let mut reader = BoundedReader::new(BufReader::with_capacity(64 * 1024, file), file_len);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err("invalid GGUF magic".to_string());
    }
    let version = reader.read_u32()?;
    if version != GGUF_VERSION_3 {
        return Err(format!("unsupported GGUF version {version} (expected 3)"));
    }
    let tensor_count = reader.read_u64()?;
    let kv_count = reader.read_u64()?;
    if tensor_count > MAX_FIELDS || kv_count > MAX_FIELDS {
        return Err("GGUF metadata exceeds field limit".to_string());
    }

    let mut hdr = GgufHeader {
        tensor_count,
        ..Default::default()
    };
    let mut alignment: u64 = 32;
    let mut u64_fields: HashMap<String, u64> = HashMap::new();
    let mut clip_proj_top: Option<String> = None;
    let mut clip_proj_vision: Option<String> = None;

    for _ in 0..kv_count {
        let key = reader.read_string(4096)?;
        let val_type = reader.read_u32()?;
        let keep_str = matches!(
            key.as_str(),
            "general.architecture"
                | "general.type"
                | "general.name"
                | "general.basename"
                | "general.size_label"
                | "clip.projector_type"
                | "clip.vision.projector_type"
        );
        let keep_u64 = matches!(
            key.as_str(),
            "general.file_type" | "general.alignment" | "split.no" | "split.count"
        ) || key.ends_with(".embedding_length")
            || key.ends_with(".block_count")
            || key.ends_with(".nextn_predict_layers")
            || key.ends_with(".context_length");
        let keep_bool = key == "clip.has_vision_encoder";

        if keep_str && val_type == 8 {
            let s = reader.read_string(64 * 1024)?;
            match key.as_str() {
                "general.architecture" => hdr.architecture = Some(s),
                "general.type" => hdr.general_type = Some(s),
                "general.name" => hdr.name = Some(s),
                "general.basename" => hdr.basename = Some(s),
                "general.size_label" => hdr.size_label = Some(s),
                "clip.projector_type" => clip_proj_top = Some(s),
                "clip.vision.projector_type" => clip_proj_vision = Some(s),
                _ => {}
            }
        } else if keep_u64 && let Some(v) = reader.try_read_uint(val_type)? {
            match key.as_str() {
                "general.file_type" => hdr.file_type = u32::try_from(v).ok(),
                "general.alignment" if v > 0 => alignment = v,
                "split.no" => hdr.split_no = u32::try_from(v).ok(),
                "split.count" => hdr.split_count = u32::try_from(v).ok(),
                _ => {
                    u64_fields.insert(key, v);
                }
            }
        } else if keep_bool && val_type == 7 {
            hdr.has_vision_encoder = reader.read_u8()? != 0;
        } else {
            reader.skip_value(val_type)?;
        }
    }

    hdr.projector_type = clip_proj_top.or(clip_proj_vision);
    if let Some(ref arch) = hdr.architecture {
        hdr.embedding_length = u64_fields.get(&format!("{arch}.embedding_length")).copied();
        hdr.block_count = u64_fields.get(&format!("{arch}.block_count")).copied();
        hdr.nextn_predict_layers = u64_fields
            .get(&format!("{arch}.nextn_predict_layers"))
            .copied()
            .unwrap_or(0);
        hdr.context_length = u64_fields.get(&format!("{arch}.context_length")).copied();
    }

    // Validate tensor descriptor table and ensure payload file length covers tensor offsets.
    let mut max_tensor_offset: u64 = 0;
    let mut has_nonempty_tensor = false;
    for _ in 0..tensor_count {
        reader.skip_string()?;
        let n_dims = reader.read_u32()?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err("invalid GGUF tensor rank".to_string());
        }
        let mut elem_count: u64 = 1;
        for _ in 0..n_dims {
            let dim = reader.read_u64()?;
            elem_count = elem_count.saturating_mul(dim);
        }
        let _ggml_type = reader.read_u32()?;
        let offset = reader.read_u64()?;
        if elem_count > 0 {
            has_nonempty_tensor = true;
        }
        if offset > max_tensor_offset {
            max_tensor_offset = offset;
        }
    }

    if tensor_count > 0 {
        let header_end = reader.pos;
        let rem = header_end % alignment;
        let data_start = if rem == 0 {
            header_end
        } else {
            header_end.saturating_add(alignment - rem)
        };
        let min_end = data_start.saturating_add(max_tensor_offset);
        if (has_nonempty_tensor && file_len <= min_end) || file_len < min_end {
            return Err(format!(
                "truncated GGUF payload (file {file_len} bytes, tensor table requires > {min_end})"
            ));
        }
    }

    Ok(hdr)
}

struct BoundedReader<R> {
    inner: R,
    pos: u64,
    file_len: u64,
}

impl<R: Read + Seek> BoundedReader<R> {
    fn new(inner: R, file_len: u64) -> Self {
        Self {
            inner,
            pos: 0,
            file_len,
        }
    }

    fn advance_check(&mut self, n: u64) -> Result<(), String> {
        let next = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF header offset overflow".to_string())?;
        if next > MAX_HEADER_BYTES {
            return Err("GGUF header exceeds 128 MiB limit".to_string());
        }
        if next > self.file_len {
            return Err("truncated GGUF metadata".to_string());
        }
        self.pos = next;
        Ok(())
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.advance_check(buf.len() as u64)?;
        self.inner
            .read_exact(buf)
            .map_err(|_| "truncated GGUF metadata".to_string())
    }

    fn skip_bytes(&mut self, n: u64) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        self.advance_check(n)?;
        let delta = i64::try_from(n).map_err(|_| "GGUF skip overflow".to_string())?;
        self.inner
            .seek_relative(delta)
            .map_err(|_| "truncated GGUF metadata".to_string())?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn try_read_uint(&mut self, val_type: u32) -> Result<Option<u64>, String> {
        match val_type {
            0 => Ok(Some(u64::from(self.read_u8()?))),
            2 => Ok(Some(u64::from(self.read_u16()?))),
            4 => Ok(Some(u64::from(self.read_u32()?))),
            5 => {
                let v = self.read_i32()?;
                Ok(u64::try_from(v).ok())
            }
            10 => Ok(Some(self.read_u64()?)),
            11 => {
                let v = self.read_i64()?;
                Ok(u64::try_from(v).ok())
            }
            _ => {
                self.skip_value(val_type)?;
                Ok(None)
            }
        }
    }

    fn read_string(&mut self, max_len: u64) -> Result<String, String> {
        let len = self.read_u64()?;
        if len > max_len.min(MAX_STRING_BYTES) {
            return Err("GGUF string exceeds size limit".to_string());
        }
        let mut buf = vec![0u8; len as usize];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| "invalid UTF-8 in GGUF metadata".to_string())
    }

    fn skip_string(&mut self) -> Result<(), String> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err("GGUF string exceeds size limit".to_string());
        }
        self.skip_bytes(len)
    }

    fn scalar_size(val_type: u32) -> Option<u64> {
        match val_type {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn skip_value(&mut self, val_type: u32) -> Result<(), String> {
        if let Some(sz) = Self::scalar_size(val_type) {
            return self.skip_bytes(sz);
        }
        match val_type {
            8 => self.skip_string(),
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                if count > MAX_ARRAY_ITEMS {
                    return Err("oversized GGUF metadata array".to_string());
                }
                if let Some(sz) = Self::scalar_size(elem_type) {
                    let total = count
                        .checked_mul(sz)
                        .ok_or_else(|| "GGUF array size overflow".to_string())?;
                    self.skip_bytes(total)
                } else if elem_type == 8 {
                    for _ in 0..count {
                        self.skip_string()?;
                    }
                    Ok(())
                } else {
                    Err(format!("unsupported GGUF array element type {elem_type}"))
                }
            }
            _ => Err(format!("unknown GGUF metadata type {val_type}")),
        }
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::fs::File;
    use std::io::Write;
    use std::path::Path;

    pub(crate) enum TestGgufVal<'a> {
        Str(&'a str),
        U32(u32),
        U64(u64),
        Bool(bool),
    }

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    /// Write a minimal valid GGUF v3 file with the given KV pairs and one small dummy tensor payload.
    pub(crate) fn write_test_gguf(path: &Path, kvs: &[(&str, TestGgufVal<'_>)]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (k, v) in kvs {
            write_str(&mut buf, k);
            match v {
                TestGgufVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut buf, s);
                }
                TestGgufVal::U32(n) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&n.to_le_bytes());
                }
                TestGgufVal::U64(n) => {
                    buf.extend_from_slice(&10u32.to_le_bytes());
                    buf.extend_from_slice(&n.to_le_bytes());
                }
                TestGgufVal::Bool(b) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*b));
                }
            }
        }

        // Single tensor info: "blk.0.weight", dims=[4], type=F32(0), offset=0
        write_str(&mut buf, "blk.0.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Align to 32 bytes and write 16 bytes of non-zero payload.
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&[1u8; 16]);

        let mut f = File::create(path).unwrap();
        f.write_all(&buf).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::{TestGgufVal, write_test_gguf};
    use super::*;

    #[test]
    fn skips_token_strings_without_discarding_buffer_or_exceeding_bounds() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&8u32.to_le_bytes()); // string array
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for token in ["one", "two"] {
            bytes.extend_from_slice(&(token.len() as u64).to_le_bytes());
            bytes.extend_from_slice(token.as_bytes());
        }
        bytes.push(42);
        let len = bytes.len() as u64;
        let make_reader = |capacity, file_len| {
            BoundedReader::new(
                BufReader::with_capacity(capacity, std::io::Cursor::new(&bytes)),
                file_len,
            )
        };

        let mut buffered = make_reader(64, len);
        buffered.skip_value(9).unwrap();
        assert_eq!(buffered.inner.buffer(), &[42]);
        assert_eq!(buffered.read_u8().unwrap(), 42);

        let mut crossing = make_reader(10, len);
        crossing.skip_value(9).unwrap();
        assert_eq!(crossing.read_u8().unwrap(), 42);

        let mut truncated = make_reader(64, len - 2);
        assert_eq!(
            truncated.skip_value(9).unwrap_err(),
            "truncated GGUF metadata"
        );
    }

    #[cfg(unix)]
    #[test]
    fn scan_reuses_alias_headers_but_rechecks_markers_roles_and_truncation() {
        let dir = std::env::temp_dir().join(format!("mira_gguf_alias_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        let alias = dir.join("mmproj-F16.gguf");
        write_test_gguf(
            &path,
            &[("clip.projector_type", TestGgufVal::Str("vision"))],
        );
        std::os::unix::fs::symlink(&path, &alias).unwrap();
        let mut scan = GgufScan::default();
        assert_eq!(
            scan.validate_mmproj_candidate(&path, "vision"),
            MmprojCandidateCheck::NotProjector
        );
        assert!(matches!(
            scan.validate_mmproj_candidate(&alias, "vision"),
            MmprojCandidateCheck::Compatible { .. }
        ));
        assert_eq!(scan.headers.len(), 1);

        fs::write(dir.join("mmproj-F16.gguf.part"), []).unwrap();
        assert!(matches!(
            scan.validate_mmproj_candidate(&alias, "vision"),
            MmprojCandidateCheck::Incomplete(_)
        ));
        fs::write(&path, b"GGUF").unwrap();
        assert!(scan.header(&path).unwrap_err().contains("truncated"));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn parses_muse_glimmer_mmproj_and_dflash_headers_by_architecture() {
        let tmp = std::env::temp_dir().join(format!("mira_gguf_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let main_path = tmp.join("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &main_path,
            &[
                ("general.architecture", TestGgufVal::Str("muse-glimmer")),
                ("general.file_type", TestGgufVal::U32(14)),
                ("muse-glimmer.embedding_length", TestGgufVal::U64(6656)),
                ("muse-glimmer.block_count", TestGgufVal::U64(52)),
                ("muse-glimmer.context_length", TestGgufVal::U64(1_048_576)),
            ],
        );
        let hdr = read_gguf_header(&main_path).unwrap();
        assert_eq!(detect_gguf_family(&hdr), Some("Muse-Glimmer-1.5-30B"));
        assert_eq!(
            hdr.role("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            GgufRole::TargetModel
        );
        assert_eq!(
            hdr.quantization_label("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
                .as_deref(),
            Some("INT4-Q4_K")
        );

        let mmproj_path = tmp.join("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf");
        write_test_gguf(
            &mmproj_path,
            &[
                ("general.architecture", TestGgufVal::Str("clip")),
                ("general.type", TestGgufVal::Str("mmproj")),
                ("clip.has_vision_encoder", TestGgufVal::Bool(true)),
                (
                    "clip.vision.projector_type",
                    TestGgufVal::Str("muse-glimmer-1.5"),
                ),
            ],
        );
        let mm_hdr = read_gguf_header(&mmproj_path).unwrap();
        assert_eq!(
            mm_hdr.role("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"),
            GgufRole::VisionProjector
        );
        assert_eq!(mm_hdr.projector_type.as_deref(), Some("muse-glimmer-1.5"));
        assert_eq!(detect_gguf_family(&mm_hdr), None);

        let draft_path = tmp.join("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf");
        write_test_gguf(
            &draft_path,
            &[
                ("general.architecture", TestGgufVal::Str("dflash")),
                ("general.type", TestGgufVal::Str("model")),
            ],
        );
        let d_hdr = read_gguf_header(&draft_path).unwrap();
        assert_eq!(
            d_hdr.role("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            GgufRole::CompanionDraft
        );
        assert_eq!(detect_gguf_family(&d_hdr), None);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn detects_split_names_and_incomplete_sparse_or_sidecar_downloads() {
        assert_eq!(
            parse_split_gguf_name("Muse-Glimmer-1.5-30B-Q6_K-00001-of-00003.gguf"),
            Some(("Muse-Glimmer-1.5-30B-Q6_K".to_string(), 1, 3))
        );
        assert_eq!(
            parse_split_gguf_name("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            None
        );

        let tmp = std::env::temp_dir().join(format!("mira_gguf_inc_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        // Sidecar .aria2 marker
        let f1 = tmp.join("model.gguf");
        write_test_gguf(
            &f1,
            &[("general.architecture", TestGgufVal::Str("muse-glimmer"))],
        );
        assert!(weight_file_incomplete_reason(&f1).is_none());
        fs::write(tmp.join("model.gguf.aria2"), b"control").unwrap();
        assert!(weight_file_incomplete_reason(&f1).is_some());

        // Sparse preallocated file (header written, tail extended to 2 MiB with unallocated hole)
        #[cfg(unix)]
        {
            let f2 = tmp.join("prealloc.gguf");
            write_test_gguf(
                &f2,
                &[("general.architecture", TestGgufVal::Str("muse-glimmer"))],
            );
            let f = fs::OpenOptions::new().write(true).open(&f2).unwrap();
            f.set_len(2 * 1024 * 1024).unwrap();
            drop(f);
            assert!(
                weight_file_incomplete_reason(&f2).is_some(),
                "sparse preallocated file must be flagged incomplete"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
