use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use quick_xml::Reader as XmlReader;
use quick_xml::events::Event as XmlEvent;
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

use super::auth::json_with_cors;
use super::error::MiraError;
use super::vision_cache::sha256_hex;
use super::{AppState, DEFAULT_CONTROL_BODY_LIMIT};

pub const MAX_RAW_UPLOAD_BYTES: usize = DEFAULT_CONTROL_BODY_LIMIT;
pub const MAX_EXTRACTED_CHARS: usize = 400_000;
pub const EXTRACTION_TIMEOUT: Duration = Duration::from_secs(15);

pub const DEFAULT_DOC_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_DOC_CACHE_TTL: Duration = Duration::from_secs(30 * 60);

const MAX_DOCX_ENTRIES: usize = 512;
const MAX_DOCX_XML_UNCOMPRESSED_BYTES: u64 = 32 * 1024 * 1024;
const MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DOCX_COMPRESSION_RATIO: u64 = 100;
const DOCX_RATIO_CHECK_MIN_UNCOMPRESSED: u64 = 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtractedDocument {
    pub id: String,
    pub filename: String,
    pub mime_type: String,
    pub char_count: usize,
    pub estimated_tokens: usize,
    pub page_count: Option<usize>,
    pub truncated: bool,
    pub warnings: Vec<String>,
    pub text: String,
}

impl ExtractedDocument {
    fn approx_stored_bytes(&self) -> usize {
        self.id
            .len()
            .saturating_add(self.filename.len())
            .saturating_add(self.mime_type.len())
            .saturating_add(self.text.len())
            .saturating_add(self.warnings.iter().map(String::len).sum::<usize>())
            .saturating_add(64)
    }
}

struct DocCacheEntry {
    doc: ExtractedDocument,
    stored_bytes: usize,
    last_accessed: Instant,
    last_seq: u64,
}

#[derive(Default)]
struct DocCacheInner {
    entries: HashMap<String, DocCacheEntry>,
    lru: BTreeMap<(u64, String), ()>,
    total_stored_bytes: usize,
    next_seq: u64,
}

impl DocCacheInner {
    fn alloc_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1);
        self.next_seq
    }

    fn is_expired(last_accessed: Instant, now: Instant, ttl: Duration) -> bool {
        now.saturating_duration_since(last_accessed) >= ttl
    }

    fn remove_key(&mut self, sha: &str) {
        if let Some(removed) = self.entries.remove(sha) {
            self.lru.remove(&(removed.last_seq, sha.to_string()));
            self.total_stored_bytes = self.total_stored_bytes.saturating_sub(removed.stored_bytes);
        }
    }

    fn purge_expired(&mut self, now: Instant, ttl: Duration) {
        let expired: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(k, entry)| {
                if Self::is_expired(entry.last_accessed, now, ttl) {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect();
        for k in expired {
            self.remove_key(&k);
        }
    }
}

pub struct DocumentAttachmentCache {
    max_bytes: usize,
    ttl: Duration,
    inner: parking_lot::Mutex<DocCacheInner>,
}

impl Default for DocumentAttachmentCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentAttachmentCache {
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_DOC_CACHE_MAX_BYTES, DEFAULT_DOC_CACHE_TTL)
    }

    pub fn with_limits(max_bytes: usize, ttl: Duration) -> Self {
        Self {
            max_bytes,
            ttl,
            inner: parking_lot::Mutex::new(DocCacheInner::default()),
        }
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.inner.lock().entries.len()
    }

    #[cfg(test)]
    pub(crate) fn total_stored_bytes(&self) -> usize {
        self.inner.lock().total_stored_bytes
    }

    pub fn get(&self, sha256: &str) -> Option<ExtractedDocument> {
        let mut inner = self.inner.lock();
        let now = Instant::now();
        let (old_seq, expired, doc) = {
            let entry = inner.entries.get(sha256)?;
            (
                entry.last_seq,
                DocCacheInner::is_expired(entry.last_accessed, now, self.ttl),
                entry.doc.clone(),
            )
        };
        if expired {
            inner.remove_key(sha256);
            return None;
        }
        let new_seq = inner.alloc_seq();
        let key_owned = sha256.to_string();
        inner.lru.remove(&(old_seq, key_owned.clone()));
        inner.lru.insert((new_seq, key_owned), ());
        if let Some(entry) = inner.entries.get_mut(sha256) {
            entry.last_seq = new_seq;
            entry.last_accessed = now;
        }
        Some(doc)
    }

    pub fn put(&self, sha256: String, doc: ExtractedDocument) {
        let stored_bytes = doc.approx_stored_bytes();
        if stored_bytes > self.max_bytes {
            return;
        }
        let mut inner = self.inner.lock();
        let now = Instant::now();

        if inner.entries.contains_key(&sha256) {
            inner.remove_key(&sha256);
        }

        if inner.total_stored_bytes.saturating_add(stored_bytes) > self.max_bytes {
            inner.purge_expired(now, self.ttl);
            while inner.total_stored_bytes.saturating_add(stored_bytes) > self.max_bytes {
                let Some(((_seq, oldest_sha), ())) = inner.lru.pop_first() else {
                    break;
                };
                if let Some(removed) = inner.entries.remove(&oldest_sha) {
                    inner.total_stored_bytes = inner
                        .total_stored_bytes
                        .saturating_sub(removed.stored_bytes);
                }
            }
        }

        let seq = inner.alloc_seq();
        inner.entries.insert(
            sha256.clone(),
            DocCacheEntry {
                doc,
                stored_bytes,
                last_accessed: now,
                last_seq: seq,
            },
        );
        inner.lru.insert((seq, sha256), ());
        inner.total_stored_bytes = inner.total_stored_bytes.saturating_add(stored_bytes);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocExtractError {
    EmptyFile,
    PayloadTooLarge { size: usize, limit: usize },
    UnsupportedBinary(String),
    EncryptedPdf,
    ZipBomb(String),
    InvalidDocument(String),
    Timeout,
}

impl DocExtractError {
    pub fn into_mira_error(self) -> MiraError {
        match self {
            Self::EmptyFile => MiraError::bad_request("Uploaded file is empty")
                .with_code("empty_file")
                .with_hint("Attach a non-empty PDF, DOCX, or UTF-8 text/code file"),
            Self::PayloadTooLarge { size, limit } => MiraError::from_status(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("File size ({size} bytes) exceeds maximum allowed limit ({limit} bytes)"),
            )
            .with_code("payload_too_large"),
            Self::UnsupportedBinary(msg) => {
                MiraError::from_status(StatusCode::UNSUPPORTED_MEDIA_TYPE, msg)
                    .with_code("unsupported_media_type")
            }
            Self::EncryptedPdf => MiraError::bad_request(
                "Encrypted or password-protected PDF files are not supported",
            )
            .with_code("encrypted_pdf")
            .with_hint("Remove password protection from the PDF and try again"),
            Self::ZipBomb(msg) => MiraError::bad_request(msg)
                .with_code("zip_bomb_detected")
                .with_hint("DOCX archive exceeded safe decompression limits"),
            Self::InvalidDocument(msg) => MiraError::bad_request(msg).with_code("invalid_document"),
            Self::Timeout => MiraError::from_status(
                StatusCode::GATEWAY_TIMEOUT,
                "Document text extraction timed out",
            )
            .with_code("extraction_timeout"),
        }
    }
}

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut ascii_chars = 0usize;
    let mut non_ascii_chars = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii_chars += 1;
        } else {
            non_ascii_chars += 1;
        }
    }
    let est = ascii_chars
        .div_ceil(4)
        .saturating_add(non_ascii_chars.saturating_mul(2).div_ceil(3));
    est.max(1)
}

fn truncate_to_char_limit(text: &str, max_chars: usize) -> (String, usize, bool) {
    let mut count = 0usize;
    for (byte_idx, _) in text.char_indices() {
        if count == max_chars {
            return (text[..byte_idx].to_string(), max_chars, true);
        }
        count += 1;
    }
    (text.to_string(), count, false)
}

fn normalize_newlines(input: &str) -> String {
    let stripped = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    stripped.replace("\r\n", "\n").replace('\r', "\n")
}

fn extension_lower(filename: &str) -> Option<String> {
    Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
}

fn has_binary_magic(raw: &[u8]) -> Option<&'static str> {
    if raw.len() >= 4 && &raw[..4] == b"\x7fELF" {
        return Some("ELF executable");
    }
    if raw.len() >= 2 && &raw[..2] == b"MZ" {
        return Some("Windows executable");
    }
    if raw.len() >= 4
        && matches!(
            &raw[..4],
            [0xFE, 0xED, 0xFA, 0xCE]
                | [0xFE, 0xED, 0xFA, 0xCF]
                | [0xCE, 0xFA, 0xED, 0xFE]
                | [0xCF, 0xFA, 0xED, 0xFE]
                | [0xCA, 0xFE, 0xBA, 0xBE]
        )
    {
        return Some("Mach-O or Java class binary");
    }
    if raw.len() >= 4 && &raw[..4] == b"\x89PNG" {
        return Some("PNG image");
    }
    if raw.len() >= 3 && raw[..3] == [0xFF, 0xD8, 0xFF] {
        return Some("JPEG image");
    }
    if raw.len() >= 4 && &raw[..4] == b"GIF8" {
        return Some("GIF image");
    }
    if raw.len() >= 12 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        return Some("WebP image");
    }
    if raw.len() >= 2 && raw[..2] == [0x1F, 0x8B] {
        return Some("gzip archive");
    }
    if raw.len() >= 6 && &raw[..6] == b"\xFD7zXZ\x00" {
        return Some("XZ archive");
    }
    if raw.len() >= 6 && &raw[..6] == b"7z\xBC\xAF\x27\x1C" {
        return Some("7-Zip archive");
    }
    if raw.len() >= 4 && &raw[..4] == b"Rar!" {
        return Some("RAR archive");
    }
    if raw.len() >= 4 && &raw[..4] == b"\x00asm" {
        return Some("WebAssembly binary");
    }
    if raw.len() >= 16 && &raw[..16] == b"SQLite format 3\0" {
        return Some("SQLite database");
    }
    if raw.len() >= 4 && (&raw[..4] == b"PK\x03\x04" || &raw[..4] == b"PK\x05\x06") {
        return Some("ZIP archive");
    }
    if raw.len() >= 4 && &raw[..4] == b"OggS" {
        return Some("Ogg media");
    }
    if raw.len() >= 4 && &raw[..4] == b"fLaC" {
        return Some("FLAC audio");
    }
    if raw.len() >= 8 && &raw[4..8] == b"ftyp" {
        return Some("MP4/MOV media");
    }
    None
}

fn infer_text_mime(filename: &str, declared_mime: Option<&str>) -> String {
    if let Some(ext) = extension_lower(filename) {
        let mapped = match ext.as_str() {
            "md" | "markdown" => Some("text/markdown"),
            "csv" => Some("text/csv"),
            "tsv" => Some("text/tab-separated-values"),
            "json" | "jsonl" => Some("application/json"),
            "yaml" | "yml" => Some("application/x-yaml"),
            "xml" => Some("application/xml"),
            "toml" => Some("application/toml"),
            "html" | "htm" => Some("text/html"),
            "css" | "scss" => Some("text/css"),
            "js" | "mjs" | "cjs" | "jsx" => Some("text/javascript"),
            "ts" | "tsx" => Some("text/typescript"),
            "rs" => Some("text/x-rust"),
            "py" => Some("text/x-python"),
            "go" => Some("text/x-go"),
            "java" => Some("text/x-java-source"),
            "swift" => Some("text/x-swift"),
            "c" | "h" | "cpp" | "hpp" | "cc" => Some("text/x-c"),
            "sql" => Some("application/sql"),
            "sh" | "bash" | "zsh" => Some("text/x-shellscript"),
            "log" | "txt" => Some("text/plain"),
            _ => None,
        };
        if let Some(m) = mapped {
            return m.to_string();
        }
    }
    if let Some(dm) = declared_mime {
        let essence = dm.split(';').next().unwrap_or(dm).trim();
        if !essence.is_empty() && !essence.eq_ignore_ascii_case("application/octet-stream") {
            return essence.to_string();
        }
    }
    mime_guess::from_path(filename)
        .first()
        .map(|m| m.essence_str().to_string())
        .unwrap_or_else(|| "text/plain".to_string())
}

fn extract_pdf(raw: &[u8]) -> Result<(String, usize, Vec<String>), DocExtractError> {
    let doc = lopdf::Document::load_mem(raw)
        .map_err(|err| DocExtractError::InvalidDocument(format!("Failed to parse PDF: {err}")))?;
    if doc.is_encrypted() {
        return Err(DocExtractError::EncryptedPdf);
    }

    let pages = doc.get_pages();
    let page_count = pages.len();
    let mut warnings = Vec::new();
    let mut parts = Vec::with_capacity(page_count);
    let mut page_errors = 0usize;

    for &page_num in pages.keys() {
        match doc.extract_text(&[page_num]) {
            Ok(page_text) => {
                let normalized = normalize_newlines(&page_text).trim().to_string();
                if !normalized.is_empty() {
                    parts.push(normalized);
                }
            }
            Err(_) => {
                page_errors += 1;
            }
        }
    }

    if page_errors > 0 {
        warnings.push(format!(
            "Failed to extract text from {page_errors} of {page_count} page(s)."
        ));
    }

    let combined = parts.join("\n\n");
    if combined.trim().is_empty() {
        warnings
            .push("No extractable text found in PDF; it may be scanned or image-only.".to_string());
    }

    Ok((combined, page_count, warnings))
}

fn extract_docx_with_limits(
    raw: &[u8],
    max_xml_bytes: u64,
    max_total_bytes: u64,
) -> Result<(String, Vec<String>), DocExtractError> {
    if raw.len() < 4 || (&raw[..4] != b"PK\x03\x04" && &raw[..4] != b"PK\x05\x06") {
        return Err(DocExtractError::UnsupportedBinary(
            "File does not appear to be a valid DOCX archive".to_string(),
        ));
    }

    let cursor = Cursor::new(raw);
    let mut archive = ZipArchive::new(cursor).map_err(|err| {
        DocExtractError::InvalidDocument(format!("Failed to open DOCX archive: {err}"))
    })?;

    if archive.len() > MAX_DOCX_ENTRIES {
        return Err(DocExtractError::ZipBomb(format!(
            "DOCX archive contains too many entries ({} > {})",
            archive.len(),
            MAX_DOCX_ENTRIES
        )));
    }

    let mut total_declared_uncompressed = 0u64;
    let mut has_document_xml = false;
    for idx in 0..archive.len() {
        let entry = archive.by_index(idx).map_err(|err| {
            DocExtractError::InvalidDocument(format!("Corrupt DOCX archive entry: {err}"))
        })?;
        let entry_name = entry.name().map_err(|err| {
            DocExtractError::InvalidDocument(format!("Invalid DOCX entry name: {err}"))
        })?;
        let uncompressed = entry.size();
        let compressed = entry.compressed_size().max(1);
        total_declared_uncompressed = total_declared_uncompressed.saturating_add(uncompressed);
        if total_declared_uncompressed > max_total_bytes {
            return Err(DocExtractError::ZipBomb(format!(
                "DOCX archive declared uncompressed size ({total_declared_uncompressed} bytes) exceeds limit ({max_total_bytes} bytes)"
            )));
        }
        if uncompressed > DOCX_RATIO_CHECK_MIN_UNCOMPRESSED
            && uncompressed / compressed > MAX_DOCX_COMPRESSION_RATIO
        {
            return Err(DocExtractError::ZipBomb(format!(
                "DOCX archive entry '{entry_name}' has suspicious compression ratio"
            )));
        }
        if entry_name == "word/document.xml" {
            has_document_xml = true;
        }
    }

    if !has_document_xml {
        return Err(DocExtractError::InvalidDocument(
            "DOCX archive is missing word/document.xml".to_string(),
        ));
    }

    let entry = archive.by_name("word/document.xml").map_err(|err| {
        DocExtractError::InvalidDocument(format!("Failed to read word/document.xml: {err}"))
    })?;

    let mut xml_bytes = Vec::new();
    let limit_plus_one = max_xml_bytes.saturating_add(1);
    entry
        .take(limit_plus_one)
        .read_to_end(&mut xml_bytes)
        .map_err(|err| {
            DocExtractError::InvalidDocument(format!(
                "Failed to decompress word/document.xml: {err}"
            ))
        })?;

    if (xml_bytes.len() as u64) > max_xml_bytes {
        return Err(DocExtractError::ZipBomb(format!(
            "DOCX word/document.xml decompressed size exceeds limit ({max_xml_bytes} bytes)"
        )));
    }

    let xml_str = String::from_utf8(xml_bytes).map_err(|_| {
        DocExtractError::InvalidDocument("DOCX word/document.xml is not valid UTF-8".to_string())
    })?;

    let text = parse_docx_document_xml(&xml_str)?;
    let mut warnings = Vec::new();
    if text.trim().is_empty() {
        warnings.push("No extractable text found in DOCX document.".to_string());
    }
    Ok((text, warnings))
}

fn parse_docx_document_xml(xml: &str) -> Result<String, DocExtractError> {
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut out = String::new();
    let mut in_text_node = false;
    let mut current_para = String::new();
    let mut current_cell = String::new();
    let mut current_row_cells: Vec<String> = Vec::new();
    let mut in_table_cell = false;

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(e)) => match e.local_name().as_ref() {
                "t" | "instrText" => in_text_node = true,
                "tc" => {
                    in_table_cell = true;
                    current_cell.clear();
                }
                "tr" => {
                    current_row_cells.clear();
                }
                _ => {}
            },
            Ok(XmlEvent::Empty(e)) => match e.local_name().as_ref() {
                "tab" => current_para.push('\t'),
                "br" | "cr" => current_para.push('\n'),
                _ => {}
            },
            Ok(XmlEvent::Text(e)) if in_text_node => {
                let unescaped = quick_xml::escape::unescape(e.as_ref()).map_err(|err| {
                    DocExtractError::InvalidDocument(format!("Malformed DOCX XML entity: {err}"))
                })?;
                current_para.push_str(&unescaped);
            }
            Ok(XmlEvent::GeneralRef(e)) if in_text_node => {
                if let Ok(Some(ch)) = e.resolve_char_ref() {
                    current_para.push(ch);
                } else if let Some(entity) = quick_xml::escape::resolve_xml_entity(e.as_ref()) {
                    current_para.push_str(entity);
                }
            }
            Ok(XmlEvent::CData(e)) if in_text_node => {
                current_para.push_str(e.as_ref());
            }
            Ok(XmlEvent::End(e)) => match e.local_name().as_ref() {
                "t" | "instrText" => in_text_node = false,
                "p" => {
                    let trimmed = current_para.trim_end_matches([' ', '\t']);
                    if in_table_cell {
                        if !trimmed.is_empty() {
                            if !current_cell.is_empty() {
                                current_cell.push(' ');
                            }
                            current_cell.push_str(trimmed);
                        }
                    } else if !trimmed.is_empty() {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(trimmed);
                    }
                    current_para.clear();
                }
                "tc" => {
                    in_table_cell = false;
                    current_row_cells.push(std::mem::take(&mut current_cell));
                }
                "tr" => {
                    if current_row_cells.iter().any(|c| !c.is_empty()) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(&current_row_cells.join("\t"));
                    }
                    current_row_cells.clear();
                }
                _ => {}
            },
            Ok(XmlEvent::Eof) => break,
            Ok(_) => {}
            Err(err) => {
                return Err(DocExtractError::InvalidDocument(format!(
                    "Failed to parse DOCX XML: {err}"
                )));
            }
        }
    }

    if !current_para.trim().is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(current_para.trim());
    }

    Ok(normalize_newlines(&out))
}

fn extract_utf8_text(
    filename: &str,
    declared_mime: Option<&str>,
    raw: &[u8],
) -> Result<(String, String, Vec<String>), DocExtractError> {
    if let Some(kind) = has_binary_magic(raw) {
        return Err(DocExtractError::UnsupportedBinary(format!(
            "Unsupported binary file format ({kind}); upload PDF, DOCX, or UTF-8 text/code files"
        )));
    }
    if raw.contains(&0) {
        return Err(DocExtractError::UnsupportedBinary(
            "Binary file detected (contains NUL bytes); upload PDF, DOCX, or UTF-8 text/code files"
                .to_string(),
        ));
    }
    let decoded = std::str::from_utf8(raw).map_err(|_| {
        DocExtractError::UnsupportedBinary(
            "File is not valid UTF-8 text; upload PDF, DOCX, or UTF-8 text/code files".to_string(),
        )
    })?;

    let normalized = normalize_newlines(decoded);
    let mime = infer_text_mime(filename, declared_mime);
    let mut warnings = Vec::new();
    if normalized.trim().is_empty() {
        warnings.push("File contains only whitespace.".to_string());
    }
    Ok((normalized, mime, warnings))
}

pub fn extract_document_bytes(
    filename: &str,
    declared_mime: Option<&str>,
    raw: &[u8],
) -> Result<ExtractedDocument, DocExtractError> {
    if raw.is_empty() {
        return Err(DocExtractError::EmptyFile);
    }
    if raw.len() > MAX_RAW_UPLOAD_BYTES {
        return Err(DocExtractError::PayloadTooLarge {
            size: raw.len(),
            limit: MAX_RAW_UPLOAD_BYTES,
        });
    }

    let safe_name = Path::new(filename)
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("document.txt")
        .to_string();

    let ext = extension_lower(&safe_name);
    let mime_essence = declared_mime
        .map(|m| m.split(';').next().unwrap_or(m).trim())
        .unwrap_or("");

    let is_pdf = ext.as_deref() == Some("pdf")
        || mime_essence.eq_ignore_ascii_case("application/pdf")
        || (raw.len() >= 5 && &raw[..5] == b"%PDF-");

    let is_docx = ext.as_deref() == Some("docx")
        || mime_essence.eq_ignore_ascii_case(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        );

    let (raw_text, mime_type, page_count, mut warnings) = if is_pdf {
        let (text, pages, w) = extract_pdf(raw)?;
        (text, "application/pdf".to_string(), Some(pages), w)
    } else if is_docx {
        let (text, w) = extract_docx_with_limits(
            raw,
            MAX_DOCX_XML_UNCOMPRESSED_BYTES,
            MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES,
        )?;
        (
            text,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document".to_string(),
            None,
            w,
        )
    } else {
        let (text, mime, w) = extract_utf8_text(&safe_name, declared_mime, raw)?;
        (text, mime, None, w)
    };

    let (text, char_count, truncated) = truncate_to_char_limit(&raw_text, MAX_EXTRACTED_CHARS);
    if truncated {
        warnings.push(format!(
            "Document text was truncated to {MAX_EXTRACTED_CHARS} characters."
        ));
    }

    let sha256 = sha256_hex(raw);
    let id = format!("doc_{}", &sha256[..16]);
    let estimated_tokens = estimate_tokens(&text);

    Ok(ExtractedDocument {
        id,
        filename: safe_name,
        mime_type,
        char_count,
        estimated_tokens,
        page_count,
        truncated,
        warnings,
        text,
    })
}

pub(crate) async fn api_extract_chat_attachment(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = "document.txt".to_string();
    let mut content_type: Option<String> = None;

    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let field_name = field.name().unwrap_or("").to_string();
                let is_file_field = field_name == "file" || field.file_name().is_some();
                if !is_file_field {
                    continue;
                }
                if let Some(fname) = field.file_name()
                    && !fname.trim().is_empty()
                {
                    filename = fname.to_string();
                }
                if let Some(ct) = field.content_type()
                    && !ct.trim().is_empty()
                {
                    content_type = Some(ct.to_string());
                }
                match field.bytes().await {
                    Ok(bytes) => {
                        file_bytes = Some(bytes.to_vec());
                        break;
                    }
                    Err(err) => {
                        let status = err.status();
                        return MiraError::from_status(
                            status,
                            format!("Failed to read uploaded file: {err}"),
                        )
                        .into_response_with_cors(&headers);
                    }
                }
            }
            Ok(None) => break,
            Err(err) => {
                let status = err.status();
                return MiraError::from_status(
                    status,
                    format!("Malformed multipart upload: {err}"),
                )
                .into_response_with_cors(&headers);
            }
        }
    }

    let Some(raw) = file_bytes else {
        return MiraError::bad_request("Missing multipart field 'file'")
            .with_code("missing_file")
            .into_response_with_cors(&headers);
    };

    if raw.is_empty() {
        return DocExtractError::EmptyFile
            .into_mira_error()
            .into_response_with_cors(&headers);
    }
    if raw.len() > MAX_RAW_UPLOAD_BYTES {
        return DocExtractError::PayloadTooLarge {
            size: raw.len(),
            limit: MAX_RAW_UPLOAD_BYTES,
        }
        .into_mira_error()
        .into_response_with_cors(&headers);
    }

    let sha256 = sha256_hex(&raw);
    if let Some(mut cached) = state.doc_cache.get(&sha256) {
        if let Some(clean_name) = Path::new(&filename)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cached.filename = clean_name.to_string();
        }
        return json_with_cors(&headers, StatusCode::OK, serde_json::json!(cached));
    }

    let fname_for_task = filename.clone();
    let ct_for_task = content_type.clone();
    let extracted_res = tokio::time::timeout(
        EXTRACTION_TIMEOUT,
        tokio::task::spawn_blocking(move || {
            extract_document_bytes(&fname_for_task, ct_for_task.as_deref(), &raw)
        }),
    )
    .await;

    let doc = match extracted_res {
        Ok(Ok(Ok(doc))) => doc,
        Ok(Ok(Err(err))) => {
            return err.into_mira_error().into_response_with_cors(&headers);
        }
        Ok(Err(join_err)) => {
            return MiraError::from_status(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Document extraction task failed: {join_err}"),
            )
            .into_response_with_cors(&headers);
        }
        Err(_) => {
            return DocExtractError::Timeout
                .into_mira_error()
                .into_response_with_cors(&headers);
        }
    };

    state.doc_cache.put(sha256, doc.clone());
    json_with_cors(&headers, StatusCode::OK, serde_json::json!(doc))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use lopdf::content::{Content, Operation};
    use lopdf::{Document, Object, Stream, dictionary};
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    use super::*;

    fn build_minimal_pdf(pages_text: &[&str]) -> Vec<u8> {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! {
                "F1" => font_id,
            },
        });

        let mut kids = Vec::new();
        for text in pages_text {
            let mut ops = Vec::new();
            if !text.is_empty() {
                ops.push(Operation::new("BT", vec![]));
                ops.push(Operation::new("Tf", vec!["F1".into(), 12.into()]));
                ops.push(Operation::new("Td", vec![72.into(), 720.into()]));
                ops.push(Operation::new("Tj", vec![Object::string_literal(*text)]));
                ops.push(Operation::new("ET", vec![]));
            }
            let content = Content { operations: ops };
            let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
            let page_id = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Contents" => content_id,
                "Resources" => resources_id,
                "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            });
            kids.push(page_id.into());
        }

        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => pages_text.len() as i64,
        };
        doc.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    fn build_docx_bytes(document_xml: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut writer = ZipWriter::new(Cursor::new(&mut buf));
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            writer.start_file("[Content_Types].xml", opts).unwrap();
            writer
                .write_all(br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>"#)
                .unwrap();
            writer.start_file("word/document.xml", opts).unwrap();
            writer.write_all(document_xml.as_bytes()).unwrap();
            writer.finish().unwrap();
        }
        buf
    }

    #[test]
    fn extracts_utf8_text_and_source_code_cleanly() {
        let src = "\u{FEFF}fn main() {\r\n    println!(\"hello 世界\");\r\n}\r\n";
        let doc = extract_document_bytes("main.rs", Some("text/plain"), src.as_bytes()).unwrap();
        assert_eq!(doc.filename, "main.rs");
        assert_eq!(doc.mime_type, "text/x-rust");
        assert_eq!(doc.page_count, None);
        assert!(!doc.truncated);
        assert!(doc.warnings.is_empty());
        assert_eq!(doc.text, "fn main() {\n    println!(\"hello 世界\");\n}\n");
        assert!(doc.char_count > 0);
        assert!(doc.estimated_tokens > 0);
    }

    #[test]
    fn rejects_binary_files_with_unsupported_media_type() {
        let elf = b"\x7fELF\x02\x01\x01\x00binarypayload";
        let err = extract_document_bytes("app.bin", None, elf).unwrap_err();
        assert!(matches!(err, DocExtractError::UnsupportedBinary(_)));
        assert_eq!(
            err.into_mira_error().status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );

        let nul_bytes = b"hello\x00world";
        let err2 = extract_document_bytes("data.txt", Some("text/plain"), nul_bytes).unwrap_err();
        assert!(matches!(err2, DocExtractError::UnsupportedBinary(_)));

        let bad_utf8 = &[0xFF, 0xFE, 0xFD, 0xFC];
        let err3 = extract_document_bytes("broken.txt", None, bad_utf8).unwrap_err();
        assert!(matches!(err3, DocExtractError::UnsupportedBinary(_)));
    }

    #[test]
    fn extracts_pdf_text_and_page_count() {
        let pdf_bytes = build_minimal_pdf(&["Hello Mira PDF", "Second page summary"]);
        let doc =
            extract_document_bytes("report.pdf", Some("application/pdf"), &pdf_bytes).unwrap();
        assert_eq!(doc.filename, "report.pdf");
        assert_eq!(doc.mime_type, "application/pdf");
        assert_eq!(doc.page_count, Some(2));
        assert!(!doc.truncated);
        assert!(
            doc.text.contains("Hello Mira PDF"),
            "text was: {}",
            doc.text
        );
        assert!(
            doc.text.contains("Second page summary"),
            "text was: {}",
            doc.text
        );
        assert!(doc.warnings.is_empty());
    }

    #[test]
    fn warns_on_scanned_or_empty_pdf() {
        let empty_pdf = build_minimal_pdf(&[""]);
        let doc =
            extract_document_bytes("scanned.pdf", Some("application/pdf"), &empty_pdf).unwrap();
        assert_eq!(doc.page_count, Some(1));
        assert!(doc.text.is_empty());
        assert!(
            doc.warnings
                .iter()
                .any(|w| w.to_ascii_lowercase().contains("scanned")
                    || w.to_ascii_lowercase().contains("no extractable text"))
        );
    }

    #[test]
    fn rejects_encrypted_pdf() {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![],
                "Count" => 0,
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        let encrypt_id = doc.add_object(dictionary! {
            "Filter" => "Standard",
            "V" => 1,
            "R" => 2,
            "O" => Object::string_literal("0123456789abcdef0123456789abcdef"),
            "U" => Object::string_literal("0123456789abcdef0123456789abcdef"),
            "P" => -4,
        });
        doc.trailer.set("Root", catalog_id);
        doc.trailer.set("Encrypt", encrypt_id);
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();

        let err = extract_document_bytes("secret.pdf", Some("application/pdf"), &out).unwrap_err();
        assert_eq!(err, DocExtractError::EncryptedPdf);
        let mira_err = err.into_mira_error();
        assert_eq!(mira_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(mira_err.code, "encrypted_pdf");
    }

    #[test]
    fn extracts_docx_paragraphs_and_entities() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Project Spec &amp; Architecture</w:t></w:r></w:p>
    <w:p><w:r><w:t>Line one</w:t><w:br/><w:t>Line two</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Model</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Context</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Splash 1.8.2</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>1M tokens</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let docx = build_docx_bytes(xml);
        let doc = extract_document_bytes("spec.docx", None, &docx).unwrap();
        assert_eq!(
            doc.mime_type,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        );
        assert_eq!(doc.page_count, None);
        assert!(doc.text.contains("Project Spec & Architecture"));
        assert!(doc.text.contains("Line one\nLine two"));
        assert!(doc.text.contains("Splash 1.8.2\t1M tokens"));
        assert!(doc.warnings.is_empty());
    }

    #[test]
    fn rejects_docx_zip_bomb() {
        // Compress 2 MB of repeated 'A' inside word/document.xml -> compresses to a few KB (>100x ratio)
        let mut xml = String::with_capacity(2 * 1024 * 1024 + 128);
        xml.push_str(r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>"#);
        xml.push_str(&"A".repeat(2 * 1024 * 1024));
        xml.push_str(r#"</w:t></w:r></w:p></w:body></w:document>"#);
        let bomb = build_docx_bytes(&xml);
        assert!(bomb.len() < 20_000, "bomb should be tiny compressed");

        let err = extract_document_bytes("bomb.docx", None, &bomb).unwrap_err();
        assert!(matches!(err, DocExtractError::ZipBomb(_)));
        let mira_err = err.into_mira_error();
        assert_eq!(mira_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(mira_err.code, "zip_bomb_detected");
    }

    #[test]
    fn truncates_oversized_text_cleanly_at_char_boundary() {
        let large = "中".repeat(MAX_EXTRACTED_CHARS + 500);
        let doc = extract_document_bytes("huge.txt", Some("text/plain"), large.as_bytes()).unwrap();
        assert!(doc.truncated);
        assert_eq!(doc.char_count, MAX_EXTRACTED_CHARS);
        assert_eq!(doc.text.chars().count(), MAX_EXTRACTED_CHARS);
        assert!(doc.warnings.iter().any(|w| w.contains("truncated")));
    }

    #[test]
    fn doc_cache_evicts_lru_and_expires_ttl() {
        let cache = DocumentAttachmentCache::with_limits(500, Duration::from_secs(60));
        let make_doc = |id: &str, text: &str| ExtractedDocument {
            id: id.to_string(),
            filename: format!("{id}.txt"),
            mime_type: "text/plain".to_string(),
            char_count: text.len(),
            estimated_tokens: estimate_tokens(text),
            page_count: None,
            truncated: false,
            warnings: vec![],
            text: text.to_string(),
        };

        cache.put("sha1".to_string(), make_doc("d1", &"a".repeat(150)));
        cache.put("sha2".to_string(), make_doc("d2", &"b".repeat(150)));
        assert_eq!(cache.entry_count(), 2);

        // Touch sha1 so sha2 becomes LRU
        assert!(cache.get("sha1").is_some());
        cache.put("sha3".to_string(), make_doc("d3", &"c".repeat(150)));
        assert!(cache.get("sha1").is_some());
        assert!(cache.get("sha3").is_some());
        assert!(cache.get("sha2").is_none());
        assert!(cache.total_stored_bytes() <= 500);

        // TTL expiry
        let short_cache = DocumentAttachmentCache::with_limits(1024, Duration::from_millis(1));
        short_cache.put("k".to_string(), make_doc("d", "hello"));
        std::thread::sleep(Duration::from_millis(5));
        assert!(short_cache.get("k").is_none());
    }

    fn build_multipart_body(
        boundary: &str,
        filename: &str,
        content_type: &str,
        data: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        body
    }

    #[tokio::test]
    async fn extract_endpoint_enforces_auth_extracts_formats_and_caches() {
        let dir = std::env::temp_dir().join(format!("mira-doc-extract-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("mira.toml");
        std::fs::write(&cfg_path, include_str!("../../mira.example.toml")).unwrap();

        let mut cfg = crate::config::MiraConfig::load_or_default(&cfg_path).unwrap();
        cfg.storage.data_dir = dir.to_string_lossy().into_owned();
        cfg.storage.outputs_dir = dir.join("outputs").to_string_lossy().into_owned();
        cfg.storage.voices_dir = dir.join("voices").to_string_lossy().into_owned();
        cfg.storage.ledger_db = dir.join("mira.db").to_string_lossy().into_owned();
        cfg.llm.models_root = dir.join("empty-models").to_string_lossy().into_owned();
        cfg.llm.hf_cache = dir.join("empty-hf").to_string_lossy().into_owned();

        let state = crate::gateway::tests::make_test_state(&dir, cfg.clone(), cfg_path, None);
        let doc_cache = Arc::clone(&state.doc_cache);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = crate::gateway::build_router(state);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let url = format!("http://{addr}/api/chat/attachments/extract");
        let boundary = "mira-boundary-12345";
        let ct = format!("multipart/form-data; boundary={boundary}");

        // 1. Unauthenticated request is rejected with 401
        let unauth = client
            .post(&url)
            .header("Content-Type", &ct)
            .body(build_multipart_body(
                boundary,
                "notes.md",
                "text/markdown",
                b"# Hello",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 2. Authenticated PDF extraction succeeds and populates cache
        let pdf_bytes = build_minimal_pdf(&["Splash 1M Context"]);
        let resp = client
            .post(&url)
            .bearer_auth(&cfg.server.api_key)
            .header("Content-Type", &ct)
            .body(build_multipart_body(
                boundary,
                "report.pdf",
                "application/pdf",
                &pdf_bytes,
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let parsed: ExtractedDocument = resp.json().await.unwrap();
        assert_eq!(parsed.filename, "report.pdf");
        assert_eq!(parsed.page_count, Some(1));
        assert!(parsed.text.contains("Splash 1M Context"));
        assert_eq!(doc_cache.entry_count(), 1);

        // 3. Repeat upload hits cache even with a renamed filename
        let resp2 = client
            .post(&url)
            .bearer_auth(&cfg.server.api_key)
            .header("Content-Type", &ct)
            .body(build_multipart_body(
                boundary,
                "copy.pdf",
                "application/pdf",
                &pdf_bytes,
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        let parsed2: ExtractedDocument = resp2.json().await.unwrap();
        assert_eq!(parsed2.id, parsed.id);
        assert_eq!(parsed2.filename, "copy.pdf");
        assert_eq!(doc_cache.entry_count(), 1);

        // 4. Binary file is rejected with 415 Unsupported Media Type
        let bin_resp = client
            .post(&url)
            .bearer_auth(&cfg.server.api_key)
            .header("Content-Type", &ct)
            .body(build_multipart_body(
                boundary,
                "evil.bin",
                "application/octet-stream",
                b"\x7fELF\x02\x01\x01\x00",
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(bin_resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
