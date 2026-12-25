use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use serde::Serialize;

pub const MAX_UPLOAD_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_ZIP_ENTRIES: usize = 100;
pub const MAX_SINGLE_ENTRY_INFLATE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_TOTAL_ARCHIVE_INFLATE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_EXTRACTED_TEXT_BYTES: usize = 2 * 1024 * 1024;

const TEXT_ACCUM_BUDGET_BYTES: usize = MAX_EXTRACTED_TEXT_BYTES + 512;
const MAX_CMAP_TARGET_CHARS: usize = 32;
const MAX_CMAP_ENTRIES: usize = 65_536;
const MAX_FAILED_PDF_INFLATES: usize = 8;
const TRUNCATION_NOTICE: &str = "\n\n[... Document truncated at 2 MiB extraction limit ...]";

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ExtractedDocument {
    pub filename: String,
    pub format: String,
    pub text: String,
    pub truncated: bool,
    pub char_count: usize,
    pub page_or_sheet_count: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractError {
    PayloadTooLarge { max_bytes: usize },
    InvalidBase64,
    UnsupportedFormat(String),
    BinaryFileRejected(String),
    CorruptArchive(String),
    ZipBomb(String),
    PdfNoTextLayer { page_count: usize },
    CorruptPdf(String),
}

impl fmt::Display for ExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { max_bytes } => {
                write!(
                    f,
                    "document exceeds {} MiB upload limit",
                    max_bytes / (1024 * 1024)
                )
            }
            Self::InvalidBase64 => write!(f, "invalid base64 document payload"),
            Self::UnsupportedFormat(msg) => write!(f, "{msg}"),
            Self::BinaryFileRejected(msg) => write!(f, "{msg}"),
            Self::CorruptArchive(msg) => write!(f, "corrupt document archive: {msg}"),
            Self::ZipBomb(msg) => write!(f, "archive exceeds decompression safety bounds: {msg}"),
            Self::PdfNoTextLayer { page_count } => write!(
                f,
                "No extractable text layer found in PDF ({page_count} page(s); likely a scanned image-only PDF). Please drop page images or screenshots directly into Chat for VLM vision analysis."
            ),
            Self::CorruptPdf(msg) => write!(f, "invalid PDF document: {msg}"),
        }
    }
}

impl std::error::Error for ExtractError {}

/// Pure-Rust bounded RFC 4648 base64 decoder (standard + URL-safe + optional `data:*;base64,` prefix).
pub fn decode_base64_bounded(raw: &str, max_bytes: usize) -> Result<Vec<u8>, ExtractError> {
    let trimmed = raw.trim();
    let payload = match trimmed.split_once(";base64,") {
        Some((prefix, rest)) if prefix.starts_with("data:") => rest,
        _ => trimmed,
    };

    // Fast upper-bound estimate before allocating
    let non_ws_estimate = payload.len();
    let mut out = Vec::with_capacity((non_ws_estimate / 4 * 3).min(max_bytes.min(256 * 1024)));
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    let mut saw_pad = false;

    for b in payload.bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if b == b'=' {
            saw_pad = true;
            continue;
        }
        if saw_pad {
            return Err(ExtractError::InvalidBase64);
        }
        let val: u32 = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(ExtractError::InvalidBase64),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            if out.len() >= max_bytes {
                return Err(ExtractError::PayloadTooLarge { max_bytes });
            }
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }

    if bits == 6 {
        return Err(ExtractError::InvalidBase64);
    }
    Ok(out)
}

fn sanitize_filename(raw: &str) -> String {
    let base = Path::new(raw.trim())
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim();
    if base.is_empty() {
        "document.txt".to_string()
    } else {
        base.chars().take(240).collect()
    }
}

fn extension_lower(filename: &str) -> String {
    Path::new(filename)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default()
}

fn finalize_extracted(
    filename: String,
    format: &str,
    raw_text: String,
    page_or_sheet_count: Option<usize>,
) -> ExtractedDocument {
    let normalized = raw_text.replace("\r\n", "\n").replace('\r', "\n");
    let (text, truncated) = truncate_utf8_with_notice(normalized, MAX_EXTRACTED_TEXT_BYTES);
    let char_count = text.chars().count();
    ExtractedDocument {
        filename,
        format: format.to_string(),
        text,
        truncated,
        char_count,
        page_or_sheet_count,
    }
}

fn truncate_utf8_with_notice(mut s: String, max_bytes: usize) -> (String, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let budget = max_bytes.saturating_sub(TRUNCATION_NOTICE.len());
    let mut cut = budget.min(s.len());
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
    s.push_str(TRUNCATION_NOTICE);
    (s, true)
}

/// Entry point for pure-Rust document extraction across plain-text/code, Office OpenXML, and PDF.
pub fn extract_document(filename: &str, bytes: &[u8]) -> Result<ExtractedDocument, ExtractError> {
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(ExtractError::PayloadTooLarge {
            max_bytes: MAX_UPLOAD_BYTES,
        });
    }
    let clean_name = sanitize_filename(filename);
    let ext = extension_lower(&clean_name);

    if ext == "pdf" || bytes.starts_with(b"%PDF-") {
        return extract_pdf(&clean_name, bytes);
    }

    if matches!(ext.as_str(), "docx" | "xlsx" | "pptx")
        || bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(b"PK\x05\x06")
    {
        return extract_openxml(&clean_name, &ext, bytes);
    }

    if matches!(
        ext.as_str(),
        "doc" | "xls" | "ppt" | "exe" | "dll" | "dylib" | "so" | "dmg" | "iso" | "tar" | "gz"
    ) {
        return Err(ExtractError::UnsupportedFormat(format!(
            "unsupported binary document format '.{ext}'; use .docx/.xlsx/.pptx, .pdf, or text/code files"
        )));
    }

    extract_plain_text(&clean_name, &ext, bytes)
}

fn classify_text_format(filename: &str, ext: &str) -> Option<&'static str> {
    let lower_name = filename.to_ascii_lowercase();
    if matches!(
        lower_name.as_str(),
        "dockerfile" | "makefile" | "cmakelists.txt" | "justfile" | "cargo.lock"
    ) {
        return Some("code");
    }
    match ext {
        "md" | "markdown" | "mdx" => Some("markdown"),
        "csv" => Some("csv"),
        "tsv" => Some("tsv"),
        "json" | "jsonl" | "ndjson" | "geojson" => Some("json"),
        "yaml" | "yml" => Some("yaml"),
        "xml" | "svg" | "plist" | "xhtml" => Some("xml"),
        "html" | "htm" => Some("html"),
        "txt" | "log" | "rst" | "tex" | "org" | "srt" | "vtt" | "env" | "gitignore" => Some("text"),
        "rs" | "py" | "pyi" | "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "swift" | "go"
        | "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "m" | "mm" | "java" | "kt" | "kts" | "cs"
        | "rb" | "php" | "css" | "scss" | "less" | "sql" | "sh" | "bash" | "zsh" | "fish"
        | "ps1" | "toml" | "ini" | "cfg" | "conf" | "lua" | "r" | "scala" | "zig" | "nim"
        | "ex" | "exs" | "erl" | "hs" | "ml" | "vue" | "svelte" | "proto" | "graphql" | "wgsl"
        | "glsl" | "metal" => Some("code"),
        _ => None,
    }
}

fn extract_plain_text(
    filename: &str,
    ext: &str,
    bytes: &[u8],
) -> Result<ExtractedDocument, ExtractError> {
    let known_fmt = classify_text_format(filename, ext);

    if bytes.is_empty() {
        return Ok(finalize_extracted(
            filename.to_string(),
            known_fmt.unwrap_or("text"),
            String::new(),
            None,
        ));
    }

    // Reject obvious binary magic headers (PNG, JPEG, GIF, WebP, ELF, Mach-O, WASM)
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(b"\xFF\xD8\xFF")
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || bytes.starts_with(b"\x7FELF")
        || bytes.starts_with(b"\0asm")
    {
        return Err(ExtractError::BinaryFileRejected(
            "binary media/executable cannot be extracted as text".to_string(),
        ));
    }

    // UTF-16 BOM handling (common in Excel-exported TSV/CSV)
    if bytes.starts_with(&[0xFF, 0xFE]) && bytes.len().is_multiple_of(2) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let decoded = String::from_utf16(&u16s).map_err(|_| {
            ExtractError::BinaryFileRejected("invalid UTF-16LE text payload".to_string())
        })?;
        return Ok(finalize_extracted(
            filename.to_string(),
            known_fmt.unwrap_or("text"),
            decoded,
            None,
        ));
    }
    if bytes.starts_with(&[0xFE, 0xFF]) && bytes.len().is_multiple_of(2) {
        let u16s: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        let decoded = String::from_utf16(&u16s).map_err(|_| {
            ExtractError::BinaryFileRejected("invalid UTF-16BE text payload".to_string())
        })?;
        return Ok(finalize_extracted(
            filename.to_string(),
            known_fmt.unwrap_or("text"),
            decoded,
            None,
        ));
    }

    let body = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if body.contains(&0) {
        return Err(ExtractError::BinaryFileRejected(
            "binary file contains NUL bytes and is not supported for text extraction".to_string(),
        ));
    }

    let decoded = match std::str::from_utf8(body) {
        Ok(s) => s.to_string(),
        Err(_) if known_fmt.is_some() => String::from_utf8_lossy(body).into_owned(),
        Err(_) => {
            return Err(ExtractError::UnsupportedFormat(format!(
                "unsupported non-UTF-8 file '{filename}'"
            )));
        }
    };

    Ok(finalize_extracted(
        filename.to_string(),
        known_fmt.unwrap_or("text"),
        decoded,
        None,
    ))
}

// ============================================================================
// Pure-Rust Minimal Safe RFC 1951 DEFLATE & RFC 1950 ZLIB Inflater
// ============================================================================

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.bits += 8;
            self.pos += 1;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, ExtractError> {
        if n == 0 {
            return Ok(0);
        }
        self.fill();
        if self.bits < n {
            return Err(ExtractError::CorruptArchive(
                "unexpected EOF in compressed stream".to_string(),
            ));
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bits % 8;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16, ExtractError> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn copy_stored_bytes(
        &mut self,
        len: usize,
        out: &mut Vec<u8>,
        max_out: usize,
    ) -> Result<(), ExtractError> {
        if out.len().saturating_add(len) > max_out {
            return Err(ExtractError::ZipBomb(format!(
                "inflated stream exceeds {} MiB entry limit",
                max_out / (1024 * 1024)
            )));
        }
        self.align_byte();
        let mut remaining = len;
        while self.bits >= 8 && remaining > 0 {
            out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
            remaining -= 1;
        }
        if self.pos.saturating_add(remaining) > self.data.len() {
            return Err(ExtractError::CorruptArchive(
                "truncated stored DEFLATE block".to_string(),
            ));
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + remaining]);
        self.pos += remaining;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct TrieNode {
    children: [u16; 2],
    symbol: Option<u16>,
}

struct HuffmanTree {
    nodes: Vec<TrieNode>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, ExtractError> {
        let mut bl_count = [0u16; 16];
        let mut active_symbols = 0usize;
        for &len in lengths {
            if len > 15 {
                return Err(ExtractError::CorruptArchive(
                    "invalid Huffman code length > 15".to_string(),
                ));
            }
            if len > 0 {
                bl_count[len as usize] += 1;
                active_symbols += 1;
            }
        }
        let mut nodes = Vec::with_capacity((active_symbols * 2).max(2));
        nodes.push(TrieNode {
            children: [0, 0],
            symbol: None,
        });
        if active_symbols == 0 {
            return Ok(Self { nodes });
        }

        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            code = (code + bl_count[bits - 1] as u32) << 1;
            if code + (bl_count[bits] as u32) > (1u32 << bits) {
                return Err(ExtractError::CorruptArchive(
                    "oversubscribed Huffman tree".to_string(),
                ));
            }
            next_code[bits] = code;
        }

        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let c = next_code[len as usize];
            next_code[len as usize] += 1;
            let mut cur = 0usize;
            for shift in (0..len).rev() {
                let bit = ((c >> shift) & 1) as usize;
                let next_idx = nodes[cur].children[bit] as usize;
                if next_idx == 0 {
                    let created = nodes.len();
                    nodes.push(TrieNode {
                        children: [0, 0],
                        symbol: None,
                    });
                    nodes[cur].children[bit] = created as u16;
                    cur = created;
                } else {
                    cur = next_idx;
                }
            }
            nodes[cur].symbol = Some(sym as u16);
        }

        Ok(Self { nodes })
    }

    fn fixed_lit_len() -> Result<Self, ExtractError> {
        let mut lengths = [0u8; 288];
        lengths[0..=143].fill(8);
        lengths[144..=255].fill(9);
        lengths[256..=279].fill(7);
        lengths[280..=287].fill(8);
        Self::from_lengths(&lengths)
    }

    fn fixed_dist() -> Result<Self, ExtractError> {
        let lengths = [5u8; 32];
        Self::from_lengths(&lengths)
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, ExtractError> {
        let mut cur = 0usize;
        loop {
            let bit = reader.read_bits(1)? as usize;
            let next = self.nodes[cur].children[bit] as usize;
            if next == 0 {
                return Err(ExtractError::CorruptArchive(
                    "invalid Huffman code in DEFLATE stream".to_string(),
                ));
            }
            if let Some(sym) = self.nodes[next].symbol {
                return Ok(sym);
            }
            cur = next;
        }
    }
}

pub fn inflate_raw(input: &[u8], max_output: usize) -> Result<Vec<u8>, ExtractError> {
    let mut produced = 0usize;
    inflate_raw_accounting(input, max_output, &mut produced)
}

fn inflate_raw_accounting(
    input: &[u8],
    max_output: usize,
    bytes_produced: &mut usize,
) -> Result<Vec<u8>, ExtractError> {
    let mut reader = BitReader::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(max_output.min(64 * 1024)));

    let res = (|| -> Result<(), ExtractError> {
        loop {
            let bfinal = reader.read_bits(1)?;
            let btype = reader.read_bits(2)?;
            match btype {
                0 => {
                    let len = reader.read_u16_aligned()?;
                    let nlen = reader.read_u16_aligned()?;
                    if len != !nlen {
                        return Err(ExtractError::CorruptArchive(
                            "stored block LEN/NLEN mismatch".to_string(),
                        ));
                    }
                    reader.copy_stored_bytes(len as usize, &mut out, max_output)?;
                }
                1 | 2 => {
                    let (lit_tree, dist_tree) = if btype == 1 {
                        (HuffmanTree::fixed_lit_len()?, HuffmanTree::fixed_dist()?)
                    } else {
                        decode_dynamic_trees(&mut reader)?
                    };
                    loop {
                        let sym = lit_tree.decode(&mut reader)?;
                        if sym < 256 {
                            if out.len() >= max_output {
                                return Err(ExtractError::ZipBomb(format!(
                                    "inflated stream exceeds {} MiB entry limit",
                                    max_output / (1024 * 1024)
                                )));
                            }
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else if (257..=285).contains(&sym) {
                            let l_idx = (sym - 257) as usize;
                            let length = (LEN_BASE[l_idx] as usize)
                                + (reader.read_bits(LEN_EXTRA[l_idx])? as usize);
                            let d_sym = dist_tree.decode(&mut reader)? as usize;
                            if d_sym >= 30 {
                                return Err(ExtractError::CorruptArchive(
                                    "invalid DEFLATE distance symbol >= 30".to_string(),
                                ));
                            }
                            let distance = (DIST_BASE[d_sym] as usize)
                                + (reader.read_bits(DIST_EXTRA[d_sym])? as usize);
                            if distance == 0 || distance > out.len() {
                                return Err(ExtractError::CorruptArchive(
                                    "DEFLATE LZ77 distance out of window bounds".to_string(),
                                ));
                            }
                            if out.len().saturating_add(length) > max_output {
                                return Err(ExtractError::ZipBomb(format!(
                                    "inflated stream exceeds {} MiB entry limit",
                                    max_output / (1024 * 1024)
                                )));
                            }
                            for _ in 0..length {
                                let b = out[out.len() - distance];
                                out.push(b);
                            }
                        } else {
                            return Err(ExtractError::CorruptArchive(
                                "reserved DEFLATE literal/length symbol".to_string(),
                            ));
                        }
                    }
                }
                _ => {
                    return Err(ExtractError::CorruptArchive(
                        "invalid DEFLATE block type 3".to_string(),
                    ));
                }
            }
            if bfinal == 1 {
                break;
            }
        }
        Ok(())
    })();

    *bytes_produced = out.len();
    res.map(|()| out)
}

fn decode_dynamic_trees(
    reader: &mut BitReader<'_>,
) -> Result<(HuffmanTree, HuffmanTree), ExtractError> {
    let hlit = (reader.read_bits(5)? as usize) + 257;
    let hdist = (reader.read_bits(5)? as usize) + 1;
    let hclen = (reader.read_bits(4)? as usize) + 4;
    if hlit > 286 || hdist > 32 {
        return Err(ExtractError::CorruptArchive(
            "dynamic Huffman HLIT/HDIST out of range".to_string(),
        ));
    }

    let mut cl_lengths = [0u8; 19];
    for &slot in CL_ORDER.iter().take(hclen) {
        cl_lengths[slot] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let total = hlit + hdist;
    let mut lengths = vec![0u8; total];
    let mut i = 0usize;
    while i < total {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => {
                lengths[i] = sym as u8;
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err(ExtractError::CorruptArchive(
                        "repeat code 16 at start of code lengths".to_string(),
                    ));
                }
                let prev = lengths[i - 1];
                let count = 3 + (reader.read_bits(2)? as usize);
                if i + count > total {
                    return Err(ExtractError::CorruptArchive(
                        "code length repeat overflows table".to_string(),
                    ));
                }
                for slot in &mut lengths[i..i + count] {
                    *slot = prev;
                }
                i += count;
            }
            17 => {
                let count = 3 + (reader.read_bits(3)? as usize);
                if i + count > total {
                    return Err(ExtractError::CorruptArchive(
                        "zero repeat 17 overflows table".to_string(),
                    ));
                }
                i += count;
            }
            18 => {
                let count = 11 + (reader.read_bits(7)? as usize);
                if i + count > total {
                    return Err(ExtractError::CorruptArchive(
                        "zero repeat 18 overflows table".to_string(),
                    ));
                }
                i += count;
            }
            _ => {
                return Err(ExtractError::CorruptArchive(
                    "invalid code-length symbol".to_string(),
                ));
            }
        }
    }

    let lit_tree = HuffmanTree::from_lengths(&lengths[..hlit])?;
    let dist_tree = HuffmanTree::from_lengths(&lengths[hlit..])?;
    Ok((lit_tree, dist_tree))
}

pub fn inflate_zlib(input: &[u8], max_output: usize) -> Result<Vec<u8>, ExtractError> {
    let mut produced = 0usize;
    inflate_zlib_accounting(input, max_output, &mut produced)
}

fn inflate_zlib_accounting(
    input: &[u8],
    max_output: usize,
    bytes_produced: &mut usize,
) -> Result<Vec<u8>, ExtractError> {
    if input.len() >= 2 {
        let cmf = input[0];
        let flg = input[1];
        let is_zlib = (cmf & 0x0F) == 8
            && ((cmf >> 4) <= 7)
            && (((cmf as u16) * 256 + (flg as u16)).is_multiple_of(31));
        if is_zlib {
            if (flg & 0x20) != 0 {
                return Err(ExtractError::CorruptArchive(
                    "zlib preset dictionary not supported".to_string(),
                ));
            }
            return inflate_raw_accounting(&input[2..], max_output, bytes_produced);
        }
    }
    inflate_raw_accounting(input, max_output, bytes_produced)
}

// ============================================================================
// Pure-Rust Bounded ZIP Central Directory Reader & Office OpenXML Extractors
// ============================================================================

#[derive(Debug, Clone)]
struct ZipEntryMeta {
    name: String,
    method: u16,
    comp_size: usize,
    local_header_offset: usize,
}

struct ZipArchive<'a> {
    data: &'a [u8],
    entries: Vec<ZipEntryMeta>,
    total_inflated: usize,
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let slice = buf.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let slice = buf.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

impl<'a> ZipArchive<'a> {
    fn parse(data: &'a [u8]) -> Result<Self, ExtractError> {
        if data.len() < 22 {
            return Err(ExtractError::CorruptArchive("ZIP too short".to_string()));
        }
        let min_eocd = data.len().saturating_sub(65_535 + 22);
        let mut eocd_off = None;
        for pos in (min_eocd..=data.len() - 22).rev() {
            if read_u32_le(data, pos) == Some(0x0605_4b50) {
                let comment_len = read_u16_le(data, pos + 20).unwrap_or(0) as usize;
                if pos + 22 + comment_len <= data.len() {
                    eocd_off = Some(pos);
                    break;
                }
            }
        }
        let eocd = eocd_off.ok_or_else(|| {
            ExtractError::CorruptArchive("missing ZIP End of Central Directory".to_string())
        })?;

        let total_entries = read_u16_le(data, eocd + 10).unwrap_or(0) as usize;
        if total_entries == 0xFFFF {
            return Err(ExtractError::ZipBomb(
                "ZIP64 archives exceed entry safety limit".to_string(),
            ));
        }
        if total_entries > MAX_ZIP_ENTRIES {
            return Err(ExtractError::ZipBomb(format!(
                "archive contains {total_entries} entries (max {MAX_ZIP_ENTRIES})"
            )));
        }

        let cd_size = read_u32_le(data, eocd + 12).unwrap_or(0) as usize;
        let cd_offset = read_u32_le(data, eocd + 16).unwrap_or(0) as usize;
        let cd_end = cd_offset.checked_add(cd_size).ok_or_else(|| {
            ExtractError::CorruptArchive("ZIP central directory overflow".to_string())
        })?;
        if cd_end > data.len() {
            return Err(ExtractError::CorruptArchive(
                "ZIP central directory out of bounds".to_string(),
            ));
        }

        let mut entries = Vec::with_capacity(total_entries.min(MAX_ZIP_ENTRIES));
        let mut cursor = cd_offset;
        while cursor < cd_end {
            if entries.len() >= MAX_ZIP_ENTRIES {
                return Err(ExtractError::ZipBomb(format!(
                    "archive exceeds max {MAX_ZIP_ENTRIES} entries"
                )));
            }
            if read_u32_le(data, cursor) != Some(0x0201_4b50) {
                return Err(ExtractError::CorruptArchive(
                    "invalid central directory header signature".to_string(),
                ));
            }
            let method = read_u16_le(data, cursor + 10).ok_or_else(|| {
                ExtractError::CorruptArchive("truncated central directory entry".to_string())
            })?;
            let comp_size = read_u32_le(data, cursor + 20).unwrap_or(0) as usize;
            let uncomp_size = read_u32_le(data, cursor + 24).unwrap_or(0) as usize;
            let name_len = read_u16_le(data, cursor + 28).unwrap_or(0) as usize;
            let extra_len = read_u16_le(data, cursor + 30).unwrap_or(0) as usize;
            let comment_len = read_u16_le(data, cursor + 32).unwrap_or(0) as usize;
            let local_header_offset = read_u32_le(data, cursor + 42).unwrap_or(0) as usize;

            if uncomp_size > MAX_SINGLE_ENTRY_INFLATE_BYTES {
                return Err(ExtractError::ZipBomb(format!(
                    "ZIP entry declares {} bytes (max {} MiB)",
                    uncomp_size,
                    MAX_SINGLE_ENTRY_INFLATE_BYTES / (1024 * 1024)
                )));
            }

            let name_start = cursor + 46;
            let name_end = name_start.saturating_add(name_len);
            let next_cursor = name_end
                .saturating_add(extra_len)
                .saturating_add(comment_len);
            if next_cursor > cd_end {
                return Err(ExtractError::CorruptArchive(
                    "central directory entry exceeds directory bounds".to_string(),
                ));
            }
            let raw_name = std::str::from_utf8(&data[name_start..name_end]).map_err(|_| {
                ExtractError::CorruptArchive("non-UTF-8 entry name in ZIP".to_string())
            })?;
            if raw_name.contains("..") || raw_name.contains('\0') || raw_name.starts_with('/') {
                return Err(ExtractError::CorruptArchive(
                    "unsafe path in ZIP entry".to_string(),
                ));
            }
            entries.push(ZipEntryMeta {
                name: raw_name.replace('\\', "/"),
                method,
                comp_size,
                local_header_offset,
            });
            cursor = next_cursor;
        }

        Ok(Self {
            data,
            entries,
            total_inflated: 0,
        })
    }

    fn has_entry(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.entries.iter().any(|e| e.name.starts_with(prefix))
    }

    fn entry_names_matching(&self, prefix: &str, suffix: &str) -> Vec<String> {
        let mut names: Vec<String> = self
            .entries
            .iter()
            .filter(|e| e.name.starts_with(prefix) && e.name.ends_with(suffix))
            .map(|e| e.name.clone())
            .collect();
        names.sort_by(|a, b| natural_path_cmp(a, b));
        names
    }

    fn read_entry_utf8(&mut self, name: &str) -> Result<Option<String>, ExtractError> {
        let Some(meta) = self.entries.iter().find(|e| e.name == name).cloned() else {
            return Ok(None);
        };
        let lh = meta.local_header_offset;
        if read_u32_le(self.data, lh) != Some(0x0403_4b50) {
            return Err(ExtractError::CorruptArchive(
                "invalid local file header signature".to_string(),
            ));
        }
        let local_name_len = read_u16_le(self.data, lh + 26).unwrap_or(0) as usize;
        let local_extra_len = read_u16_le(self.data, lh + 28).unwrap_or(0) as usize;
        let data_start = lh
            .saturating_add(30)
            .saturating_add(local_name_len)
            .saturating_add(local_extra_len);
        let data_end = data_start.saturating_add(meta.comp_size);
        let comp_slice = self.data.get(data_start..data_end).ok_or_else(|| {
            ExtractError::CorruptArchive("compressed entry data out of bounds".to_string())
        })?;

        let remaining_archive_budget =
            MAX_TOTAL_ARCHIVE_INFLATE_BYTES.saturating_sub(self.total_inflated);
        let cap = MAX_SINGLE_ENTRY_INFLATE_BYTES.min(remaining_archive_budget);

        let raw_bytes = match meta.method {
            0 => {
                if comp_slice.len() > cap {
                    return Err(ExtractError::ZipBomb(
                        "stored ZIP entry exceeds inflate limit".to_string(),
                    ));
                }
                comp_slice.to_vec()
            }
            8 => inflate_raw(comp_slice, cap)?,
            other => {
                return Err(ExtractError::UnsupportedFormat(format!(
                    "unsupported ZIP compression method {other}"
                )));
            }
        };

        self.total_inflated = self.total_inflated.saturating_add(raw_bytes.len());
        let text = String::from_utf8(raw_bytes)
            .map_err(|_| ExtractError::CorruptArchive(format!("non-UTF-8 XML inside '{name}'")))?;
        Ok(Some(text))
    }
}

fn natural_path_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let extract_num = |s: &str| -> usize {
        let base = s.rsplit('/').next().unwrap_or(s);
        let digits: String = base.chars().filter(|c| c.is_ascii_digit()).collect();
        digits.parse::<usize>().unwrap_or(0)
    };
    extract_num(a).cmp(&extract_num(b)).then_with(|| a.cmp(b))
}

fn extract_openxml(
    filename: &str,
    ext: &str,
    bytes: &[u8],
) -> Result<ExtractedDocument, ExtractError> {
    let mut zip = ZipArchive::parse(bytes)?;

    let detected = if ext == "docx" || zip.has_entry("word/document.xml") {
        "docx"
    } else if ext == "xlsx" || zip.has_entry("xl/workbook.xml") || zip.has_prefix("xl/worksheets/")
    {
        "xlsx"
    } else if ext == "pptx" || zip.has_prefix("ppt/slides/") {
        "pptx"
    } else {
        return Err(ExtractError::UnsupportedFormat(
            "ZIP archive is not a supported Office OpenXML (.docx, .xlsx, .pptx) document"
                .to_string(),
        ));
    };

    match detected {
        "docx" => {
            let xml = zip.read_entry_utf8("word/document.xml")?.ok_or_else(|| {
                ExtractError::CorruptArchive("missing word/document.xml in .docx".to_string())
            })?;
            let (text, pages) = parse_docx_xml(&xml);
            Ok(finalize_extracted(
                filename.to_string(),
                "docx",
                text,
                Some(pages.max(1)),
            ))
        }
        "xlsx" => {
            let shared = match zip.read_entry_utf8("xl/sharedStrings.xml")? {
                Some(xml) => parse_xlsx_shared_strings(&xml),
                None => Vec::new(),
            };
            let sheet_names = match zip.read_entry_utf8("xl/workbook.xml")? {
                Some(xml) => parse_xlsx_sheet_names(&xml),
                None => Vec::new(),
            };
            let sheet_paths = zip.entry_names_matching("xl/worksheets/sheet", ".xml");
            if sheet_paths.is_empty() {
                return Err(ExtractError::CorruptArchive(
                    "missing worksheets in .xlsx".to_string(),
                ));
            }
            let multi = sheet_paths.len() > 1;
            let mut out = String::new();
            for (idx, path) in sheet_paths.iter().enumerate() {
                let Some(xml) = zip.read_entry_utf8(path)? else {
                    continue;
                };
                if idx > 0 && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                if multi {
                    let label = sheet_names
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| format!("Sheet {}", idx + 1));
                    out.push_str(&format!("## Sheet: {label}\n"));
                }
                let remaining = TEXT_ACCUM_BUDGET_BYTES.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                out.push_str(&parse_xlsx_worksheet(&xml, &shared, remaining));
                if out.len() >= TEXT_ACCUM_BUDGET_BYTES {
                    break;
                }
            }
            Ok(finalize_extracted(
                filename.to_string(),
                "xlsx",
                out.trim_end().to_string(),
                Some(sheet_paths.len()),
            ))
        }
        "pptx" => {
            let slide_paths = zip.entry_names_matching("ppt/slides/slide", ".xml");
            if slide_paths.is_empty() {
                return Err(ExtractError::CorruptArchive(
                    "missing slides in .pptx".to_string(),
                ));
            }
            let mut out = String::new();
            for (idx, path) in slide_paths.iter().enumerate() {
                let Some(xml) = zip.read_entry_utf8(path)? else {
                    continue;
                };
                let remaining = TEXT_ACCUM_BUDGET_BYTES.saturating_sub(out.len());
                if remaining == 0 {
                    break;
                }
                let slide_txt = parse_pptx_slide(&xml, remaining);
                if idx > 0 {
                    out.push_str("\n\n");
                }
                out.push_str(&format!("--- Slide {} ---\n", idx + 1));
                out.push_str(slide_txt.trim());
                if out.len() >= TEXT_ACCUM_BUDGET_BYTES {
                    break;
                }
            }
            Ok(finalize_extracted(
                filename.to_string(),
                "pptx",
                out.trim().to_string(),
                Some(slide_paths.len()),
            ))
        }
        _ => unreachable!(),
    }
}

fn decode_xml_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        if let Some(semi) = after_amp.find(';') {
            let entity = &after_amp[..semi];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                _ if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X")) =>
                {
                    u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
                }
                _ if let Some(dec) = entity.strip_prefix('#') => {
                    dec.parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after_amp[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

fn xml_attr_val<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag[start..].find(quote) {
                return Some(&tag[start..start + end]);
            }
        }
    }
    None
}

fn parse_docx_xml(xml: &str) -> (String, usize) {
    let mut out = String::new();
    let mut pages = 1usize;
    let mut in_wt = false;
    let mut cursor = 0usize;
    let bytes = xml.as_bytes();

    while cursor < bytes.len() {
        if let Some(rel_lt) = xml[cursor..].find('<') {
            let lt = cursor + rel_lt;
            if in_wt && lt > cursor && out.len() < TEXT_ACCUM_BUDGET_BYTES {
                let decoded = decode_xml_entities(&xml[cursor..lt]);
                let rem = TEXT_ACCUM_BUDGET_BYTES.saturating_sub(out.len());
                out.push_str(slice_utf8_prefix(&decoded, rem));
            }
            let Some(rel_gt) = xml[lt + 1..].find('>') else {
                break;
            };
            let gt = lt + 1 + rel_gt;
            let tag = xml[lt + 1..gt].trim();
            let self_closing = tag.ends_with('/');
            let name = tag
                .trim_end_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or("");

            match name {
                "w:t" | "t" if !self_closing => in_wt = true,
                "/w:t" | "/t" => in_wt = false,
                "w:tab" => out.push('\t'),
                "w:br" | "w:cr" => {
                    if xml_attr_val(tag, "w:type") == Some("page") {
                        pages += 1;
                    }
                    out.push('\n');
                }
                "w:lastRenderedPageBreak" => {
                    pages += 1;
                }
                "/w:tc" => {
                    if !out.ends_with('\t') && !out.ends_with('\n') {
                        out.push('\t');
                    }
                }
                "/w:p" | "/w:tr" => {
                    while out.ends_with('\t') {
                        out.pop();
                    }
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
                _ => {}
            }
            cursor = gt + 1;
        } else {
            if in_wt {
                out.push_str(&decode_xml_entities(&xml[cursor..]));
            }
            break;
        }
    }

    (out.trim().to_string(), pages)
}

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut in_si = false;
    let mut in_t = false;
    let mut cur_item = String::new();
    let mut cursor = 0usize;

    while let Some(rel_lt) = xml[cursor..].find('<') {
        let lt = cursor + rel_lt;
        if in_si && in_t && lt > cursor {
            cur_item.push_str(&decode_xml_entities(&xml[cursor..lt]));
        }
        let Some(rel_gt) = xml[lt + 1..].find('>') else {
            break;
        };
        let gt = lt + 1 + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        let self_closing = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        match name {
            "si" if !self_closing => {
                in_si = true;
                cur_item.clear();
            }
            "/si" => {
                if in_si {
                    items.push(std::mem::take(&mut cur_item));
                }
                in_si = false;
                in_t = false;
            }
            "t" | "x:t" if in_si && !self_closing => in_t = true,
            "/t" | "/x:t" => in_t = false,
            _ => {}
        }
        cursor = gt + 1;
    }

    items
}

fn parse_xlsx_sheet_names(xml: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_lt) = xml[cursor..].find('<') {
        let lt = cursor + rel_lt;
        let Some(rel_gt) = xml[lt + 1..].find('>') else {
            break;
        };
        let gt = lt + 1 + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        if matches!(name, "sheet" | "x:sheet")
            && let Some(raw_label) = xml_attr_val(tag, "name")
        {
            names.push(decode_xml_entities(raw_label));
        }
        cursor = gt + 1;
    }
    names
}

fn parse_col_index(cell_ref: &str) -> Option<usize> {
    let letters: String = cell_ref
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return None;
    }
    let mut col = 0usize;
    for ch in letters.bytes() {
        let upper = ch.to_ascii_uppercase();
        if !upper.is_ascii_uppercase() {
            return None;
        }
        col = col
            .saturating_mul(26)
            .saturating_add((upper - b'A' + 1) as usize);
    }
    col.checked_sub(1)
}

fn slice_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn parse_xlsx_worksheet(xml: &str, shared: &[String], max_bytes: usize) -> String {
    let mut out = String::new();
    let mut in_row = false;
    let mut row_cells: Vec<String> = Vec::new();
    let mut row_bytes = 0usize;
    let mut cell_type = String::new();
    let mut cell_col: Option<usize> = None;
    let mut cell_val = String::new();
    let mut in_val = false;
    let mut cursor = 0usize;

    while let Some(rel_lt) = xml[cursor..].find('<') {
        if out.len() >= max_bytes {
            break;
        }
        let lt = cursor + rel_lt;
        if in_val && lt > cursor && cell_val.len() < max_bytes {
            let decoded = decode_xml_entities(&xml[cursor..lt]);
            let rem = max_bytes.saturating_sub(cell_val.len());
            cell_val.push_str(slice_utf8_prefix(&decoded, rem));
        }
        let Some(rel_gt) = xml[lt + 1..].find('>') else {
            break;
        };
        let gt = lt + 1 + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        let self_closing = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");

        match name {
            "row" | "x:row" if !self_closing => {
                in_row = true;
                row_cells.clear();
                row_bytes = 0;
            }
            "/row" | "/x:row" => {
                if in_row && row_cells.iter().any(|c| !c.is_empty()) {
                    out.push_str(&row_cells.join("\t"));
                    out.push('\n');
                }
                row_cells.clear();
                row_bytes = 0;
                in_row = false;
            }
            "c" | "x:c" if in_row => {
                cell_type = xml_attr_val(tag, "t").unwrap_or("").to_string();
                cell_col = xml_attr_val(tag, "r").and_then(parse_col_index);
                cell_val.clear();
                in_val = false;
                if self_closing {
                    let target_idx = cell_col.unwrap_or(row_cells.len()).min(256);
                    while row_cells.len() <= target_idx {
                        row_cells.push(String::new());
                    }
                }
            }
            "/c" | "/x:c" if in_row => {
                let budget_left = max_bytes.saturating_sub(out.len().saturating_add(row_bytes));
                if budget_left == 0 {
                    if row_cells.iter().any(|c| !c.is_empty()) {
                        out.push_str(&row_cells.join("\t"));
                        out.push('\n');
                    }
                    break;
                }
                let borrowed_shared: Option<&str> = if cell_type == "s" {
                    cell_val
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .and_then(|idx| shared.get(idx).map(String::as_str))
                } else {
                    None
                };
                let owned_val;
                let raw_cell: &str = if cell_type == "s" {
                    borrowed_shared.unwrap_or("")
                } else if cell_type == "b" {
                    if cell_val.trim() == "1" {
                        "TRUE"
                    } else {
                        "FALSE"
                    }
                } else {
                    owned_val = std::mem::take(&mut cell_val);
                    &owned_val
                };
                let clamped = slice_utf8_prefix(raw_cell, budget_left);
                let clean_cell = clamped.replace(['\t', '\r', '\n'], " ");
                let target_idx = cell_col.unwrap_or(row_cells.len()).min(256);
                while row_cells.len() < target_idx {
                    row_cells.push(String::new());
                    row_bytes = row_bytes.saturating_add(1);
                }
                row_bytes = row_bytes.saturating_add(clean_cell.len() + 1);
                if target_idx < row_cells.len() {
                    row_cells[target_idx] = clean_cell;
                } else {
                    row_cells.push(clean_cell);
                }
                in_val = false;
                if out.len().saturating_add(row_bytes) >= max_bytes {
                    out.push_str(&row_cells.join("\t"));
                    out.push('\n');
                    break;
                }
            }
            "v" | "x:v" | "t" | "x:t" if in_row && !self_closing => {
                in_val = true;
            }
            "/v" | "/x:v" | "/t" | "/x:t" => {
                in_val = false;
            }
            _ => {}
        }
        cursor = gt + 1;
    }

    out
}

fn parse_pptx_slide(xml: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut in_at = false;
    let mut cursor = 0usize;

    while let Some(rel_lt) = xml[cursor..].find('<') {
        if out.len() >= max_bytes {
            break;
        }
        let lt = cursor + rel_lt;
        if in_at && lt > cursor {
            let decoded = decode_xml_entities(&xml[cursor..lt]);
            let rem = max_bytes.saturating_sub(out.len());
            out.push_str(slice_utf8_prefix(&decoded, rem));
        }
        let Some(rel_gt) = xml[lt + 1..].find('>') else {
            break;
        };
        let gt = lt + 1 + rel_gt;
        let tag = xml[lt + 1..gt].trim();
        let self_closing = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        match name {
            "a:t" if !self_closing => in_at = true,
            "/a:t" => in_at = false,
            "a:br" => out.push('\n'),
            "/a:p" if !out.is_empty() && !out.ends_with('\n') => {
                out.push('\n');
            }
            _ => {}
        }
        cursor = gt + 1;
    }

    out
}

// ============================================================================
// Pure-Rust PDF Text Stream Extractor (Uncompressed + FlateDecode + Tj/TJ/CMap)
// ============================================================================

fn extract_pdf(filename: &str, bytes: &[u8]) -> Result<ExtractedDocument, ExtractError> {
    if !bytes.starts_with(b"%PDF-") {
        return Err(ExtractError::CorruptPdf(
            "missing %PDF- header signature".to_string(),
        ));
    }

    let page_count = count_pdf_pages(bytes).max(1);
    let streams = collect_pdf_decompressed_streams(bytes)?;

    let mut cmap: HashMap<u32, String> = HashMap::new();
    for s in &streams {
        if find_subslice(s, b"beginbfchar").is_some() || find_subslice(s, b"beginbfrange").is_some()
        {
            parse_pdf_tounicode_cmap(s, &mut cmap);
        }
    }

    let mut text = String::new();
    for s in &streams {
        if find_subslice(s, b"beginbfchar").is_some() || find_subslice(s, b"beginbfrange").is_some()
        {
            continue;
        }
        let remaining = TEXT_ACCUM_BUDGET_BYTES.saturating_sub(text.len());
        if remaining == 0 {
            break;
        }
        let chunk = extract_pdf_content_stream_text(s, &cmap, remaining);
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            let rem = TEXT_ACCUM_BUDGET_BYTES.saturating_sub(text.len());
            text.push_str(slice_utf8_prefix(trimmed, rem));
            if text.len() >= TEXT_ACCUM_BUDGET_BYTES {
                break;
            }
        }
    }

    #[cfg(target_os = "macos")]
    if !cfg!(test)
        && text.trim().is_empty()
        && let Some(fallback) = try_macos_mdimport_pdf_text(bytes)
    {
        text = fallback;
    }

    if text.trim().is_empty() {
        return Err(ExtractError::PdfNoTextLayer { page_count });
    }

    Ok(finalize_extracted(
        filename.to_string(),
        "pdf",
        text,
        Some(page_count),
    ))
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn count_pdf_pages(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&bytes[pos..], b"/Type") {
        let mut cur = pos + rel + 5;
        while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
            cur += 1;
        }
        if bytes[cur..].starts_with(b"/Page") {
            let next = bytes.get(cur + 5).copied().unwrap_or(b' ');
            // Match `/Page` but not `/Pages`
            if !next.is_ascii_alphabetic() {
                count += 1;
            }
        }
        pos = cur;
    }
    count
}

fn collect_pdf_decompressed_streams(bytes: &[u8]) -> Result<Vec<Vec<u8>>, ExtractError> {
    let mut out = Vec::new();
    let mut total_inflated = 0usize;
    let mut failed_inflates = 0usize;
    let mut cursor = 0usize;

    while let Some(rel) = find_subslice(&bytes[cursor..], b"stream") {
        let kw_pos = cursor + rel;
        // Must not be part of `endstream`
        if kw_pos >= 3 && &bytes[kw_pos - 3..kw_pos] == b"end" {
            cursor = kw_pos + 6;
            continue;
        }
        let prev_ok = kw_pos == 0 || !bytes[kw_pos - 1].is_ascii_alphabetic();
        let after_kw = kw_pos + 6;
        let data_start = if bytes.get(after_kw..after_kw + 2) == Some(b"\r\n") {
            Some(after_kw + 2)
        } else if bytes.get(after_kw) == Some(&b'\n') || bytes.get(after_kw) == Some(&b'\r') {
            Some(after_kw + 1)
        } else {
            None
        };
        let Some(mut start) = data_start.filter(|_| prev_ok) else {
            cursor = after_kw;
            continue;
        };
        if bytes.get(after_kw) == Some(&b'\r') && bytes.get(after_kw + 1) == Some(&b'\n') {
            start = after_kw + 2;
        }

        // Inspect preceding dictionary `<< ... >>`
        let dict_window_start = kw_pos.saturating_sub(512);
        let dict_slice = &bytes[dict_window_start..kw_pos];
        let dict_body = match find_last_subslice(dict_slice, b"<<") {
            Some(d_start) => &dict_slice[d_start..],
            None => dict_slice,
        };

        let Some(rel_end) = find_subslice(&bytes[start..], b"endstream") else {
            break;
        };
        let mut end = start + rel_end;
        if end >= start + 2 && &bytes[end - 2..end] == b"\r\n" {
            end -= 2;
        } else if end > start && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
            end -= 1;
        }
        cursor = start + rel_end + 9;

        // Skip binary image/xref/font streams
        if find_subslice(dict_body, b"/Image").is_some()
            || find_subslice(dict_body, b"/XRef").is_some()
            || find_subslice(dict_body, b"/Length1").is_some()
            || find_subslice(dict_body, b"/FontFile").is_some()
            || find_subslice(dict_body, b"/Metadata").is_some()
        {
            continue;
        }

        let raw_stream = &bytes[start..end];
        let is_flate = find_subslice(dict_body, b"/FlateDecode").is_some()
            || find_subslice(dict_body, b"/Fl").is_some();

        let remaining_budget = MAX_TOTAL_ARCHIVE_INFLATE_BYTES.saturating_sub(total_inflated);
        let cap = MAX_SINGLE_ENTRY_INFLATE_BYTES.min(remaining_budget);
        if cap == 0 {
            break;
        }

        if is_flate {
            let mut produced = 0usize;
            match inflate_zlib_accounting(raw_stream, cap, &mut produced) {
                Ok(decoded) => {
                    total_inflated = total_inflated.saturating_add(decoded.len());
                    out.push(decoded);
                }
                Err(err @ ExtractError::ZipBomb(_)) => return Err(err),
                Err(_) => {
                    // Charge bytes produced before failure against the archive inflate budget
                    total_inflated = total_inflated.saturating_add(produced.max(raw_stream.len()));
                    failed_inflates += 1;
                    if failed_inflates >= MAX_FAILED_PDF_INFLATES {
                        break;
                    }
                }
            }
        } else if find_subslice(dict_body, b"/Filter").is_none() {
            if raw_stream.len() > cap {
                return Err(ExtractError::ZipBomb(
                    "uncompressed PDF stream exceeds safety limit".to_string(),
                ));
            }
            total_inflated = total_inflated.saturating_add(raw_stream.len());
            out.push(raw_stream.to_vec());
        }
    }

    Ok(out)
}

fn find_last_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

fn parse_pdf_tounicode_cmap(data: &[u8], cmap: &mut HashMap<u32, String>) {
    let text = String::from_utf8_lossy(data);
    // Parse `beginbfchar ... endbfchar`
    let mut rest = text.as_ref();
    while let Some(pos) = rest.find("beginbfchar") {
        if cmap.len() >= MAX_CMAP_ENTRIES {
            break;
        }
        let after = &rest[pos + 11..];
        let Some(end) = after.find("endbfchar") else {
            break;
        };
        let block = &after[..end];
        let hex_tokens = collect_angle_hex_tokens(block);
        for pair in hex_tokens.as_chunks::<2>().0 {
            if cmap.len() >= MAX_CMAP_ENTRIES {
                break;
            }
            if let Ok(code) = u32::from_str_radix(&pair[0], 16)
                && let Some(target) = decode_utf16be_hex_str(&pair[1])
            {
                let capped: String = target.chars().take(MAX_CMAP_TARGET_CHARS).collect();
                cmap.insert(code, capped);
            }
        }
        rest = &after[end + 9..];
    }

    // Parse `beginbfrange ... endbfrange` (simple `<start> <end> <dstStart>` form)
    let mut rest = text.as_ref();
    while let Some(pos) = rest.find("beginbfrange") {
        if cmap.len() >= MAX_CMAP_ENTRIES {
            break;
        }
        let after = &rest[pos + 12..];
        let Some(end) = after.find("endbfrange") else {
            break;
        };
        let block = &after[..end];
        for line in block.lines() {
            if cmap.len() >= MAX_CMAP_ENTRIES {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.contains('[') {
                continue;
            }
            let toks = collect_angle_hex_tokens(trimmed);
            if toks.len() == 3
                && let (Ok(lo), Ok(hi), Ok(dst)) = (
                    u32::from_str_radix(&toks[0], 16),
                    u32::from_str_radix(&toks[1], 16),
                    u32::from_str_radix(&toks[2], 16),
                )
            {
                for offset in 0..=(hi.saturating_sub(lo)).min(512) {
                    if cmap.len() >= MAX_CMAP_ENTRIES {
                        break;
                    }
                    if let Some(ch) = char::from_u32(dst.saturating_add(offset)) {
                        cmap.insert(lo + offset, ch.to_string());
                    }
                }
            }
        }
        rest = &after[end + 10..];
    }
}

fn collect_angle_hex_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(lt) = rest.find('<') {
        let after = &rest[lt + 1..];
        let Some(gt) = after.find('>') else {
            break;
        };
        let hex: String = after[..gt]
            .chars()
            .filter(|c| c.is_ascii_hexdigit())
            .collect();
        if !hex.is_empty() {
            out.push(hex);
        }
        rest = &after[gt + 1..];
    }
    out
}

fn decode_utf16be_hex_str(hex: &str) -> Option<String> {
    let bytes = decode_hex_bytes(hex);
    if bytes.is_empty() {
        return None;
    }
    if bytes.len().is_multiple_of(2) {
        let units: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        if let Ok(s) = String::from_utf16(&units) {
            return Some(s);
        }
    }
    Some(bytes.into_iter().map(|b| b as char).collect())
}

fn decode_hex_bytes(hex: &str) -> Vec<u8> {
    let clean: Vec<u8> = hex.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    let mut out = Vec::with_capacity(clean.len().div_ceil(2));
    let mut i = 0usize;
    while i < clean.len() {
        let hi = hex_nibble(clean[i]);
        let lo = if i + 1 < clean.len() {
            hex_nibble(clean[i + 1])
        } else {
            0
        };
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

#[derive(Debug)]
enum PdfToken {
    Str(String),
    Num(f64),
    Array(Vec<PdfToken>),
    Op(String),
}

fn decode_pdf_bytes_to_string(
    raw: &[u8],
    cmap: &HashMap<u32, String>,
    is_hex: bool,
    budget: &mut usize,
) -> String {
    if *budget == 0 || raw.is_empty() {
        return String::new();
    }
    let finish = |mut s: String, rem: &mut usize| -> String {
        if s.len() > *rem {
            let cut = slice_utf8_prefix(&s, *rem).len();
            s.truncate(cut);
        }
        *rem = rem.saturating_sub(s.len());
        s
    };

    if raw.starts_with(&[0xFE, 0xFF]) && raw.len() >= 4 {
        let max_units = (*budget).saturating_add(4);
        let units: Vec<u16> = raw[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_units)
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        if let Ok(s) = String::from_utf16(&units) {
            return finish(s, budget);
        }
    }

    if !cmap.is_empty() {
        if is_hex && raw.len().is_multiple_of(2) && raw.len() >= 2 {
            let mut mapped = String::new();
            let mut all_hit = true;
            for pair in raw.as_chunks::<2>().0 {
                let code = u16::from_be_bytes(*pair) as u32;
                if let Some(ch) = cmap.get(&code) {
                    mapped.push_str(ch);
                    if mapped.len() >= *budget {
                        break;
                    }
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit && !mapped.is_empty() {
                return finish(mapped, budget);
            }
        }
        let mut single_mapped = String::new();
        let mut hits = 0usize;
        for &b in raw {
            if let Some(s) = cmap.get(&(b as u32)) {
                single_mapped.push_str(s);
                hits += 1;
            } else {
                single_mapped.push(b as char);
            }
            if single_mapped.len() >= *budget {
                break;
            }
        }
        if hits > 0 {
            return finish(single_mapped, budget);
        }
    }

    let capped_raw = &raw[..raw.len().min(*budget)];
    if let Ok(s) = std::str::from_utf8(capped_raw) {
        return finish(s.to_string(), budget);
    }
    let latin: String = capped_raw.iter().map(|&b| b as char).collect();
    finish(latin, budget)
}

fn parse_pdf_literal_string(
    data: &[u8],
    start: usize,
    cmap: &HashMap<u32, String>,
    budget: &mut usize,
) -> (String, usize) {
    let mut raw = Vec::new();
    let mut depth = 1usize;
    let mut i = start + 1;
    while i < data.len() && depth > 0 {
        match data[i] {
            b'(' => {
                depth += 1;
                raw.push(b'(');
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth > 0 {
                    raw.push(b')');
                }
                i += 1;
            }
            b'\\' => {
                i += 1;
                if i >= data.len() {
                    break;
                }
                match data[i] {
                    b'n' => {
                        raw.push(b'\n');
                        i += 1;
                    }
                    b'r' => {
                        raw.push(b'\r');
                        i += 1;
                    }
                    b't' => {
                        raw.push(b'\t');
                        i += 1;
                    }
                    b'b' => {
                        raw.push(0x08);
                        i += 1;
                    }
                    b'f' => {
                        raw.push(0x0C);
                        i += 1;
                    }
                    b'(' | b')' | b'\\' => {
                        raw.push(data[i]);
                        i += 1;
                    }
                    b'\r' => {
                        i += 1;
                        if data.get(i) == Some(&b'\n') {
                            i += 1;
                        }
                    }
                    b'\n' => {
                        i += 1;
                    }
                    b'0'..=b'7' => {
                        let mut oct = (data[i] - b'0') as u16;
                        i += 1;
                        for _ in 0..2 {
                            if let Some(&d @ b'0'..=b'7') = data.get(i) {
                                oct = oct * 8 + (d - b'0') as u16;
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        raw.push((oct & 0xFF) as u8);
                    }
                    other => {
                        raw.push(other);
                        i += 1;
                    }
                }
            }
            b => {
                raw.push(b);
                i += 1;
            }
        }
    }
    (decode_pdf_bytes_to_string(&raw, cmap, false, budget), i)
}

fn tokenize_pdf_stream(
    data: &[u8],
    cmap: &HashMap<u32, String>,
    max_bytes: usize,
) -> Vec<PdfToken> {
    let mut tokens = Vec::new();
    let mut array_stack: Option<Vec<PdfToken>> = None;
    let mut string_budget = max_bytes.saturating_add(4096);
    let mut i = 0usize;

    let push_tok = |tok: PdfToken, arr: &mut Option<Vec<PdfToken>>, out: &mut Vec<PdfToken>| {
        if let Some(a) = arr.as_mut() {
            a.push(tok);
        } else {
            out.push(tok);
        }
    };

    while i < data.len() {
        let b = data[i];
        if b.is_ascii_whitespace() || b == 0 {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            let (s, next) = parse_pdf_literal_string(data, i, cmap, &mut string_budget);
            push_tok(PdfToken::Str(s), &mut array_stack, &mut tokens);
            i = next;
            continue;
        }
        if b == b'<' {
            if data.get(i + 1) == Some(&b'<') {
                i += 2;
                continue;
            }
            let start_hex = i + 1;
            let mut end_hex = start_hex;
            while end_hex < data.len() && data[end_hex] != b'>' {
                end_hex += 1;
            }
            let hex_slice = &data[start_hex
                ..end_hex.min(start_hex.saturating_add(string_budget.saturating_mul(4).max(64)))];
            let hex_str = String::from_utf8_lossy(hex_slice);
            let raw = decode_hex_bytes(&hex_str);
            let s = decode_pdf_bytes_to_string(&raw, cmap, true, &mut string_budget);
            push_tok(PdfToken::Str(s), &mut array_stack, &mut tokens);
            i = (end_hex + 1).min(data.len());
            continue;
        }
        if b == b'>' && data.get(i + 1) == Some(&b'>') {
            i += 2;
            continue;
        }
        if b == b'[' {
            array_stack = Some(Vec::new());
            i += 1;
            continue;
        }
        if b == b']' {
            if let Some(arr) = array_stack.take() {
                tokens.push(PdfToken::Array(arr));
            }
            i += 1;
            continue;
        }
        if b == b'/' {
            i += 1;
            while i < data.len() && !is_pdf_delim(data[i]) {
                i += 1;
            }
            continue;
        }

        let start = i;
        while i < data.len() && !is_pdf_delim(data[i]) {
            i += 1;
        }
        if i == start {
            i += 1;
            continue;
        }
        let word = String::from_utf8_lossy(&data[start..i]);
        if let Ok(num) = word.parse::<f64>() {
            push_tok(PdfToken::Num(num), &mut array_stack, &mut tokens);
        } else {
            push_tok(
                PdfToken::Op(word.into_owned()),
                &mut array_stack,
                &mut tokens,
            );
            if string_budget == 0 && array_stack.is_none() {
                break;
            }
        }
    }

    tokens
}

#[inline]
fn is_pdf_delim(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            0 | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

fn extract_pdf_content_stream_text(
    data: &[u8],
    cmap: &HashMap<u32, String>,
    max_bytes: usize,
) -> String {
    let tokens = tokenize_pdf_stream(data, cmap, max_bytes);
    let mut out = String::new();
    let mut operands: Vec<PdfToken> = Vec::new();
    let mut last_tm_y: Option<f64> = None;

    let push_bounded = |dst: &mut String, piece: &str| {
        let rem = max_bytes.saturating_sub(dst.len());
        if rem > 0 {
            dst.push_str(slice_utf8_prefix(piece, rem));
        }
    };

    for tok in tokens {
        if out.len() >= max_bytes {
            break;
        }
        match tok {
            PdfToken::Op(op) => {
                match op.as_str() {
                    "BT" => {
                        last_tm_y = None;
                        if !out.is_empty() && !out.ends_with('\n') && !out.ends_with(' ') {
                            out.push('\n');
                        }
                    }
                    "Tj" => {
                        if let Some(PdfToken::Str(s)) = operands.pop() {
                            push_bounded(&mut out, &s);
                        }
                    }
                    "TJ" => {
                        if let Some(PdfToken::Array(items)) = operands.pop() {
                            for item in items {
                                if out.len() >= max_bytes {
                                    break;
                                }
                                match item {
                                    PdfToken::Str(s) => push_bounded(&mut out, &s),
                                    PdfToken::Num(kern)
                                        if kern < -120.0
                                            && !out.ends_with(' ')
                                            && !out.ends_with('\n') =>
                                    {
                                        out.push(' ');
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    "'" => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        if let Some(PdfToken::Str(s)) = operands.pop() {
                            push_bounded(&mut out, &s);
                        }
                    }
                    "\"" => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        if let Some(PdfToken::Str(s)) = operands.pop() {
                            push_bounded(&mut out, &s);
                        }
                    }
                    "T*" if !out.is_empty() && !out.ends_with('\n') => {
                        out.push('\n');
                    }
                    "Td" | "TD" => {
                        let ty = match operands.last() {
                            Some(PdfToken::Num(v)) => *v,
                            _ => 0.0,
                        };
                        if ty.abs() > 0.5 {
                            if !out.is_empty() && !out.ends_with('\n') {
                                out.push('\n');
                            }
                        } else if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') {
                            out.push(' ');
                        }
                    }
                    "Tm" => {
                        if operands.len() >= 6
                            && let PdfToken::Num(y) = operands[operands.len() - 1]
                        {
                            if let Some(prev_y) = last_tm_y {
                                if (y - prev_y).abs() > 1.5 {
                                    if !out.is_empty() && !out.ends_with('\n') {
                                        out.push('\n');
                                    }
                                } else if !out.is_empty()
                                    && !out.ends_with(' ')
                                    && !out.ends_with('\n')
                                {
                                    out.push(' ');
                                }
                            }
                            last_tm_y = Some(y);
                        }
                    }
                    _ => {}
                }
                operands.clear();
            }
            other => operands.push(other),
        }
    }

    out
}

#[cfg(target_os = "macos")]
fn run_command_with_timeout(
    program: &Path,
    args: &[&str],
    target_file: &Path,
    timeout: std::time::Duration,
) -> Option<String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::Instant;

    let mut child = Command::new(program)
        .args(args)
        .arg(target_file)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;

    let mut out_pipe = child.stdout.take()?;
    let mut err_pipe = child.stderr.take()?;
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut out_pipe).take(4 * 1024 * 1024).read_to_end(&mut buf);
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut err_pipe).take(4 * 1024 * 1024).read_to_end(&mut buf);
        buf
    });

    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }

    let stdout = out_reader.join().ok()?;
    let stderr = err_reader.join().ok()?;
    Some(format!(
        "{}\n{}",
        String::from_utf8_lossy(&stdout),
        String::from_utf8_lossy(&stderr)
    ))
}

#[cfg(target_os = "macos")]
fn parse_mdimport_text_content(combined: &str) -> Option<String> {
    let marker = "kMDItemTextContent = \"";
    let start = combined.find(marker)? + marker.len();
    let tail = &combined[start..];
    let end = tail.find("\";\n").or_else(|| tail.find("\";\r\n"))?;
    let unescaped = tail[..end]
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\\"", "\"")
        .replace("\\\\", "\\");
    let trimmed = unescaped.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(target_os = "macos")]
fn try_macos_mdimport_pdf_text(bytes: &[u8]) -> Option<String> {
    let bin = Path::new("/usr/bin/mdimport");
    if !bin.is_file() {
        return None;
    }
    let tmp_path = std::env::temp_dir().join(format!("mira-pdf-{}.pdf", uuid::Uuid::new_v4()));
    if std::fs::write(&tmp_path, bytes).is_err() {
        return None;
    }
    struct TempGuard(std::path::PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _guard = TempGuard(tmp_path.clone());

    let combined = run_command_with_timeout(
        bin,
        &["-t", "-d3"],
        &tmp_path,
        std::time::Duration::from_secs(5),
    )?;
    parse_mdimport_text_content(&combined)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_base64_test(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    /// Encode raw bytes into a valid RFC 1951 stored DEFLATE stream (`BTYPE=00`).
    fn deflate_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let chunks: Vec<&[u8]> = if raw.is_empty() {
            vec![&[][..]]
        } else {
            raw.chunks(65_535).collect()
        };
        for (idx, chunk) in chunks.iter().enumerate() {
            let is_final = idx + 1 == chunks.len();
            out.push(u8::from(is_final)); // BFINAL=0/1, BTYPE=00
            let len = chunk.len() as u16;
            let nlen = !len;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(chunk);
        }
        out
    }

    /// Wrap a raw DEFLATE stream in an RFC 1950 zlib container (`0x78 0x9C` + stream + Adler32).
    fn zlib_wrap_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x9C];
        out.extend_from_slice(&deflate_stored(raw));
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in raw {
            s1 = (s1 + b as u32) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        let adler = (s2 << 16) | s1;
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    /// Build a real synthetic ZIP archive in memory with mixed stored (0) and DEFLATE (8) entries.
    fn build_synthetic_zip(entries: &[(&str, u16, Vec<u8>, usize)]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut cd = Vec::new();

        for (name, method, payload, declared_uncomp_size) in entries {
            let lh_offset = buf.len() as u32;
            let name_bytes = name.as_bytes();
            let comp_len = payload.len() as u32;
            let uncomp_len = *declared_uncomp_size as u32;

            // Local file header
            buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            buf.extend_from_slice(&method.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
            buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
            buf.extend_from_slice(&0u32.to_le_bytes()); // crc32
            buf.extend_from_slice(&comp_len.to_le_bytes());
            buf.extend_from_slice(&uncomp_len.to_le_bytes());
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(payload);

            // Central directory header
            cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made by
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&comp_len.to_le_bytes());
            cd.extend_from_slice(&uncomp_len.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
            cd.extend_from_slice(&0u16.to_le_bytes()); // int attrs
            cd.extend_from_slice(&0u32.to_le_bytes()); // ext attrs
            cd.extend_from_slice(&lh_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }

        let cd_offset = buf.len() as u32;
        let cd_size = cd.len() as u32;
        buf.extend_from_slice(&cd);

        // End of Central Directory
        buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        buf.extend_from_slice(&cd_size.to_le_bytes());
        buf.extend_from_slice(&cd_offset.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf
    }

    #[test]
    fn inflate_handles_stored_fixed_and_dynamic_huffman_zlib_vectors() {
        // 1) Stored block (BTYPE=00)
        let raw = b"Hello pure-Rust stored DEFLATE!";
        let stored = deflate_stored(raw);
        assert_eq!(inflate_raw(&stored, 1024).unwrap(), raw);

        // 2) Fixed Huffman zlib vector (BTYPE=01)
        let fixed_zlib: Vec<u8> = vec![
            120, 218, 243, 205, 44, 74, 84, 40, 51, 208, 51, 213, 51, 80, 40, 40, 45, 74, 213, 13,
            42, 45, 46, 81, 72, 169, 204, 75, 204, 205, 76, 86, 240, 40, 77, 75, 203, 77, 204, 83,
            112, 113, 117, 243, 113, 12, 113, 85, 40, 73, 45, 46, 81, 84, 240, 29, 213, 51, 170,
            135, 76, 61, 161, 121, 153, 133, 165, 169, 33, 249, 217, 169, 121, 38, 70, 0, 58, 119,
            207, 179,
        ];
        let inflated_fixed = String::from_utf8(inflate_zlib(&fixed_zlib, 4096).unwrap()).unwrap();
        assert!(inflated_fixed.starts_with("Mira v0.5.0 pure-Rust dynamic Huffman DEFLATE test!"));
        assert!(inflated_fixed.ends_with("UniqueToken42"));

        // 3) Dynamic Huffman zlib vector (BTYPE=10) with UTF-8 Chinese + JSON back-references
        let dynamic_zlib: Vec<u8> = vec![
            120,
            218,
            157,
            212,
            189,
            106,
            194,
            80,
            24,
            198,
            241,
            91,
            57,
            156,
            89,
            66,
            158,
            19,
            243,
            161,
            247,
            224,
            228,
            88,
            58,
            20,
            155,
            225,
            136,
            109,
            74,
            204,
            38,
            130,
            93,
            116,
            179,
            110,
            133,
            226,
            34,
            116,
            112,
            104,
            197,
            209,
            11,
            106,
            98,
            189,
            11,
            147,
            82,
            48,
            47,
            188,
            203,
            121,
            167,
            192,
            33,
            249,
            13,
            135,
            231,
            159,
            153,
            126,
            201,
            179,
            113,
            58,
            42,
            116,
            95,
            233,
            129,
            205,
            31,
            116,
            71,
            105,
            91,
            164,
            79,
            211,
            250,
            224,
            110,
            66 + 100,
            237,
            99,
            253,
            244,
            235,
            179,
            194,
            22,
            147,
            180,
            121,
            105,
            88,
            191,
            108,
            179,
            103,
            229,
            247,
            213,
            101,
            245,
            86,
            126,
            111,
            126,
            15,
            187,
            243,
            225,
            253,
            231,
            180,
            174,
            182,
            95,
            229,
            246,
            88,
            126,
            126,
            84,
            251,
            93,
            181,
            120,
            173,
            214,
            251,
            243,
            102,
            217,
            120,
            211,
            81,
            150,
            55,
            223,
            250,
            158,
            63,
            239,
            168,
            127,
            20,
            28,
            10,
            119,
            20,
            158,
            9,
            111,
            170,
            225,
            84,
            227,
            174,
            26,
            175,
            133,
            6,
            28,
            26,
            184,
            163,
            129,
            23,
            183,
            212,
            46,
            167,
            118,
            221,
            213,
            176,
            125,
            171,
            33,
            135,
            134,
            238,
            104,
            68,
            110,
            53,
            226,
            212,
            200,
            93,
            141,
            219,
            183,
            26,
            115,
            104,
            236,
            142,
            38,
            228,
            86,
            19,
            78,
            77,
            4,
            179,
            34,
            99,
            237,
            113,
            106,
            79,
            160,
            210,
            181,
            130,
            45,
            11,
            130,
            180,
            64,
            6,
            11,
            62,
            46,
            73,
            93,
            116,
            179,
            96,
            251,
            130,
            32,
            48,
            144,
            217,
            130,
            77,
            12,
            130,
            198,
            64,
            151,
            11,
            182,
            50,
            8,
            50,
            3,
            25,
            47,
            216,
            208,
            32,
            40,
            13,
            116,
            191,
            96,
            91,
            131,
            32,
            54,
            67,
            127,
            183,
            108,
            110,
            16,
            244,
            102,
            254,
            54,
            124,
            63,
            191,
            2,
            78,
            93,
            201,
            41,
        ];
        assert_eq!((dynamic_zlib[2] >> 1) & 3, 2, "must exercise BTYPE=2");
        let inflated_dyn = String::from_utf8(inflate_zlib(&dynamic_zlib, 8192).unwrap()).unwrap();
        assert!(inflated_dyn.contains("量子计算与本地多模态推理"));
        assert!(inflated_dyn.contains("Section 17"));

        // Enforce strict inflate output cap
        assert!(matches!(
            inflate_zlib(&dynamic_zlib, 64),
            Err(ExtractError::ZipBomb(_))
        ));
    }

    #[test]
    fn plain_text_and_code_extract_and_truncate_at_2_mib() {
        let rust_src = b"pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let doc = extract_document("../src/math.rs", rust_src).unwrap();
        assert_eq!(doc.filename, "math.rs");
        assert_eq!(doc.format, "code");
        assert!(!doc.truncated);
        assert!(doc.text.contains("pub fn add"));
        assert_eq!(doc.page_or_sheet_count, None);

        // Exceed 2 MiB extracted text cap with multi-byte UTF-8 characters
        let huge = "测试多模态文档提取".repeat(120_000); // > 3.2 MiB UTF-8
        let doc_trunc = extract_document("notes.md", huge.as_bytes()).unwrap();
        assert_eq!(doc_trunc.format, "markdown");
        assert!(doc_trunc.truncated);
        assert!(doc_trunc.text.len() <= MAX_EXTRACTED_TEXT_BYTES);
        assert!(doc_trunc.text.contains("Document truncated at 2 MiB"));
    }

    #[test]
    fn synthetic_docx_xlsx_and_pptx_extract_cleanly() {
        // 1) Synthetic DOCX (DEFLATE-compressed word/document.xml)
        let docx_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>Quarterly &amp; Annual Review</w:t></w:r></w:p>
                <w:p><w:r><w:lastRenderedPageBreak/><w:t>Second page findings: 99.4% uptime</w:t></w:r></w:p>
              </w:body>
            </w:document>"#;
        let docx_bytes = build_synthetic_zip(&[(
            "word/document.xml",
            8,
            deflate_stored(docx_xml),
            docx_xml.len(),
        )]);
        let docx = extract_document("report.docx", &docx_bytes).unwrap();
        assert_eq!(docx.format, "docx");
        assert_eq!(docx.page_or_sheet_count, Some(2));
        assert!(docx.text.contains("Quarterly & Annual Review"));
        assert!(docx.text.contains("Second page findings: 99.4% uptime"));

        // 2) Synthetic XLSX (sharedStrings + 2 worksheets with sparse cells)
        let shared_xml =
            br#"<?xml version="1.0"?><sst><si><t>Model</t></si><si><t>Qwen4-35B</t></si></sst>"#;
        let wb_xml = br#"<?xml version="1.0"?><workbook><sheets><sheet name="Benchmarks" sheetId="1"/><sheet name="Costs" sheetId="2"/></sheets></workbook>"#;
        let sheet1_xml = br#"<?xml version="1.0"?><worksheet><sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>TPS</t></is></c></row>
            <row r="2"><c r="A2" t="s"><v>1</v></c><c r="C2"><v>84.5</v></c></row>
        </sheetData></worksheet>"#;
        let sheet2_xml = br#"<?xml version="1.0"?><worksheet><sheetData>
            <row r="1"><c r="A1" t="b"><v>1</v></c></row>
        </sheetData></worksheet>"#;
        let xlsx_bytes = build_synthetic_zip(&[
            (
                "xl/sharedStrings.xml",
                8,
                deflate_stored(shared_xml),
                shared_xml.len(),
            ),
            ("xl/workbook.xml", 0, wb_xml.to_vec(), wb_xml.len()),
            (
                "xl/worksheets/sheet1.xml",
                8,
                deflate_stored(sheet1_xml),
                sheet1_xml.len(),
            ),
            (
                "xl/worksheets/sheet2.xml",
                0,
                sheet2_xml.to_vec(),
                sheet2_xml.len(),
            ),
        ]);
        let xlsx = extract_document("metrics.xlsx", &xlsx_bytes).unwrap();
        assert_eq!(xlsx.format, "xlsx");
        assert_eq!(xlsx.page_or_sheet_count, Some(2));
        assert!(xlsx.text.contains("## Sheet: Benchmarks"));
        assert!(xlsx.text.contains("Model\t\tTPS"));
        assert!(xlsx.text.contains("Qwen4-35B\t\t84.5"));
        assert!(xlsx.text.contains("## Sheet: Costs\nTRUE"));

        // 3) Synthetic PPTX
        let slide1 = br#"<p:sld><a:p><a:r><a:t>Mira v0.5.0 Launch</a:t></a:r></a:p></p:sld>"#;
        let slide2 =
            br#"<p:sld><a:p><a:r><a:t>Zero-Trust Sandboxed Artifacts</a:t></a:r></a:p></p:sld>"#;
        let pptx_bytes = build_synthetic_zip(&[
            (
                "ppt/slides/slide1.xml",
                8,
                deflate_stored(slide1),
                slide1.len(),
            ),
            (
                "ppt/slides/slide2.xml",
                8,
                deflate_stored(slide2),
                slide2.len(),
            ),
        ]);
        let pptx = extract_document("deck.pptx", &pptx_bytes).unwrap();
        assert_eq!(pptx.format, "pptx");
        assert_eq!(pptx.page_or_sheet_count, Some(2));
        assert!(pptx.text.contains("--- Slide 1 ---\nMira v0.5.0 Launch"));
        assert!(
            pptx.text
                .contains("--- Slide 2 ---\nZero-Trust Sandboxed Artifacts")
        );
    }

    #[test]
    fn zip_bomb_entry_count_and_inflate_bounds_are_rejected() {
        // 1) > 100 entries must be rejected immediately
        let mut many_entries = Vec::new();
        for i in 0..101 {
            many_entries.push((format!("word/extra_{i}.xml"), 0u16, b"ok".to_vec(), 2usize));
        }
        let refs: Vec<(&str, u16, Vec<u8>, usize)> = many_entries
            .iter()
            .map(|(n, m, p, u)| (n.as_str(), *m, p.clone(), *u))
            .collect();
        let too_many_zip = build_synthetic_zip(&refs);
        assert!(matches!(
            extract_document("bomb.docx", &too_many_zip),
            Err(ExtractError::ZipBomb(_))
        ));

        // 2) Single entry claiming > 8 MiB uncompressed size must be rejected
        let declared_bomb = build_synthetic_zip(&[(
            "word/document.xml",
            8,
            deflate_stored(b"<w:t>tiny</w:t>"),
            MAX_SINGLE_ENTRY_INFLATE_BYTES + 1,
        )]);
        assert!(matches!(
            extract_document("bomb2.docx", &declared_bomb),
            Err(ExtractError::ZipBomb(_))
        ));

        // 3) Lying central directory (declares 16 bytes, actually inflates > 8 MiB) must be stopped during inflate
        let actual_huge = vec![b'A'; MAX_SINGLE_ENTRY_INFLATE_BYTES + 128];
        let lying_bomb =
            build_synthetic_zip(&[("word/document.xml", 8, deflate_stored(&actual_huge), 16)]);
        assert!(matches!(
            extract_document("lying_bomb.docx", &lying_bomb),
            Err(ExtractError::ZipBomb(_))
        ));

        // 4) Upload payload > 20 MiB rejected upfront
        let oversized = vec![b'x'; MAX_UPLOAD_BYTES + 1];
        assert!(matches!(
            extract_document("huge.txt", &oversized),
            Err(ExtractError::PayloadTooLarge { .. })
        ));

        // 5) Base64 decoder enforces max_bytes without over-allocating
        let b64 = encode_base64_test(&[b'Z'; 1024]);
        assert!(matches!(
            decode_base64_bounded(&b64, 512),
            Err(ExtractError::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn synthetic_pdf_extracts_flate_and_raw_streams_and_flags_scanned_pdfs() {
        let stream1 = b"BT /F1 12 Tf 72 720 Td (Architecture \\(v0.5.0\\)) Tj ET";
        let stream2_raw =
            b"BT /F1 11 Tf 72 700 Td [(Pure-Rust) -220 (PDF) -180 <45787472616374>] TJ ET";
        let stream2_flate = zlib_wrap_stored(stream2_raw);

        let mut pdf = Vec::new();
        pdf.extend_from_slice(
            b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
              2 0 obj << /Type /Pages /Count 2 >> endobj\n\
              3 0 obj << /Type /Page /Contents 5 0 R >> endobj\n\
              4 0 obj << /Type /Page /Contents 6 0 R >> endobj\n\
              5 0 obj << /Length ",
        );
        pdf.extend_from_slice(stream1.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(stream1);
        pdf.extend_from_slice(b"\nendstream\nendobj\n6 0 obj << /Filter /FlateDecode /Length ");
        pdf.extend_from_slice(stream2_flate.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&stream2_flate);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let extracted = extract_document("spec.pdf", &pdf).unwrap();
        assert_eq!(extracted.format, "pdf");
        assert_eq!(extracted.page_or_sheet_count, Some(2));
        assert!(extracted.text.contains("Architecture (v0.5.0)"));
        assert!(extracted.text.contains("Pure-Rust PDF Extract"));

        // Scanned image-only PDF (contains /Subtype /Image stream and zero text streams)
        let scanned_pdf = b"%PDF-1.4\n\
            1 0 obj << /Type /Page >> endobj\n\
            2 0 obj << /Subtype /Image /Width 800 /Height 600 /Length 4 >>\nstream\n\x00\x01\x02\x03\nendstream\nendobj\n%%EOF";
        let err = extract_document("scan.pdf", scanned_pdf).unwrap_err();
        assert_eq!(err, ExtractError::PdfNoTextLayer { page_count: 1 });
        assert!(err.to_string().contains("VLM"));
    }

    #[test]
    fn xlsx_shared_strings_amplification_bomb_is_bounded_at_2_mib() {
        // 1 MiB shared string referenced 20,000 times (~20 GiB logical expansion!)
        let giant_str = "A".repeat(1024 * 1024);
        let shared_xml = format!(r#"<?xml version="1.0"?><sst><si><t>{giant_str}</t></si></sst>"#);
        let mut sheet_xml = String::from(r#"<?xml version="1.0"?><worksheet><sheetData>"#);
        for r in 1..=20_000 {
            sheet_xml.push_str(&format!(
                r#"<row r="{r}"><c r="A{r}" t="s"><v>0</v></c></row>"#
            ));
        }
        sheet_xml.push_str("</sheetData></worksheet>");

        let xlsx_bytes = build_synthetic_zip(&[
            (
                "xl/sharedStrings.xml",
                8,
                deflate_stored(shared_xml.as_bytes()),
                shared_xml.len(),
            ),
            (
                "xl/worksheets/sheet1.xml",
                8,
                deflate_stored(sheet_xml.as_bytes()),
                sheet_xml.len(),
            ),
        ]);

        let doc = extract_document("amp_bomb.xlsx", &xlsx_bytes).unwrap();
        assert_eq!(doc.format, "xlsx");
        assert!(doc.truncated);
        assert!(doc.text.len() <= MAX_EXTRACTED_TEXT_BYTES);
    }

    #[test]
    fn pdf_tounicode_cmap_amplification_bomb_is_bounded() {
        // CMap mapping single byte <01> to 4,096 UTF-16BE 'X' chars (must cap target at 32 chars)
        // plus content stream repeating <01> 120,000 times (~480 MiB uncapped, >3.8 MiB even at 32x)
        let huge_utf16_hex = "0058".repeat(4096);
        let cmap_stream = format!(
            "/CIDInit /ProcSet findresource begin\n1 beginbfchar\n<01> <{huge_utf16_hex}>\nendbfchar\nend"
        );
        let repeated_hex = "01".repeat(120_000);
        let content_stream = format!("BT /F1 12 Tf <{repeated_hex}> Tj ET");

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n");
        pdf.extend_from_slice(
            format!("2 0 obj << /Length {} >>\nstream\n", cmap_stream.len()).as_bytes(),
        );
        pdf.extend_from_slice(cmap_stream.as_bytes());
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(
            format!("3 0 obj << /Length {} >>\nstream\n", content_stream.len()).as_bytes(),
        );
        pdf.extend_from_slice(content_stream.as_bytes());
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");

        let doc = extract_document("cmap_bomb.pdf", &pdf).unwrap();
        assert_eq!(doc.format, "pdf");
        assert!(doc.truncated);
        assert!(doc.text.len() <= MAX_EXTRACTED_TEXT_BYTES);
        assert!(doc.text.starts_with(&"X".repeat(32)));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_mdimport_parser_and_command_timeout_work() {
        let sample = "Attributes: {\n    kMDItemTextContent = \"Hello\\nSpotlight PDF\";\n}\n";
        assert_eq!(
            parse_mdimport_text_content(sample).as_deref(),
            Some("Hello\nSpotlight PDF")
        );
        // Verify timeout kills hung child cleanly without blocking forever
        let started = std::time::Instant::now();
        let res = run_command_with_timeout(
            Path::new("/bin/sleep"),
            &[],
            Path::new("5"),
            std::time::Duration::from_millis(60),
        );
        assert!(res.is_none());
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }
}
