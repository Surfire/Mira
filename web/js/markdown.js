import { escapeHtml } from "./state.js";
import { t } from "./i18n.js";

const FENCE_OPEN_RE = /^ {0,3}(`{3,}|~{3,})([^\n]*)$/;
const UL_ITEM_RE = /^ {0,3}[-*+]\s+/;
const OL_ITEM_RE = /^ {0,3}\d+\.\s+/;
const INDENTED_CONT_RE = /^(?: {2,}|\t)\S/;

function matchFenceOpen(line) {
  const m = FENCE_OPEN_RE.exec(line);
  if (!m) return null;
  const marker = m[1];
  const info = m[2] || "";
  // CommonMark: backtick fence info string cannot contain backticks
  if (marker[0] === "`" && info.includes("`")) return null;
  return {
    char: marker[0],
    len: marker.length,
    lang: info.trim().split(/\s+/)[0] || "",
  };
}

function isFenceClose(line, fenceChar, fenceLen) {
  let i = 0;
  while (i < line.length && i < 3 && line[i] === " ") i += 1;
  let count = 0;
  while (i < line.length && line[i] === fenceChar) {
    count += 1;
    i += 1;
  }
  if (count < fenceLen) return false;
  while (i < line.length) {
    if (line[i] !== " " && line[i] !== "\t") return false;
    i += 1;
  }
  return true;
}

function splitLinesWithRawOffsets(rawText) {
  const lines = [];
  let lineStart = 0;
  const n = rawText.length;
  for (let i = 0; i < n; i++) {
    const ch = rawText[i];
    if (ch === "\r") {
      lines.push({ text: rawText.slice(lineStart, i), rawStart: lineStart });
      if (i + 1 < n && rawText[i + 1] === "\n") i += 1;
      lineStart = i + 1;
    } else if (ch === "\n") {
      lines.push({ text: rawText.slice(lineStart, i), rawStart: lineStart });
      lineStart = i + 1;
    }
  }
  lines.push({ text: rawText.slice(lineStart), rawStart: lineStart });
  return lines;
}

function renderInline(rawEscaped) {
  const inlineCodes = [];
  let s = rawEscaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `\u0000IC${idx}\u0000`;
  });
  s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^\*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  s = s.replace(/\u0000IC(\d+)\u0000/g, (_, i) => inlineCodes[Number(i)] || "");
  return s;
}

function renderTable(lines) {
  if (lines.length < 2) return null;
  const parseCells = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());
  const sepCells = parseCells(lines[1]);
  if (!sepCells.length || !sepCells.every((c) => /^:?-{3,}:?$/.test(c))) return null;
  const headers = parseCells(lines[0]);
  const bodyRows = lines.slice(2).map(parseCells);
  const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${bodyRows
    .map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join("")}</tr>`)
    .join("")}</tbody>`;
  return `<div class="table-wrap"><table>${thead}${tbody}</table></div>`;
}

function renderFencedCodeHtml(lang, bodyLines) {
  const cleanLang = (lang || "code").toLowerCase().replace(/[^a-z0-9_+#.-]/g, "") || "code";
  const body = escapeHtml(bodyLines.join("\n"));
  const copyLbl = escapeHtml(t("chat.copy_code", "复制"));
  return `<div class="md-code-wrap md-code-block"><div class="md-code-head"><span>${escapeHtml(cleanLang)}</span><button type="button" class="md-code-copy" data-copy-code>${copyLbl}</button></div><pre><code>${body}</code></pre></div>`;
}

/**
 * Zero-dependency safe Markdown renderer:
 * 1. Parses fenced code blocks (` ``` ` / `~~~`, up to 3 leading spaces) using the same
 *    fence grammar as `splitMarkdownBlocks`, escaping all HTML entities (XSS-safe).
 * 2. Renders headings, tight & loose lists, blockquotes, GFM tables, inline code, bold, italic.
 */
export function renderMarkdown(rawText) {
  const src = String(rawText ?? "").replace(/\r\n?/g, "\n");
  if (!src) return "";

  const rawLines = src.split("\n");
  const codeBlocks = [];
  const escapedLines = [];

  for (let i = 0; i < rawLines.length; i++) {
    const open = matchFenceOpen(rawLines[i]);
    if (open) {
      const bodyLines = [];
      i += 1;
      while (i < rawLines.length && !isFenceClose(rawLines[i], open.char, open.len)) {
        bodyLines.push(rawLines[i]);
        i += 1;
      }
      const idx = codeBlocks.length;
      codeBlocks.push(renderFencedCodeHtml(open.lang, bodyLines));
      escapedLines.push(`\u0000CB${idx}\u0000`);
    } else {
      escapedLines.push(escapeHtml(rawLines[i]));
    }
  }

  const lines = escapedLines;
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    const cbMatch = trimmed.match(/^\u0000CB(\d+)\u0000$/);
    if (cbMatch) {
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      i += 1;
      continue;
    }

    if (/^---+$/.test(trimmed)) {
      out.push("<hr />");
      i += 1;
      continue;
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${renderInline(hMatch[2])}</h${lvl}>`);
      i += 1;
      continue;
    }

    if (trimmed.startsWith("&gt;")) {
      const bq = [];
      while (i < lines.length && lines[i].trim().startsWith("&gt;")) {
        bq.push(renderInline(lines[i].trim().replace(/^&gt;\s?/, "")));
        i += 1;
      }
      out.push(`<blockquote>${bq.join("<br />")}</blockquote>`);
      continue;
    }

    if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
      const tLines = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        tLines.push(lines[i]);
        i += 1;
      }
      const tbl = renderTable(tLines);
      if (tbl) {
        out.push(tbl);
        continue;
      }
      out.push(`<p>${tLines.map(renderInline).join("<br />")}</p>`);
      continue;
    }

    if (UL_ITEM_RE.test(line) || OL_ITEM_RE.test(line)) {
      const isOl = OL_ITEM_RE.test(line);
      const itemRe = isOl ? OL_ITEM_RE : UL_ITEM_RE;
      const tag = isOl ? "ol" : "ul";
      const items = [];
      while (i < lines.length) {
        if (itemRe.test(lines[i])) {
          const itemParts = [renderInline(lines[i].replace(itemRe, "").trim())];
          i += 1;
          // Collect indented continuation lines (including across blank lines for loose lists)
          while (i < lines.length) {
            if (!lines[i].trim()) {
              let j = i;
              while (j < lines.length && !lines[j].trim()) j += 1;
              if (j < lines.length && INDENTED_CONT_RE.test(lines[j])) {
                i = j;
                itemParts.push(renderInline(lines[i].trim()));
                i += 1;
                continue;
              }
              break;
            }
            if (INDENTED_CONT_RE.test(lines[i]) && !itemRe.test(lines[i])) {
              itemParts.push(renderInline(lines[i].trim()));
              i += 1;
              continue;
            }
            break;
          }
          items.push(`<li>${itemParts.join("<br />")}</li>`);
          // Allow blank line(s) between items in a loose list of the same kind
          let nextNonBlank = i;
          while (nextNonBlank < lines.length && !lines[nextNonBlank].trim()) nextNonBlank += 1;
          if (nextNonBlank > i && nextNonBlank < lines.length && itemRe.test(lines[nextNonBlank])) {
            i = nextNonBlank;
            continue;
          }
          if (i < lines.length && itemRe.test(lines[i])) continue;
          break;
        }
        break;
      }
      out.push(`<${tag}>${items.join("")}</${tag}>`);
      continue;
    }

    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\u0000CB\d+\u0000$/.test(lines[i].trim()) &&
      !/^(#{1,4}\s+|&gt;|---+$)/.test(lines[i].trim()) &&
      !UL_ITEM_RE.test(lines[i]) &&
      !OL_ITEM_RE.test(lines[i])
    ) {
      para.push(renderInline(lines[i]));
      i += 1;
    }
    out.push(`<p>${para.join("<br />")}</p>`);
  }

  return out.join("");
}

function splitMarkdownBlocksWithOffset(rawText) {
  const src = String(rawText ?? "");
  if (!src) {
    return { rawText: "", stableBlocks: [], tail: "", tailStartRawOffset: 0 };
  }

  const lines = splitLinesWithRawOffsets(src);
  const stableBlocks = [];
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;
  let inList = false;
  let listType = "";
  let blockStart = 0;

  for (let i = 0; i < lines.length; i++) {
    const isLastLine = i === lines.length - 1;
    const line = lines[i].text;
    const trimmed = line.trim();

    if (inFence) {
      if (isFenceClose(line, fenceChar, fenceLen) && i > blockStart && !isLastLine) {
        stableBlocks.push(
          lines
            .slice(blockStart, i + 1)
            .map((l) => l.text)
            .join("\n")
        );
        inFence = false;
        fenceChar = "";
        fenceLen = 0;
        inList = false;
        listType = "";
        blockStart = i + 1;
      }
      continue;
    }

    const fenceOpen = !isLastLine ? matchFenceOpen(line) : null;
    if (fenceOpen) {
      if (i > blockStart) {
        const prev = lines
          .slice(blockStart, i)
          .map((l) => l.text)
          .join("\n");
        if (prev.trim()) stableBlocks.push(prev);
      }
      blockStart = i;
      inFence = true;
      fenceChar = fenceOpen.char;
      fenceLen = fenceOpen.len;
      inList = false;
      listType = "";
      continue;
    }

    if (!inList && i === blockStart) {
      if (UL_ITEM_RE.test(line)) {
        inList = true;
        listType = "ul";
      } else if (OL_ITEM_RE.test(line)) {
        inList = true;
        listType = "ol";
      }
    }

    if (!trimmed) {
      if (inList) {
        let j = i + 1;
        while (j < lines.length && !lines[j].text.trim()) j += 1;
        if (j >= lines.length - 1) {
          // Wait until the first non-blank line after the gap has a terminating newline
          // so partial markers ("-", "1.", "  ") never prematurely split loose lists.
          break;
        }
        const nextLine = lines[j].text;
        const sameListMarker = listType === "ol" ? OL_ITEM_RE.test(nextLine) : UL_ITEM_RE.test(nextLine);
        const isIndentedCont = !matchFenceOpen(nextLine) && INDENTED_CONT_RE.test(nextLine);
        if (sameListMarker || isIndentedCont) {
          continue;
        }
        // Confirmed non-list block follows: seal the completed list cleanly
        if (i > blockStart) {
          const prev = lines
            .slice(blockStart, i)
            .map((l) => l.text)
            .join("\n");
          if (prev.trim()) stableBlocks.push(prev);
        }
        inList = false;
        listType = "";
        blockStart = i + 1;
      } else if (!isLastLine) {
        if (i > blockStart) {
          const prev = lines
            .slice(blockStart, i)
            .map((l) => l.text)
            .join("\n");
          if (prev.trim()) stableBlocks.push(prev);
        }
        blockStart = i + 1;
      }
    }
  }

  const tail = lines
    .slice(blockStart)
    .map((l) => l.text)
    .join("\n");
  const tailStartRawOffset = blockStart < lines.length ? lines[blockStart].rawStart : src.length;
  return { rawText: src, stableBlocks, tail, tailStartRawOffset };
}

/**
 * Split streaming Markdown into sealed prefix blocks (closed paragraphs / lists / tables / fenced code blocks)
 * plus the active unclosed tail block, so streaming only re-parses and mutates the tail.
 */
export function splitMarkdownBlocks(rawText) {
  const { stableBlocks, tail } = splitMarkdownBlocksWithOffset(rawText);
  return { stableBlocks, tail };
}

/**
 * Append-only incremental tail splitter:
 * When `fullText` strictly extends `prevState.rawText` without splitting a `\r\n` boundary,
 * only the unstable tail slice is re-scanned. Falls back cleanly to a full split on any
 * non-append edit or CRLF boundary split, guaranteeing 100% parity with `splitMarkdownBlocks`.
 */
export function splitMarkdownIncremental(prevState, fullText) {
  const nextRaw = String(fullText ?? "");
  if (
    prevState &&
    typeof prevState.rawText === "string" &&
    typeof prevState.tailStartRawOffset === "number" &&
    prevState.tailStartRawOffset >= 0 &&
    prevState.tailStartRawOffset <= prevState.rawText.length &&
    !prevState.rawText.endsWith("\r") &&
    nextRaw.startsWith(prevState.rawText)
  ) {
    if (nextRaw.length === prevState.rawText.length) {
      return prevState;
    }
    const tailSlice = nextRaw.slice(prevState.tailStartRawOffset);
    const delta = splitMarkdownBlocksWithOffset(tailSlice);
    return {
      rawText: nextRaw,
      stableBlocks: delta.stableBlocks.length
        ? prevState.stableBlocks.concat(delta.stableBlocks)
        : prevState.stableBlocks,
      tail: delta.tail,
      tailStartRawOffset: prevState.tailStartRawOffset + delta.tailStartRawOffset,
    };
  }
  return splitMarkdownBlocksWithOffset(nextRaw);
}

/**
 * Incremental DOM renderer for streaming Markdown:
 * - Frozen completed blocks are appended once into `.md-stream-stable` and never rebuilt,
 *   preserving user text selection and one-click code copy during generation.
 * - Uses `splitMarkdownIncremental` so long streams stay O(tail) per flush.
 * - Only the active trailing block in `.md-stream-tail` is re-rendered per flush.
 */
export function createMarkdownStreamRenderer(container) {
  let stableWrap = null;
  let tailWrap = null;
  let renderedStableCount = 0;
  let lastStableBlocks = [];
  let lastTail = null;
  let splitState = null;

  const ensureContainers = () => {
    if (!stableWrap || !tailWrap || !container.contains(stableWrap) || !container.contains(tailWrap)) {
      container.innerHTML = "";
      stableWrap = document.createElement("div");
      stableWrap.className = "md-stream-stable";
      tailWrap = document.createElement("div");
      tailWrap.className = "md-stream-tail";
      container.appendChild(stableWrap);
      container.appendChild(tailWrap);
      renderedStableCount = 0;
      lastStableBlocks = [];
      lastTail = null;
      splitState = null;
    }
  };

  return {
    update(rawText) {
      ensureContainers();
      splitState = splitMarkdownIncremental(splitState, rawText);
      const { stableBlocks, tail } = splitState;

      let prefixValid = renderedStableCount <= stableBlocks.length;
      if (prefixValid) {
        for (let i = 0; i < renderedStableCount; i++) {
          if (lastStableBlocks[i] !== stableBlocks[i]) {
            prefixValid = false;
            break;
          }
        }
      }
      if (!prefixValid) {
        stableWrap.innerHTML = "";
        renderedStableCount = 0;
        lastStableBlocks = [];
      }

      for (let i = renderedStableCount; i < stableBlocks.length; i++) {
        const html = renderMarkdown(stableBlocks[i]);
        if (html) stableWrap.insertAdjacentHTML("beforeend", html);
      }
      renderedStableCount = stableBlocks.length;
      lastStableBlocks = stableBlocks;

      if (tail !== lastTail) {
        tailWrap.innerHTML = tail ? renderMarkdown(tail) : "";
        lastTail = tail;
      }
    },
    finalize(rawText) {
      this.update(rawText);
    },
  };
}
