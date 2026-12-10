import { escapeHtml } from "./state.js";
import { t } from "./i18n.js";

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

/**
 * Zero-dependency safe Markdown renderer:
 * 1. Escapes all HTML entities first (XSS-safe).
 * 2. Renders fenced code blocks with language badge + one-click Copy button.
 * 3. Renders headings, lists, blockquotes, GFM tables, inline code, bold, italic.
 */
export function renderMarkdown(rawText) {
  const src = String(rawText ?? "");
  if (!src) return "";

  const codeBlocks = [];
  const escaped = escapeHtml(src).replace(
    /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g,
    (_, lang, code) => {
      const idx = codeBlocks.length;
      const cleanLang = (lang || "code").toLowerCase();
      const body = code.replace(/\n$/, "");
      const copyLbl = escapeHtml(t("chat.copy_code", "复制"));
      codeBlocks.push(
        `<div class="md-code-wrap md-code-block"><div class="md-code-head"><span>${escapeHtml(cleanLang)}</span><button type="button" class="md-code-copy" data-copy-code>${copyLbl}</button></div><pre><code>${body}</code></pre></div>`
      );
      return `\n\u0000CB${idx}\u0000\n`;
    }
  );

  const lines = escaped.split("\n");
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

    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInline(lines[i].trim().replace(/^[-*+]\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^\u0000CB\d+\u0000$/.test(lines[i].trim()) &&
      !/^(#{1,4}\s+|[-*+]\s+|\d+\.\s+|&gt;|---+$)/.test(lines[i].trim())
    ) {
      para.push(renderInline(lines[i]));
      i += 1;
    }
    out.push(`<p>${para.join("<br />")}</p>`);
  }

  return out.join("");
}

/**
 * Split streaming Markdown into sealed prefix blocks (closed paragraphs / fenced code blocks)
 * plus the active unclosed tail block, so streaming only re-parses and mutates the tail.
 */
export function splitMarkdownBlocks(rawText) {
  const src = String(rawText ?? "").replace(/\r\n?/g, "\n");
  if (!src) return { stableBlocks: [], tail: "" };

  const lines = src.split("\n");
  const stableBlocks = [];
  let inFence = false;
  let blockStart = 0;

  for (let i = 0; i < lines.length; i++) {
    const isLastLine = i === lines.length - 1;
    const trimmed = lines[i].trim();

    if (!inFence) {
      if (/^```[a-zA-Z0-9_+-]*$/.test(trimmed)) {
        if (i > blockStart) {
          const prev = lines.slice(blockStart, i).join("\n");
          if (prev.trim()) stableBlocks.push(prev);
        }
        blockStart = i;
        inFence = true;
      } else if (!trimmed && !isLastLine) {
        if (i > blockStart) {
          const prev = lines.slice(blockStart, i).join("\n");
          if (prev.trim()) stableBlocks.push(prev);
        }
        blockStart = i + 1;
      }
    } else if (trimmed === "```" && i > blockStart && !isLastLine) {
      stableBlocks.push(lines.slice(blockStart, i + 1).join("\n"));
      inFence = false;
      blockStart = i + 1;
    }
  }

  const tail = lines.slice(blockStart).join("\n");
  return { stableBlocks, tail };
}

/**
 * Incremental DOM renderer for streaming Markdown:
 * - Frozen completed blocks are appended once into `.md-stream-stable` and never rebuilt,
 *   preserving user text selection and one-click code copy during generation.
 * - Only the active trailing block in `.md-stream-tail` is re-rendered per flush.
 */
export function createMarkdownStreamRenderer(container) {
  let stableWrap = null;
  let tailWrap = null;
  let renderedStableCount = 0;
  let lastStableBlocks = [];
  let lastTail = null;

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
    }
  };

  return {
    update(rawText) {
      ensureContainers();
      const { stableBlocks, tail } = splitMarkdownBlocks(rawText);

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
