import { escapeHtml, escapeAttr } from "./state.js";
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
        `<div class="md-code-wrap"><div class="md-code-head"><span>${escapeHtml(cleanLang)}</span><button type="button" class="md-code-copy" data-copy-code="${escapeAttr(body)}">${copyLbl}</button></div><pre><code>${body}</code></pre></div>`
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
