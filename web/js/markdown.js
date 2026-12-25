import { escapeHtml, escapeAttr } from "./state.js";
import { t } from "./i18n.js";

const FENCE_OPEN_RE = /^ {0,3}(`{3,}|~{3,})([^\n]*)$/;
const UL_ITEM_RE = /^ {0,3}[-*+]\s+/;
const OL_ITEM_RE = /^ {0,3}\d+\.\s+/;
const INDENTED_CONT_RE = /^(?: {2,}|\t)\S/;

const MD_IMAGE_RE = /!\[([^\[\]\n]*)\]\(([^()\s]+(?:\([^()\s]*\)[^()\s]*)*)\)/g;
const MD_LINK_RE = /\[([^\[\]\n]+)\]\(([^()\s]+(?:\([^()\s]*\)[^()\s]*)*)\)/g;

const CODE_TOKEN_RE =
  /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|<!--[\s\S]*?-->|"""[\s\S]*?"""|'''[\s\S]*?'''|`(?:\\[\s\S]|[^`\\])*`|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|#[!?]\[[^\]]*\]|@[A-Za-z_]\w*|<\/?[A-Za-z][A-Za-z0-9:-]*|\b(?:const|let|var|function|async|await|return|if|else|for|while|do|match|switch|case|default|break|continue|fn|pub|mod|use|struct|enum|impl|trait|type|where|mut|ref|self|Self|super|crate|move|loop|in|as|def|class|import|from|try|except|catch|finally|throw|raise|with|yield|lambda|pass|del|global|nonlocal|package|interface|extends|implements|new|this|typeof|instanceof|void|delete|export|static|readonly|private|protected|public|override|guard|defer|fallthrough|actor|init|deinit|protocol|extension|func|go|chan|select|range|map|true|false|null|None|True|False|undefined|nil|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|JOIN|LEFT|RIGHT|INNER|ON|GROUP|ORDER|BY|LIMIT|CREATE|TABLE|ALTER|DROP|AND|OR|NOT|NULL|AS)\b|\b[A-Z][A-Za-z0-9_]*\b|\b(?:0x[0-9a-fA-F_]+|0b[01_]+|\d[\d_]*(?:\.[\d_]+)?(?:e[+-]?\d+)?)\b)/g;

const HASH_COMMENT_LANGS = new Set([
  "py",
  "python",
  "sh",
  "bash",
  "zsh",
  "shell",
  "yaml",
  "yml",
  "toml",
  "ini",
  "conf",
  "rb",
  "ruby",
  "r",
  "dockerfile",
  "makefile",
]);

function unescapeHtmlEntities(str) {
  return String(str ?? "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, "&");
}

/**
 * Strictly allow ONLY `http://`, `https://`, and `mailto:` URLs for Markdown links.
 * Rejects `javascript:`, `data:`, `vbscript:`, `file:`, `blob:`, control chars, and relative paths.
 */
export function sanitizeMarkdownLinkUrl(rawEscapedUrl) {
  const clean = unescapeHtmlEntities(rawEscapedUrl).trim();
  if (!clean || /[\u0000-\u0020\u007f]/.test(clean)) return "";
  try {
    const parsed = new URL(clean);
    if (
      parsed.protocol === "http:" ||
      parsed.protocol === "https:" ||
      parsed.protocol === "mailto:"
    ) {
      return parsed.href;
    }
  } catch {
    return "";
  }
  return "";
}

/**
 * Strictly allow ONLY clean loopback `/api/artifacts/<job_id>/<filename>` URLs for Markdown images.
 * Rejects `%` (e.g. `%2e%2e`), `..`, backslashes, and all external `http(s):`/`data:`/`javascript:` URLs.
 */
export function sanitizeMarkdownImageUrl(rawEscapedUrl) {
  const clean = unescapeHtmlEntities(rawEscapedUrl).trim();
  if (!clean || /[\u0000-\u0020\u007f%]/.test(clean)) return "";
  if (
    clean.startsWith("/api/artifacts/") &&
    !clean.startsWith("//") &&
    !clean.includes("..") &&
    !clean.includes("\\") &&
    /^\/api\/artifacts\/[A-Za-z0-9_-]+\/[A-Za-z0-9._-]+(?:\?(?:thumb=1|format=[a-z0-9]+))?$/.test(clean)
  ) {
    return clean;
  }
  return "";
}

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

function formatInlineEmphasis(escapedStr) {
  let s = escapedStr.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^\*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  return s;
}

function renderInline(rawEscaped) {
  const inlineCodes = [];
  const mediaAndLinks = [];

  let s = rawEscaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `\u0000IC${idx}\u0000`;
  });

  // Safe inline images: ![alt](url) -> /api/artifacts/ or https:// only
  s = s.replace(MD_IMAGE_RE, (_, altEscaped, rawUrl) => {
    const safeSrc = sanitizeMarkdownImageUrl(rawUrl);
    const idx = mediaAndLinks.length;
    if (safeSrc) {
      const plainAlt = unescapeHtmlEntities(altEscaped);
      mediaAndLinks.push(
        `<img class="md-inline-img" src="${escapeAttr(safeSrc)}" alt="${escapeAttr(plainAlt)}" loading="lazy" referrerpolicy="no-referrer" />`
      );
    } else {
      mediaAndLinks.push(`<span class="md-blocked-link">[${altEscaped || "image"}]</span>`);
    }
    return `\u0000ML${idx}\u0000`;
  });

  // Safe external/mailto links: [label](url) -> http://, https://, mailto: only
  s = s.replace(MD_LINK_RE, (_, labelEscaped, rawUrl) => {
    const safeHref = sanitizeMarkdownLinkUrl(rawUrl);
    const innerHtml = formatInlineEmphasis(labelEscaped);
    const idx = mediaAndLinks.length;
    if (safeHref) {
      mediaAndLinks.push(
        `<a class="md-link" href="${escapeAttr(safeHref)}" target="_blank" rel="noopener noreferrer nofollow">${innerHtml}</a>`
      );
    } else {
      mediaAndLinks.push(innerHtml);
    }
    return `\u0000ML${idx}\u0000`;
  });

  s = formatInlineEmphasis(s);
  s = s.replace(/\u0000ML(\d+)\u0000/g, (_, i) => mediaAndLinks[Number(i)] || "");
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

function highlightLineForHashLang(rawCode, cleanLang) {
  if (
    !rawCode ||
    rawCode.length > 80_000 ||
    cleanLang === "text" ||
    cleanLang === "plaintext" ||
    cleanLang === "txt"
  ) {
    return escapeHtml(rawCode);
  }
  const allowHashComment = HASH_COMMENT_LANGS.has(cleanLang);
  const re = allowHashComment
    ? new RegExp(`(#[^\\n]*|${CODE_TOKEN_RE.source.slice(1)}`, "g")
    : new RegExp(CODE_TOKEN_RE.source, "g");

  let out = "";
  let lastIndex = 0;
  let m;
  while ((m = re.exec(rawCode)) !== null) {
    const idx = m.index;
    if (idx > lastIndex) {
      out += escapeHtml(rawCode.slice(lastIndex, idx));
    }
    const tok = m[0];
    let cls = "md-tok-kw";
    const c0 = tok[0];
    const c1 = tok[1] || "";
    if (
      (c0 === "/" && (c1 === "/" || c1 === "*")) ||
      (c0 === "<" && c1 === "!") ||
      (allowHashComment && c0 === "#" && c1 !== "[" && c1 !== "!")
    ) {
      cls = "md-tok-comment";
    } else if (c0 === '"' || c0 === "'" || c0 === "`") {
      cls = "md-tok-str";
    } else if (c0 === "@" || c0 === "#") {
      cls = "md-tok-attr";
    } else if (c0 === "<") {
      cls = "md-tok-kw";
    } else if ((c0 >= "0" && c0 <= "9")) {
      cls = "md-tok-num";
    } else if (c0 >= "A" && c0 <= "Z" && !/^(SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|JOIN|LEFT|RIGHT|INNER|ON|GROUP|ORDER|BY|LIMIT|CREATE|TABLE|ALTER|DROP|AND|OR|NOT|NULL|AS|True|False|None|Self)$/.test(tok)) {
      cls = "md-tok-type";
    }
    out += `<span class="${cls}">${escapeHtml(tok)}</span>`;
    lastIndex = idx + tok.length;
  }
  if (lastIndex < rawCode.length) {
    out += escapeHtml(rawCode.slice(lastIndex));
  }
  return out;
}

export function highlightCodeHtml(rawCode, lang = "code") {
  const cleanLang = (lang || "code").toLowerCase().replace(/[^a-z0-9_+#.-]/g, "") || "code";
  return highlightLineForHashLang(String(rawCode ?? ""), cleanLang);
}

function resolveArtifactPreviewKind(cleanLang) {
  if (cleanLang === "html" || cleanLang === "htm") return "html";
  if (cleanLang === "svg") return "svg";
  if (cleanLang === "mermaid") return "mermaid";
  return "";
}

function renderFencedCodeHtml(lang, bodyLines) {
  const cleanLang = (lang || "code").toLowerCase().replace(/[^a-z0-9_+#.-]/g, "") || "code";
  const rawBody = bodyLines.join("\n");
  const highlighted = highlightLineForHashLang(rawBody, cleanLang);
  const copyLbl = escapeHtml(t("chat.copy_code", "复制"));
  const previewKind = resolveArtifactPreviewKind(cleanLang);
  const previewBtn = previewKind
    ? `<button type="button" class="md-code-preview" data-preview-artifact="${escapeAttr(previewKind)}">${escapeHtml(t("chat.preview_code", "预览"))}</button>`
    : "";
  return `<div class="md-code-wrap md-code-block" data-code-lang="${escapeAttr(cleanLang)}"><div class="md-code-head"><span>${escapeHtml(cleanLang)}</span><span class="md-code-actions">${previewBtn}<button type="button" class="md-code-copy" data-copy-code>${copyLbl}</button></span></div><pre><code>${highlighted}</code></pre></div>`;
}

/**
 * Lightweight zero-CDN Mermaid-to-SVG compiler for flowcharts, state diagrams, and sequence diagrams,
 * with a clean Editorial structured diagram fallback so offline / sandboxed previews always render crisply.
 */
export function renderMermaidToSvg(rawSource, { dark = false } = {}) {
  const palette = dark
    ? {
        bg: "#1C1C1F",
        surface: "#25252A",
        stroke: "#E09843",
        border: "rgba(255,255,255,0.16)",
        text: "#F4F4F6",
        sub: "#B4B4BF",
        edge: "#B4B4BF",
        pillBg: "#2E2E35",
      }
    : {
        bg: "#FAF8F5",
        surface: "#FFFFFF",
        stroke: "#B46A1A",
        border: "rgba(28,25,23,0.18)",
        text: "#1C1917",
        sub: "#524E49",
        edge: "#6B655F",
        pillBg: "#F1EEE8",
      };

  const lines = String(rawSource ?? "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("%%"));

  if (!lines.length) {
    return buildFallbackMermaidSvg(["(Empty diagram)"], "mermaid", palette);
  }

  const head = lines[0];
  if (/^sequenceDiagram\b/i.test(head)) {
    return renderSequenceMermaidSvg(lines.slice(1), palette);
  }
  const flowMatch = head.match(/^(?:flowchart|graph)\s*(TD|TB|BT|LR|RL)?\b/i);
  if (flowMatch) {
    const dir = (flowMatch[1] || "TD").toUpperCase();
    return renderFlowMermaidSvg(lines.slice(1), dir, palette);
  }
  if (/^stateDiagram(?:-v2)?\b/i.test(head)) {
    return renderFlowMermaidSvg(lines.slice(1), "TD", palette, { isState: true });
  }
  return buildFallbackMermaidSvg(lines, head.split(/\s+/)[0] || "diagram", palette);
}

function cleanMermaidLabel(raw) {
  return String(raw || "")
    .trim()
    .replace(/^["']|["']$/g, "")
    .replace(/<br\s*\/?>/gi, " / ");
}

function parseMermaidNodeToken(rawToken) {
  const tok = rawToken.trim();
  if (!tok) return null;
  if (tok === "[*]") {
    return { id: "__start_end__", label: "●", shape: "circle" };
  }
  const patterns = [
    { re: /^([A-Za-z0-9_.-]+)\(\[([\s\S]+)\]\)$/, shape: "stadium" },
    { re: /^([A-Za-z0-9_.-]+)\(\(([\s\S]+)\)\)$/, shape: "circle" },
    { re: /^([A-Za-z0-9_.-]+)\{([\s\S]+)\}$/, shape: "diamond" },
    { re: /^([A-Za-z0-9_.-]+)\(([\s\S]+)\)$/, shape: "round" },
    { re: /^([A-Za-z0-9_.-]+)\[([\s\S]+)\]$/, shape: "rect" },
    { re: /^([A-Za-z0-9_.-]+)$/, shape: "round" },
  ];
  for (const p of patterns) {
    const m = tok.match(p.re);
    if (m) {
      return {
        id: m[1],
        label: m[2] != null ? cleanMermaidLabel(m[2]) : m[1],
        shape: p.shape,
      };
    }
  }
  return null;
}

function renderFlowMermaidSvg(bodyLines, dir, palette, { isState = false } = {}) {
  const nodes = new Map();
  const edges = [];

  const ensureNode = (parsed) => {
    if (!parsed) return null;
    let id = parsed.id;
    if (isState && id === "__start_end__") {
      id = `__state_dot_${nodes.size}`;
    }
    const existing = nodes.get(id);
    if (!existing) {
      nodes.set(id, { id, label: parsed.label, shape: parsed.shape });
    } else if (parsed.label && parsed.label !== id && existing.label === id) {
      existing.label = parsed.label;
      existing.shape = parsed.shape;
    }
    return id;
  };

  for (const rawLine of bodyLines) {
    if (/^(?:subgraph\b|end\b|classDef\b|class\b|style\b|linkStyle\b|direction\b)/i.test(rawLine)) {
      continue;
    }
    const line = rawLine.replace(/;$/, "").trim();
    // State diagram `A --> B : label`
    const stateEdge = line.match(/^(.+?)\s*(-->|-.->|==>)\s*(.+?)(?:\s*:\s*(.+))?$/);
    if (stateEdge && !line.includes("|")) {
      const lhsParts = stateEdge[1].split(/\s*&\s*/);
      const rhsParts = stateEdge[3].split(/\s*&\s*/);
      let ok = true;
      const fromIds = lhsParts.map((p) => ensureNode(parseMermaidNodeToken(p)));
      const toIds = rhsParts.map((p) => ensureNode(parseMermaidNodeToken(p)));
      if (fromIds.some((x) => !x) || toIds.some((x) => !x)) ok = false;
      if (ok) {
        const dashed = stateEdge[2].includes(".");
        const lbl = stateEdge[4] ? cleanMermaidLabel(stateEdge[4]) : "";
        for (const f of fromIds) {
          for (const tId of toIds) {
            edges.push({ from: f, to: tId, label: lbl, dashed });
          }
        }
        continue;
      }
    }

    // Flowchart edges including `-- text -->` and `-->|text|`
    const edgeRe = /\s*(?:--\s*([^->|]+?)\s*-->|-\.\s*([^->|]+?)\s*\.->|(==>|-.->|-->|---)(?:\|([^|]*)\|)?)\s*/g;
    if (edgeRe.test(line)) {
      edgeRe.lastIndex = 0;
      const segs = [];
      const ops = [];
      let lastIdx = 0;
      let m;
      while ((m = edgeRe.exec(line)) !== null) {
        segs.push(line.slice(lastIdx, m.index));
        const label = cleanMermaidLabel(m[1] || m[2] || m[4] || "");
        const arrow = m[3] || (m[2] ? "-.->" : "-->");
        ops.push({
          label,
          dashed: arrow.includes("."),
          directed: arrow.includes(">"),
        });
        lastIdx = m.index + m[0].length;
      }
      segs.push(line.slice(lastIdx));
      const groupIds = segs.map((seg) =>
        seg
          .split(/\s*&\s*/)
          .map((tok) => ensureNode(parseMermaidNodeToken(tok)))
          .filter(Boolean)
      );
      if (groupIds.every((g) => g.length > 0)) {
        for (let k = 0; k < ops.length; k++) {
          for (const f of groupIds[k]) {
            for (const tId of groupIds[k + 1]) {
              edges.push({ from: f, to: tId, ...ops[k] });
            }
          }
        }
        continue;
      }
    }

    const solo = parseMermaidNodeToken(line);
    if (solo) ensureNode(solo);
  }

  if (!nodes.size) {
    return buildFallbackMermaidSvg(bodyLines, "flowchart", palette);
  }

  // Compute topological ranks
  const indeg = new Map();
  const adj = new Map();
  for (const id of nodes.keys()) {
    indeg.set(id, 0);
    adj.set(id, []);
  }
  for (const e of edges) {
    if (e.from !== e.to) {
      adj.get(e.from)?.push(e.to);
      indeg.set(e.to, (indeg.get(e.to) || 0) + 1);
    }
  }
  const rank = new Map();
  const queue = [];
  for (const [id, d] of indeg.entries()) {
    if (d === 0) {
      rank.set(id, 0);
      queue.push(id);
    }
  }
  while (queue.length) {
    const u = queue.shift();
    const r = rank.get(u) || 0;
    for (const v of adj.get(u) || []) {
      const nextR = Math.max(rank.get(v) || 0, r + 1);
      rank.set(v, nextR);
      indeg.set(v, (indeg.get(v) || 1) - 1);
      if (indeg.get(v) === 0) queue.push(v);
    }
  }
  for (const id of nodes.keys()) {
    if (!rank.has(id)) rank.set(id, 0);
  }

  const layers = new Map();
  let maxRank = 0;
  for (const [id, r] of rank.entries()) {
    if (!layers.has(r)) layers.set(r, []);
    layers.get(r).push(id);
    if (r > maxRank) maxRank = r;
  }

  const horiz = dir === "LR" || dir === "RL";
  const reverse = dir === "RL" || dir === "BT";
  const nodeW = 164;
  const nodeH = 46;
  const gapRank = horiz ? 96 : 74;
  const gapCross = horiz ? 28 : 34;
  const pad = 36;

  let maxLayerCount = 1;
  for (const arr of layers.values()) {
    if (arr.length > maxLayerCount) maxLayerCount = arr.length;
  }

  const spanCross = horiz
    ? maxLayerCount * nodeH + (maxLayerCount - 1) * gapCross
    : maxLayerCount * nodeW + (maxLayerCount - 1) * gapCross;
  const spanMain = horiz
    ? (maxRank + 1) * nodeW + maxRank * gapRank
    : (maxRank + 1) * nodeH + maxRank * gapRank;

  const width = Math.max(360, (horiz ? spanMain : spanCross) + pad * 2);
  const height = Math.max(200, (horiz ? spanCross : spanMain) + pad * 2);

  const coords = new Map();
  for (let r = 0; r <= maxRank; r++) {
    const arr = layers.get(r) || [];
    const effR = reverse ? maxRank - r : r;
    const layerSpan = horiz
      ? arr.length * nodeH + Math.max(0, arr.length - 1) * gapCross
      : arr.length * nodeW + Math.max(0, arr.length - 1) * gapCross;
    const startCross = ((horiz ? height : width) - layerSpan) / 2;

    arr.forEach((id, idx) => {
      const x = horiz
        ? pad + effR * (nodeW + gapRank) + nodeW / 2
        : startCross + idx * (nodeW + gapCross) + nodeW / 2;
      const y = horiz
        ? startCross + idx * (nodeH + gapCross) + nodeH / 2
        : pad + effR * (nodeH + gapRank) + nodeH / 2;
      coords.set(id, { x, y });
    });
  }

  const edgeSvg = edges
    .map((e) => {
      const a = coords.get(e.from);
      const b = coords.get(e.to);
      if (!a || !b) return "";
      let x1 = a.x;
      let y1 = a.y;
      let x2 = b.x;
      let y2 = b.y;
      if (horiz) {
        const sign = x2 >= x1 ? 1 : -1;
        x1 += sign * (nodeW / 2);
        x2 -= sign * (nodeW / 2 + 5);
      } else {
        const sign = y2 >= y1 ? 1 : -1;
        y1 += sign * (nodeH / 2);
        y2 -= sign * (nodeH / 2 + 5);
      }
      const cx1 = horiz ? (x1 + x2) / 2 : x1;
      const cy1 = horiz ? y1 : (y1 + y2) / 2;
      const cx2 = horiz ? (x1 + x2) / 2 : x2;
      const cy2 = horiz ? y2 : (y1 + y2) / 2;
      const dash = e.dashed ? ` stroke-dasharray="5 4"` : "";
      const marker = e.directed === false ? "" : ` marker-end="url(#mira-arrow)"`;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const lbl = e.label
        ? `<g transform="translate(${mx.toFixed(1)},${my.toFixed(1)})"><rect x="${-(e.label.length * 4 + 10)}" y="-10" width="${e.label.length * 8 + 20}" height="20" rx="6" fill="${palette.pillBg}" stroke="${palette.border}" /><text x="0" y="4" text-anchor="middle" font-size="11" fill="${palette.sub}">${escapeHtml(e.label)}</text></g>`
        : "";
      return `<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${palette.edge}" stroke-width="1.6"${dash}${marker} />${lbl}`;
    })
    .join("");

  const nodeSvg = Array.from(nodes.values())
    .map((n) => {
      const c = coords.get(n.id);
      if (!c) return "";
      const label = n.label.length > 22 ? `${n.label.slice(0, 21)}…` : n.label;
      let shapeEl = "";
      if (n.shape === "diamond") {
        const hw = nodeW / 2 + 6;
        const hh = nodeH / 2 + 6;
        shapeEl = `<polygon points="${c.x},${c.y - hh} ${c.x + hw},${c.y} ${c.x},${c.y + hh} ${c.x - hw},${c.y}" fill="${palette.surface}" stroke="${palette.stroke}" stroke-width="1.5" />`;
      } else if (n.shape === "circle") {
        const r = n.label === "●" ? 11 : 26;
        shapeEl = `<circle cx="${c.x}" cy="${c.y}" r="${r}" fill="${palette.surface}" stroke="${palette.stroke}" stroke-width="1.6" />`;
      } else {
        const rx = n.shape === "stadium" ? 23 : n.shape === "round" ? 11 : 5;
        shapeEl = `<rect x="${(c.x - nodeW / 2).toFixed(1)}" y="${(c.y - nodeH / 2).toFixed(1)}" width="${nodeW}" height="${nodeH}" rx="${rx}" fill="${palette.surface}" stroke="${palette.border}" stroke-width="1.4" />`;
      }
      return `<g>${shapeEl}<text x="${c.x.toFixed(1)}" y="${(c.y + 4.5).toFixed(1)}" text-anchor="middle" font-size="12.5" font-weight="600" fill="${palette.text}">${escapeHtml(label)}</text></g>`;
    })
    .join("");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="max-width:100%;height:auto;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','PingFang SC',sans-serif;background:${palette.bg};border-radius:12px">
    <defs>
      <marker id="mira-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${palette.edge}" />
      </marker>
    </defs>
    ${edgeSvg}
    ${nodeSvg}
  </svg>`;
}

function renderSequenceMermaidSvg(bodyLines, palette) {
  const actors = [];
  const actorLabels = new Map();
  const messages = [];

  const ensureActor = (id, label = null) => {
    const cleanId = id.trim();
    if (!cleanId) return;
    if (!actorLabels.has(cleanId)) {
      actors.push(cleanId);
      actorLabels.set(cleanId, label ? cleanMermaidLabel(label) : cleanId);
    } else if (label) {
      actorLabels.set(cleanId, cleanMermaidLabel(label));
    }
  };

  for (const line of bodyLines) {
    const part = line.match(/^(?:participant|actor)\s+([A-Za-z0-9_.-]+)(?:\s+as\s+(.+))?$/i);
    if (part) {
      ensureActor(part[1], part[2]);
      continue;
    }
    const msg = line.match(/^([A-Za-z0-9_.-]+)\s*(--?>>|--?>|--?[x)])\s*([A-Za-z0-9_.-]+)\s*:\s*(.*)$/);
    if (msg) {
      ensureActor(msg[1]);
      ensureActor(msg[3]);
      messages.push({
        from: msg[1],
        to: msg[3],
        dashed: msg[2].includes("--"),
        text: cleanMermaidLabel(msg[4]),
      });
    }
  }

  if (!actors.length) {
    return buildFallbackMermaidSvg(bodyLines, "sequenceDiagram", palette);
  }

  const colW = 180;
  const padX = 48;
  const topY = 32;
  const boxW = 132;
  const boxH = 38;
  const rowH = 48;
  const width = Math.max(380, padX * 2 + (actors.length - 1) * colW + boxW);
  const bottomY = topY + boxH + 28 + Math.max(1, messages.length) * rowH;
  const height = bottomY + boxH + 28;
  const xOf = (id) => padX + boxW / 2 + actors.indexOf(id) * colW;

  const lifelines = actors
    .map((id) => {
      const cx = xOf(id);
      const lbl = actorLabels.get(id) || id;
      const short = lbl.length > 16 ? `${lbl.slice(0, 15)}…` : lbl;
      return `<g>
        <line x1="${cx}" y1="${topY + boxH}" x2="${cx}" y2="${bottomY}" stroke="${palette.border}" stroke-dasharray="4 4" stroke-width="1.3" />
        <rect x="${cx - boxW / 2}" y="${topY}" width="${boxW}" height="${boxH}" rx="8" fill="${palette.surface}" stroke="${palette.stroke}" stroke-width="1.4" />
        <text x="${cx}" y="${topY + 23}" text-anchor="middle" font-size="12.5" font-weight="600" fill="${palette.text}">${escapeHtml(short)}</text>
        <rect x="${cx - boxW / 2}" y="${bottomY}" width="${boxW}" height="${boxH}" rx="8" fill="${palette.surface}" stroke="${palette.border}" stroke-width="1.2" />
        <text x="${cx}" y="${bottomY + 23}" text-anchor="middle" font-size="12" fill="${palette.sub}">${escapeHtml(short)}</text>
      </g>`;
    })
    .join("");

  const msgSvg = messages
    .map((m, i) => {
      const y = topY + boxH + 34 + i * rowH;
      const x1 = xOf(m.from);
      const x2 = xOf(m.to);
      const dash = m.dashed ? ` stroke-dasharray="5 4"` : "";
      if (x1 === x2) {
        return `<g>
          <path d="M ${x1} ${y - 6} L ${x1 + 36} ${y - 6} L ${x1 + 36} ${y + 12} L ${x1 + 6} ${y + 12}" fill="none" stroke="${palette.edge}" stroke-width="1.5"${dash} marker-end="url(#mira-seq-arrow)" />
          <text x="${x1 + 42}" y="${y + 6}" font-size="11.5" fill="${palette.text}">${escapeHtml(m.text)}</text>
        </g>`;
      }
      const sign = x2 > x1 ? 1 : -1;
      return `<g>
        <line x1="${x1}" y1="${y}" x2="${x2 - sign * 6}" y2="${y}" stroke="${palette.edge}" stroke-width="1.5"${dash} marker-end="url(#mira-seq-arrow)" />
        <text x="${(x1 + x2) / 2}" y="${y - 7}" text-anchor="middle" font-size="11.5" fill="${palette.text}">${escapeHtml(m.text)}</text>
      </g>`;
    })
    .join("");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="max-width:100%;height:auto;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','PingFang SC',sans-serif;background:${palette.bg};border-radius:12px">
    <defs>
      <marker id="mira-seq-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${palette.edge}" />
      </marker>
    </defs>
    ${lifelines}
    ${msgSvg}
  </svg>`;
}

function buildFallbackMermaidSvg(lines, kindLabel, palette) {
  const shown = lines.slice(0, 18);
  const width = 560;
  const height = 76 + shown.length * 22;
  const rows = shown
    .map(
      (line, idx) =>
        `<text x="24" y="${64 + idx * 22}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12" fill="${palette.text}">${escapeHtml(line.slice(0, 74))}</text>`
    )
    .join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" style="max-width:100%;height:auto;background:${palette.bg};border-radius:12px">
    <rect x="8" y="8" width="${width - 16}" height="${height - 16}" rx="10" fill="${palette.surface}" stroke="${palette.border}" />
    <text x="24" y="34" font-family="-apple-system,BlinkMacSystemFont,sans-serif" font-size="11.5" font-weight="700" fill="${palette.stroke}">${escapeHtml(String(kindLabel).toUpperCase())}</text>
    ${rows}
  </svg>`;
}

/**
 * Zero-dependency safe Markdown renderer:
 * 1. Parses fenced code blocks (` ``` ` / `~~~`, up to 3 leading spaces) using the same
 *    fence grammar as `splitMarkdownBlocks`, escaping all HTML entities (XSS-safe).
 * 2. Renders headings, tight & loose lists, blockquotes, GFM tables, inline code, safe links/images, bold, italic.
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
          break;
        }
        const nextLine = lines[j].text;
        const sameListMarker = listType === "ol" ? OL_ITEM_RE.test(nextLine) : UL_ITEM_RE.test(nextLine);
        const isIndentedCont = !matchFenceOpen(nextLine) && INDENTED_CONT_RE.test(nextLine);
        if (sameListMarker || isIndentedCont) {
          continue;
        }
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
