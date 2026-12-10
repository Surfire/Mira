import { $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";

function parseChartTs(ts) {
  if (ts == null) return 0;
  if (typeof ts === "number") return ts < 1e12 ? ts * 1000 : ts;
  const n = Number(ts);
  if (!Number.isNaN(n) && String(ts).trim() !== "") return n < 1e12 ? n * 1000 : n;
  const d = Date.parse(ts);
  return Number.isNaN(d) ? 0 : d;
}

function fmtShortClock(ms) {
  if (!ms) return "";
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

/**
 * Fritsch-Carlson Monotone Cubic Hermite spline -> SVG cubic Bezier path.
 * Smooth, publication-grade curves with zero overshoot.
 */
function monotoneCubicPath(points) {
  if (!points.length) return "";
  if (points.length === 1) return `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
  if (points.length === 2) {
    return `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)} L ${points[1][0].toFixed(1)} ${points[1][1].toFixed(1)}`;
  }

  const n = points.length;
  const dx = new Array(n - 1);
  const dy = new Array(n - 1);
  const slopes = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    dx[i] = points[i + 1][0] - points[i][0] || 1e-6;
    dy[i] = points[i + 1][1] - points[i][1];
    slopes[i] = dy[i] / dx[i];
  }

  const tangents = new Array(n);
  tangents[0] = slopes[0];
  tangents[n - 1] = slopes[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (slopes[i - 1] * slopes[i] <= 0) {
      tangents[i] = 0;
    } else {
      tangents[i] = (slopes[i - 1] + slopes[i]) / 2;
    }
  }

  // Enforce monotonicity constraints
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(slopes[i]) < 1e-9) {
      tangents[i] = 0;
      tangents[i + 1] = 0;
    } else {
      const a = tangents[i] / slopes[i];
      const b = tangents[i + 1] / slopes[i];
      const sumSq = a * a + b * b;
      if (sumSq > 9) {
        const tau = 3 / Math.sqrt(sumSq);
        tangents[i] = tau * a * slopes[i];
        tangents[i + 1] = tau * b * slopes[i];
      }
    }
  }

  let d = `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[i + 1];
    const h = dx[i];
    const cp1x = x0 + h / 3;
    const cp1y = y0 + (tangents[i] * h) / 3;
    const cp2x = x1 - h / 3;
    const cp2y = y1 - (tangents[i + 1] * h) / 3;
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  }
  return d;
}

function buildAreaPath(lineD, points, baselineY) {
  if (!lineD || points.length < 2) return "";
  const firstX = points[0][0].toFixed(1);
  const lastX = points[points.length - 1][0].toFixed(1);
  return `${lineD} L ${lastX} ${baselineY.toFixed(1)} L ${firstX} ${baselineY.toFixed(1)} Z`;
}

function attachHoverCrosshair(container, svg, { L, R, T, B, W, points, formatTooltip }) {
  if (!svg || !points.length) return;
  const ns = "http://www.w3.org/2000/svg";
  const crosshair = document.createElementNS(ns, "line");
  crosshair.setAttribute("class", "chart-crosshair hidden");
  crosshair.setAttribute("y1", String(T));
  crosshair.setAttribute("y2", String(B));
  svg.appendChild(crosshair);

  const dot = document.createElementNS(ns, "circle");
  dot.setAttribute("r", "3.8");
  dot.setAttribute("fill", "var(--amber)");
  dot.setAttribute("stroke", "var(--surface-bg)");
  dot.setAttribute("stroke-width", "1.5");
  dot.setAttribute("class", "hidden");
  dot.style.pointerEvents = "none";
  svg.appendChild(dot);

  const tip = document.createElement("div");
  tip.className = "chart-tooltip hidden";
  container.appendChild(tip);

  const hide = () => {
    crosshair.classList.add("hidden");
    dot.classList.add("hidden");
    tip.classList.add("hidden");
  };

  svg.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    if (relX < L - 6 || relX > R + 6) {
      hide();
      return;
    }
    let best = points[0];
    let bestDist = Infinity;
    for (const pt of points) {
      const dist = Math.abs(pt.x - relX);
      if (dist < bestDist) {
        bestDist = dist;
        best = pt;
      }
    }
    crosshair.setAttribute("x1", best.x.toFixed(1));
    crosshair.setAttribute("x2", best.x.toFixed(1));
    crosshair.classList.remove("hidden");

    if (best.y != null) {
      dot.setAttribute("cx", best.x.toFixed(1));
      dot.setAttribute("cy", best.y.toFixed(1));
      dot.classList.remove("hidden");
    }

    tip.innerHTML = formatTooltip(best);
    tip.classList.remove("hidden");
    const pctX = Math.max(16, Math.min(84, (best.x / W) * 100));
    tip.style.left = `${pctX}%`;
  });

  svg.addEventListener("mouseleave", hide);
}

function findNearestCoordByTs(coords, targetTs, fallbackRelX, useTs) {
  if (!coords.length) return null;
  let best = coords[0];
  let bestDist = Infinity;
  for (const c of coords) {
    const dist = useTs && c.pt.ts > 0 ? Math.abs(c.pt.ts - targetTs) : Math.abs(c.x - fallbackRelX);
    if (dist < bestDist) {
      bestDist = dist;
      best = c;
    }
  }
  return best;
}

/**
 * Pure geometry builder for the Memory/VRAM chart: normalizes X coordinates
 * strictly by real timestamps `[minTs, maxTs]` across both Mac & WSL series.
 */
export function buildMemoryChartModel(series, { L = 34, R = 332, T = 10, B = 100 } = {}) {
  const rows = Array.isArray(series) ? series : [];
  const macPts = rows
    .filter((r) => /mac|local|apple/i.test(String(r.node || "")))
    .map((r) => ({ ts: parseChartTs(r.ts), val: Number(r.used_gb) || 0, total: Number(r.total_gb) || 0 }))
    .sort((a, b) => a.ts - b.ts);
  const wslPts = rows
    .filter((r) => /wsl|cuda|remote|gpu/i.test(String(r.node || "")))
    .map((r) => ({ ts: parseChartTs(r.ts), val: Number(r.used_gb) || 0, total: Number(r.total_gb) || 0 }))
    .sort((a, b) => a.ts - b.ts);

  const allVals = [...macPts, ...wslPts].map((p) => p.val);
  const maxVal = allVals.length ? Math.max(...allVals, 1) : 1;
  const maxY = Math.max(8, Math.ceil((maxVal * 1.18) / 8) * 8);
  const plotW = R - L;
  const plotH = B - T;

  const allTs = [...macPts, ...wslPts].map((p) => p.ts).filter((ts) => ts > 0).sort((a, b) => a - b);
  const minTs = allTs.length ? allTs[0] : 0;
  const maxTs = allTs.length ? allTs[allTs.length - 1] : 0;
  const spanTs = maxTs - minTs;

  const mapCoords = (pts) =>
    pts.map((p, i) => {
      let x;
      if (allTs.length > 0 && p.ts > 0) {
        x = spanTs > 0 ? L + ((p.ts - minTs) / spanTs) * plotW : L + plotW / 2;
      } else {
        x = pts.length === 1 ? L + plotW / 2 : L + (i / (pts.length - 1)) * plotW;
      }
      const y = B - Math.min(1, Math.max(0, p.val / maxY)) * plotH;
      return { x, y, pt: p };
    });

  return {
    L,
    R,
    T,
    B,
    plotW,
    plotH,
    maxY,
    minTs,
    maxTs,
    spanTs,
    macPts,
    wslPts,
    macCoords: mapCoords(macPts),
    wslCoords: mapCoords(wslPts),
  };
}

/**
 * Resolve hovered X coordinate to the closest timestamped Mac and WSL samples independently.
 */
export function matchMemoryHoverAtX(relX, model) {
  const { L, R, plotW, minTs, spanTs, macCoords, wslCoords } = model;
  if (!macCoords.length && !wslCoords.length) return null;

  const clampedX = Math.max(L, Math.min(R, relX));
  const useTs = spanTs > 0 && minTs > 0;
  const targetTs = useTs ? minTs + ((clampedX - L) / plotW) * spanTs : minTs;
  const tol = useTs ? Math.max(90_000, Math.min(300_000, spanTs * 0.08)) : Infinity;

  const withinSpan = (coords, ts) => {
    if (!coords.length) return false;
    if (!useTs) return true;
    const firstTs = coords[0].pt.ts;
    const lastTs = coords[coords.length - 1].pt.ts;
    if (!firstTs || !lastTs) return true;
    return ts >= firstTs - tol && ts <= lastTs + tol;
  };

  let mac = withinSpan(macCoords, targetTs) ? findNearestCoordByTs(macCoords, targetTs, clampedX, useTs) : null;
  let wsl = withinSpan(wslCoords, targetTs) ? findNearestCoordByTs(wslCoords, targetTs, clampedX, useTs) : null;

  // If mouse is in an empty gap between two non-overlapping spans, snap to the nearest overall point
  if (!mac && !wsl) {
    const all = [...macCoords.map((c) => ({ side: "mac", c })), ...wslCoords.map((c) => ({ side: "wsl", c }))];
    let best = all[0];
    let bestDist = Infinity;
    for (const item of all) {
      const dist = Math.abs(item.c.x - clampedX);
      if (dist < bestDist) {
        bestDist = dist;
        best = item;
      }
    }
    if (best.side === "mac") {
      mac = best.c;
      if (withinSpan(wslCoords, best.c.pt.ts)) {
        wsl = findNearestCoordByTs(wslCoords, best.c.pt.ts, best.c.x, useTs);
      }
    } else {
      wsl = best.c;
      if (withinSpan(macCoords, best.c.pt.ts)) {
        mac = findNearestCoordByTs(macCoords, best.c.pt.ts, best.c.x, useTs);
      }
    }
  }

  let anchor = mac || wsl;
  if (mac && wsl) {
    anchor = Math.abs(mac.x - clampedX) <= Math.abs(wsl.x - clampedX) ? mac : wsl;
  }

  return {
    x: anchor.x,
    ts: anchor.pt.ts || targetTs,
    mac,
    wsl,
  };
}

function attachMemoryHoverCrosshair(container, svg, { W, model, formatTooltip }) {
  if (!svg || (!model.macCoords.length && !model.wslCoords.length)) return;
  const ns = "http://www.w3.org/2000/svg";
  const crosshair = document.createElementNS(ns, "line");
  crosshair.setAttribute("class", "chart-crosshair hidden");
  crosshair.setAttribute("y1", String(model.T));
  crosshair.setAttribute("y2", String(model.B));
  svg.appendChild(crosshair);

  const makeDot = (color) => {
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("r", "3.8");
    dot.setAttribute("fill", color);
    dot.setAttribute("stroke", "var(--surface-bg)");
    dot.setAttribute("stroke-width", "1.5");
    dot.setAttribute("class", "hidden");
    dot.style.pointerEvents = "none";
    svg.appendChild(dot);
    return dot;
  };
  const macDot = makeDot("var(--green)");
  const wslDot = makeDot("var(--amber)");

  const tip = document.createElement("div");
  tip.className = "chart-tooltip hidden";
  container.appendChild(tip);

  const hide = () => {
    crosshair.classList.add("hidden");
    macDot.classList.add("hidden");
    wslDot.classList.add("hidden");
    tip.classList.add("hidden");
  };

  svg.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    if (relX < model.L - 6 || relX > model.R + 6) {
      hide();
      return;
    }
    const matched = matchMemoryHoverAtX(relX, model);
    if (!matched) {
      hide();
      return;
    }
    crosshair.setAttribute("x1", matched.x.toFixed(1));
    crosshair.setAttribute("x2", matched.x.toFixed(1));
    crosshair.classList.remove("hidden");

    if (matched.mac) {
      macDot.setAttribute("cx", matched.mac.x.toFixed(1));
      macDot.setAttribute("cy", matched.mac.y.toFixed(1));
      macDot.classList.remove("hidden");
    } else {
      macDot.classList.add("hidden");
    }
    if (matched.wsl) {
      wslDot.setAttribute("cx", matched.wsl.x.toFixed(1));
      wslDot.setAttribute("cy", matched.wsl.y.toFixed(1));
      wslDot.classList.remove("hidden");
    } else {
      wslDot.classList.add("hidden");
    }

    tip.innerHTML = formatTooltip(matched);
    tip.classList.remove("hidden");
    const pctX = Math.max(16, Math.min(84, (matched.x / W) * 100));
    tip.style.left = `${pctX}%`;
  });

  svg.addEventListener("mouseleave", hide);
}

export function renderMemoryChart(series) {
  const el = $("chart-memory");
  const pillsEl = $("chart-memory-pills");
  if (!el || !pillsEl) return;

  const W = 340, H = 122, L = 34, R = 332, T = 10, B = 100;
  const model = buildMemoryChartModel(series, { L, R, T, B });
  const { macPts, wslPts, macCoords, wslCoords, maxY, minTs, maxTs } = model;

  const pills = [];
  if (macPts.length) {
    pills.push(`<span class="chart-pill is-green">Mac ${macPts[macPts.length - 1].val.toFixed(1)} GB</span>`);
  }
  if (wslPts.length) {
    pills.push(`<span class="chart-pill is-amber">WSL ${wslPts[wslPts.length - 1].val.toFixed(1)} GB</span>`);
  }
  pillsEl.innerHTML = pills.join("");

  if (!macPts.length && !wslPts.length) {
    el.innerHTML = `<div class="chart-empty">${escapeHtml(t("charts.empty", "暂无采样数据"))}</div>`;
    return;
  }

  const macLine = monotoneCubicPath(macCoords.map((c) => [c.x, c.y]));
  const wslLine = monotoneCubicPath(wslCoords.map((c) => [c.x, c.y]));
  const macArea = buildAreaPath(macLine, macCoords.map((c) => [c.x, c.y]), B);
  const wslArea = buildAreaPath(wslLine, wslCoords.map((c) => [c.x, c.y]), B);

  const tStart = minTs ? fmtShortClock(minTs) : "";
  const tEnd = maxTs ? fmtShortClock(maxTs) : "";
  const midYVal = Math.round(maxY / 2);

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.memory_title", "节点资源趋势"))}">
    <defs>
      <linearGradient id="mira-grad-green" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--green)" stop-opacity="0.22" />
        <stop offset="100%" stop-color="var(--green)" stop-opacity="0.01" />
      </linearGradient>
      <linearGradient id="mira-grad-amber-mem" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--amber)" stop-opacity="0.26" />
        <stop offset="100%" stop-color="var(--amber)" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    <line class="chart-grid-line" x1="${L}" y1="${T}" x2="${R}" y2="${T}" />
    <line class="chart-grid-line" x1="${L}" y1="${(T + B) / 2}" x2="${R}" y2="${(T + B) / 2}" />
    <line class="chart-grid-line" x1="${L}" y1="${B}" x2="${R}" y2="${B}" />
    <text class="chart-axis-text" x="${L - 4}" y="${T + 3}" text-anchor="end">${maxY}G</text>
    <text class="chart-axis-text" x="${L - 4}" y="${(T + B) / 2 + 3}" text-anchor="end">${midYVal}G</text>
    <text class="chart-axis-text" x="${L - 4}" y="${B + 3}" text-anchor="end">0G</text>
    ${macArea ? `<path d="${macArea}" fill="url(#mira-grad-green)" />` : ""}
    ${wslArea ? `<path d="${wslArea}" fill="url(#mira-grad-amber-mem)" />` : ""}
    ${macLine ? `<path d="${macLine}" fill="none" stroke="var(--green)" stroke-width="2" stroke-linecap="round" />` : ""}
    ${wslLine ? `<path d="${wslLine}" fill="none" stroke="var(--amber)" stroke-width="2" stroke-linecap="round" />` : ""}
    ${macCoords.length ? `<circle cx="${macCoords[macCoords.length - 1].x.toFixed(1)}" cy="${macCoords[macCoords.length - 1].y.toFixed(1)}" r="3.2" fill="var(--green)" />` : ""}
    ${wslCoords.length ? `<circle cx="${wslCoords[wslCoords.length - 1].x.toFixed(1)}" cy="${wslCoords[wslCoords.length - 1].y.toFixed(1)}" r="3.2" fill="var(--amber)" />` : ""}
    ${tStart ? `<text class="chart-axis-text" x="${L}" y="${H - 4}" text-anchor="start">${escapeHtml(tStart)}</text>` : ""}
    ${tEnd && tEnd !== tStart ? `<text class="chart-axis-text" x="${R}" y="${H - 4}" text-anchor="end">${escapeHtml(tEnd)}</text>` : ""}
  </svg>
  <div class="chart-legend">
    <div class="chart-legend-items">
      <span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--green)"></span>${escapeHtml(t("charts.mac_mem", "Mac 内存"))}</span>
      <span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--amber)"></span>${escapeHtml(t("charts.wsl_vram", "WSL 显存"))}</span>
    </div>
    <span>GB</span>
  </div>`;

  attachMemoryHoverCrosshair(el, el.querySelector("svg"), {
    W,
    model,
    formatTooltip: (p) => {
      const parts = [];
      if (p.ts) parts.push(`<strong>${escapeHtml(fmtShortClock(p.ts))}</strong>`);
      if (p.mac != null) parts.push(`Mac ${p.mac.pt.val.toFixed(1)} GB`);
      if (p.wsl != null) parts.push(`WSL ${p.wsl.pt.val.toFixed(1)} GB`);
      return parts.join(" · ");
    },
  });
}

export function renderModalityChart(modalityCounts, summary) {
  const el = $("chart-modality");
  const pillsEl = $("chart-modality-pills");
  if (!el || !pillsEl) return;

  const counts = { chat: 0, image: 0, video: 0, music: 0, voice: 0 };
  const addRow = (mod, cnt) => {
    const m = String(mod || "").toLowerCase();
    const n = Number(cnt) || 0;
    if (m === "chat" || m === "vision") counts.chat += n;
    else if (m === "image") counts.image += n;
    else if (m === "video") counts.video += n;
    else if (m === "music") counts.music += n;
    else if (m === "tts" || m === "asr" || m === "voice") counts.voice += n;
  };

  if (Array.isArray(modalityCounts) && modalityCounts.length) {
    for (const r of modalityCounts) addRow(r.modality, r.total ?? r.total_jobs ?? r.succeeded ?? 0);
  } else if (Array.isArray(summary?.by_modality)) {
    for (const r of summary.by_modality) addRow(r.modality, r.total_jobs ?? r.succeeded_jobs ?? 0);
  }

  const rows = [
    { key: "chat", label: t("mod.chat", "对话 · 识图"), val: counts.chat, color: "var(--amber)" },
    { key: "image", label: t("mod.image", "生图"), val: counts.image, color: "color-mix(in srgb, var(--amber) 84%, var(--text-primary))" },
    { key: "video", label: t("mod.video", "生视频"), val: counts.video, color: "color-mix(in srgb, var(--amber) 68%, var(--text-secondary))" },
    { key: "music", label: t("mod.music", "音乐"), val: counts.music, color: "var(--green)" },
    { key: "voice", label: t("mod.voice", "语音 · 转写"), val: counts.voice, color: "color-mix(in srgb, var(--green) 70%, var(--text-secondary))" },
  ];
  const total = rows.reduce((acc, r) => acc + r.val, 0);
  pillsEl.innerHTML = `<span class="chart-pill">${total}</span>`;

  if (total === 0) {
    el.innerHTML = `<div class="chart-empty">${escapeHtml(t("charts.empty", "暂无采样数据"))}</div>`;
    return;
  }

  const maxVal = Math.max(...rows.map((r) => r.val), 1);
  const W = 340, H = 136, labelX = 76, trackX = 82, trackW = 218;
  const barRows = rows
    .map((r, idx) => {
      const y = 8 + idx * 25;
      const bw = r.val > 0 ? Math.max(4, (r.val / maxVal) * trackW) : 0;
      return `<g class="chart-mod-row" data-mod-nav="${escapeAttr(r.key)}" role="button" tabindex="0" aria-label="${escapeAttr(r.label)}">
        <rect x="0" y="${y}" width="${W}" height="20" fill="transparent" />
        <text class="chart-bar-label" x="${labelX}" y="${y + 13}" text-anchor="end">${escapeHtml(r.label)}</text>
        <rect class="chart-mod-track" x="${trackX}" y="${y + 4}" width="${trackW}" height="12" rx="4" fill="var(--well-bg)" />
        ${bw > 0 ? `<rect x="${trackX}" y="${y + 4}" width="${bw.toFixed(1)}" height="12" rx="4" fill="${r.color}" />` : ""}
        <text class="chart-bar-val" x="${trackX + trackW + 8}" y="${y + 13}" text-anchor="start">${r.val}</text>
      </g>`;
    })
    .join("");

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.modality_title", "模态产出分布"))}">${barRows}</svg>`;

  el.querySelectorAll("[data-mod-nav]").forEach((row) => {
    const go = () => {
      const target = row.getAttribute("data-mod-nav");
      if (target) hooks.switchView(target);
    };
    row.addEventListener("click", go);
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        go();
      }
    });
  });
}

export function renderLlmChart(series) {
  const el = $("chart-llm");
  const pillsEl = $("chart-llm-pills");
  if (!el || !pillsEl) return;

  const pts = (Array.isArray(series) ? series : [])
    .filter((r) => r.tok_per_sec != null && Number(r.tok_per_sec) > 0)
    .map((r) => ({
      ts: parseChartTs(r.ts),
      tps: Number(r.tok_per_sec) || 0,
      ttft: r.ttft_ms != null && Number(r.ttft_ms) > 0 ? Number(r.ttft_ms) : null,
      model: r.model || "",
    }))
    .sort((a, b) => a.ts - b.ts);

  if (!pts.length) {
    pillsEl.innerHTML = "";
    el.innerHTML = `<div class="chart-empty">${escapeHtml(t("charts.empty", "暂无采样数据"))}</div>`;
    return;
  }

  const tpsVals = pts.map((p) => p.tps);
  const peakTps = Math.max(...tpsVals);
  const avgTps = tpsVals.reduce((a, b) => a + b, 0) / tpsVals.length;
  const ttftPts = pts.filter((p) => p.ttft != null);
  const avgTtft = ttftPts.length ? ttftPts.reduce((a, b) => a + b.ttft, 0) / ttftPts.length : null;

  pillsEl.innerHTML = [
    `<span class="chart-pill is-amber">${escapeHtml(t("charts.peak", "峰值"))} ${peakTps.toFixed(1)} tok/s</span>`,
    `<span class="chart-pill">${escapeHtml(t("charts.avg", "均值"))} ${avgTps.toFixed(1)}</span>`,
    avgTtft != null ? `<span class="chart-pill is-green">TTFT ${Math.round(avgTtft)}ms</span>` : "",
  ]
    .filter(Boolean)
    .join("");

  const maxY = Math.max(20, Math.ceil((peakTps * 1.18) / 10) * 10);
  const maxTtft = ttftPts.length
    ? Math.ceil((Math.max(...ttftPts.map((p) => p.ttft), 50) * 1.18) / 10) * 10
    : 100;
  const hasTtft = ttftPts.length > 0;
  const W = 340, H = 122, L = 34, R = hasTtft ? 300 : 332, T = 10, B = 100;
  const plotW = R - L, plotH = B - T;

  const coords = pts.map((p, i) => {
    const x = pts.length === 1 ? L + plotW / 2 : L + (i / (pts.length - 1)) * plotW;
    const y = B - Math.min(1, Math.max(0, p.tps / maxY)) * plotH;
    const ty = p.ttft != null ? B - Math.min(1, Math.max(0, p.ttft / maxTtft)) * plotH : null;
    return { x, y, ty, pt: p, idx: i + 1 };
  });

  const tpsLine = monotoneCubicPath(coords.map((c) => [c.x, c.y]));
  const tpsArea = buildAreaPath(tpsLine, coords.map((c) => [c.x, c.y]), B);
  const ttftCoords = coords.filter((c) => c.ty != null);
  const ttftLine = monotoneCubicPath(ttftCoords.map((c) => [c.x, c.ty]));
  const dots = coords
    .map((c) => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="2.4" fill="var(--amber)" />`)
    .join("");
  const rightAxis = hasTtft
    ? `<text class="chart-axis-text is-green" x="${R + 4}" y="${T + 3}" text-anchor="start">${maxTtft}ms</text>
       <text class="chart-axis-text is-green" x="${R + 4}" y="${(T + B) / 2 + 3}" text-anchor="start">${Math.round(maxTtft / 2)}ms</text>
       <text class="chart-axis-text is-green" x="${R + 4}" y="${B + 3}" text-anchor="start">0</text>`
    : "";

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.llm_title", "文本推理性能走势"))}">
    <defs>
      <linearGradient id="mira-grad-amber-llm" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--amber)" stop-opacity="0.26" />
        <stop offset="100%" stop-color="var(--amber)" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    <line class="chart-grid-line" x1="${L}" y1="${T}" x2="${R}" y2="${T}" />
    <line class="chart-grid-line" x1="${L}" y1="${(T + B) / 2}" x2="${R}" y2="${(T + B) / 2}" />
    <line class="chart-grid-line" x1="${L}" y1="${B}" x2="${R}" y2="${B}" />
    <text class="chart-axis-text" x="${L - 4}" y="${T + 3}" text-anchor="end">${maxY}</text>
    <text class="chart-axis-text" x="${L - 4}" y="${(T + B) / 2 + 3}" text-anchor="end">${Math.round(maxY / 2)}</text>
    <text class="chart-axis-text" x="${L - 4}" y="${B + 3}" text-anchor="end">0</text>
    ${rightAxis}
    ${tpsArea ? `<path d="${tpsArea}" fill="url(#mira-grad-amber-llm)" />` : ""}
    ${ttftLine && ttftCoords.length > 1 ? `<path d="${ttftLine}" fill="none" stroke="var(--green)" stroke-width="1.5" stroke-dasharray="3 3" stroke-linecap="round" />` : ""}
    ${tpsLine ? `<path d="${tpsLine}" fill="none" stroke="var(--amber)" stroke-width="2" stroke-linecap="round" />` : ""}
    ${dots}
    <text class="chart-axis-text" x="${L}" y="${H - 4}" text-anchor="start">#1</text>
    ${pts.length > 1 ? `<text class="chart-axis-text" x="${R}" y="${H - 4}" text-anchor="end">#${pts.length}</text>` : ""}
  </svg>
  <div class="chart-legend">
    <div class="chart-legend-items">
      <span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--amber)"></span>${escapeHtml(t("charts.axis_tps", "tok/s (左轴)"))}</span>
      ${hasTtft ? `<span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--green)"></span>${escapeHtml(t("charts.axis_ttft", "TTFT ms (右轴)"))}</span>` : ""}
    </div>
    <span>${escapeHtml(t("charts.runs_count", { count: pts.length }, `${pts.length} 次`))}</span>
  </div>`;

  attachHoverCrosshair(el, el.querySelector("svg"), {
    L,
    R,
    T,
    B,
    W,
    points: coords,
    formatTooltip: (c) => {
      const parts = [];
      if (c.pt.ts) parts.push(`<strong>${escapeHtml(fmtShortClock(c.pt.ts))}</strong>`);
      else parts.push(`<strong>#${c.idx}</strong>`);
      parts.push(`${c.pt.tps.toFixed(1)} tok/s`);
      if (c.pt.ttft != null) parts.push(`TTFT ${Math.round(c.pt.ttft)}ms`);
      return parts.join(" · ");
    },
  });
}

export function renderOverviewCharts(charts, summary) {
  renderMemoryChart(charts?.memory_series || []);
  renderModalityChart(charts?.modality_counts || [], summary);
  renderLlmChart(charts?.llm_series || []);
}
