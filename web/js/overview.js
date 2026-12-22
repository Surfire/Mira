import { state, $, escapeHtml, escapeAttr, hooks, modelsFingerprint, getLoadState, setLoadState } from "./state.js";
import { t, modalityLabel, pill, normalizeStatusKey } from "./i18n.js";
import { apiJson } from "./api.js";
import { classifyApiError, renderInlineErrorHtml } from "./errors.js";
import { renderOverviewCharts } from "./charts.js";
import { openModal, closeModal, isModalOpen, showToast, scheduleSoftDelete } from "./modal.js";

let telemetryEs = null;
let lastRenderedJobs = [];

function sumMediaCounts(mc) {
  if (!mc || typeof mc !== "object") return 0;
  return (
    (Number(mc.image) || 0) +
    (Number(mc.video) || 0) +
    (Number(mc.music) || 0) +
    (Number(mc.voice) || 0)
  );
}

export function applyLedgerCollapseState() {
  const sec = $("ledger-section");
  const wrap = $("ledger-body-wrap");
  const btn = $("btn-toggle-ledger");
  if (!sec || !wrap || !btn) return;
  const collapsed = Boolean(state.ledgerCollapsed);
  sec.classList.toggle("is-collapsed", collapsed);
  wrap.classList.toggle("hidden", collapsed);
  btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
  btn.textContent = collapsed ? t("ledger.expand", "展开") : t("ledger.collapse", "收起");
}

export function toggleLedgerCollapse() {
  state.ledgerCollapsed = !state.ledgerCollapsed;
  localStorage.setItem("mira.ledgerCollapsed", state.ledgerCollapsed ? "true" : "false");
  applyLedgerCollapseState();
}

export function syncOverviewOnboarding() {
  const banner = $("overview-onboarding-banner");
  if (!banner) return;
  const anyDiscoveryOk =
    getLoadState("v1Models").status === "ok" ||
    getLoadState("models").status === "ok" ||
    getLoadState("catalog").status === "ok";
  if (!anyDiscoveryOk) {
    banner.classList.add("hidden");
    return;
  }
  const hasChatModel =
    (Array.isArray(state.models) && state.models.length > 0) ||
    (Array.isArray(state.v1Models) && state.v1Models.some((m) => Boolean(m?.id))) ||
    (Array.isArray(state.catalog) && state.catalog.some((m) => m.modality === "chat"));
  banner.classList.toggle("hidden", hasChatModel);
}

function syncDisabledNodesCollapse(wslEnabled, colabEnabled) {
  const wslCard = $("node-card-wsl");
  const colabCard = $("node-card-colab");
  const strip = $("overview-add-compute-strip");
  const namesEl = $("overview-disabled-nodes-names");
  const toggleBtn = $("btn-toggle-disabled-nodes");
  const grid = $("overview-nodes-grid");

  const disabledLabels = [];
  if (!wslEnabled) disabledLabels.push("WSL CUDA");
  if (!colabEnabled) disabledLabels.push("Colab Studio");

  const expanded = Boolean(state.disabledNodesExpanded);
  if (wslCard) wslCard.classList.toggle("hidden", !wslEnabled && !expanded);
  if (colabCard) colabCard.classList.toggle("hidden", !colabEnabled && !expanded);

  if (grid) {
    let visibleCount = 1; // Mac local card is always visible
    if (wslEnabled || expanded) visibleCount += 1;
    if (colabEnabled || expanded) visibleCount += 1;
    grid.dataset.visibleCount = String(visibleCount);
  }

  if (strip) {
    strip.classList.toggle("hidden", disabledLabels.length === 0);
  }
  if (namesEl) {
    namesEl.textContent = disabledLabels.join(" · ");
  }
  if (toggleBtn) {
    toggleBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
    toggleBtn.textContent = expanded
      ? t("overview.hide_diagnostics", "收起未启用节点")
      : t("overview.show_diagnostics", "展开诊断");
  }
}

function renderColabFallbackTrack(colab) {
  const track = $("colab-fallback-track");
  if (!track) return;
  const order =
    Array.isArray(colab.accelerator_candidates) && colab.accelerator_candidates.length
      ? colab.accelerator_candidates
      : ["G4", "H100", "A100"];
  const activeGpu = String(colab.gpu_model || colab.accelerator || "").toUpperCase();
  const cState = normalizeStatusKey(colab.state || "disabled");

  track.innerHTML = order
    .map((acc) => {
      const upper = String(acc).toUpperCase();
      const matched = activeGpu && activeGpu.includes(upper);
      const cls =
        matched && cState === "ready"
          ? " is-active"
          : cState === "waking" && (matched || upper === String(order[0]).toUpperCase())
          ? " is-waking"
          : "";
      return `<span class="colab-track-step${cls}" data-acc="${escapeAttr(upper)}">${escapeHtml(upper)}</span>`;
    })
    .join(`<span class="colab-track-sep">→</span>`);
}

export function renderTelemetry(snap) {
  if (!snap) return;
  state.lastTelemetrySnap = snap;
  // Pause DOM updates while tab is hidden; will sync immediately on visibilitychange
  if (document.hidden) return;

  const mac = snap.mac || {};
  const used = mac.used_gb ?? 0;
  const total = mac.total_gb ?? 0;
  const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  if ($("mac-mem-main")) $("mac-mem-main").textContent = `${used.toFixed(1)} / ${total.toFixed(0)} GB`;
  if ($("mac-mem-bar")) $("mac-mem-bar").style.width = `${pct.toFixed(1)}%`;
  if ($("mac-mem-sub")) {
    $("mac-mem-sub").textContent = t(
      "overview.mac_mem_sub",
      { wired: (mac.wired_gb ?? 0).toFixed(1), compressed: (mac.compressed_gb ?? 0).toFixed(1) },
      `联动内存 ${(mac.wired_gb ?? 0).toFixed(1)} GB · 压缩 ${(mac.compressed_gb ?? 0).toFixed(1)} GB`
    );
  }
  if ($("mac-thermal")) {
    const th = mac.thermal_state || "nominal";
    $("mac-thermal").className = th === "nominal" ? "pill pill-green" : "pill pill-amber";
    $("mac-thermal").textContent = th === "nominal" ? t("status.nominal", "正常") : th;
  }

  const macInflight = Array.isArray(snap.models) && snap.models.some((m) => Number(m.inflight || 0) > 0);
  $("node-card-mac")?.classList.toggle("is-active", Boolean(macInflight || state.activeJobs.music));

  const wsl = snap.wsl || {};
  const wslEnabled = Boolean(wsl.enabled);
  const wBadge = $("wsl-badge");
  if (wBadge) {
    if (!wslEnabled) {
      wBadge.className = "pill";
      wBadge.textContent = t("status.disabled", "未启用");
      if ($("wsl-vram-stat")) $("wsl-vram-stat").textContent = "--";
      if ($("wsl-vram-bar")) $("wsl-vram-bar").style.width = "0%";
      if ($("wsl-gpu-sub")) $("wsl-gpu-sub").textContent = t("overview.wsl_disabled", "未启用远端 WSL 节点");
    } else if (wsl.reachable) {
      wBadge.className = wsl.active_job_id ? "pill pill-amber" : "pill pill-green";
      wBadge.textContent = wsl.active_job_id ? t("status.running", "运行中") : t("status.online", "在线");
      if ($("wsl-gpu-main")) $("wsl-gpu-main").textContent = (wsl.gpu_name || "WSL CUDA").replace("NVIDIA GeForce ", "");
      if ($("wsl-vram-stat")) $("wsl-vram-stat").textContent = `${Math.round(wsl.vram_used_mb)} / ${Math.round(wsl.vram_total_mb)} MiB`;
      const vPct = wsl.vram_total_mb > 0 ? Math.min(100, (wsl.vram_used_mb / wsl.vram_total_mb) * 100) : 0;
      if ($("wsl-vram-bar")) $("wsl-vram-bar").style.width = `${vPct.toFixed(1)}%`;
      if ($("wsl-gpu-sub")) $("wsl-gpu-sub").textContent = `${Math.round(wsl.gpu_util_pct)}% · ${Math.round(wsl.temp_c)}°C · ${Number(wsl.power_w || 0).toFixed(1)} W`;
    } else {
      wBadge.className = "pill pill-red";
      wBadge.textContent = t("status.offline", "离线");
      if ($("wsl-vram-stat")) $("wsl-vram-stat").textContent = "--";
      if ($("wsl-gpu-sub")) $("wsl-gpu-sub").textContent = t("overview.wsl_offline", "远端主机不可达");
    }
  }
  if ($("btn-probe-wsl")) $("btn-probe-wsl").disabled = !wslEnabled;
  if ($("btn-wsl-unload")) $("btn-wsl-unload").disabled = !wslEnabled || !wsl.reachable;
  $("node-card-wsl")?.classList.toggle("is-active", Boolean(wslEnabled && wsl.active_job_id));

  const colab = snap.colab || {};
  const prevColabEnabled = state.colabEnabled;
  const colabEnabled = Boolean(colab.enabled);
  state.colabEnabled = colabEnabled;
  const cState = normalizeStatusKey(colab.state || "disabled");
  const cBadge = $("colab-badge");
  if (cBadge) {
    cBadge.className = cState === "ready" ? "pill pill-green" : colabEnabled ? "pill pill-amber" : "pill";
    cBadge.textContent = t(`status.${cState}`, cState);
  }
  if ($("colab-cu-main")) {
    $("colab-cu-main").textContent =
      colab.cu_balance != null
        ? `${Number(colab.cu_balance).toFixed(1)} CU`
        : colabEnabled
        ? t("overview.colab_connected", "已接入")
        : t("status.disabled", "未启用");
  }
  renderColabFallbackTrack(colab);
  const todayTxt =
    colab.cu_today != null
      ? t("overview.colab_today", { cu: Number(colab.cu_today).toFixed(2) }, `今日 ${Number(colab.cu_today).toFixed(2)} CU`)
      : "";
  if ($("colab-sub")) {
    $("colab-sub").textContent =
      [colab.gpu_model || colab.profile, todayTxt].filter(Boolean).join(" · ") ||
      (colabEnabled
        ? t("overview.colab_gate_ready", "18788 Gate 已就绪")
        : t("overview.colab_enable_hint", "可在算力节点中配置 Colab 网关"));
  }
  const isSleeping = !colabEnabled || ["sleeping", "offline", "stopped", "disabled"].includes(cState);
  if ($("btn-colab-probe")) $("btn-colab-probe").disabled = !colabEnabled;
  if ($("btn-colab-stop")) $("btn-colab-stop").disabled = isSleeping;
  if ($("btn-colab-wake")) $("btn-colab-wake").disabled = !colabEnabled || cState === "ready" || cState === "waking";
  $("node-card-colab")?.classList.toggle("is-active", cState === "waking" || cState === "running");

  syncDisabledNodesCollapse(wslEnabled, colabEnabled);

  // Fingerprint snap.models before touching <select> or #models-tbody — eliminates 3s SSE DOM thrashing!
  if (Array.isArray(snap.models)) {
    const fp = modelsFingerprint(snap.models);
    if (fp !== state.lastModelsFingerprint || prevColabEnabled !== state.colabEnabled) {
      state.lastModelsFingerprint = fp;
      state.models = snap.models;
      hooks.populateModelSelects();
      hooks.renderModelsTable({ patchOnly: true });
      syncOverviewOnboarding();
    }
  } else if (prevColabEnabled !== state.colabEnabled) {
    hooks.populateModelSelects();
    syncOverviewOnboarding();
  }
}

export function updateGlobalJobsBadge(
  activeJobs = state.lastOverviewActiveJobs,
  recentJobs = state.lastOverviewRecentJobs
) {
  const serverActive = Array.isArray(activeJobs)
    ? activeJobs.filter((j) => ["queued", "running", "cancelling"].includes(String(j?.status || "").toLowerCase()))
    : [];
  const activeIds = new Set(serverActive.map((j) => j.id));
  const localExtra = Object.values(state.activeJobs || {}).filter((id) => id && !activeIds.has(id));
  if (state.activeCatalogJobId && !activeIds.has(state.activeCatalogJobId)) {
    localExtra.push(state.activeCatalogJobId);
  }
  const totalActive = serverActive.length + localExtra.length;

  const recent = Array.isArray(recentJobs) ? recentJobs : [];
  const retryableCount = recent.filter(
    (j) => !state.pendingDeletedJobIds.has(j.id) && (j.fetch_retryable || j.delivery_state === "fetch_failed")
  ).length;

  let label = t("tasks.idle_pill", "任务");
  let tone = "idle";
  if (totalActive > 0) {
    tone = "active";
    const first = serverActive[0];
    const pct = first?.progress_pct != null ? `${Math.round(Number(first.progress_pct))}%` : "";
    const activeText = t("tasks.running_pill", { count: totalActive }, `${totalActive} 运行中`);
    const parts = [activeText];
    if (pct) parts.push(pct);
    else if (first?.step_info) parts.push(String(first.step_info).slice(0, 18));
    if (retryableCount > 0) {
      parts.push(t("tasks.retryable_short", { count: retryableCount }, `${retryableCount} 待取回`));
    }
    label = parts.join(" · ");
  } else if (retryableCount > 0) {
    tone = "warn";
    label = t("tasks.retryable_pill", { count: retryableCount }, `${retryableCount} 待取回`);
  }

  for (const [btnId, textId] of [
    ["global-active-jobs", "global-active-jobs-text"],
    ["mobile-active-jobs", "mobile-active-jobs-text"],
  ]) {
    const btn = $(btnId);
    const txt = $(textId);
    if (!btn) continue;
    btn.classList.toggle("is-active", tone === "active");
    btn.classList.toggle("is-warn", tone === "warn");
    if (txt) txt.textContent = label;
  }
}

export function renderLedgerRows(jobs = lastRenderedJobs) {
  lastRenderedJobs = jobs;
  const tbody = $("ledger-tbody");
  if (!tbody) return;
  const visible = jobs.filter((j) => !state.pendingDeletedJobIds.has(j.id));
  tbody.innerHTML = visible.length
    ? visible
        .map((j) => {
          const speed = j.tok_per_sec
            ? `${j.tok_per_sec.toFixed(1)} tok/s${j.ttft_ms ? ` · ${j.ttft_ms}ms` : ""}`
            : j.rtf
            ? `RTF ${j.rtf.toFixed(2)}`
            : j.duration_ms
            ? `${(j.duration_ms / 1000).toFixed(1)}s`
            : "-";
          const vram = j.peak_vram_mb
            ? `${Math.round(j.peak_vram_mb)} MiB${j.avg_power_w ? ` · ${j.avg_power_w.toFixed(0)}W` : ""}`
            : "-";
          const isFetchFailed = j.delivery_state === "fetch_failed";
          const statusHtml = isFetchFailed ? `${pill(j.status)} ${pill("fetch_failed")}` : pill(j.status);
          const retryBtn =
            j.fetch_retryable || isFetchFailed
              ? `<button type="button" class="link-btn" data-retry-fetch="${escapeAttr(j.id)}">${escapeHtml(
                  t("action.retry_fetch", "重新取回")
                )}</button>`
              : "";
          const delBtn =
            !["running", "queued", "cancelling"].includes(String(j.status || "").toLowerCase())
              ? `<button type="button" class="danger-link" data-del-job="${escapeAttr(j.id)}">${escapeHtml(
                  t("action.delete", "删除")
                )}</button>`
              : "";
          return `<tr data-ledger-job="${escapeAttr(j.id)}">
            <td class="mono-input"><button type="button" class="link-btn mono-input" data-open-job="${escapeAttr(j.id)}">${escapeHtml(j.id)}</button></td>
            <td><span class="pill">${escapeHtml(modalityLabel(j.modality))}</span></td>
            <td>${escapeHtml(j.node)}</td>
            <td>${escapeHtml(j.model)}</td>
            <td><div class="inline-actions">${statusHtml}</div></td>
            <td>${escapeHtml(speed)}</td>
            <td>${escapeHtml(vram)}</td>
            <td><div class="inline-actions">${retryBtn}${delBtn}</div></td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="8" class="empty-row">${escapeHtml(t("ledger.empty", "暂无任务记录"))}</td></tr>`;
}

export function markOverviewDirty() {
  if (state.activeView === "overview" && !document.hidden) {
    refreshOverview();
  } else {
    state.overviewDirty = true;
  }
  updateGlobalJobsBadge();
  if (isModalOpen("task-drawer-modal")) {
    refreshTaskDrawer();
  }
}

export function renderOverviewSummary(summary, today = state.lastOverviewToday) {
  if (!summary) return;
  const s = summary;
  const byMod = {};
  for (const row of s.by_modality || []) byMod[row.modality] = row;
  const chatCnt = (byMod.chat?.total_jobs || 0) + (byMod.vision?.total_jobs || 0);

  // Reconcile mediaTotal with ledger.rs & charts.js (image + video + music + voice)
  const allTimeMc = s.all_time_media_counts || today?.all_time_media_counts || null;
  const mediaTotal = allTimeMc
    ? sumMediaCounts(allTimeMc)
    : (byMod.image?.succeeded_jobs || 0) +
      (byMod.video?.succeeded_jobs || 0) +
      (byMod.music?.succeeded_jobs || 0) +
      (byMod.tts?.succeeded_jobs || 0) +
      (byMod.asr?.succeeded_jobs || 0) +
      (byMod.voice?.succeeded_jobs || 0);
  const todayMediaTotal = today?.media_counts ? sumMediaCounts(today.media_counts) : null;

  if ($("kpi-total-jobs")) $("kpi-total-jobs").textContent = String(s.total_jobs ?? 0);
  if ($("kpi-24h-sub")) {
    if (today && typeof today.jobs === "number") {
      $("kpi-24h-sub").textContent = t(
        "kpi.sub_today_24h",
        { today: today.jobs, last24h: s.last_24h_jobs ?? 0 },
        `今日 ${today.jobs} 次 · 近 24h ${s.last_24h_jobs ?? 0} 次`
      );
    } else {
      $("kpi-24h-sub").textContent = t(
        "kpi.sub_24h",
        { count: s.last_24h_jobs ?? 0 },
        `近 24 小时 ${s.last_24h_jobs ?? 0} 次`
      );
    }
  }

  if ($("kpi-tokens")) $("kpi-tokens").textContent = (s.total_completion_tokens ?? 0).toLocaleString();
  if ($("kpi-speed-sub")) {
    const speedPart = s.avg_tok_per_sec
      ? t("kpi.sub_speed", { speed: s.avg_tok_per_sec.toFixed(1) }, `均速 ${s.avg_tok_per_sec.toFixed(1)} tok/s`)
      : t("kpi.sub_no_speed", "暂无速率样本");
    const todayTokPart =
      today && typeof today.tokens === "number"
        ? t("kpi.sub_today_tokens", { tokens: today.tokens.toLocaleString() }, `今日 ${today.tokens.toLocaleString()}`)
        : "";
    $("kpi-speed-sub").textContent = [speedPart, todayTokPart].filter(Boolean).join(" · ");
  }

  if ($("kpi-ttft")) $("kpi-ttft").textContent = s.avg_ttft_ms ? `${Math.round(s.avg_ttft_ms)} ms` : "--";
  if ($("kpi-text-jobs-sub")) {
    const chatPart = t("kpi.sub_chat_count", { count: chatCnt }, `对话与识图 ${chatCnt} 次`);
    const voiceChars = Number(s.total_voice_chars ?? 0);
    const voicePart =
      voiceChars > 0
        ? t("kpi.sub_voice_chars", { chars: voiceChars.toLocaleString() }, `语音 ${voiceChars.toLocaleString()} 字`)
        : "";
    $("kpi-text-jobs-sub").textContent = [chatPart, voicePart].filter(Boolean).join(" · ");
  }

  if ($("kpi-gpu-sec")) $("kpi-gpu-sec").textContent = `${(s.total_gpu_seconds ?? 0).toFixed(1)}s`;
  if ($("kpi-media-sub")) {
    if (todayMediaTotal != null) {
      $("kpi-media-sub").textContent = t(
        "kpi.sub_media_window",
        { total: mediaTotal, today: todayMediaTotal },
        `媒体产出 ${mediaTotal} 件 · 今日 ${todayMediaTotal} 件`
      );
    } else {
      $("kpi-media-sub").textContent = t("kpi.sub_media_count", { count: mediaTotal }, `媒体产出 ${mediaTotal} 件`);
    }
  }
}

function syncChartsCompactClass() {
  const charts = state.overviewCharts || {};
  const hasMem = Array.isArray(charts.memory_series) && charts.memory_series.length > 0;
  const hasLlm = Array.isArray(charts.llm_series) && charts.llm_series.some((r) => Number(r.tok_per_sec) > 0);
  const hasMod =
    (Array.isArray(charts.modality_counts) && charts.modality_counts.some((r) => Number(r.total ?? r.succeeded ?? 0) > 0)) ||
    (Array.isArray(state.lastOverviewSummary?.by_modality) &&
      state.lastOverviewSummary.by_modality.some((r) => Number(r.total_jobs ?? 0) > 0));
  $("overview-charts")?.classList.toggle("is-all-empty", !hasMem && !hasLlm && !hasMod);
}

function renderChartsErrorPlaceholders(errInfo) {
  const html = renderInlineErrorHtml(errInfo, {
    resource: "charts",
    variant: "chart",
  });
  for (const [canvasId, pillsId] of [
    ["chart-memory", "chart-memory-pills"],
    ["chart-modality", "chart-modality-pills"],
    ["chart-llm", "chart-llm-pills"],
  ]) {
    const pillsEl = $(pillsId);
    if (pillsEl) pillsEl.innerHTML = "";
    const canvasEl = $(canvasId);
    if (canvasEl) canvasEl.innerHTML = html;
  }
  $("overview-charts")?.classList.remove("is-all-empty");
}

export function renderOverviewErrorState() {
  const banner = $("overview-error-banner");
  const ovState = getLoadState("overview");
  const chState = getLoadState("charts");

  if (ovState.status === "error") {
    const hasCached = Boolean(state.lastTelemetrySnap || state.lastOverviewSummary);
    if (banner) {
      banner.innerHTML = renderInlineErrorHtml(ovState.error, {
        resource: "overview",
        variant: "banner",
        titleKey: "error.overview_title",
        titleFallback: "无法加载算力总览数据",
        descKey: "error.overview_desc",
        descFallback: "本机网关暂时无响应，当前节点指标与图表未更新。请确认 Mira 服务已启动或检查连接设置。",
        showSettings: true,
        cached: hasCached,
      });
      banner.classList.remove("hidden");
    }
    if (!state.lastTelemetrySnap && $("mac-thermal")) {
      $("mac-thermal").className = "pill";
      $("mac-thermal").textContent = t("status.offline", "离线");
    }
  } else if (chState.status === "error" && state.overviewCharts) {
    if (banner) {
      banner.innerHTML = renderInlineErrorHtml(chState.error, {
        resource: "charts",
        variant: "banner",
        titleKey: "error.charts_refresh_title",
        titleFallback: "图表数据刷新失败",
        showSettings: chState.error?.kind === "auth",
        cached: true,
      });
      banner.classList.remove("hidden");
    }
  } else if (banner) {
    banner.classList.add("hidden");
    banner.innerHTML = "";
  }

  if (chState.status === "error" && !state.overviewCharts) {
    renderChartsErrorPlaceholders(chState.error);
  }
}

export function renderOverviewLocaleRefresh() {
  if (state.lastTelemetrySnap) renderTelemetry(state.lastTelemetrySnap);
  if (state.lastOverviewSummary) renderOverviewSummary(state.lastOverviewSummary, state.lastOverviewToday);
  if (getLoadState("charts").status !== "error" || state.overviewCharts) {
    renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
    syncChartsCompactClass();
  }
  renderOverviewErrorState();
  applyLedgerCollapseState();
  if (lastRenderedJobs.length) renderLedgerRows(lastRenderedJobs);
  updateGlobalJobsBadge();
  syncOverviewOnboarding();
  if (isModalOpen("task-drawer-modal")) renderTaskDrawerBody();
}

export async function refreshOverviewCharts() {
  setLoadState("charts", "loading");
  try {
    const chartsData = await apiJson("/api/overview/charts");
    state.overviewCharts = chartsData;
    setLoadState("charts", "ok");
    renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
    syncChartsCompactClass();
    renderOverviewErrorState();
  } catch (e) {
    const errInfo = classifyApiError(e);
    setLoadState("charts", "error", errInfo);
    console.error("overview charts refresh failed", e);
    renderOverviewErrorState();
  }
}

export async function refreshOverview(force = false) {
  if (!force && (document.hidden || state.activeView !== "overview")) {
    state.overviewDirty = true;
    return;
  }
  state.overviewDirty = false;
  setLoadState("overview", "loading");
  setLoadState("charts", "loading");
  try {
    const [overviewRes, chartsRes] = await Promise.allSettled([
      apiJson("/api/overview"),
      apiJson("/api/overview/charts"),
    ]);

    if (chartsRes.status === "fulfilled") {
      state.overviewCharts = chartsRes.value;
      setLoadState("charts", "ok");
    } else {
      setLoadState("charts", "error", classifyApiError(chartsRes.reason));
    }

    if (overviewRes.status !== "fulfilled") {
      const ovErr = classifyApiError(overviewRes.reason);
      setLoadState("overview", "error", ovErr);
      console.error("overview refresh failed", overviewRes.reason);
      if (chartsRes.status === "fulfilled") {
        renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
        syncChartsCompactClass();
      }
      renderOverviewErrorState();
      syncOverviewOnboarding();
      return;
    }

    const data = overviewRes.value;
    setLoadState("overview", "ok");
    state.lastOverviewSummary = data.summary || null;
    state.lastOverviewToday = data.today || null;
    state.lastOverviewActiveJobs = Array.isArray(data.active_jobs) ? data.active_jobs : [];
    state.lastOverviewRecentJobs = Array.isArray(data.recent_jobs) ? data.recent_jobs : [];

    renderTelemetry(data.telemetry);
    if (data.summary) renderOverviewSummary(data.summary, data.today);

    if (chartsRes.status === "fulfilled" || state.overviewCharts) {
      renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
      syncChartsCompactClass();
    }
    renderOverviewErrorState();

    const jobs = state.lastOverviewRecentJobs;
    const totalCount = data.summary?.total_jobs ?? jobs.length;
    if ($("ledger-count-badge")) $("ledger-count-badge").textContent = String(totalCount);
    applyLedgerCollapseState();
    renderLedgerRows(jobs);
    updateGlobalJobsBadge(state.lastOverviewActiveJobs, state.lastOverviewRecentJobs);
    syncOverviewOnboarding();
  } catch (e) {
    const errInfo = classifyApiError(e);
    setLoadState("overview", "error", errInfo);
    if (getLoadState("charts").status === "loading") {
      setLoadState("charts", "error", errInfo);
    }
    console.error("overview refresh failed", e);
    renderOverviewErrorState();
    syncOverviewOnboarding();
  }
}

/* --- Global Task Drawer --- */
function renderTaskDrawerItem(job, mode) {
  const shortModel = String(job.model || "").split("/").pop() || job.id;
  const pct = job.progress_pct != null ? Math.max(0, Math.min(100, Number(job.progress_pct))) : null;
  const isRetryable = Boolean(job.fetch_retryable || job.delivery_state === "fetch_failed");
  const isActive = mode === "active";
  const subParts = [job.node, job.duration_ms ? `${(job.duration_ms / 1000).toFixed(1)}s` : ""].filter(Boolean);
  const metaRight = subParts.join(" · ");
  const rawSub = String(job.step_info || job.error || "").trim();
  const subLine = rawSub && rawSub !== metaRight ? rawSub : "";

  return `<div class="task-drawer-item${isRetryable ? " is-retryable" : ""}" data-drawer-job="${escapeAttr(job.id)}">
    <div class="task-drawer-item-top">
      <div class="inline-actions">
        <span class="pill">${escapeHtml(modalityLabel(job.modality))}</span>
        <strong class="task-drawer-model" title="${escapeAttr(job.model || job.id)}">${escapeHtml(shortModel)}</strong>
      </div>
      <div class="inline-actions">
        ${isRetryable ? pill("fetch_failed") : pill(job.status)}
      </div>
    </div>
    <div class="task-drawer-meta">
      <span class="mono-input">${escapeHtml(job.id)}</span>
      ${subParts.length ? `<span>${escapeHtml(subParts.join(" · "))}</span>` : ""}
    </div>
    ${subLine ? `<div class="task-drawer-sub">${escapeHtml(subLine)}</div>` : ""}
    ${isActive && pct != null ? `<div class="meter"><div class="meter-bar amber" style="width:${pct.toFixed(0)}%"></div></div>` : ""}
    <div class="task-drawer-actions">
      <button type="button" class="btn-soft" data-drawer-open-job="${escapeAttr(job.id)}">${escapeHtml(t("tasks.open", "打开"))}</button>
      ${isActive ? `<button type="button" class="btn-ghost-danger" data-drawer-cancel-job="${escapeAttr(job.id)}">${escapeHtml(t("action.cancel", "取消"))}</button>` : ""}
      ${isRetryable ? `<button type="button" class="btn-cta task-drawer-cta" data-drawer-retry-fetch="${escapeAttr(job.id)}">${escapeHtml(t("action.retry_fetch", "重新取回"))}</button>` : ""}
    </div>
  </div>`;
}

function renderTaskDrawerBody() {
  const body = $("task-drawer-body");
  if (!body) return;
  const active = Array.isArray(state.lastOverviewActiveJobs) ? state.lastOverviewActiveJobs : [];
  const history = (Array.isArray(state.lastOverviewRecentJobs) ? state.lastOverviewRecentJobs : []).filter(
    (j) => !state.pendingDeletedJobIds.has(j.id)
  );
  const activeIds = new Set(active.map((j) => j.id));
  const retryable = history.filter(
    (j) => !activeIds.has(j.id) && (j.fetch_retryable || j.delivery_state === "fetch_failed")
  );
  const retryIds = new Set(retryable.map((j) => j.id));
  const recent = history.filter((j) => !activeIds.has(j.id) && !retryIds.has(j.id)).slice(0, 15);

  const sections = [];
  if (active.length) {
    sections.push(`<div class="task-drawer-group">
      <div class="task-drawer-group-head"><span>${escapeHtml(t("tasks.group_active", "进行中"))}</span><span class="pill pill-amber">${active.length}</span></div>
      ${active.map((j) => renderTaskDrawerItem(j, "active")).join("")}
    </div>`);
  }
  if (retryable.length) {
    sections.push(`<div class="task-drawer-group">
      <div class="task-drawer-group-head"><span>${escapeHtml(t("tasks.group_retryable", "待取回（可重试下载）"))}</span><span class="pill pill-amber">${retryable.length}</span></div>
      ${retryable.map((j) => renderTaskDrawerItem(j, "retryable")).join("")}
    </div>`);
  }
  if (recent.length) {
    sections.push(`<div class="task-drawer-group">
      <div class="task-drawer-group-head"><span>${escapeHtml(t("tasks.group_recent", "最近任务"))}</span><span class="pill">${recent.length}</span></div>
      ${recent.map((j) => renderTaskDrawerItem(j, "recent")).join("")}
    </div>`);
  }

  body.innerHTML = sections.length
    ? sections.join("")
    : `<div class="empty-canvas"><div class="empty-title">${escapeHtml(t("tasks.empty_title", "暂无活动任务"))}</div><div class="empty-sub">${escapeHtml(t("tasks.empty_sub", "发起对话、生图、生视频或音乐创作后，可在此实时查看进度与恢复传输。"))}</div></div>`;
}

export async function refreshTaskDrawer() {
  const body = $("task-drawer-body");
  try {
    const data = await apiJson("/api/jobs?limit=30");
    state.lastOverviewActiveJobs = Array.isArray(data.active) ? data.active : [];
    state.lastOverviewRecentJobs = Array.isArray(data.history) ? data.history : [];
    updateGlobalJobsBadge(state.lastOverviewActiveJobs, state.lastOverviewRecentJobs);
    renderTaskDrawerBody();
  } catch (err) {
    if (body) {
      body.innerHTML = `<div class="empty-row">${escapeHtml(err.message)}</div>`;
    }
  }
}

export async function openTaskDrawer() {
  renderTaskDrawerBody();
  openModal("task-drawer-modal", { focusEl: $("btn-task-drawer-close") });
  await refreshTaskDrawer();
}

export function softDeleteJobAsset(jobId, modality = null) {
  if (!jobId || state.pendingDeletedJobIds.has(jobId)) return;
  state.pendingDeletedJobIds.add(jobId);

  // Optimistically remove from DOM immediately
  document.querySelectorAll(`[data-asset-card="${CSS.escape(jobId)}"], [data-ledger-job="${CSS.escape(jobId)}"]`).forEach((el) => {
    el.classList.add("hidden");
  });

  scheduleSoftDelete({
    key: `job:${jobId}`,
    message: t("toast.deleted_job", { id: jobId }, `已移除任务 ${jobId}`),
    commit: async () => {
      await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      state.pendingDeletedJobIds.delete(jobId);
      delete state.galleryById[jobId];
      markOverviewDirty();
      if (modality) hooks.refreshGallery(modality);
    },
    rollback: () => {
      state.pendingDeletedJobIds.delete(jobId);
      document.querySelectorAll(`[data-asset-card="${CSS.escape(jobId)}"], [data-ledger-job="${CSS.escape(jobId)}"]`).forEach((el) => {
        el.classList.remove("hidden");
      });
    },
  });
}

export function connectTelemetrySse() {
  if (telemetryEs) {
    try {
      telemetryEs.close();
    } catch {
      // noop
    }
  }
  const es = new EventSource("/api/telemetry/stream");
  telemetryEs = es;

  es.addEventListener("telemetry", (ev) => {
    const ind = $("sse-indicator");
    ind?.classList.remove("is-reconnecting");
    if ($("sse-text")) $("sse-text").textContent = t("status.live", "实时连接");
    try {
      renderTelemetry(JSON.parse(ev.data));
    } catch {
      // ignore malformed frame
    }
  });

  es.onerror = () => {
    $("sse-indicator")?.classList.add("is-reconnecting");
    if ($("sse-text")) $("sse-text").textContent = t("status.reconnecting", "重连中...");
  };
}

export function bindOverviewEvents() {
  $("btn-refresh-overview")?.addEventListener("click", () => refreshOverview(true));
  $("btn-toggle-ledger")?.addEventListener("click", toggleLedgerCollapse);

  $("btn-overview-configure-models")?.addEventListener("click", () => {
    hooks.switchView("models");
    document.querySelector('#models-tabs .seg-tab[data-mtab="local"]')?.click();
  });

  $("btn-toggle-disabled-nodes")?.addEventListener("click", () => {
    state.disabledNodesExpanded = !state.disabledNodesExpanded;
    const snap = state.lastTelemetrySnap;
    syncDisabledNodesCollapse(Boolean(snap?.wsl?.enabled), Boolean(snap?.colab?.enabled));
  });

  $("btn-overview-add-compute")?.addEventListener("click", () => {
    hooks.switchView("models");
    document.querySelector('#models-tabs .seg-tab[data-mtab="nodes"]')?.click();
  });

  $("global-active-jobs")?.addEventListener("click", () => {
    hooks.closeMobileNav?.();
    openTaskDrawer();
  });
  $("mobile-active-jobs")?.addEventListener("click", () => {
    hooks.closeMobileNav?.();
    openTaskDrawer();
  });
  $("btn-task-drawer-close")?.addEventListener("click", () => closeModal("task-drawer-modal"));
  $("btn-task-drawer-refresh")?.addEventListener("click", () => refreshTaskDrawer());
  $("task-drawer-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "task-drawer-modal") closeModal("task-drawer-modal");
  });

  $("task-drawer-body")?.addEventListener("click", async (e) => {
    const openBtn = e.target.closest("button[data-drawer-open-job]");
    if (openBtn) {
      const jid = openBtn.dataset.drawerOpenJob;
      closeModal("task-drawer-modal");
      await hooks.openJobById(jid);
      return;
    }
    const cancelBtn = e.target.closest("button[data-drawer-cancel-job]");
    if (cancelBtn) {
      const jid = cancelBtn.dataset.drawerCancelJob;
      cancelBtn.disabled = true;
      try {
        await apiJson(`/api/jobs/${encodeURIComponent(jid)}/cancel`, { method: "POST" });
        showToast({ message: t("toast.job_cancelling", { id: jid }, `已发送取消请求: ${jid}`), type: "ok" });
        await refreshTaskDrawer();
        markOverviewDirty();
      } catch (err) {
        showToast({ message: err.message, type: "error" });
      } finally {
        if (cancelBtn.isConnected) cancelBtn.disabled = false;
      }
      return;
    }
    const retryBtn = e.target.closest("button[data-drawer-retry-fetch]");
    if (retryBtn) {
      const jid = retryBtn.dataset.drawerRetryFetch;
      retryBtn.disabled = true;
      try {
        await hooks.retryFetchJob(jid);
        await refreshTaskDrawer();
      } finally {
        if (retryBtn.isConnected) retryBtn.disabled = false;
      }
    }
  });

  $("btn-probe-wsl")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/wsl/probe");
      refreshOverview(true);
    } catch (e) {
      showToast({ message: e.message, type: "error" });
    }
  });

  $("btn-wsl-unload")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/wsl/unload", { method: "POST" });
      showToast({ message: t("toast.wsl_released", "已释放 WSL 显存"), type: "ok" });
      refreshOverview(true);
    } catch (e) {
      showToast({ message: e.message, type: "error" });
    }
  });

  $("btn-colab-probe")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/colab/status");
      refreshOverview(true);
    } catch (e) {
      showToast({ message: e.message, type: "error" });
    }
  });

  $("btn-colab-wake")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/colab/wake", { method: "POST", body: "{}" });
      showToast({ message: t("toast.colab_waking", "正在唤醒 Colab 节点"), type: "ok" });
      refreshOverview(true);
    } catch (e) {
      showToast({ message: e.message, type: "error" });
    }
  });

  $("btn-colab-stop")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/colab/stop", { method: "POST", body: "{}" });
      showToast({ message: t("toast.colab_sleeping", "已发送 Colab 休眠指令"), type: "ok" });
      refreshOverview(true);
    } catch (e) {
      showToast({ message: e.message, type: "error" });
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      if (state.lastTelemetrySnap) renderTelemetry(state.lastTelemetrySnap);
      if (state.overviewDirty && state.activeView === "overview") {
        refreshOverview(true);
      }
    }
  });
}
