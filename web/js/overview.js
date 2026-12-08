import { state, $, escapeHtml, escapeAttr, hooks, modelsFingerprint } from "./state.js";
import { t, modalityLabel, pill, normalizeStatusKey } from "./i18n.js";
import { apiJson } from "./api.js";
import { renderOverviewCharts } from "./charts.js";
import { showToast, scheduleSoftDelete } from "./modal.js";

let telemetryEs = null;
let lastRenderedJobs = [];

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
    $("mac-thermal").textContent = th === "nominal" ? t("status.nominal", "正常") : th;
  }

  const macInflight = Array.isArray(snap.models) && snap.models.some((m) => Number(m.inflight || 0) > 0);
  $("node-card-mac")?.classList.toggle("is-active", Boolean(macInflight || state.activeJobs.music));

  const wsl = snap.wsl || {};
  const wBadge = $("wsl-badge");
  if (wBadge) {
    if (!wsl.enabled) {
      wBadge.className = "pill";
      wBadge.textContent = t("status.disabled", "未启用");
      $("wsl-vram-stat").textContent = "--";
      $("wsl-gpu-sub").textContent = t("overview.wsl_disabled", "未启用远端 WSL 节点");
    } else if (wsl.reachable) {
      wBadge.className = wsl.active_job_id ? "pill pill-amber" : "pill pill-green";
      wBadge.textContent = wsl.active_job_id ? t("status.running", "运行中") : t("status.online", "在线");
      $("wsl-gpu-main").textContent = (wsl.gpu_name || "WSL CUDA").replace("NVIDIA GeForce ", "");
      $("wsl-vram-stat").textContent = `${Math.round(wsl.vram_used_mb)} / ${Math.round(wsl.vram_total_mb)} MiB`;
      const vPct = wsl.vram_total_mb > 0 ? Math.min(100, (wsl.vram_used_mb / wsl.vram_total_mb) * 100) : 0;
      $("wsl-vram-bar").style.width = `${vPct.toFixed(1)}%`;
      $("wsl-gpu-sub").textContent = `${Math.round(wsl.gpu_util_pct)}% · ${Math.round(wsl.temp_c)}°C · ${Number(wsl.power_w || 0).toFixed(1)} W`;
    } else {
      wBadge.className = "pill pill-red";
      wBadge.textContent = t("status.offline", "离线");
      $("wsl-vram-stat").textContent = "--";
      $("wsl-gpu-sub").textContent = t("overview.wsl_offline", "远端主机不可达");
    }
  }
  $("node-card-wsl")?.classList.toggle("is-active", Boolean(wsl.active_job_id));

  const colab = snap.colab || {};
  const prevColabEnabled = state.colabEnabled;
  state.colabEnabled = Boolean(colab.enabled);
  const cState = normalizeStatusKey(colab.state || "disabled");
  const cBadge = $("colab-badge");
  if (cBadge) {
    cBadge.className = cState === "ready" ? "pill pill-green" : colab.enabled ? "pill pill-amber" : "pill";
    cBadge.textContent = t(`status.${cState}`, cState);
  }
  if ($("colab-cu-main")) {
    $("colab-cu-main").textContent =
      colab.cu_balance != null
        ? `${Number(colab.cu_balance).toFixed(1)} CU`
        : colab.enabled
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
      (colab.enabled
        ? t("overview.colab_gate_ready", "18788 Gate 已就绪")
        : t("overview.colab_enable_hint", "可在算力节点中配置 Colab 网关"));
  }
  const isSleeping = !colab.enabled || ["sleeping", "offline", "stopped", "disabled"].includes(cState);
  if ($("btn-colab-stop")) $("btn-colab-stop").disabled = isSleeping;
  if ($("btn-colab-wake")) $("btn-colab-wake").disabled = !colab.enabled || cState === "ready" || cState === "waking";
  $("node-card-colab")?.classList.toggle("is-active", cState === "waking" || cState === "running");

  // Fingerprint snap.models before touching <select> or #models-tbody — eliminates 3s SSE DOM thrashing!
  if (Array.isArray(snap.models)) {
    const fp = modelsFingerprint(snap.models);
    if (fp !== state.lastModelsFingerprint || prevColabEnabled !== state.colabEnabled) {
      state.lastModelsFingerprint = fp;
      state.models = snap.models;
      hooks.populateModelSelects();
      hooks.renderModelsTable({ patchOnly: true });
    }
  } else if (prevColabEnabled !== state.colabEnabled) {
    hooks.populateModelSelects();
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
          return `<tr data-ledger-job="${escapeAttr(j.id)}">
            <td class="mono-input">${escapeHtml(j.id)}</td>
            <td><span class="pill">${escapeHtml(modalityLabel(j.modality))}</span></td>
            <td>${escapeHtml(j.node)}</td>
            <td>${escapeHtml(j.model)}</td>
            <td>${pill(j.status)}</td>
            <td>${escapeHtml(speed)}</td>
            <td>${escapeHtml(vram)}</td>
            <td>${j.status !== "running" ? `<button type="button" class="danger-link" data-del-job="${escapeAttr(j.id)}">${escapeHtml(t("action.delete", "删除"))}</button>` : ""}</td>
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
}

export function renderOverviewSummary(summary) {
  if (!summary) return;
  const s = summary;
  const byMod = {};
  for (const row of s.by_modality || []) byMod[row.modality] = row;
  const chatCnt = (byMod.chat?.total_jobs || 0) + (byMod.vision?.total_jobs || 0);
  const imgCnt = byMod.image?.succeeded_jobs || 0;
  const vidCnt = byMod.video?.succeeded_jobs || 0;
  const musCnt = byMod.music?.succeeded_jobs || 0;
  const mediaTotal = imgCnt + vidCnt + musCnt;

  if ($("kpi-total-jobs")) $("kpi-total-jobs").textContent = String(s.total_jobs ?? 0);
  if ($("kpi-24h-sub")) {
    $("kpi-24h-sub").textContent = t(
      "kpi.sub_24h",
      { count: s.last_24h_jobs ?? 0 },
      `近 24 小时 ${s.last_24h_jobs ?? 0} 次`
    );
  }
  if ($("kpi-tokens")) $("kpi-tokens").textContent = (s.total_completion_tokens ?? 0).toLocaleString();
  if ($("kpi-speed-sub")) {
    $("kpi-speed-sub").textContent = s.avg_tok_per_sec
      ? t("kpi.sub_speed", { speed: s.avg_tok_per_sec.toFixed(1) }, `均速 ${s.avg_tok_per_sec.toFixed(1)} tok/s`)
      : t("kpi.sub_no_speed", "暂无速率样本");
  }
  if ($("kpi-ttft")) $("kpi-ttft").textContent = s.avg_ttft_ms ? `${Math.round(s.avg_ttft_ms)} ms` : "--";
  if ($("kpi-text-jobs-sub")) {
    $("kpi-text-jobs-sub").textContent = t(
      "kpi.sub_chat_count",
      { count: chatCnt },
      `对话与识图 ${chatCnt} 次`
    );
  }
  if ($("kpi-gpu-sec")) $("kpi-gpu-sec").textContent = `${(s.total_gpu_seconds ?? 0).toFixed(1)}s`;
  if ($("kpi-media-sub")) {
    $("kpi-media-sub").textContent = t(
      "kpi.sub_media_count",
      { count: mediaTotal },
      `媒体产出 ${mediaTotal} 件`
    );
  }
}

export function renderOverviewLocaleRefresh() {
  if (state.lastTelemetrySnap) renderTelemetry(state.lastTelemetrySnap);
  if (state.lastOverviewSummary) renderOverviewSummary(state.lastOverviewSummary);
  renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
  applyLedgerCollapseState();
  if (lastRenderedJobs.length) renderLedgerRows(lastRenderedJobs);
}

export async function refreshOverview(force = false) {
  if (!force && (document.hidden || state.activeView !== "overview")) {
    state.overviewDirty = true;
    return;
  }
  state.overviewDirty = false;
  try {
    const [overviewRes, chartsRes] = await Promise.allSettled([
      apiJson("/api/overview"),
      apiJson("/api/overview/charts"),
    ]);
    if (overviewRes.status !== "fulfilled") throw overviewRes.reason;
    const data = overviewRes.value;
    state.lastOverviewSummary = data.summary || null;
    if (chartsRes.status === "fulfilled") {
      state.overviewCharts = chartsRes.value;
    }

    renderTelemetry(data.telemetry);
    if (data.summary) renderOverviewSummary(data.summary);
    renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);

    const jobs = data.recent_jobs || [];
    const totalCount = data.summary?.total_jobs ?? jobs.length;
    if ($("ledger-count-badge")) $("ledger-count-badge").textContent = String(totalCount);
    applyLedgerCollapseState();
    renderLedgerRows(jobs);
  } catch (e) {
    console.error("overview refresh failed", e);
  }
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
