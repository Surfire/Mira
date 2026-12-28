import {
  state,
  $,
  escapeHtml,
  escapeAttr,
  canonicalNodeKind as baseCanonicalNodeKind,
  hooks,
  applyModelSnapshot,
  getLoadState,
  beginLoad,
} from "./state.js";
import { t, modalityLabel, pill, normalizeStatusKey } from "./i18n.js";
import { apiJson, safeUrl, watchJobEvents } from "./api.js";
import { renderLoadNotice, submissionError } from "./errors.js";
import { openModal, closeModal, showToast, confirmDialog } from "./modal.js";
import { createRailController, attachHoldToConfirm, announceMotion } from "./motion.js";

let activeCatalogRails = [];
let deleteConfirmHold = null;
let colabPrepareHold = null;
let colabWakeHolds = [];

function clearCatalogRails() {
  for (const r of activeCatalogRails) r.destroy();
  activeCatalogRails = [];
}

function isDeletePlanPhysicalArmed() {
  return Boolean($("delete-plan-files")?.checked || $("delete-plan-permanent")?.checked);
}

function syncDeleteConfirmButtonLabel() {
  const btn = $("btn-delete-plan-confirm");
  if (!btn) return;
  const deleteFiles = Boolean($("delete-plan-files")?.checked);
  const permanent = Boolean($("delete-plan-permanent")?.checked);
  const label = permanent
    ? t("motion.hold_delete_permanent", "按住 0.8 秒永久删除")
    : deleteFiles
      ? t("motion.hold_delete_files", "按住 0.8 秒删除磁盘文件")
      : t("catalog.delete_confirm_btn", "确认执行");
  // Preserve .hold-rail child if present by updating text node cleanly
  const rail = btn.querySelector(":scope > .hold-rail");
  btn.textContent = label;
  if (rail) btn.prepend(rail);
  deleteConfirmHold?.sync();
}

function canonicalNodeKind(raw) {
  const k = String(raw || "").trim().toLowerCase();
  if (
    [
      "openai_provider",
      "openai-provider",
      "openai",
      "openai_compatible",
      "openai-compatible",
      "provider",
      "external",
    ].includes(k)
  ) {
    return "openai_provider";
  }
  return baseCanonicalNodeKind(raw);
}

const CLOUD_PROVIDER_PRESETS = {
  openai: { id: "openai", slug: "openai", label: "OpenAI", base_url: "https://api.openai.com/v1" },
  deepseek: { id: "deepseek", slug: "deepseek", label: "DeepSeek", base_url: "https://api.deepseek.com/v1" },
  gemini: {
    id: "gemini",
    slug: "gemini",
    label: "Google AI Studio",
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
  },
  openrouter: {
    id: "openrouter",
    slug: "openrouter",
    label: "OpenRouter",
    base_url: "https://openrouter.ai/api/v1",
  },
  custom: { id: "custom", slug: "custom_cloud", label: "", base_url: "" },
};

let pendingSelectRefresh = false;
let gpuShare = { target: 100, actual: null, mixed: false };
let gpuShareBusy = false;
let catalogModalityFilter = "all";
let catalogStateFilter = "all";
let catalogSearchQuery = "";
let addModelMode = "repo";
let activeDetailTarget = null;
let activeDeleteTarget = null;
let latestEvalByTarget = new Map();
const selectedCompareModels = new Map();
let activeDownloadPreview = null;
let previewRequest = null;
let activeEvalTarget = { mode: "single", node: "mac_local", modelId: "", runId: null };
let activeEvalWatch = null;
let activeEvalJobId = null;

function formatBytesHuman(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const gib = 1024 * 1024 * 1024;
  const mib = 1024 * 1024;
  const kib = 1024;
  if (n >= gib) return `${(n / gib).toFixed(2)} GB`;
  if (n >= mib) return `${(n / mib).toFixed(1)} MB`;
  if (n >= kib) return `${(n / kib).toFixed(1)} KB`;
  return `${Math.round(n)} B`;
}

function formatSpeedBps(bps) {
  const n = Number(bps);
  if (!Number.isFinite(n) || n <= 0) return "";
  const mib = 1024 * 1024;
  if (n >= mib) return `${(n / mib).toFixed(1)} MB/s`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KB/s`;
  return `${Math.round(n)} B/s`;
}

function formatEtaSecs(secs) {
  const n = Number(secs);
  if (!Number.isFinite(n) || n < 0) return "";
  const s = Math.round(n);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${String(rem).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function evalKey(node, modelId) {
  return JSON.stringify([String(node || "mac_local").toLowerCase(), modelId]);
}

function selectEvalTarget(cb) {
  const id = cb.dataset.selectModelId;
  const node = cb.dataset.selectModelNode || "mac_local";
  const key = evalKey(node, id);
  if (cb.checked) selectedCompareModels.set(key, { id, node });
  else selectedCompareModels.delete(key);
}

function evalSuiteLabel(run) {
  return run.modality === "asr" ? t("eval.asr_check", "ASR 连通性检查") : run.suite || "--";
}

function syncCompareSelectedButton() {
  const toggle = $("catalog-select-all");
  if (toggle) {
    const rows = document.querySelectorAll("#models-tbody input[data-select-model-id]");
    const checked = Array.from(rows).filter((cb) => cb.checked).length;
    toggle.disabled = !rows.length;
    toggle.checked = checked > 0 && checked === rows.length;
    toggle.indeterminate = checked > 0 && checked < rows.length;
  }
  const btn = $("btn-compare-selected");
  if (!btn) return;
  const count = selectedCompareModels.size;
  btn.classList.toggle("hidden", count === 0);
  btn.disabled = count < 2;
  btn.textContent =
    count > 0
      ? t("catalog.compare_selected_count", { count }, `对比已选 (${count})`)
      : t("catalog.compare_selected", "对比已选模型");
}

function renderEvalBadgeHtml(modelId, node) {
  const ev = latestEvalByTarget.get(evalKey(node, modelId));
  if (!ev) return "";
  const passed = Number(ev.passed_cases ?? 0);
  const total = Number(ev.total_cases ?? 0);
  const tps = Number(ev.median_decode_tok_per_sec);
  const ttft = Number(ev.median_ttft_ms);
  const parts = [];
  if (ev.modality === "asr") parts.push(evalSuiteLabel(ev));
  if (total > 0) parts.push(`${passed}/${total}`);
  if (Number.isFinite(tps) && tps > 0) parts.push(`${Math.round(tps)} tok/s`);
  else if (Number.isFinite(ttft) && ttft > 0) parts.push(`${Math.round(ttft)} ms`);
  if (!parts.length && ev.status) parts.push(String(ev.status));
  const allPass = total > 0 && passed === total;
  const cls = ev.contended
    ? "is-contended"
    : allPass
    ? "is-pass"
    : total > 0 && passed < total
    ? "is-fail"
    : "";
  const tip = `${t("eval.latest_label", "最后实测")}: ${parts.join(" · ")}${ev.contended ? " (contended)" : ""}`;
  return `<button type="button" class="eval-badge ${cls}" title="${escapeAttr(tip)}" data-eval-open-run="${escapeAttr(
    ev.id || ""
  )}" data-model-test-id="${escapeAttr(modelId)}" data-model-test-node="${escapeAttr(node || "mac_local")}">${escapeHtml(
    parts.join(" · ")
  )}${ev.contended ? " ⚠" : ""}</button>`;
}

function normalizeGpuShare(raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return 100;
  return Math.max(50, Math.min(100, Math.round(n)));
}

function syncGpuSharePills() {
  const group = $("mac-energy-pills");
  if (!group) return;
  const { target, actual, mixed } = gpuShare;
  const preset = mixed ? null : actual;
  const hint = $("mac-energy-hint");
  if (hint) {
    if (mixed) hint.textContent = t("catalog.energy_mixed", { target });
    else if (actual != null && actual !== target) hint.textContent = t("catalog.energy_live", { actual, target });
    else if (actual == null || ![50, 75, 100].includes(actual)) hint.textContent = t("catalog.energy_target", { target });
    else hint.textContent = t("catalog.energy_hint");
  }
  group.querySelectorAll("button[data-gpu-share]").forEach((btn) => {
    const val = Number(btn.dataset.gpuShare);
    const active = val === preset;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
    btn.disabled = gpuShareBusy;
  });
}

/**
 * Resolve display metadata for a catalog node ID, preferring live node labels
 * from `state.nodes` instead of hardcoding all SSH nodes as "WSL CUDA".
 */
export function catalogNodeMeta(node, nodesList = state.nodes) {
  const raw = String(node || "").trim();
  const k = raw.toLowerCase();
  const nodes = Array.isArray(nodesList) ? nodesList : [];
  const matched = nodes.find((n) => String(n.id || "").toLowerCase() === k);
  const kind = matched ? canonicalNodeKind(matched.kind) : null;

  if (k === "mac_local" || k === "local_mac" || kind === "local_mac") {
    const label = matched?.label || t("catalog.node_mac", "本机 Mac");
    return { key: matched?.id || "mac_local", filterKey: "mac_local", cls: "is-mac", label, short: "Mac" };
  }
  if (k === "colab" || k === "colab_gate" || kind === "colab_gate") {
    const label = matched?.label || t("catalog.node_colab", "云端 Colab");
    return { key: "colab", filterKey: "colab", cls: "is-colab", label, short: "Colab" };
  }
  if (kind === "openai_provider" || ["openai", "deepseek", "gemini", "openrouter"].includes(k) || k === "cloud") {
    const presetLabel = CLOUD_PROVIDER_PRESETS[k]?.label;
    const label = matched?.label || presetLabel || raw || t("catalog.node_cloud", "云端 API");
    const short = label.length > 16 ? `${label.slice(0, 14)}…` : label;
    return { key: matched?.id || raw || "cloud", filterKey: "cloud", cls: "is-colab", label, short };
  }
  if (matched) {
    const label = matched.label || matched.id;
    const short =
      String(matched.id).toLowerCase() === "wsl_cuda" && !matched.label
        ? "WSL"
        : label.length > 18
        ? `${label.slice(0, 16)}…`
        : label;
    return { key: matched.id, filterKey: "wsl_cuda", cls: "is-wsl", label, short };
  }
  if (!raw || k === "wsl_cuda") {
    return { key: "wsl_cuda", filterKey: "wsl_cuda", cls: "is-wsl", label: t("catalog.node_wsl", "远端 WSL"), short: "WSL" };
  }
  return { key: raw, filterKey: "wsl_cuda", cls: "is-wsl", label: raw, short: raw };
}

export function findNodeRecord(nodeId, nodesList = state.nodes) {
  const raw = String(nodeId || "").trim();
  const low = raw.toLowerCase();
  const nodes = Array.isArray(nodesList) ? nodesList : [];
  if (!nodes.length || !low) return null;
  const exact = nodes.find((n) => String(n.id || "").toLowerCase() === low);
  if (exact) return exact;
  if (low === "mac_local" || low === "local_mac") {
    return nodes.find((n) => canonicalNodeKind(n.kind) === "local_mac") || null;
  }
  if (low === "colab" || low === "colab_gate") {
    return nodes.find((n) => canonicalNodeKind(n.kind) === "colab_gate") || null;
  }
  if (low === "wsl_cuda") {
    return (
      nodes.find((n) => canonicalNodeKind(n.kind) === "remote_ssh" && n.enabled !== false) ||
      nodes.find((n) => canonicalNodeKind(n.kind) === "remote_ssh") ||
      null
    );
  }
  return null;
}

export function getNodeReadiness(nodeId) {
  const low = String(nodeId || "").trim().toLowerCase();
  const rec = findNodeRecord(nodeId);
  if (rec) {
    if (rec.enabled === false) {
      return {
        enabled: false,
        state: "disabled",
        label: t("studio.readiness_disabled", "未启用"),
        node: rec,
      };
    }
    const st = normalizeStatusKey(rec.status || "online");
    const ready = ["online", "ready", "running", "loaded"].includes(st);
    return {
      enabled: true,
      state: ready ? "ready" : "prepare",
      label: ready ? t("studio.readiness_ready", "可运行") : t("studio.readiness_prepare", "需准备"),
      node: rec,
    };
  }
  // Fallback before /api/nodes completes using live telemetry snapshot
  if (low === "mac_local" || low === "local_mac") {
    return { enabled: true, state: "ready", label: t("studio.readiness_ready", "可运行"), node: null };
  }
  const snap = state.lastTelemetrySnap;
  if (low === "colab" || low === "colab_gate") {
    const enabled = Boolean(state.colabEnabled || snap?.colab?.enabled);
    if (!enabled) {
      return { enabled: false, state: "disabled", label: t("studio.readiness_disabled", "未启用"), node: null };
    }
    const ready = normalizeStatusKey(snap?.colab?.state || "") === "ready";
    return {
      enabled: true,
      state: ready ? "ready" : "prepare",
      label: ready ? t("studio.readiness_ready", "可运行") : t("studio.readiness_prepare", "需准备"),
      node: null,
    };
  }
  if (snap?.wsl && snap.wsl.enabled === false) {
    return { enabled: false, state: "disabled", label: t("studio.readiness_disabled", "未启用"), node: null };
  }
  if (snap?.wsl?.enabled) {
    const ready = Boolean(snap.wsl.reachable);
    return {
      enabled: true,
      state: ready ? "ready" : "prepare",
      label: ready ? t("studio.readiness_ready", "可运行") : t("studio.readiness_prepare", "需准备"),
      node: null,
    };
  }
  return { enabled: true, state: "prepare", label: t("studio.readiness_prepare", "需准备"), node: null };
}

function hasEnabledRemoteSshNode() {
  if (Array.isArray(state.nodes) && state.nodes.length) {
    return state.nodes.some((n) => canonicalNodeKind(n.kind) === "remote_ssh" && n.enabled !== false);
  }
  return Boolean(state.lastTelemetrySnap?.wsl?.enabled);
}

function isColabNodeEnabled() {
  if (Array.isArray(state.nodes) && state.nodes.length) {
    return state.nodes.some((n) => canonicalNodeKind(n.kind) === "colab_gate" && n.enabled !== false);
  }
  if (state.colabEnabled) return true;
  if (state.v1Models.some((m) => m.owned_by === "colab-vlm" || String(m.id || "").startsWith("colab/"))) return true;
  return false;
}

export function syncCatalogToolbarButtons() {
  const wslEnabled = hasEnabledRemoteSshNode();
  const colabEnabled = isColabNodeEnabled();

  const wslRefreshBtn = $("btn-catalog-refresh-wsl");
  if (wslRefreshBtn) {
    wslRefreshBtn.classList.toggle("hidden", !wslEnabled);
    wslRefreshBtn.disabled = !wslEnabled;
    wslRefreshBtn.title = wslEnabled
      ? ""
      : t("catalog.wsl_disabled_tip", "远端 WSL 节点未启用，请先在算力节点中配置并启用");
  }
  for (const id of ["btn-cache-refresh", "btn-cache-prune"]) {
    const b = $(id);
    if (!b) continue;
    b.disabled = !wslEnabled;
    b.title = wslEnabled
      ? ""
      : t("catalog.wsl_disabled_tip", "远端 WSL 节点未启用，请先在算力节点中配置并启用");
  }
  const colabBtn = $("btn-colab-prepare");
  if (colabBtn) {
    colabBtn.classList.toggle("hidden", !colabEnabled);
    colabBtn.disabled = !colabEnabled;
    colabBtn.title = colabEnabled
      ? t("catalog.sync_gdrive_tip", "免算力单元同步模型权重至 Google Drive")
      : t("catalog.colab_disabled_tip", "Colab 云端节点未启用，请先在算力节点中配置并启用");
  }
}

/**
 * Populate model <select> dropdowns; defer mutation while any target <select> is focused
 * so user dropdown interaction is never interrupted by background telemetry SSE.
 */
export function populateModelSelects() {
  const selectIds = ["img-enhance-model", "vid-enhance-model"];
  const activeEl = document.activeElement;
  if (activeEl && selectIds.includes(activeEl.id)) {
    pendingSelectRefresh = true;
    activeEl.addEventListener(
      "blur",
      () => {
        if (pendingSelectRefresh) {
          pendingSelectRefresh = false;
          populateModelSelects();
        }
      },
      { once: true }
    );
    return;
  }

  const chatEntries = [];
  const seen = new Set();

  for (const m of state.models) {
    if (!m.model_id || seen.has(m.model_id)) continue;
    seen.add(m.model_id);
    const caps = Array.isArray(m.capabilities) ? m.capabilities : [];
    const st = String(m.state || "").toLowerCase();
    chatEntries.push({
      id: m.model_id,
      label: m.model_id.split("/").pop(),
      group: "local",
      state: st === "loaded" || st === "running" || st === "ready" ? "ready" : st === "loading" ? "loading" : "cold",
      quant: m.quantization || "",
      supportsVision: Boolean(m.supports_vision || caps.includes("vision") || caps.includes("image")),
      supportsVideo: Boolean(m.supports_video || caps.includes("video")),
      isDefault: Boolean(m.is_default),
    });
  }

  let hasColabEntry = false;
  for (const m of state.v1Models) {
    const id = String(m?.id || "");
    if (!id || seen.has(id)) continue;
    if (m.owned_by === "colab-vlm" || id.startsWith("colab/")) {
      seen.add(id);
      hasColabEntry = true;
      const shortName = id.replace(/^colab\//, "");
      chatEntries.push({
        id,
        label: `Colab · ${shortName}`,
        group: "colab",
        state: m.on_demand === false ? "ready" : "cold",
        quant: "",
        supportsVision: true,
        supportsVideo: false,
        isDefault: false,
      });
      continue;
    }
    if (m.is_cloud || m.source === "cloud") {
      seen.add(id);
      const provId = String(m.node || m.owned_by || id.split("/")[0] || "cloud");
      const provMeta = catalogNodeMeta(provId);
      const shortModel = m.upstream_model || (id.startsWith(`${provId}/`) ? id.slice(provId.length + 1) : id);
      const visionLikely = /vision|vl|gpt-4o|gpt-4\.1|gemini|claude|omni|pixtral/i.test(shortModel);
      chatEntries.push({
        id,
        label: `${provMeta.short} · ${shortModel}`,
        group: "custom",
        state: "ready",
        quant: "",
        supportsVision: visionLikely,
        supportsVideo: false,
        isDefault: false,
      });
    }
  }

  for (const n of state.nodes) {
    if (canonicalNodeKind(n.kind) !== "openai_provider" || n.enabled === false) continue;
    const exposed = Array.isArray(n.exposed_models) ? n.exposed_models : [];
    const provMeta = catalogNodeMeta(n.id);
    for (const fullId of exposed) {
      const id = String(fullId || "");
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const shortModel = id.startsWith(`${n.id}/`) ? id.slice(n.id.length + 1) : id;
      const visionLikely = /vision|vl|gpt-4o|gpt-4\.1|gemini|claude|omni|pixtral/i.test(shortModel);
      chatEntries.push({
        id,
        label: `${provMeta.short} · ${shortModel}`,
        group: "custom",
        state: "ready",
        quant: "",
        supportsVision: visionLikely,
        supportsVideo: false,
        isDefault: false,
      });
    }
  }

  if (!hasColabEntry && isColabNodeEnabled()) {
    const reported = state.colabWorkbench?.vlm?.model;
    if (reported) {
      const id = reported.startsWith("colab/") ? reported : `colab/${reported}`;
      if (!seen.has(id)) {
        seen.add(id);
        const shortName = id.replace(/^colab\//, "");
        chatEntries.push({
          id,
          label: `Colab · ${shortName}`,
          group: "colab",
          state: "cold",
          quant: "",
          supportsVision: true,
          supportsVideo: false,
          isDefault: false,
        });
      }
    }
  }

  for (const m of state.catalog) {
    if (m.source !== "custom" || m.modality !== "chat") continue;
    const id = String(m.repo_or_url || m.id || "");
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const shortName = m.name || id.split("/").pop();
    chatEntries.push({
      id,
      label: shortName,
      group: "custom",
      state: "cold",
      quant: m.quantization || "",
      supportsVision: false,
      supportsVideo: false,
      isDefault: false,
    });
  }

  state.chatModelEntries = chatEntries;
  hooks.syncChatModels();

  for (const id of ["img-enhance-model", "vid-enhance-model"]) {
    const sel = $(id);
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = `<option value="">${escapeHtml(t("enhance.auto_model", "自动选择本地对话模型"))}</option>`;
    for (const m of state.models) {
      const shortName = m.model_id.split("/").pop();
      const opt = document.createElement("option");
      opt.value = m.model_id;
      opt.textContent = shortName;
      sel.appendChild(opt);
    }
    if (prev && state.models.some((m) => m.model_id === prev)) sel.value = prev;
  }
}

function getEffectiveCatalogItems() {
  const base = state.catalogLoaded
    ? [...state.catalog]
    : state.models.map((m) => ({
        id: m.model_id,
        name: m.model_id.split("/").pop(),
        node: "mac_local",
        modality: "chat",
        source: "discovered",
        repo_or_url: m.model_id,
        size_gb: null,
        status: m.state,
        pinned: Boolean(m.pinned),
        deletable: false,
        detail: [m.family, m.port ? `:${m.port}` : "", m.inflight ? `inflight ${m.inflight}` : ""].filter(Boolean).join(" · "),
      }));

  const seen = new Set(base.map((x) => `${String(x.node || "").toLowerCase()}::${String(x.id || "")}`));
  for (const n of state.nodes) {
    if (canonicalNodeKind(n.kind) !== "openai_provider" || n.enabled === false) continue;
    const exposed = Array.isArray(n.exposed_models) ? n.exposed_models : [];
    for (const fullId of exposed) {
      const id = String(fullId || "").trim();
      if (!id) continue;
      const dedupKey = `${String(n.id).toLowerCase()}::${id}`;
      if (seen.has(dedupKey)) continue;
      seen.add(dedupKey);
      const shortModel = id.startsWith(`${n.id}/`) ? id.slice(n.id.length + 1) : id;
      base.push({
        id,
        name: shortModel,
        node: n.id,
        modality: "chat",
        source: "cloud",
        repo_or_url: id,
        size_gb: null,
        status: "ready",
        runtime_state: "ready",
        install_state: "remote",
        pinned: false,
        deletable: false,
        supports_vision: /vision|vl|gpt-4o|gpt-4\.1|gemini|claude|omni|pixtral/i.test(shortModel),
        detail: [n.base_url || "", n.masked_api_key || ""].filter(Boolean).join(" · "),
      });
    }
  }
  return base;
}

function renderCatalogCounts(items) {
  let mac = 0;
  let wsl = 0;
  let colab = 0;
  let cloud = 0;
  for (const item of items) {
    const fk = catalogNodeMeta(item.node).filterKey;
    if (fk === "mac_local") mac += 1;
    else if (fk === "wsl_cuda") wsl += 1;
    else if (fk === "colab") colab += 1;
    else if (fk === "cloud") cloud += 1;
  }
  if ($("catalog-count-all")) $("catalog-count-all").textContent = String(items.length);
  if ($("catalog-count-mac")) $("catalog-count-mac").textContent = String(mac);
  if ($("catalog-count-wsl")) $("catalog-count-wsl").textContent = String(wsl);
  if ($("catalog-count-colab")) $("catalog-count-colab").textContent = String(colab);
  if ($("catalog-count-cloud")) $("catalog-count-cloud").textContent = String(cloud);
}

function renderStorageStrip() {
  const strip = $("catalog-storage-strip");
  if (!strip) return;
  const list = state.catalogSummary?.node_storage;
  if (!Array.isArray(list) || !list.length) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML = list
    .map((entry) => {
      const nMeta = catalogNodeMeta(entry.node);
      const used = Number(entry.used_gb);
      const free = Number(entry.free_gb);
      const total = Number(entry.total_gb);
      const count = Number(entry.model_count || 0);
      const hasUsed = Number.isFinite(used);
      const hasFree = Number.isFinite(free);
      const hasTotal = Number.isFinite(total) && total > 0;
      const pct = hasUsed && hasTotal ? Math.min(100, Math.max(0, (used / total) * 100)) : 0;
      const usedText =
        hasUsed && hasTotal
          ? t("catalog.storage_used_total", { used: used.toFixed(1), total: total.toFixed(1) }, `${used.toFixed(1)} / ${total.toFixed(1)} GB`)
          : hasUsed
          ? t("catalog.storage_used", { used: used.toFixed(1) }, `已用 ${used.toFixed(1)} GB`)
          : "--";
      const freeText = hasFree
        ? t("catalog.storage_free", { free: free.toFixed(1) }, `剩余 ${free.toFixed(1)} GB`)
        : "";
      const largest = Array.isArray(entry.largest_models) && entry.largest_models.length
        ? entry.largest_models
            .slice(0, 2)
            .map((x) => `${String(x.id || "").split("/").pop()} (${Number(x.size_gb || 0).toFixed(1)} GB)`)
            .join(" · ")
        : "";
      return `<div class="storage-node-card">
        <div class="storage-node-head">
          <span class="storage-node-name">${escapeHtml(nMeta.label)}</span>
          <span class="storage-node-count">${escapeHtml(t("catalog.storage_models", { count }, `${count} 个模型`))}</span>
        </div>
        <div class="storage-node-metrics">
          <span>${escapeHtml(usedText)}</span>
          ${freeText ? `<span class="storage-node-free">${escapeHtml(freeText)}</span>` : ""}
        </div>
        ${hasTotal ? `<div class="storage-node-meter"><div class="storage-node-meter-fill" style="width:${pct.toFixed(1)}%"></div></div>` : ""}
        ${largest ? `<div class="storage-node-largest" title="${escapeAttr(largest)}">${escapeHtml(t("catalog.storage_largest", "最大模型"))}: ${escapeHtml(largest)}</div>` : ""}
      </div>`;
    })
    .join("");
}

function findCatalogModel(node, id) {
  const items = getEffectiveCatalogItems();
  const nLow = String(node || "").toLowerCase();
  const idStr = String(id || "");
  return (
    items.find((x) => String(x.id) === idStr && String(x.node || "").toLowerCase() === nLow) ||
    items.find((x) => String(x.id) === idStr) ||
    null
  );
}

function matchesCatalogFilters(m, splashById) {
  const nodeFilter = state.catalogFilter || "all";
  if (nodeFilter !== "all") {
    const meta = catalogNodeMeta(m.node);
    if (meta.key !== nodeFilter && meta.filterKey !== nodeFilter) return false;
  }

  const nMeta = catalogNodeMeta(m.node);
  const splash = nMeta.filterKey === "mac_local" ? splashById.get(m.id) || splashById.get(m.repo_or_url) : null;
  const mod = String(m.modality || "chat").toLowerCase();
  const supportsVision = Boolean(
    m.supports_vision ||
      splash?.supports_vision ||
      m.mmproj_shared ||
      splash?.mmproj_shared ||
      m.vision_status === "ready" ||
      m.vision_status === "shared_mmproj" ||
      splash?.vision_status === "ready" ||
      splash?.vision_status === "shared_mmproj"
  );

  if (catalogModalityFilter !== "all") {
    if (catalogModalityFilter === "vision") {
      if (mod !== "vision" && !supportsVision) return false;
    } else if (catalogModalityFilter === "audio") {
      if (!["audio", "voice", "tts", "asr"].includes(mod)) return false;
    } else if (mod !== catalogModalityFilter) {
      return false;
    }
  }

  if (catalogStateFilter !== "all") {
    const st = normalizeStatusKey(splash ? splash.state : m.runtime_state || m.status || m.install_state || "stopped");
    const installSt = String(m.install_state || "").toLowerCase();
    if (catalogStateFilter === "running") {
      if (!["loaded", "running", "waking", "preparing"].includes(st)) return false;
    } else if (catalogStateFilter === "installed") {
      const isInstalled =
        installSt === "installed" ||
        ["loaded", "running", "released", "stopped", "cached", "ready", "local", "drive_verified"].includes(st);
      if (!isInstalled || installSt === "remote" || st === "remote") return false;
    } else if (catalogStateFilter === "remote") {
      if (!["remote", "sleeping", "drive_verified"].includes(st) && installSt !== "remote") return false;
    } else if (catalogStateFilter === "unavailable") {
      const unavail =
        ["unavailable", "offline", "failed", "error", "disabled", "missing"].includes(st) ||
        installSt === "unavailable" ||
        Boolean(m.last_error);
      if (!unavail) return false;
    }
  }

  const q = catalogSearchQuery.trim().toLowerCase();
  if (q) {
    const haystack = [
      m.name,
      m.id,
      m.repo_or_url,
      m.node,
      nMeta.label,
      m.modality,
      m.format || splash?.format,
      m.quantization || splash?.quantization,
      m.revision,
      m.variant,
      m.detail,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    if (!haystack.includes(q)) return false;
  }

  return true;
}

function buildModelRowCells(m, splashById) {
  const nMeta = catalogNodeMeta(m.node);
  const splash = nMeta.filterKey === "mac_local" ? splashById.get(m.id) || splashById.get(m.repo_or_url) : null;
  const isSplash = Boolean(splash) || (nMeta.filterKey === "mac_local" && m.source === "discovered" && m.modality === "chat");
  const status = normalizeStatusKey(splash ? splash.state : m.runtime_state || m.status || "stopped");
  const isPinned = splash ? Boolean(splash.pinned) : Boolean(m.pinned);
  const isDefault = Boolean(splash?.is_default ?? m.is_default);
  const displayName = m.name || m.id || m.repo_or_url || "--";
  const repoLine = m.repo_or_url && m.repo_or_url !== displayName ? m.repo_or_url : "";

  const formatStr = m.format || splash?.format || "";
  const quantStr = m.quantization || splash?.quantization || "";
  const backendVer = m.backend_version || splash?.backend_version || "";
  const splashDetail = splash
    ? [
        backendVer || "Splash",
        splash.family,
        formatStr ? `${String(formatStr).toUpperCase()}${quantStr ? ` ${quantStr}` : ""}` : "",
        splash.max_memory ? `max ${splash.max_memory}` : "",
        splash.port ? `:${splash.port}` : "",
        splash.inflight ? `inflight ${splash.inflight}` : "",
      ]
        .filter(Boolean)
        .join(" · ")
    : [
        backendVer,
        formatStr ? `${String(formatStr).toUpperCase()}${quantStr ? ` ${quantStr}` : ""}` : "",
        m.variant || m.revision || "",
      ]
        .filter(Boolean)
        .join(" · ");
  const detailLine = m.detail || splashDetail;

  const effectiveBytes = splash?.size_bytes;
  const logicalSizeGb =
    m.logical_size_gb != null && Number.isFinite(Number(m.logical_size_gb))
      ? Number(m.logical_size_gb)
      : m.size_gb != null && Number.isFinite(Number(m.size_gb))
      ? Number(m.size_gb)
      : effectiveBytes != null && Number(effectiveBytes) > 0
      ? Number(effectiveBytes) / (1024 * 1024 * 1024)
      : null;
  const reclaimableGb =
    m.reclaimable_gb != null && Number.isFinite(Number(m.reclaimable_gb))
      ? Number(m.reclaimable_gb)
      : null;
  const sizeTxt = logicalSizeGb != null ? `${logicalSizeGb.toFixed(2)} GB` : "--";
  const showReclaimDiff =
    logicalSizeGb != null && reclaimableGb != null && Math.abs(logicalSizeGb - reclaimableGb) >= 0.05;
  const sizeSub = showReclaimDiff
    ? reclaimableGb < 0.01
      ? t("catalog.size_shared_only", "共享/链接 · 0 GB 独占")
      : t("catalog.size_reclaimable", { gb: reclaimableGb.toFixed(2) }, `可释放 ${reclaimableGb.toFixed(2)} GB`)
    : "";
  const sizeTitle = showReclaimDiff
    ? t(
        "catalog.size_tooltip",
        { logical: logicalSizeGb.toFixed(2), reclaimable: reclaimableGb.toFixed(2) },
        `逻辑占用 ${logicalSizeGb.toFixed(2)} GB · 独占可释放 ${reclaimableGb.toFixed(2)} GB`
      )
    : "";

  const supportsVision = Boolean(m.supports_vision ?? splash?.supports_vision);
  const supportsVideo = Boolean(m.supports_video ?? splash?.supports_video);
  const visionStatus = m.vision_status || splash?.vision_status || "";
  const mmprojShared = Boolean(m.mmproj_shared || splash?.mmproj_shared || visionStatus === "shared_mmproj");
  const draftStatus = m.draft_status || splash?.draft_status || "";
  const draftKind = m.draft_kind || splash?.draft_kind || "";

  const capPills = [];
  if (quantStr) {
    capPills.push(`<span class="pill">${escapeHtml(quantStr)}</span>`);
  }
  if (mmprojShared) {
    const sharedLabel = supportsVideo
      ? t("catalog.cap_vision_video_shared", "视觉+视频 (共享投影)")
      : t("catalog.cap_vision_shared", "视觉 (共享投影)");
    capPills.push(`<span class="pill pill-shared">${escapeHtml(sharedLabel)}</span>`);
  } else if (supportsVision && supportsVideo) {
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_vision_video", "视觉+视频"))}</span>`);
  } else if (supportsVision) {
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_vision", "视觉"))}</span>`);
  } else if (visionStatus === "missing_mmproj") {
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_text_no_mmproj", "仅文本 · 缺 mmproj"))}</span>`);
  } else if (visionStatus === "mmproj_incomplete") {
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_text_mmproj_incomplete", "仅文本 · mmproj 未完成"))}</span>`);
  } else if (visionStatus === "incompatible_mmproj") {
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_text_mmproj_incompat", "仅文本 · mmproj 不兼容"))}</span>`);
  }
  if (draftStatus === "ready") {
    const dk = draftKind ? ` ${draftKind}` : "";
    capPills.push(`<span class="pill">${escapeHtml(t("catalog.cap_draft_ready", { kind: dk }, `Draft${dk}`))}</span>`);
  }

  const mid = splash?.model_id || m.id;
  const isCloudProviderModel = m.source === "cloud" || nMeta.filterKey === "cloud";
  const primaryActions = [];
  if (isSplash && status !== "loaded") {
    primaryActions.push(
      `<button type="button" class="btn-soft" data-mact="load" data-mid="${escapeAttr(mid)}">${escapeHtml(
        t("action.load", "加载")
      )}</button>`
    );
  } else {
    primaryActions.push(
      `<button type="button" class="btn-soft" data-model-use-id="${escapeAttr(mid)}" data-model-use-mod="${escapeAttr(
        m.modality || "chat"
      )}" data-model-use-node="${escapeAttr(m.node || "mac_local")}">${escapeHtml(
        t("catalog.action_use", "使用")
      )}</button>`
    );
  }
  primaryActions.push(
    `<button type="button" class="btn-soft" data-model-test-id="${escapeAttr(mid)}" data-model-test-node="${escapeAttr(
      m.node || "mac_local"
    )}">${escapeHtml(t("catalog.action_test", "测试"))}</button>`
  );
  if (isCloudProviderModel) {
    primaryActions.push(
      `<button type="button" class="btn-soft" data-cloud-node-edit="${escapeAttr(m.node)}">${escapeHtml(
        t("nodes.action.configure", "配置")
      )}</button>`
    );
  } else {
    primaryActions.push(
      `<button type="button" class="btn-soft" data-model-detail-id="${escapeAttr(m.id)}" data-model-detail-node="${escapeAttr(
        m.node
      )}">${escapeHtml(t("action.details", "详情"))}</button>`
    );
  }

  const moreItems = [];
  if (isSplash) {
    moreItems.push(
      `<button type="button" class="row-more-item" data-mact="pin" data-mid="${escapeAttr(mid)}" data-pinned="${!isPinned}">${escapeHtml(
        isPinned ? t("action.unpin", "取消常驻") : t("action.pin", "常驻")
      )}</button>`
    );
    if (status === "loaded" || status === "running") {
      moreItems.push(
        `<button type="button" class="row-more-item" data-mact="release" data-mid="${escapeAttr(mid)}">${escapeHtml(
          t("action.release", "释放")
        )}</button>`
      );
    } else {
      moreItems.push(
        `<button type="button" class="row-more-item" data-mact="load" data-mid="${escapeAttr(mid)}">${escapeHtml(
          t("action.load", "加载")
        )}</button>`
      );
    }
  }
  if ((m.modality || "chat") === "chat" && nMeta.filterKey === "mac_local") {
    moreItems.push(
      `<button type="button" class="row-more-item" data-model-default="${escapeAttr(mid)}">${escapeHtml(
        t("catalog.action_set_default", "设为默认对话模型")
      )}</button>`
    );
  }
  if (!isCloudProviderModel) {
    if (moreItems.length) {
      moreItems.push('<div class="row-more-sep"></div>');
    }
    moreItems.push(
      `<button type="button" class="row-more-item is-danger" data-delete-plan-id="${escapeAttr(m.id)}" data-delete-plan-node="${escapeAttr(
        m.node
      )}">${escapeHtml(t("catalog.action_safe_delete", "安全卸载 / 移除"))}</button>`
    );
  }

  const moreMenu = moreItems.length
    ? `<details class="row-more-menu">
    <summary class="btn-soft">${escapeHtml(t("catalog.action_more", "更多"))} ▾</summary>
    <div class="row-more-popover">${moreItems.join("")}</div>
  </details>`
    : "";

  const isSelected = selectedCompareModels.has(evalKey(m.node, mid));
  const evalBadgeHtml = renderEvalBadgeHtml(mid, m.node);

  return `<td class="catalog-select-col">
      <input type="checkbox" class="catalog-row-check" data-select-model-id="${escapeAttr(mid)}" data-select-model-node="${escapeAttr(
        m.node || "mac_local"
      )}" ${isSelected ? "checked" : ""} aria-label="${escapeAttr(displayName)}" />
    </td>
    <td>
      <div class="catalog-model-cell">
        <div class="catalog-model-title">
          <button type="button" class="catalog-model-link" ${
            isCloudProviderModel
              ? `data-cloud-node-edit="${escapeAttr(m.node)}"`
              : `data-model-detail-id="${escapeAttr(m.id)}" data-model-detail-node="${escapeAttr(m.node)}"`
          }>${escapeHtml(displayName)}</button>
          ${isDefault ? `<span class="pill pill-amber">${escapeHtml(t("catalog.badge_default", "默认"))}</span>` : ""}
          ${isPinned ? '<span class="pill pill-amber">PIN</span>' : ""}
          ${isCloudProviderModel ? `<span class="pill pill-amber">${escapeHtml(t("catalog.badge_cloud", "云端"))}</span>` : ""}
          ${m.source === "custom" ? `<span class="pill">${escapeHtml(t("catalog.badge_custom", "自定义"))}</span>` : ""}
          ${capPills.join("")}
          ${evalBadgeHtml}
        </div>
        ${repoLine ? `<div class="catalog-model-repo" title="${escapeAttr(repoLine)}">${escapeHtml(repoLine)}</div>` : ""}
        ${detailLine ? `<div class="catalog-model-detail" title="${escapeAttr(detailLine)}">${escapeHtml(detailLine)}</div>` : ""}
      </div>
    </td>
    <td><span class="catalog-node-badge ${nMeta.cls}">${escapeHtml(nMeta.label)}</span></td>
    <td><span class="pill">${escapeHtml(modalityLabel(m.modality || "chat"))}</span></td>
    <td class="catalog-size-cell" ${sizeTitle ? `title="${escapeAttr(sizeTitle)}"` : ""}>
      <div class="catalog-size-main">${escapeHtml(sizeTxt)}</div>
      ${sizeSub ? `<div class="catalog-size-sub">${escapeHtml(sizeSub)}</div>` : ""}
    </td>
    <td data-col-status>${pill(status)}</td>
    <td data-col-actions><div class="inline-actions">${primaryActions.join("")}${moreMenu}</div></td>`;
}

function hashRowCells(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return `${str.length.toString(36)}_${(h >>> 0).toString(16).padStart(8, "0")}`;
}

/**
 * Render #models-tbody. When `patchOnly: true` and rows already exist for the Models tab,
 * patch rows in-place by `data-mid` instead of wiping the entire table DOM.
 */
export function renderModelsTable({ patchOnly = false } = {}) {
  const tbody = $("models-tbody");
  if (!tbody) return;
  const splashById = new Map(state.models.map((m) => [m.model_id, m]));
  const items = getEffectiveCatalogItems();
  renderCatalogCounts(items);
  renderStorageStrip();

  const filter = state.catalogFilter || "all";
  const empty = !items.length;
  tbody.closest("table")?.tHead?.classList.toggle("hidden", empty);
  $("catalog-filter-pills")?.classList.toggle("hidden", empty);
  $("catalog-search-bar")?.classList.toggle("hidden", empty);
  $("btn-refresh-models")?.classList.toggle("hidden", empty);
  $("wsl-cache-inline")?.classList.toggle("hidden", empty || filter !== "wsl_cuda" || !hasEnabledRemoteSshNode());
  $("mac-energy-inline")?.classList.toggle("hidden", empty || (filter !== "all" && filter !== "mac_local"));
  syncCatalogToolbarButtons();
  syncGpuSharePills();

  // Skip offscreen table rebuild if patchOnly and Models view isn't visible
  if (patchOnly && state.activeView !== "models") return;

  const visible = items.filter((m) => matchesCatalogFilters(m, splashById));

  const catalogLoad = getLoadState("catalog");
  const modelsLoad = getLoadState("models");
  const error = catalogLoad.error || modelsLoad.error;
  renderLoadNotice($("models-error-banner"), error, {
    resource: "models",
    title: t("error.models_title", "无法加载模型目录"),
    cached: Boolean(items.length || catalogLoad.hasValue || modelsLoad.hasValue),
  });

  if (!visible.length) {
    if (!items.length && (error || catalogLoad.pending || modelsLoad.pending)) {
      tbody.innerHTML = error
        ? ""
        : `<tr><td colspan="7" class="empty-row">${escapeHtml(t("status.loading", "加载中"))}</td></tr>`;
      return;
    }
    if (items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-row">
        <div class="catalog-empty-state">
          <div class="catalog-empty-title">${escapeHtml(t("catalog.empty_no_models", "尚未发现本机或远端模型"))}</div>
          <div class="inline-actions catalog-empty-actions">
            <button type="button" class="btn-soft" data-empty-act="scan">${escapeHtml(t("catalog.action_scan_local", "扫描本机模型"))}</button>
            <button type="button" class="btn-soft" data-empty-act="import">${escapeHtml(t("catalog.add_mode_import", "导入本机已有路径"))}</button>
          </div>
        </div>
      </td></tr>`;
    } else {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-row">
        <div class="catalog-empty-state">
          <div class="catalog-empty-title">${escapeHtml(t("catalog.empty", "当前筛选下暂无模型"))}</div>
          <div class="inline-actions catalog-empty-actions">
            <button type="button" class="btn-soft" data-empty-act="show-all">${escapeHtml(t("catalog.action_show_all", "查看全部模型"))}</button>
          </div>
        </div>
      </td></tr>`;
    }
    syncCompareSelectedButton();
    return;
  }

  if (patchOnly) {
    const existingRows = new Map(
      Array.from(tbody.querySelectorAll("tr[data-mid]")).map((tr) => [evalKey(tr.dataset.node, tr.dataset.mid), tr])
    );
    if (existingRows.size === visible.length && visible.every((m) => existingRows.has(evalKey(m.node, m.id)))) {
      for (const m of visible) {
        const tr = existingRows.get(evalKey(m.node, m.id));
        if (!tr) continue;
        const nextHtml = buildModelRowCells(m, splashById);
        const nextHash = hashRowCells(nextHtml);
        if (tr.dataset.rowHash !== nextHash) {
          tr.innerHTML = nextHtml;
          tr.dataset.rowHash = nextHash;
        }
      }
      syncCompareSelectedButton();
      return;
    }
  }

  tbody.innerHTML = visible
    .map((m) => {
      const cells = buildModelRowCells(m, splashById);
      return `<tr data-mid="${escapeAttr(m.id)}" data-node="${escapeAttr(m.node || "mac_local")}" data-row-hash="${hashRowCells(cells)}">${cells}</tr>`;
    })
    .join("");
  syncCompareSelectedButton();
}

export function renderCustomStudioChips() {
  const studioMap = [
    { modality: "image", containerId: "img-presets" },
    { modality: "video", containerId: "vid-presets" },
    { modality: "music", containerId: "music-presets" },
  ];
  for (const cfg of studioMap) {
    const row = $(cfg.containerId);
    if (!row) continue;
    const prevActiveModel = row.querySelector(".chip[data-dynamic-chip='true'].active")?.dataset.model || null;
    row.querySelectorAll(".chip[data-dynamic-chip='true']").forEach((el) => el.remove());

    const existingKeys = new Set(
      Array.from(row.querySelectorAll(".chip")).map((el) => {
        const n = String(el.dataset.node || "").toLowerCase();
        const m = String(el.dataset.model || "").toLowerCase();
        return `${n}::${m}`;
      })
    );

    const dynamicModels = state.catalog.filter(
      (m) => (m.source === "custom" || m.source === "builtin") && m.modality === cfg.modality
    );
    for (const m of dynamicModels) {
      const nMeta = catalogNodeMeta(m.node);
      const modelRef = m.repo_or_url || m.id;
      const key = `${nMeta.key.toLowerCase()}::${String(modelRef).toLowerCase()}`;
      if (existingKeys.has(key)) continue;
      existingKeys.add(key);

      const baseName = m.name || String(modelRef).split("/").pop();
      const label = baseName.toLowerCase().startsWith(nMeta.short.toLowerCase()) ? baseName : `${nMeta.short} · ${baseName}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = m.source === "custom" ? "chip chip-custom" : nMeta.filterKey === "colab" ? "chip chip-colab" : "chip";
      btn.dataset.dynamicChip = "true";
      btn.dataset.node = nMeta.key;
      btn.dataset.model = modelRef;
      const lowModel = String(modelRef).toLowerCase();
      if (cfg.modality === "image") {
        btn.dataset.steps = String(m.default_steps ?? (lowModel.includes("minimax-h3") ? 6 : 8));
        btn.dataset.guidance = String(m.default_guidance ?? (lowModel.includes("minimax-h3") ? 1.0 : 0.0));
      } else if (cfg.modality === "video") {
        const isWslH3 = nMeta.filterKey === "wsl_cuda" && (lowModel.includes("minimax-h3") || lowModel.includes("sulphur"));
        btn.dataset.steps = String(m.default_steps ?? (lowModel.includes("ref2v") ? 4 : isWslH3 ? 8 : 24));
        if (m.default_guidance != null) btn.dataset.guidance = String(m.default_guidance);
        btn.dataset.frames = isWslH3 ? "73" : "49";
        btn.dataset.fps = "24";
        btn.dataset.size = isWslH3 ? "832x480" : "1280x704";
      }
      if (prevActiveModel && prevActiveModel === modelRef) btn.classList.add("active");
      btn.textContent = label;
      if (m.source === "builtin" && nMeta.filterKey === "wsl_cuda") {
        const firstNonWsl = row.querySelector(".chip:not([data-node='wsl_cuda'])");
        if (firstNonWsl) row.insertBefore(btn, firstNonWsl);
        else row.appendChild(btn);
      } else {
        row.appendChild(btn);
      }
    }
  }
  syncStudioNodeSelects();
}

export async function refreshV1Models() {
  const finish = beginLoad("v1Models");
  try {
    const data = await apiJson("/v1/models");
    if (!Array.isArray(data?.data)) throw new Error("Invalid model list");
    if (!finish()) return;
    state.v1Models = data.data;
    populateModelSelects();
    hooks.syncOverviewOnboarding?.();
  } catch (e) {
    if (!finish(e)) return;
    console.warn("v1/models fetch failed", e);
    hooks.syncOverviewOnboarding?.();
  }
}

export async function refreshModels({ force = false } = {}) {
  const finish = beginLoad("models");
  if (!getLoadState("models").hasValue) renderModelsTable();
  try {
    const data = await apiJson(force ? "/api/models?refresh=true" : "/api/models");
    if (!Array.isArray(data?.models)) throw new Error("Invalid model list");
    if (!finish()) return false;
    const localModels = data.models.filter((m) => !m?.is_cloud && m?.source !== "cloud");
    applyModelSnapshot(localModels, data.sampled_at);
    if (!gpuShareBusy) {
      gpuShare = {
        target: normalizeGpuShare(data.gpu_share),
        actual: "effective_gpu_share" in data ? data.effective_gpu_share : normalizeGpuShare(data.gpu_share),
        mixed: data.gpu_share_mixed === true,
      };
    }
    populateModelSelects();
    renderModelsTable();
    hooks.syncOverviewOnboarding?.();
    return true;
  } catch (e) {
    if (!finish(e)) return false;
    renderModelsTable();
    hooks.syncOverviewOnboarding?.();
    return false;
  }
}

// Both catalog and /v1/models consult discovery. Wait for the forced scan first.
async function rescanModels() {
  if (!(await refreshModels({ force: true }))) return false;
  await Promise.all([refreshCatalog(false), refreshV1Models()]);
  return !getLoadState("catalog").error;
}

export async function refreshEvalSummary() {
  try {
    const data = await apiJson("/api/eval/runs?limit=50");
    const summaries = data?.latest_by_node
      ? Object.values(data.latest_by_node).flatMap((models) => Object.values(models))
      : [...Object.values(data?.latest_by_model || {}), ...(data?.runs || [])];
    const latest = new Map();
    for (const run of summaries) {
      if (!run?.node || !run.model_id) continue;
      const key = evalKey(run.node, run.model_id);
      if (!latest.has(key)) latest.set(key, run);
    }
    latestEvalByTarget = latest;
    if (state.activeView === "models") {
      renderModelsTable({ patchOnly: true });
    }
  } catch {
    // Eval backend may be unavailable in older builds; degrade quietly
  }
}

export async function refreshCatalog(refreshWsl = false) {
  const wslBtn = $("btn-catalog-refresh-wsl");
  if (refreshWsl && wslBtn) wslBtn.disabled = true;
  const finish = beginLoad("catalog");
  if (!getLoadState("catalog").hasValue) renderModelsTable();
  try {
    const url = refreshWsl ? "/api/catalog?refresh_wsl=true" : "/api/catalog";
    const data = await apiJson(url);
    if (!Array.isArray(data?.models)) throw new Error("Invalid model catalog");
    if (!finish()) return;
    state.catalog = data.models;
    if (selectedCompareModels.size) {
      const present = new Set();
      for (const m of data.models) {
        present.add(evalKey(m.node, m.id));
        if (m.repo_or_url) present.add(evalKey(m.node, m.repo_or_url));
      }
      for (const key of selectedCompareModels.keys()) {
        if (!present.has(key)) selectedCompareModels.delete(key);
      }
    }
    state.catalogSummary = data.summary || null;
    state.catalogLoaded = true;
    renderModelsTable();
    renderCustomStudioChips();
    populateModelSelects();
    hooks.syncOverviewOnboarding?.();
    refreshEvalSummary();
  } catch (e) {
    if (!finish(e)) return;
    renderModelsTable();
    hooks.syncOverviewOnboarding?.();
  } finally {
    if (refreshWsl && wslBtn) wslBtn.disabled = false;
  }
}

export async function refreshWslCache(prune = false) {
  const sumEl = $("wsl-cache-summary");
  if (sumEl) {
    sumEl.textContent = prune ? t("cache.pruning", "正在清理 WSL 缓存...") : t("cache.loading", "正在读取 WSL 缓存...");
  }
  try {
    const res = await apiJson(prune ? "/api/wsl/cache" : "/api/wsl/cache?prune=false", {
      method: prune ? "POST" : "GET",
    });
    const pct = res.max_gb > 0 ? Math.min(100, (res.total_gb / res.max_gb) * 100) : 0;
    $("wsl-cache-track")?.classList.remove("hidden");
    if ($("wsl-cache-bar")) $("wsl-cache-bar").style.width = `${pct.toFixed(1)}%`;
    if (sumEl) {
      sumEl.textContent = t(
        "cache.summary",
        { used: res.total_gb, max: res.max_gb, count: res.entries.length },
        `已用 ${res.total_gb} / ${res.max_gb} GB（共 ${res.entries.length} 个模型）`
      );
    }
    const details = $("wsl-cache-details");
    const listEl = $("wsl-cache-list");
    if (details) details.classList.remove("hidden");
    if (listEl) {
      listEl.innerHTML = res.entries.length
        ? res.entries
            .map(
              (e) =>
                `<div class="cache-row"><span>${escapeHtml(
                  e.name.replace("models--", "").replace(/--/g, "/")
                )}</span><strong>${(e.size_mb / 1024).toFixed(2)} GB</strong></div>`
            )
            .join("")
        : `<div class="empty-sub">${escapeHtml(t("cache.empty", "缓存为空"))}</div>`;
    }
    if (prune) {
      showToast({ message: t("toast.cache_pruned", "WSL LRU 缓存清理完成"), type: "ok" });
      refreshCatalog(true);
    }
  } catch (err) {
    if (sumEl) sumEl.textContent = err.message;
    showToast({ message: err.message, type: "error" });
  }
}

export function watchCatalogJob(jobId, opts = {}) {
  const showInModal = Boolean(opts.showInModal);
  const isDownload = Boolean(opts.isDownload);
  if (state.activeCatalogWatch) {
    state.activeCatalogWatch.close();
    state.activeCatalogWatch = null;
  }
  clearCatalogRails();
  state.activeCatalogJobId = jobId;

  const targets = [
    {
      monitor: $("catalog-job-monitor"),
      phase: $("catalog-job-phase"),
      step: $("catalog-job-step"),
      metrics: $("catalog-job-metrics"),
      bar: $("catalog-job-bar"),
      logs: $("catalog-job-logs"),
      pauseBtn: $("btn-catalog-job-pause"),
      resumeBtn: $("btn-catalog-job-resume"),
      retryBtn: $("btn-catalog-job-retry"),
      cancelBtn: $("btn-catalog-job-cancel"),
    },
  ];
  if (showInModal) {
    targets.push({
      monitor: $("add-model-job-monitor"),
      phase: $("add-model-job-phase"),
      step: $("add-model-job-step"),
      metrics: $("add-model-job-metrics"),
      bar: $("add-model-job-bar"),
      logs: $("add-model-job-logs"),
      pauseBtn: $("btn-add-model-job-pause"),
      resumeBtn: $("btn-add-model-job-resume"),
      retryBtn: $("btn-add-model-job-retry"),
      cancelBtn: $("btn-add-model-job-cancel"),
    });
  }

  for (const el of targets) {
    el.rail = el.bar ? createRailController(el.bar, { monitorEl: el.monitor }) : null;
    if (el.rail) activeCatalogRails.push(el.rail);
  }

  const syncDownloadButtons = (phaseStr, paused, finished, retryable, pausable = false) => {
    for (const el of targets) {
      if (el.phase) {
        if (phaseStr) {
          el.phase.classList.remove("hidden");
          const pLow = String(phaseStr).toLowerCase();
          el.phase.textContent =
            pLow === "paused"
              ? t("catalog.dl_paused", "已暂停")
              : pLow === "verifying"
              ? t("catalog.dl_verifying", "校验中")
              : pLow === "downloading"
              ? t("catalog.dl_downloading", "下载中")
              : phaseStr;
        } else {
          el.phase.classList.add("hidden");
        }
      }
      el.pauseBtn?.classList.toggle("hidden", !pausable || paused);
      el.resumeBtn?.classList.toggle("hidden", !pausable || !paused);
      el.retryBtn?.classList.toggle("hidden", !isDownload || !retryable);
      el.cancelBtn?.classList.toggle("hidden", finished);
    }
  };

  for (const el of targets) {
    if (el.logs) el.logs.textContent = "";
    if (el.metrics) {
      el.metrics.textContent = "";
      el.metrics.classList.add("hidden");
    }
    if (el.step) el.step.textContent = `${jobId} ...`;
    if (el.rail) el.rail.appear(4);
    else el.monitor?.classList.remove("hidden");
  }
  syncDownloadButtons(isDownload ? "downloading" : "", false, false, false);

  const baseWatch = watchJobEvents(jobId, {
    onLog(d) {
      for (const el of targets) {
        if (!el.logs) continue;
        el.logs.textContent += (d.message || "") + "\n";
        el.logs.scrollTop = el.logs.scrollHeight;
      }
    },
    onStatus(d) {
      const payload = d?.data || {};
      const bytesDone = Number(payload.bytes_done);
      const bytesTotal = Number(payload.bytes_total);
      const speed = formatSpeedBps(payload.speed_bps);
      const eta = formatEtaSecs(payload.eta_secs);
      const paused = payload.status === "paused" || payload.paused === true;
      const phaseStr = payload.connection_lost ? "" : paused ? "paused" : payload.status === "cancelling"
        ? t("status.cancelling", "取消中") : payload.phase || (isDownload ? "downloading" : "");

      let pct = payload.progress_pct != null ? Number(payload.progress_pct) : null;
      if ((pct == null || !Number.isFinite(pct)) && Number.isFinite(bytesDone) && Number.isFinite(bytesTotal) && bytesTotal > 0) {
        pct = (bytesDone / bytesTotal) * 100;
      }

      const metricParts = [];
      if (Number.isFinite(bytesDone) && Number.isFinite(bytesTotal) && bytesTotal > 0) {
        metricParts.push(`${formatBytesHuman(bytesDone)} / ${formatBytesHuman(bytesTotal)}`);
      } else if (Number.isFinite(bytesDone) && bytesDone > 0) {
        metricParts.push(formatBytesHuman(bytesDone));
      }
      if (speed) metricParts.push(speed);
      if (eta) metricParts.push(`ETA ${eta}`);

      for (const el of targets) {
        if (el.step && d.message) el.step.textContent = d.message;
        if (el.rail) {
          el.rail.setPaused(paused);
          if (!paused && pct != null && Number.isFinite(pct)) {
            el.rail.setProgress(pct);
          }
        } else if (el.bar && pct != null && Number.isFinite(pct)) {
          el.bar.style.width = `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`;
        }
        if (el.metrics) {
          if (metricParts.length) {
            el.metrics.textContent = metricParts.join(" · ");
            el.metrics.classList.remove("hidden");
          }
        }
      }
      if (isDownload) {
        syncDownloadButtons(phaseStr, paused, false, false, payload.pausable === true);
        const previous = state.lastOverviewActiveJobs.find((j) => j.id === jobId);
        if (payload.status && previous?.status !== payload.status) {
          if (previous) Object.assign(previous, payload);
          else state.lastOverviewActiveJobs.push({ ...payload, id: jobId, modality: "download" });
          hooks.updateGlobalJobsBadge?.();
        }
      }
    },
    onFinish(d) {
      state.activeCatalogWatch = null;
      const st = normalizeStatusKey(d.data?.status || d.kind || "done");
      const succeeded = d.kind === "done";
      if (succeeded || st === "unknown") {
        state.activeCatalogJobId = null;
      }
      for (const el of targets) {
        if (el.step) el.step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
        if (el.rail) {
          if (succeeded) el.rail.complete({ collapse: false });
          else el.rail.fail({ cancelled: st === "cancelled" });
        } else if (el.bar && succeeded) {
          el.bar.style.width = "100%";
        }
      }
      announceMotion(
        succeeded
          ? t("motion.rail_done", "任务已完成")
          : st === "cancelled"
            ? t("motion.rail_cancelled", "任务已取消，当前输入已保留")
            : t("motion.rail_failed", "任务执行失败，当前输入已保留")
      );
      state.lastOverviewActiveJobs = state.lastOverviewActiveJobs.filter((job) => job.id !== jobId);
      syncDownloadButtons(st, false, true, !succeeded && st !== "unknown" && d.data?.cleanup_state !== "pending_confirm");
      if (isDownload && succeeded) void rescanModels();
      else void refreshCatalog(false);
      hooks.markOverviewDirty();
      hooks.updateGlobalJobsBadge?.();
      if (typeof opts.onDone === "function") opts.onDone(d);
    },
  });
  state.activeCatalogWatch = {
    close() {
      baseWatch.close();
      clearCatalogRails();
    },
  };
  hooks.updateGlobalJobsBadge?.();
}

async function controlDownloadJob(action) {
  const jobId = state.activeCatalogJobId;
  if (!jobId) return;
  const buttons = document.querySelectorAll(`#btn-catalog-job-${action}, #btn-add-model-job-${action}`);
  buttons.forEach((button) => { button.disabled = true; });
  try {
    const res = await apiJson(`/api/catalog/download/${encodeURIComponent(jobId)}/${encodeURIComponent(action)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (action === "retry") {
      const nextJobId = res?.job_id || jobId;
      watchCatalogJob(nextJobId, { showInModal: !$("add-model-modal")?.classList.contains("hidden"), isDownload: true });
    }
    hooks.markOverviewDirty();
  } catch (err) {
    showToast({ message: err?.message || String(err), type: "error" });
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
}

async function runColabPrepare() {
  const btn = $("btn-colab-prepare");
  if (btn) btn.disabled = true;
  try {
    const res = await apiJson("/api/colab/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const jobId = res?.job_id || res?.id;
    if (jobId) {
      showToast({ message: t("catalog.sync_started", "已启动 0 CU GDrive 同步任务"), type: "ok" });
      watchCatalogJob(jobId, {
        showInModal: false,
        onDone: () => {
          if (btn) btn.disabled = false;
        },
      });
    } else {
      if (btn) btn.disabled = false;
      refreshCatalog(false);
    }
  } catch (err) {
    if (btn) btn.disabled = false;
    showToast({ message: err.message, type: "error" });
  }
}

async function setDefaultChatModel(modelId) {
  await apiJson("/api/models/default", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  showToast({
    message: t("catalog.default_updated", { model: modelId }, `已将默认对话模型设为 ${modelId}`),
    type: "ok",
  });
  await Promise.all([refreshModels(), refreshCatalog(false)]);
}

function useModelInStudio(id, modality, node) {
  const mod = String(modality || "chat").toLowerCase();
  if (mod === "image") {
    hooks.switchView("image");
  } else if (mod === "video") {
    hooks.switchView("video");
  } else if (mod === "music") {
    hooks.switchView("music");
  } else if (["voice", "tts", "asr", "audio"].includes(mod)) {
    hooks.switchView("voice");
  } else {
    hooks.switchView("chat");
    const target = node === "colab" && !String(id).startsWith("colab/") ? `colab/${id}` : id;
    hooks.selectChatModel(target, id);
  }
}

function openModelDetailDrawer(node, id) {
  const m = findCatalogModel(node, id);
  if (!m || (node && evalKey(node, id) !== evalKey(m.node, m.id))) return;
  activeDetailTarget = { node: m.node, id: m.id };
  const splashById = new Map(state.models.map((x) => [x.model_id, x]));
  const nMeta = catalogNodeMeta(m.node);
  const splash = nMeta.filterKey === "mac_local" ? splashById.get(m.id) || splashById.get(m.repo_or_url) : null;

  const titleEl = $("model-detail-title");
  const subEl = $("model-detail-subtitle");
  const bodyEl = $("model-detail-body");
  const footEl = $("model-detail-footer");
  if (!bodyEl) return;

  if (titleEl) titleEl.textContent = m.name || m.id || t("catalog.detail_title", "模型详情与资产清单");
  if (subEl) subEl.textContent = `${m.id} · ${nMeta.label}`;

  const fmt = [m.format || splash?.format, m.quantization || splash?.quantization].filter(Boolean).join(" / ") || "--";
  const rev = [m.revision, m.variant].filter(Boolean).join(" · ") || "--";
  const backend = m.backend_version || splash?.backend_version || "--";
  const statesStr = [m.install_state || m.source || "--", m.runtime_state || splash?.state || m.status || "--"].join(" / ");
  const logicalGb = m.logical_size_gb ?? m.size_gb ?? (splash?.size_bytes ? splash.size_bytes / (1024 * 1024 * 1024) : null);
  const reclaimGb = m.reclaimable_gb;
  const sizeSummary =
    logicalGb != null
      ? `${Number(logicalGb).toFixed(2)} GB / ${reclaimGb != null ? `${Number(reclaimGb).toFixed(2)} GB` : "--"}`
      : "--";

  const visionStatus = m.vision_status || splash?.vision_status || "";
  const mmprojShared = Boolean(m.mmproj_shared || splash?.mmproj_shared || visionStatus === "shared_mmproj");
  const supportsVideo = Boolean(m.supports_video ?? splash?.supports_video);
  const supportsVision = Boolean(m.supports_vision ?? splash?.supports_vision);
  const visionText = mmprojShared
    ? supportsVideo
      ? t("catalog.cap_vision_video_shared", "视觉+视频 (共享投影)")
      : t("catalog.cap_vision_shared", "视觉 (共享投影)")
    : supportsVision && supportsVideo
    ? t("catalog.cap_vision_video", "视觉+视频")
    : supportsVision
    ? t("catalog.cap_vision", "视觉")
    : visionStatus || "--";

  const draftStatus = m.draft_status || splash?.draft_status || "--";
  const draftKind = m.draft_kind || splash?.draft_kind || "";
  const draftText = draftKind ? `${draftStatus} (${draftKind})` : draftStatus;

  const assets = Array.isArray(m.assets) ? m.assets : Array.isArray(splash?.assets) ? splash.assets : [];
  const assetsHtml = assets.length
    ? `<div class="asset-manifest-list">${assets
        .map((a) => {
          const role = a.role || "asset";
          const path = a.path || "";
          const canon = a.canonical_path || "";
          const showCanon = Boolean(a.is_symlink || (canon && canon !== path));
          const sharedBy = Array.isArray(a.shared_by) ? a.shared_by.filter(Boolean) : [];
          return `<div class="asset-manifest-item">
            <div class="asset-manifest-head">
              <div class="inline-actions">
                <span class="pill">${escapeHtml(role)}</span>
                ${a.is_symlink ? `<span class="pill">${escapeHtml(t("catalog.detail_symlink", "符号链接"))}</span>` : ""}
              </div>
              <strong>${escapeHtml(formatBytesHuman(a.size_bytes || 0))}</strong>
            </div>
            <div class="asset-manifest-path">${escapeHtml(path)}</div>
            ${showCanon ? `<div class="asset-manifest-canon">→ ${escapeHtml(canon)}</div>` : ""}
            ${sharedBy.length ? `<div class="asset-shared-line">${escapeHtml(t("catalog.detail_shared_by", "共享引用"))}: ${escapeHtml(sharedBy.join(", "))}</div>` : ""}
          </div>`;
        })
        .join("")}</div>`
    : `<div class="node-foot">${escapeHtml(t("catalog.detail_assets_empty", "暂无本地文件清单记录（可能为远端或未扫描模型）。"))}</div>`;

  bodyEl.innerHTML = `
    ${m.last_error ? `<div class="detail-alert is-danger"><strong>${escapeHtml(t("catalog.detail_last_error", "上次错误"))}:</strong> ${escapeHtml(m.last_error)}</div>` : ""}
    ${m.delete_block_reason ? `<div class="detail-alert"><strong>${escapeHtml(t("catalog.detail_delete_blocked", "当前不可直接删除"))}:</strong> ${escapeHtml(m.delete_block_reason)}</div>` : ""}
    <div class="detail-kv-grid">
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_node", "所在节点"))}</span><span class="detail-kv-val">${escapeHtml(nMeta.label)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_format", "格式 / 量化"))}</span><span class="detail-kv-val">${escapeHtml(fmt)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_revision", "版本 / 变体"))}</span><span class="detail-kv-val">${escapeHtml(rev)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_backend", "后端版本"))}</span><span class="detail-kv-val">${escapeHtml(backend)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_states", "安装 / 运行状态"))}</span><span class="detail-kv-val">${escapeHtml(statesStr)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_size", "逻辑大小 / 独占可释放"))}</span><span class="detail-kv-val">${escapeHtml(sizeSummary)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_vision", "多模态与投影器"))}</span><span class="detail-kv-val">${escapeHtml(visionText)}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.detail_draft", "投机解码 Draft"))}</span><span class="detail-kv-val">${escapeHtml(draftText)}</span></div>
    </div>
    <div class="stack" style="gap:8px">
      <strong style="font-size:13px">${escapeHtml(t("catalog.detail_assets_title", "物理文件与资产清单"))} (${assets.length})</strong>
      ${assetsHtml}
    </div>
    <div class="stack" style="gap:8px">
      <strong style="font-size:13px">${escapeHtml(t("catalog.detail_eval_title", "历史实测记录"))}</strong>
      <div id="model-detail-eval-history" class="detail-eval-list">
        <div class="node-foot">${escapeHtml(t("catalog.detail_eval_loading", "正在加载实测记录..."))}</div>
      </div>
    </div>`;

  if (footEl) {
    const mid = splash?.model_id || m.id;
    const isChatMac = (m.modality || "chat") === "chat" && nMeta.filterKey === "mac_local";
    footEl.innerHTML = `
      <button type="button" class="btn-soft" data-detail-test-id="${escapeAttr(mid)}" data-detail-test-node="${escapeAttr(m.node)}">${escapeHtml(t("catalog.action_test", "测试"))}</button>
      ${isChatMac ? `<button type="button" class="btn-soft" data-detail-default="${escapeAttr(mid)}">${escapeHtml(t("catalog.action_set_default", "设为默认对话模型"))}</button>` : ""}
      <button type="button" class="btn-ghost-danger" data-detail-delete-id="${escapeAttr(m.id)}" data-detail-delete-node="${escapeAttr(m.node)}">${escapeHtml(t("catalog.action_safe_delete", "安全卸载 / 移除"))}</button>
    `;
  }
  openModal("model-detail-modal");
  loadModelDetailEvalHistory(splash?.model_id || m.id, m.node);
}

async function loadModelDetailEvalHistory(modelId, node) {
  const box = $("model-detail-eval-history");
  if (!box) return;
  try {
    const params = new URLSearchParams({ node: node || "mac_local", model_id: modelId, limit: "10" });
    const data = await apiJson(`/api/eval/runs?${params}`);
    const runs = (data?.runs || []).filter((r) => evalKey(r.node, r.model_id) === evalKey(node, modelId));
    if (!runs.length) {
      box.innerHTML = `<div class="node-foot">${escapeHtml(t("catalog.detail_eval_empty", "暂无该模型的实测记录，可点击下方「测试」立即验证。"))}</div>`;
      return;
    }
    box.innerHTML = runs
      .map((r) => {
        const passed = Number(r.passed_cases ?? 0);
        const total = Number(r.total_cases ?? 0);
        const tps = Number(r.median_decode_tok_per_sec);
        const ttft = Number(r.median_ttft_ms);
        const when = r.finished_at || r.created_at || "";
        const metrics = [
          total > 0 ? `${passed}/${total}` : r.status || "--",
          Number.isFinite(tps) && tps > 0 ? `${tps.toFixed(1)} tok/s` : "",
          Number.isFinite(ttft) && ttft > 0 ? `${Math.round(ttft)} ms` : "",
          r.contended ? "⚠ contended" : "",
        ]
          .filter(Boolean)
          .join(" · ");
        return `<div class="detail-eval-row" data-detail-eval-run="${escapeAttr(r.id || "")}" data-detail-eval-model="${escapeAttr(
          modelId
        )}" data-detail-eval-node="${escapeAttr(node || "mac_local")}">
          <div>
            <strong>${escapeHtml(evalSuiteLabel(r))}</strong>
            ${when ? `<div class="node-foot">${escapeHtml(String(when).slice(0, 19).replace("T", " "))}</div>` : ""}
          </div>
          <div class="inline-actions">
            <span>${escapeHtml(metrics)}</span>
            ${pill(normalizeStatusKey(r.status || (total > 0 && passed === total ? "succeeded" : "failed")))}
          </div>
        </div>`;
      })
      .join("");
  } catch (err) {
    showEvalRetry(box, err, () => loadModelDetailEvalHistory(modelId, node));
  }
}

function showEvalRetry(container, err, retry) {
  if (!container) return;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "btn-soft";
  btn.textContent = t("eval.retry", "重试");
  btn.onclick = () => {
    btn.disabled = true;
    retry();
  };
  container.replaceChildren(`${err?.message || err} `, btn);
}

function formatDeleteFileEntryHtml(entry) {
  if (typeof entry === "string") {
    return escapeHtml(entry);
  }
  if (entry && typeof entry === "object") {
    const path = String(entry.path || entry.canonical_path || "").trim();
    const role = entry.role ? `[${entry.role}]` : "";
    const size =
      entry.size_bytes != null && Number.isFinite(Number(entry.size_bytes)) && Number(entry.size_bytes) > 0
        ? `(${formatBytesHuman(entry.size_bytes)})`
        : "";
    const sharedBy =
      Array.isArray(entry.shared_by) && entry.shared_by.length ? `shared: ${entry.shared_by.join(", ")}` : "";
    const reason = entry.reason ? String(entry.reason) : "";
    const meta = [role, size, reason, sharedBy].filter(Boolean).join(" · ");
    if (path && meta) {
      return `${escapeHtml(path)} <span style="opacity:0.75">${escapeHtml(meta)}</span>`;
    }
    return escapeHtml(path || meta || JSON.stringify(entry));
  }
  return escapeHtml(String(entry ?? ""));
}

function renderDeletePlanBody() {
  const bodyEl = $("delete-plan-body");
  const confirmBtn = $("btn-delete-plan-confirm");
  if (!bodyEl || !activeDeleteTarget) return;

  if (activeDeleteTarget.loading) {
    bodyEl.innerHTML = `<div class="node-foot">${escapeHtml(t("catalog.delete_plan_loading", "正在计算文件引用与可释放空间..."))}</div>`;
    if (confirmBtn) confirmBtn.disabled = true;
    return;
  }

  if (activeDeleteTarget.error) {
    const err = activeDeleteTarget.error;
    const stale = err.status === 409 && Array.isArray(err.data?.block_reasons) && err.data.block_reasons.includes("stale_plan_token");
    bodyEl.innerHTML = `<div role="alert" tabindex="-1" class="detail-alert is-danger">${escapeHtml(stale ? t("catalog.delete_stale") : err.message)}</div>
      <button type="button" class="btn-soft">${escapeHtml(t("catalog.delete_preview_again"))}</button>`;
    const preview = bodyEl.querySelector("button");
    preview.addEventListener("click", fetchDeletePlan);
    bodyEl.querySelector("[role=alert]").focus();
    if (confirmBtn) confirmBtn.disabled = true;
    return;
  }

  const plan = activeDeleteTarget.plan;
  if (!plan) return;
  const blocked = Boolean(plan.blocked);
  const reasons = Array.isArray(plan.block_reasons) ? plan.block_reasons : [];
  const filesToDelete = Array.isArray(plan.files_to_delete) ? plan.files_to_delete : [];
  const sharedKept = Array.isArray(plan.shared_kept_files) ? plan.shared_kept_files : [];
  const recoverable = plan.recoverable !== false;

  const blocksHtml = blocked
    ? `<div class="detail-alert is-danger">
        <strong>${escapeHtml(t("catalog.delete_blocked_title", "当前无法执行删除"))}</strong>
        ${reasons.length ? `<ul style="margin:6px 0 0 18px;padding:0">${reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>` : ""}
      </div>`
    : "";

  const warnHtml = plan.warning
    ? `<div class="detail-alert">${escapeHtml(plan.warning)}</div>`
    : "";

  const modeHtml = `<div class="detail-alert${recoverable ? "" : " is-danger"}">${escapeHtml(
    recoverable
      ? t("catalog.delete_mode_recoverable", "可恢复模式（移入受控隔离区/废纸篓）")
      : t("catalog.delete_mode_permanent", "永久删除模式（立即释放磁盘，不可撤销）")
  )}</div>`;

  const filesHtml = filesToDelete.length
    ? `<div class="stack" style="gap:6px">
        <strong style="font-size:12.5px">${escapeHtml(t("catalog.delete_files_heading", { count: filesToDelete.length }, `将被删除的文件 (${filesToDelete.length})`))}</strong>
        <ul class="delete-file-list">${filesToDelete.map((f) => `<li>${formatDeleteFileEntryHtml(f)}</li>`).join("")}</ul>
      </div>`
    : `<div class="node-foot">${escapeHtml(t("catalog.delete_files_none", "仅移除目录注册条目，不会删除任何磁盘文件。"))}</div>`;

  const keptHtml = sharedKept.length
    ? `<div class="stack" style="gap:6px">
        <strong style="font-size:12.5px">${escapeHtml(t("catalog.delete_kept_heading", { count: sharedKept.length }, `受保护的共享文件 · 将完整保留 (${sharedKept.length})`))}</strong>
        <ul class="delete-file-list is-protected">${sharedKept.map((f) => `<li>${formatDeleteFileEntryHtml(f)}</li>`).join("")}</ul>
      </div>`
    : "";

  bodyEl.innerHTML = `
    ${blocksHtml}
    ${warnHtml}
    <div class="detail-kv-grid">
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.delete_space_logical", "模型逻辑大小"))}</span><span class="detail-kv-val">${escapeHtml(formatBytesHuman(plan.logical_size_bytes || 0))}</span></div>
      <div class="detail-kv-item"><span class="detail-kv-label">${escapeHtml(t("catalog.delete_space_reclaimable", "预计可释放独占空间"))}</span><span class="detail-kv-val">${escapeHtml(formatBytesHuman(plan.reclaimable_bytes || 0))}</span></div>
    </div>
    ${modeHtml}
    ${filesHtml}
    ${keptHtml}
  `;

  if (confirmBtn) {
    confirmBtn.disabled = blocked || !plan.plan_token;
    syncDeleteConfirmButtonLabel();
  }
}

async function fetchDeletePlan() {
  const deleteFiles = Boolean($("delete-plan-files")?.checked);
  const permEl = $("delete-plan-permanent");
  if (permEl) {
    permEl.disabled = !deleteFiles;
    if (!deleteFiles) permEl.checked = false;
  }
  syncDeleteConfirmButtonLabel();
  if (!activeDeleteTarget) return;
  const permanent = Boolean(permEl?.checked);

  const { node, id } = activeDeleteTarget.request;
  const request = { node, id, delete_files: deleteFiles, permanent };
  // Changing options or reopening creates a new preview. Late replies cannot replace it.
  const target = { request, loading: true };
  activeDeleteTarget = target;
  renderDeletePlanBody();
  try {
    target.plan = await apiJson("/api/catalog/delete-plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
  } catch (err) {
    target.error = err;
  } finally {
    target.loading = false;
    if (activeDeleteTarget === target) {
      renderDeletePlanBody();
      if (target.plan && document.activeElement === document.body) $("delete-plan-files").focus();
    }
  }
}

async function openDeletePlanModal(node, id) {
  const m = findCatalogModel(node, id);
  const nMeta = catalogNodeMeta(node);
  const defaultDeleteFiles = Boolean(
    m?.can_delete_files === true || m?.source === "cached" || (Array.isArray(m?.assets) && m.assets.length > 0)
  );
  activeDeleteTarget = { request: { node, id } };
  $("delete-plan-subtitle").textContent = `${m?.name || id} (${id}) · ${nMeta.label}`;
  $("delete-plan-files").disabled = false;
  $("delete-plan-files").checked = defaultDeleteFiles;
  $("delete-plan-permanent").checked = false;
  syncDeleteConfirmButtonLabel();
  openModal("delete-plan-modal", {
    onClose: () => {
      activeDeleteTarget = null;
      deleteConfirmHold?.reset();
    },
  });
  await fetchDeletePlan();
}

async function executeDeletePlan() {
  const target = activeDeleteTarget;
  if (!target?.plan?.plan_token || target.plan.blocked) return;
  const btn = $("btn-delete-plan-confirm");
  const plan = target.plan;
  target.plan = null;
  btn.disabled = true;
  btn.textContent = t("catalog.delete_executing", "正在执行...");
  $("delete-plan-files").disabled = true;
  $("delete-plan-permanent").disabled = true;
  try {
    const res = await apiJson("/api/catalog/delete-execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...target.request, plan_token: plan.plan_token, confirm: true }),
    });
    if (activeDeleteTarget === target) closeModal("delete-plan-modal");
    if (activeDetailTarget?.id === target.request.id && activeDetailTarget.node === target.request.node) {
      closeModal("model-detail-modal");
    }
    const deletedCount = Array.isArray(res?.deleted_files) ? res.deleted_files.length : 0;
    const reclaimed = formatBytesHuman(res?.reclaimed_bytes || 0);
    showToast({
      message: t("catalog.delete_done", { files: deletedCount, reclaimed }, `已完成移除（删除 ${deletedCount} 个文件，释放 ${reclaimed}）`),
      type: "ok",
    });
    await rescanModels();
  } catch (err) {
    if (activeDeleteTarget !== target) {
      showToast({ message: err.message, type: "error" });
      return;
    }
    $("delete-plan-files").disabled = false;
    $("delete-plan-permanent").disabled = !target.request.delete_files;
    syncDeleteConfirmButtonLabel();
    target.error = err;
    renderDeletePlanBody();
  }
}

const ADD_MODEL_EXAMPLES = {
  mac_local: {
    chat: ["Qwen/Qwen3-8B-MLX-4bit", "mlx-community/Qwen2.5-14B-Instruct-4bit"],
    video: ["PipeNetwork/MiniMax-H3-MLX-8bit"],
    music: ["mlx-community/MiniMax-Music3-8bit", "mlx-community/MiniMax-Music3-4bit"],
  },
  wsl_cuda: {
    chat: ["Qwen/Qwen2.5-7B-Instruct"],
    image: ["wsl/noctq-v4", "Tongyi-MAI/Z-Image-Turbo", "black-forest-labs/FLUX.1-schnell"],
    video: ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"],
    music: ["facebook/musicgen-medium"],
  },
  colab: {
    chat: ["colab/qwen3.8-27b-vlm"],
    image: ["colab/minimax-h3-image", "https://huggingface.co/owner/repo/resolve/main/model.safetensors"],
    video: ["colab/minimax-h3-video"],
    music: ["colab/minimax-music3"],
  },
};

function getAddModelNodeTargets() {
  const nodes = Array.isArray(state.nodes) ? state.nodes : [];
  if (!nodes.length) {
    return [
      {
        id: "mac_local",
        title: t("catalog.add_node_mac", "本机 Mac (Splash / MLX)"),
        desc: t("catalog.add_node_mac_desc", "本地统一内存 MLX 推理与 Splash 对话池"),
      },
      {
        id: "wsl_cuda",
        title: t("catalog.add_node_wsl", "远端 WSL CUDA"),
        desc: t("catalog.add_node_wsl_desc", "按需独显 Diffusers 权重缓存"),
      },
      {
        id: "colab",
        title: t("catalog.add_node_colab", "云端 Colab"),
        desc: t("catalog.add_node_colab_desc", "ComfyUI / GDrive 弹性大显存权重"),
      },
    ];
  }

  const targets = [];
  const seen = new Set();

  const localMac = nodes.find((n) => canonicalNodeKind(n.kind) === "local_mac");
  if (!localMac || localMac.enabled !== false) {
    const id = localMac?.id || "mac_local";
    seen.add(id);
    targets.push({
      id,
      title: localMac?.label || t("catalog.add_node_mac", "本机 Mac (Splash / MLX)"),
      desc: t("catalog.add_node_mac_desc", "本地统一内存 MLX 推理与 Splash 对话池"),
    });
  }

  for (const n of nodes) {
    if (canonicalNodeKind(n.kind) !== "remote_ssh" || n.enabled === false) continue;
    if (!n.id || seen.has(n.id)) continue;
    seen.add(n.id);
    const desc = n.ssh_host
      ? `SSH · ${n.ssh_host}`
      : t("catalog.add_node_wsl_desc", "按需独显 Diffusers 权重缓存");
    targets.push({
      id: n.id,
      title: n.label || n.id,
      desc,
    });
  }

  const colabNode = nodes.find((n) => canonicalNodeKind(n.kind) === "colab_gate" && n.enabled !== false);
  if (colabNode && !seen.has("colab")) {
    seen.add("colab");
    targets.push({
      id: "colab",
      title: colabNode.label || t("catalog.add_node_colab", "云端 Colab"),
      desc: t("catalog.add_node_colab_desc", "ComfyUI / GDrive 弹性大显存权重"),
    });
  }

  if (!targets.length) {
    targets.push({
      id: "mac_local",
      title: t("catalog.add_node_mac", "本机 Mac (Splash / MLX)"),
      desc: t("catalog.add_node_mac_desc", "本地统一内存 MLX 推理与 Splash 对话池"),
    });
  }
  return targets;
}

function renderAddModelNodeCards() {
  const grid = $("add-model-node-grid");
  if (!grid) return [];
  const targets = getAddModelNodeTargets();
  const current = $("add-model-node")?.value || targets[0].id;
  grid.innerHTML = targets
    .map(
      (item) => `<button type="button" class="add-node-card${item.id === current ? " active" : ""}" data-add-node="${escapeAttr(item.id)}">
        <div class="add-node-title">${escapeHtml(item.title)}</div>
        <div class="add-node-desc">${escapeHtml(item.desc)}</div>
      </button>`
    )
    .join("");
  return targets;
}

export function renderAddModelExamples() {
  const wrap = $("add-model-examples");
  const repoInput = $("add-model-repo");
  if (!wrap) return;
  const node = $("add-model-node")?.value || "mac_local";
  const mod = $("add-model-modality")?.value || "image";
  const exampleGroup = node === "mac_local" || node === "colab" ? node : "wsl_cuda";
  const list =
    ADD_MODEL_EXAMPLES[exampleGroup]?.[mod] ||
    ADD_MODEL_EXAMPLES[exampleGroup]?.chat ||
    ADD_MODEL_EXAMPLES.wsl_cuda.image;
  if (repoInput && list.length) repoInput.placeholder = `e.g. ${list[0]}`;
  wrap.innerHTML = list
    .map((ex) => `<button type="button" class="example-chip" data-example-repo="${escapeAttr(ex)}">${escapeHtml(ex)}</button>`)
    .join("");
}

function setAddModelNode(node) {
  const targets = getAddModelNodeTargets();
  const allowedIds = targets.map((item) => item.id);
  let normalized = allowedIds.includes(node) ? node : null;
  if (!normalized && node === "wsl_cuda") {
    const firstSsh = targets.find((item) => item.id !== "mac_local" && item.id !== "colab");
    normalized = firstSsh?.id || null;
  }
  normalized = normalized || allowedIds[0] || "mac_local";
  if ($("add-model-node")) $("add-model-node").value = normalized;
  if (normalized === "mac_local" && $("add-model-modality")?.value === "image") {
    $("add-model-modality").value = "chat";
  }
  $("add-model-node-grid")?.querySelectorAll(".add-node-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.addNode === normalized);
  });
  renderAddModelExamples();
  resetDownloadPreview();
}

function setAddModelMode(mode) {
  addModelMode = mode === "import" ? "import" : "repo";
  $("add-model-mode-switch")?.querySelectorAll("button[data-add-mode]").forEach((btn) => {
    const active = btn.dataset.addMode === addModelMode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  const isImport = addModelMode === "import";
  $("add-model-repo-group")?.classList.toggle("hidden", isImport);
  $("add-model-import-group")?.classList.toggle("hidden", !isImport);
  $("add-model-adv")?.classList.toggle("hidden", isImport);
  resetDownloadPreview();
}

function wantsDownload() {
  return addModelMode === "repo" && $("add-model-node").value !== "colab" && $("add-model-download").checked;
}

function resetDownloadPreview() {
  previewRequest?.abort();
  previewRequest = null;
  activeDownloadPreview = null;
  $("download-preview-panel").classList.add("hidden");
  $("add-model-feedback").classList.add("hidden");
  $("add-model-download-wrap").classList.toggle("hidden", addModelMode === "import" || $("add-model-node").value === "colab");
  $("add-model-source-fields").classList.toggle("hidden", !wantsDownload());
  const btn = $("btn-add-model-submit");
  btn.disabled = false;
  btn.textContent = addModelMode === "import"
    ? t("catalog.import_submit", "原位导入")
    : wantsDownload()
    ? t("catalog.dl_preview_btn", "预览文件")
    : t("catalog.add_submit", "仅登记");
}

function updateDownloadPreviewSelectedSummary() {
  const listEl = $("download-preview-files");
  const sumEl = $("download-preview-selected-summary");
  const confirmBtn = $("btn-add-model-submit");
  if (!listEl || !activeDownloadPreview) return;
  const checks = Array.from(listEl.querySelectorAll("input[type='checkbox'][data-dl-file]"));
  const selected = checks.filter((c) => c.checked);
  let totalBytes = 0;
  for (const c of selected) {
    const sz = Number(c.dataset.dlBytes || 0);
    if (Number.isFinite(sz) && sz > 0) totalBytes += sz;
  }
  if (sumEl) {
    sumEl.textContent = `${selected.length} / ${checks.length} · ${formatBytesHuman(totalBytes)}`;
  }
  if (confirmBtn) {
    confirmBtn.disabled = selected.length === 0;
  }
}

function renderDownloadPreview(data) {
  activeDownloadPreview = data;
  const panel = $("download-preview-panel");
  const badgesEl = $("download-preview-badges");
  const customCodeEl = $("download-preview-custom-code");
  const metaEl = $("download-preview-meta");
  const filesEl = $("download-preview-files");
  if (!panel || !metaEl || !filesEl) return;

  panel.classList.remove("hidden");

  if (badgesEl) {
    const badges = [];
    if (data.source) badges.push(`<span class="pill">${escapeHtml(data.source)}</span>`);
    if (data.revision) badges.push(`<span class="mono-pill">${escapeHtml(data.revision)}</span>`);
    if (data.license) badges.push(`<span class="pill">${escapeHtml(data.license)}</span>`);
    badges.push(
      data.gated
        ? `<span class="pill pill-amber">${escapeHtml(t("catalog.dl_gated_badge", "需鉴权 (Gated)"))}</span>`
        : `<span class="pill">${escapeHtml(t("catalog.dl_open_badge", "公开可下载"))}</span>`
    );
    badgesEl.innerHTML = badges.join("");
  }

  if (customCodeEl) {
    const hasCustom = Boolean(data.requires_custom_code);
    customCodeEl.classList.toggle("hidden", !hasCustom);
    if (hasCustom) {
      const files = Array.isArray(data.custom_code_files) && data.custom_code_files.length
        ? data.custom_code_files.join(", ")
        : "trust_remote_code";
      customCodeEl.textContent = t(
        "catalog.dl_custom_code_warn",
        { files },
        `检测到自定义执行代码（默认不执行）：${files}`
      );
    }
  }

  const diskFree = data.disk_free_bytes != null ? formatBytesHuman(data.disk_free_bytes) : "--";
  const estTotal = data.estimated_total_bytes != null ? formatBytesHuman(data.estimated_total_bytes) : "--";
  metaEl.innerHTML = `
    <div class="detail-kv-item">
      <span class="detail-kv-label">${escapeHtml(t("catalog.dl_target_dir", "目标目录"))}</span>
      <span class="detail-kv-val mono-input" style="font-size:11.5px">${escapeHtml(data.target_dir || "--")}</span>
    </div>
    <div class="detail-kv-item">
      <span class="detail-kv-label">${escapeHtml(t("catalog.dl_disk_free", "磁盘剩余 / 预计下载"))}</span>
      <span class="detail-kv-val">${escapeHtml(`${diskFree} / ${estTotal}`)}</span>
    </div>
  `;

  const files = Array.isArray(data.files) ? data.files : [];
  filesEl.innerHTML = files.length
    ? files
        .map((f) => {
          const checked = Boolean(f.selected_default);
          const bytes = Number(f.size_bytes || 0);
          return `<label class="dl-file-row">
            <div class="dl-file-row-left">
              <input type="checkbox" data-dl-file="${escapeAttr(f.rfilename)}" data-dl-bytes="${escapeAttr(bytes)}" ${
            checked ? "checked" : ""
          } />
              <span class="dl-file-name">${escapeHtml(f.rfilename)}</span>
            </div>
            <div class="dl-file-meta">
              ${f.quant_tag ? `<span class="pill">${escapeHtml(f.quant_tag)}</span>` : ""}
              ${f.role ? `<span class="pill">${escapeHtml(f.role)}</span>` : ""}
              ${f.already_present ? `<span class="pill pill-amber">${escapeHtml(t("catalog.dl_already_present", "已存在"))}</span>` : ""}
              <span>${escapeHtml(formatBytesHuman(bytes))}</span>
            </div>
          </label>`;
        })
        .join("")
    : `<div class="node-foot">--</div>`;

  $("btn-add-model-submit").textContent = t("catalog.dl_confirm_btn", "确认开始下载");
  updateDownloadPreviewSelectedSummary();
  panel.scrollIntoView({ block: "nearest" });
}

async function previewCatalogDownload() {
  const repo = $("add-model-repo")?.value.trim() || "";
  if (!repo) {
    showAddModelFeedback(false, t("catalog.add_need_repo", "请填写模型仓库 ID 或直链 URL"));
    $("add-model-repo")?.focus();
    return;
  }
  const request = new AbortController();
  previewRequest = request;
  const btn = $("btn-add-model-submit");
  const orig = btn?.textContent || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("catalog.dl_preview_loading", "正在获取仓库文件清单...");
  }
  $("add-model-feedback")?.classList.add("hidden");
  try {
    const source = $("add-model-source")?.value || null;
    const revision = $("add-model-revision")?.value.trim() || null;
    const payload = {
      source,
      repo_or_url: repo,
      node: $("add-model-node")?.value || "mac_local",
      revision,
      modality: $("add-model-modality")?.value || null,
    };
    const data = await apiJson("/api/catalog/download-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: request.signal,
    });
    if (!request.signal.aborted) renderDownloadPreview(data);
  } catch (err) {
    if (request.signal.aborted) return;
    showAddModelFeedback(false, err?.message || String(err));
    btn.disabled = false;
    btn.textContent = orig;
  } finally {
    if (previewRequest === request) previewRequest = null;
  }
}

async function confirmCatalogDownload(payload) {
  const preview = activeDownloadPreview;
  const listEl = $("download-preview-files");
  const files = Array.from(listEl?.querySelectorAll("input[type='checkbox'][data-dl-file]:checked") || []).map(
    (c) => c.dataset.dlFile
  );
  if (!files.length) {
    showAddModelFeedback(false, t("catalog.dl_need_files", "请至少勾选一个需要下载的文件"));
    return;
  }
  const btn = $("btn-add-model-submit");
  const orig = btn?.textContent || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("catalog.add_submitting", "正在提交...");
  }
  try {
    const res = await apiJson("/api/catalog/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...payload,
        node: preview.node,
        repo_or_url: preview.repo_or_url,
        source: preview.source,
        revision: preview.revision,
        manifest_digest: preview.manifest_digest,
        files,
        confirm: true,
      }),
    });
    void refreshCatalog(false);
    if (preview !== activeDownloadPreview) return;
    resetDownloadPreview();
    if (res?.already_installed) {
      const msg = t(
        "catalog.dl_already_installed",
        { dir: res.target_dir || preview.target_dir || "" },
        `目标文件已完整存在，已直接复用：${res.target_dir || ""}`
      );
      showAddModelFeedback(true, msg);
      showToast({ message: msg, type: "ok" });
    } else if (res?.job_id) {
      showAddModelFeedback(true, t("catalog.dl_started", { id: res.job_id }, `已启动后台下载任务：${res.job_id}`));
      watchCatalogJob(res.job_id, { showInModal: true, isDownload: true });
    } else {
      showAddModelFeedback(true, res?.message || t("catalog.add_saved", "模型已添加到模型中心"));
    }
  } catch (err) {
    if (preview !== activeDownloadPreview) return;
    if (err.status === 400) resetDownloadPreview();
    else {
      btn.textContent = orig;
      updateDownloadPreviewSelectedSummary();
    }
    showAddModelFeedback(false, err?.message || String(err));
  }
}

/* --- Model Test Center & Side-by-Side Comparison --- */
function setEvalMode(mode) {
  const m = mode === "compare" ? "compare" : "single";
  activeEvalTarget.mode = m;
  $("eval-mode-switch")?.querySelectorAll("button[data-eval-mode]").forEach((btn) => {
    const active = btn.dataset.evalMode === m;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  $("eval-pane-single")?.classList.toggle("hidden", m !== "single");
  $("eval-pane-compare")?.classList.toggle("hidden", m !== "compare");
  if (m === "compare") {
    renderEvalCompareChips();
  }
}

function renderEvalCompareChips() {
  const wrap = $("eval-compare-chips");
  if (!wrap) return;
  const entries = Array.from(selectedCompareModels.values());
  if (!entries.length) {
    wrap.innerHTML = `<span class="node-foot">${escapeHtml(t("catalog.compare_need_two", "请先勾选至少 2 个模型进行对比"))}</span>`;
    return;
  }
  wrap.innerHTML = entries
    .map(
      ({ id, node }) =>
        `<span class="pill pill-amber">${escapeHtml(id.split("/").pop())} <span style="opacity:0.7">(${escapeHtml(
          node
        )})</span></span>`
    )
    .join("");
}

function renderEvalRunResults(run) {
  const banner = $("eval-contended-banner");
  const summaryEl = $("eval-summary-strip");
  const tbody = $("eval-cases-tbody");
  if (!tbody) return;

  if (!run) {
    banner?.classList.add("hidden");
    summaryEl?.classList.add("hidden");
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">${escapeHtml(
      t("eval.empty_cases", "点击「开始测试」运行真实节点端到端验证，结果将展示在此处。")
    )}</td></tr>`;
    return;
  }

  banner?.classList.toggle("hidden", !run.contended);

  if (summaryEl) {
    const passed = Number(run.passed_cases ?? 0);
    const total = Number(run.total_cases ?? (Array.isArray(run.cases) ? run.cases.length : 0));
    const ttft = run.median_ttft_ms != null ? `${Math.round(Number(run.median_ttft_ms))} ms` : "--";
    const decode = run.median_decode_tok_per_sec != null ? `${Number(run.median_decode_tok_per_sec).toFixed(1)} tok/s` : "--";
    const mem = run.peak_memory_mb != null ? `${(Number(run.peak_memory_mb) / 1024).toFixed(2)} GB` : "--";
    summaryEl.classList.remove("hidden");
    summaryEl.innerHTML = `
      <div class="eval-kpi-card"><span class="eval-kpi-label">${escapeHtml(run.modality === "asr" ? evalSuiteLabel(run) : t("eval.kpi_pass", "通过率"))}</span><span class="eval-kpi-value">${passed}/${total}</span></div>
      <div class="eval-kpi-card"><span class="eval-kpi-label">${escapeHtml(t("eval.kpi_ttft", "中位 TTFT"))}</span><span class="eval-kpi-value">${escapeHtml(ttft)}</span></div>
      <div class="eval-kpi-card"><span class="eval-kpi-label">${escapeHtml(t("eval.kpi_decode", "中位解码速率"))}</span><span class="eval-kpi-value">${escapeHtml(decode)}</span></div>
      <div class="eval-kpi-card"><span class="eval-kpi-label">${escapeHtml(t("eval.kpi_memory", "峰值内存"))}</span><span class="eval-kpi-value">${escapeHtml(mem)}</span></div>
    `;
  }

  const cases = Array.isArray(run.cases) ? run.cases : [];
  if (!cases.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">${escapeHtml(run.error || run.status || "--")}</td></tr>`;
    return;
  }
  tbody.innerHTML = cases
    .map((c) => {
      const stPill = c.skipped
        ? `<span class="pill">${escapeHtml(t("eval.case_skip", "跳过"))}</span>`
        : c.passed
        ? `<span class="eval-badge is-pass">${escapeHtml(t("eval.case_pass", "通过"))}</span>`
        : `<span class="eval-badge is-fail">${escapeHtml(t("eval.case_fail", "失败"))}</span>`;
      const ttft = c.ttft_ms != null ? `${Math.round(Number(c.ttft_ms))} ms` : "--";
      const tps = c.decode_tok_per_sec != null ? `${Number(c.decode_tok_per_sec).toFixed(1)} tok/s` : "--";
      const rTok = c.reasoning_tokens != null ? Number(c.reasoning_tokens) : 0;
      const cTok = c.content_tokens != null ? Number(c.content_tokens) : 0;
      const tokStr = rTok || cTok ? `${rTok} / ${cTok}` : "--";
      const dur = c.duration_ms != null ? `${(Number(c.duration_ms) / 1000).toFixed(2)}s` : "--";
      const detail = c.error || c.preview || "";
      const caseLabel = c.name === "asr" ? t("eval.asr_check", "ASR 连通性检查") : c.name;
      const unknown = c.name === "asr" && !c.actual_model_returned ? t("eval.unknown_model", "实际模型未知") : "";
      return `<tr>
        <td><strong>${escapeHtml(caseLabel || "--")}</strong></td>
        <td>${stPill}</td>
        <td>${escapeHtml(ttft)}</td>
        <td>${escapeHtml(tps)}</td>
        <td>${escapeHtml(tokStr)}</td>
        <td>${escapeHtml(dur)}</td>
        <td class="eval-case-detail">${escapeHtml([unknown, detail].filter(Boolean).join(" · "))}</td>
      </tr>`;
    })
    .join("");
}

async function loadEvalRunById(runId, target = activeEvalTarget) {
  if (!runId || target !== activeEvalTarget) return;
  target.runId = runId;
  try {
    const data = await apiJson(`/api/eval/runs/${encodeURIComponent(runId)}`);
    const run = data?.run || data;
    if (target !== activeEvalTarget || target.runId !== runId) return;
    if (evalKey(run.node, run.model_id) !== evalKey(target.node, target.modelId)) return;
    renderEvalRunResults(run);
  } catch (err) {
    showToast({ message: err?.message || String(err), type: "error" });
  }
}

async function openEvalCenterModal({ mode = "single", node = "mac_local", modelId = "", runId = null } = {}) {
  activeEvalTarget = { mode, node: node || "mac_local", modelId: modelId || "", runId };
  const nMeta = catalogNodeMeta(activeEvalTarget.node);
  if ($("eval-center-subtitle")) {
    $("eval-center-subtitle").textContent =
      mode === "compare"
        ? t("catalog.compare_selected_count", { count: selectedCompareModels.size }, `对比已选 (${selectedCompareModels.size})`)
        : `${activeEvalTarget.modelId} · ${nMeta.label}`;
  }
  $("eval-job-monitor")?.classList.add("hidden");
  $("eval-compare-feedback")?.classList.add("hidden");
  renderEvalComparison(null);
  renderEvalRunResults(null);
  setEvalMode(mode);
  openModal("eval-center-modal");

  if (mode === "single") {
    const targetRunId = runId || latestEvalByTarget.get(evalKey(node, modelId))?.id;
    if (targetRunId) await loadEvalRunById(targetRunId);
  }
}

async function runModelEval() {
  const target = activeEvalTarget;
  const modelId = target.modelId;
  if (!modelId) return;
  const suite = $("eval-suite-select")?.value || "quick";
  const reasoningEffort = $("eval-reasoning-select")?.value || null;
  const scenarios =
    suite === "scenario"
      ? Array.from($("eval-scenarios-grid")?.querySelectorAll("input[type='checkbox']:checked") || []).map((c) => c.value)
      : undefined;
  if (scenarios?.length === 0) {
    showToast({ message: t("eval.scenarios_required", "请选择至少一个验证场景。"), type: "error" });
    return;
  }

  const runBtn = $("btn-eval-run");
  const cancelBtn = $("btn-eval-cancel");
  const monitor = $("eval-job-monitor");
  const stepEl = $("eval-job-step");
  const barEl = $("eval-job-bar");
  const logsEl = $("eval-job-logs");

  if (runBtn) {
    runBtn.disabled = true;
    runBtn.textContent = t("eval.running", "测试运行中...");
  }
  if (activeEvalWatch) {
    activeEvalWatch.close();
    activeEvalWatch = null;
  }

  try {
    const res = await apiJson("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        node: activeEvalTarget.node || "mac_local",
        model_id: modelId,
        suite,
        scenarios,
        reasoning_effort: reasoningEffort || null,
        allow_cloud_wake: false,
      }),
    });
    const runId = res?.run_id;
    const jobId = res?.job_id;
    activeEvalJobId = jobId || null;

    if (jobId) {
      monitor?.classList.remove("hidden");
      cancelBtn?.classList.remove("hidden");
      if (logsEl) logsEl.textContent = "";
      if (barEl) barEl.style.width = "6%";
      if (stepEl) stepEl.textContent = `${t("eval.running", "测试运行中...")} (${jobId})`;

      activeEvalWatch = watchJobEvents(jobId, {
        onLog(d) {
          if (logsEl) {
            logsEl.textContent += (d.message || "") + "\n";
            logsEl.scrollTop = logsEl.scrollHeight;
          }
        },
        onStatus(d) {
          if (stepEl && d.message) stepEl.textContent = d.message;
          if (barEl && d.data?.progress_pct != null) {
            barEl.style.width = `${Math.min(100, Number(d.data.progress_pct))}%`;
          }
        },
        async onFinish(d) {
          activeEvalWatch = null;
          activeEvalJobId = null;
          cancelBtn?.classList.add("hidden");
          if (runBtn) {
            runBtn.disabled = false;
            runBtn.textContent = t("eval.run_btn", "开始测试");
          }
          if (barEl && d.kind === "done") barEl.style.width = "100%";
          if (stepEl) stepEl.textContent = d.message || t("status.succeeded", "已完成");
          if (runId) await loadEvalRunById(runId, target);
          await refreshEvalSummary();
        },
      });
    } else if (runId) {
      await loadEvalRunById(runId, target);
      await refreshEvalSummary();
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = t("eval.run_btn", "开始测试");
      }
    }
  } catch (err) {
    showToast({ message: err?.message || String(err), type: "error" });
    if (runBtn) {
      runBtn.disabled = false;
      runBtn.textContent = t("eval.run_btn", "开始测试");
    }
  }
}

function renderEvalComparison(data) {
  const wrap = $("eval-compare-table-wrap");
  if (!wrap) return;
  const rows = Array.isArray(data?.runs)
    ? data.runs
    : Array.isArray(data?.entries)
    ? data.entries
    : Array.isArray(data?.models)
    ? data.models
    : [];
  if (!rows.length) {
    wrap.innerHTML = `<div class="empty-row" style="padding:18px">${escapeHtml(
      data?.message || t("eval.compare_empty", "请勾选 2 个及以上模型并点击「生成对比报告」。")
    )}</div>`;
    return;
  }
  const warnHtml =
    Array.isArray(data?.warnings) && data.warnings.length
      ? `<div class="detail-alert" style="margin-bottom:8px">${data.warnings.map((w) => escapeHtml(w)).join("<br>")}</div>`
      : "";
  wrap.innerHTML = `${warnHtml}<table>
    <thead>
      <tr>
        <th>${escapeHtml(t("eval.compare_col_model", "模型 / 运行"))}</th>
        <th>${escapeHtml(t("eval.compare_col_suite", "套件"))}</th>
        <th>${escapeHtml(t("eval.compare_col_pass", "通过率"))}</th>
        <th>${escapeHtml(t("eval.compare_col_ttft", "TTFT"))}</th>
        <th>${escapeHtml(t("eval.compare_col_decode", "解码 tok/s"))}</th>
        <th>${escapeHtml(t("eval.compare_col_tokens", "总 Tokens"))}</th>
        <th>${escapeHtml(t("eval.compare_col_memory", "峰值内存"))}</th>
        <th>${escapeHtml(t("eval.compare_col_params", "参数 / 状态"))}</th>
      </tr>
    </thead>
    <tbody>
      ${rows
        .map((r) => {
          const passed = Number(r.passed_cases ?? 0);
          const total = Number(r.total_cases ?? 0);
          const passStr = total > 0 ? `${passed}/${total}` : r.status || "--";
          const ttft = r.median_ttft_ms != null ? `${Math.round(Number(r.median_ttft_ms))} ms` : "--";
          const tps = r.median_decode_tok_per_sec != null ? `${Number(r.median_decode_tok_per_sec).toFixed(1)} tok/s` : "--";
          const hasSplitTotal = r.total_reasoning_tokens != null || r.total_content_tokens != null;
          const hasLegacySplit = r.reasoning_tokens != null || r.content_tokens != null;
          const tokens = hasSplitTotal
            ? String(Number(r.total_reasoning_tokens || 0) + Number(r.total_content_tokens || 0))
            : r.total_tokens != null
            ? String(r.total_tokens)
            : hasLegacySplit
            ? String(Number(r.reasoning_tokens || 0) + Number(r.content_tokens || 0))
            : "--";
          const mem = r.peak_memory_mb != null ? `${(Number(r.peak_memory_mb) / 1024).toFixed(2)} GB` : "--";
          const effort = r.params?.reasoning_effort ?? r.reasoning_effort ?? "";
          const params = [
            effort ? `effort=${effort}` : "",
            r.modality === "asr" && !r.actual_model_returned ? t("eval.unknown_model", "实际模型未知") : r.backend_version || "",
            r.contended ? "⚠ contended" : "",
          ]
            .filter(Boolean)
            .join(" · ") || r.status || "--";
          return `<tr>
            <td><strong>${escapeHtml(r.model_id || "--")}</strong>
              <div class="node-foot">${escapeHtml([r.node, r.run_id || r.id].filter(Boolean).join(" · "))}</div>
            </td>
            <td>${escapeHtml(evalSuiteLabel(r))}</td>
            <td>${escapeHtml(passStr)}</td>
            <td>${escapeHtml(ttft)}</td>
            <td>${escapeHtml(tps)}</td>
            <td>${escapeHtml(tokens)}</td>
            <td>${escapeHtml(mem)}</td>
            <td class="eval-case-detail">${escapeHtml(params)}</td>
          </tr>`;
        })
        .join("")}
    </tbody>
  </table>`;
}

async function runEvalComparison() {
  const entries = Array.from(selectedCompareModels.values());
  if (entries.length < 2) {
    showToast({ message: t("catalog.compare_need_two", "请先勾选至少 2 个模型进行对比"), type: "error" });
    return;
  }
  const nodes = [...new Set(entries.map(({ node }) => node))];
  const fb = $("eval-compare-feedback");
  if (nodes.length !== 1) {
    const listed = nodes.join(", ");
    const message = t("eval.mixed_nodes", { nodes: listed }, `请选择同一节点的模型。当前选择包含 ${listed}。`);
    if (fb) {
      fb.className = "probe-banner fail";
      fb.textContent = message;
    }
    return;
  }
  const target = activeEvalTarget;
  const btn = $("btn-eval-compare-run");
  const orig = btn?.textContent || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("eval.compare_running", "正在生成对比...");
  }
  fb?.classList.add("hidden");
  try {
    const modelIds = entries.map(({ id }) => id);
    const [node] = nodes;
    const suite = $("eval-compare-suite")?.value || "quick";
    const data = await apiJson("/api/eval/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node, model_ids: modelIds, suite }),
    });
    if (target !== activeEvalTarget) return;
    const jobIds = data.job_ids || data.queued_job_ids || (data.job_id ? [data.job_id] : []);
    if (!jobIds.length || !data.run_ids?.length) {
      renderEvalComparison(data);
      return;
    }
    if (fb) {
      fb.className = "probe-banner ok";
      fb.textContent = `${t("eval.compare_running", "正在生成对比...")} ${node} · ${data.batch_id || ""}`;
    }
    target.batch = data.run_ids;
    const loadReport = async () => {
      try {
        const report = await apiJson("/api/eval/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run_ids: data.run_ids }),
        });
        if (target !== activeEvalTarget || target.batch !== data.run_ids) return;
        fb?.classList.add("hidden");
        renderEvalComparison(report);
      } catch (err) {
        if (target !== activeEvalTarget || target.batch !== data.run_ids || !fb) return;
        fb.className = "probe-banner fail";
        showEvalRetry(fb, err, loadReport);
      }
    };
    watchJobEvents(jobIds[jobIds.length - 1], {
      onFinish() {
        refreshEvalSummary();
        if (target === activeEvalTarget && target.batch === data.run_ids) loadReport();
      },
    });
  } catch (err) {
    if (target === activeEvalTarget && fb) {
      fb.className = "probe-banner fail";
      fb.textContent = err?.message || String(err);
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }
}

export function openAddModelModal() {
  const targets = renderAddModelNodeCards();
  const filter = state.catalogFilter;
  const initialNode =
    targets.some((item) => item.id === filter)
      ? filter
      : filter === "wsl_cuda"
      ? targets.find((item) => item.id !== "mac_local" && item.id !== "colab")?.id || targets[0]?.id || "mac_local"
      : targets[0]?.id || "mac_local";
  setAddModelNode(initialNode);
  setAddModelMode("repo");
  if ($("add-model-modality")) $("add-model-modality").value = initialNode === "mac_local" ? "chat" : "image";
  if ($("add-model-repo")) $("add-model-repo").value = "";
  if ($("add-model-source")) $("add-model-source").value = "";
  if ($("add-model-revision")) $("add-model-revision").value = "";
  if ($("add-model-import-path")) $("add-model-import-path").value = "";
  if ($("add-model-name")) $("add-model-name").value = "";
  if ($("add-model-steps")) $("add-model-steps").value = "";
  if ($("add-model-guidance")) $("add-model-guidance").value = "";
  if ($("add-model-download")) $("add-model-download").checked = true;
  if ($("add-model-adv")) $("add-model-adv").open = false;
  resetDownloadPreview();
  $("add-model-job-monitor")?.classList.add("hidden");
  renderAddModelExamples();
  openModal("add-model-modal", { focusEl: $("add-model-repo"), onClose: resetDownloadPreview });
}

export function closeAddModelModal() {
  closeModal("add-model-modal");
}

function showAddModelFeedback(ok, text) {
  const box = $("add-model-feedback");
  if (!box) return;
  box.className = `probe-banner ${ok ? "ok" : "fail"}`;
  box.textContent = text;
}

async function submitAddModel(e) {
  e.preventDefault();
  const btn = $("btn-add-model-submit");
  if (btn.disabled) return;
  const origText = btn.textContent;

  if (addModelMode === "import") {
    const path = $("add-model-import-path")?.value.trim() || "";
    if (!path) {
      showAddModelFeedback(false, t("catalog.import_need_path", "请填写已存在的本地模型路径"));
      $("add-model-import-path")?.focus();
      return;
    }
    const name = $("add-model-name")?.value.trim() || "";
    const modality = $("add-model-modality")?.value || null;
    const payload = {
      node: $("add-model-node").value || "mac_local",
      path,
      name: name || null,
      modality,
    };
    btn.disabled = true;
    btn.textContent = t("catalog.add_submitting", "正在提交...");
    $("add-model-feedback")?.classList.add("hidden");
    try {
      await apiJson("/api/catalog/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await rescanModels();
      showAddModelFeedback(true, t("catalog.import_saved", "模型已原位导入模型中心"));
      setTimeout(() => closeAddModelModal(), 650);
    } catch (err) {
      showAddModelFeedback(false, err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
    return;
  }

  const repo = $("add-model-repo").value.trim();
  if (!repo) {
    showAddModelFeedback(false, t("catalog.add_need_repo", "请填写模型仓库 ID 或直链 URL"));
    $("add-model-repo").focus();
    return;
  }
  const name = $("add-model-name").value.trim();
  const stepsRaw = $("add-model-steps").value.trim();
  const guidanceRaw = $("add-model-guidance").value.trim();
  const stepsNum = stepsRaw !== "" ? parseInt(stepsRaw, 10) : null;
  const guidanceNum = guidanceRaw !== "" ? parseFloat(guidanceRaw) : null;

  const payload = {
    node: $("add-model-node").value || "mac_local",
    modality: $("add-model-modality").value || "image",
    repo_or_url: repo,
    name: name || null,
    default_steps: Number.isFinite(stepsNum) ? stepsNum : null,
    default_guidance: Number.isFinite(guidanceNum) ? guidanceNum : null,
  };
  if (wantsDownload()) {
    return activeDownloadPreview ? confirmCatalogDownload(payload) : previewCatalogDownload();
  }

  btn.disabled = true;
  btn.textContent = t("catalog.add_submitting", "正在提交...");
  $("add-model-feedback")?.classList.add("hidden");

  try {
    await apiJson("/api/catalog/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    void refreshCatalog(false);
    showAddModelFeedback(true, t("catalog.add_saved", "模型已添加到模型中心"));
    setTimeout(closeAddModelModal, 650);
  } catch (err) {
    showAddModelFeedback(false, err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

/* --- Compute Nodes Manager & Guided Onboarding --- */
function slugifyNodeId(label, kind) {
  const cleaned = String(label || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 28);
  if (cleaned) return cleaned;
  if (kind === "colab_gate") return "colab_cloud";
  if (kind === "openai_provider") return "custom_cloud";
  return "remote_gpu";
}

function extractColabWorkflows(cw) {
  if (!cw) return [];
  if (Array.isArray(cw.workflows) && cw.workflows.length) return cw.workflows;
  if (Array.isArray(cw.profiles)) {
    const out = [];
    for (const p of cw.profiles) {
      if (Array.isArray(p.workflows)) out.push(...p.workflows);
    }
    return out;
  }
  return [];
}

async function refreshColabWorkbench() {
  try {
    state.colabWorkbench = await apiJson("/api/colab/workflows");
  } catch {
    state.colabWorkbench = null;
  }
}

export async function refreshNodes() {
  const finish = beginLoad("nodes");
  try {
    const data = await apiJson("/api/nodes");
    if (!Array.isArray(data?.nodes)) throw new Error("Invalid node list");
    if (!finish()) return;
    state.nodes = data.nodes;
    const hasColab = state.nodes.some((n) => canonicalNodeKind(n.kind) === "colab_gate" && n.enabled !== false);
    if (hasColab && state.activeView === "models") {
      await refreshColabWorkbench();
    }
    renderComputeNodes();
    syncStudioNodeSelects();
    syncCatalogToolbarButtons();
    renderAddModelNodeCards();
    populateModelSelects();
    if (state.catalogLoaded) {
      renderModelsTable();
      renderCustomStudioChips();
    }
  } catch (e) {
    if (finish(e)) renderComputeNodes();
  }
}

function applyStudioPresetChip(chip, kind) {
  if (!chip) return;
  const presetsId = kind === "image" ? "img-presets" : "vid-presets";
  const nodeSelId = kind === "image" ? "img-node" : "vid-node";
  const modelId = kind === "image" ? "img-model" : "vid-model";
  const stepsId = kind === "image" ? "img-steps" : "vid-steps";
  const guidanceId = kind === "image" ? "img-guidance" : "vid-guidance";

  $(presetsId)?.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
  chip.classList.add("active");

  const sel = $(nodeSelId);
  if (sel && chip.dataset.node) {
    const match = Array.from(sel.options).find(
      (o) => !o.disabled && (o.value === chip.dataset.node || (chip.dataset.node === "wsl_cuda" && o.dataset.kind === "remote_ssh"))
    );
    if (match) sel.value = match.value;
  }
  if (chip.dataset.model && $(modelId)) $(modelId).value = chip.dataset.model;
  if (chip.dataset.steps != null && chip.dataset.steps !== "" && $(stepsId)) $(stepsId).value = chip.dataset.steps;
  if (chip.dataset.guidance != null && chip.dataset.guidance !== "" && $(guidanceId)) {
    $(guidanceId).value = chip.dataset.guidance;
  }
  if (kind === "video") {
    if (chip.dataset.frames && $("vid-frames")) $("vid-frames").value = chip.dataset.frames;
    if (chip.dataset.fps && $("vid-fps")) $("vid-fps").value = chip.dataset.fps;
    if (chip.dataset.size) {
      state.vidSize = chip.dataset.size;
      $("vid-ratio-group")?.querySelectorAll(".seg-btn").forEach((x) => {
        x.classList.toggle("active", x.dataset.size === state.vidSize);
      });
    }
  }
  chip.scrollIntoView?.({ inline: "nearest", block: "nearest" });
}

function decorateStudioPresetChips(presetsId, kind) {
  const row = $(presetsId);
  if (!row) return;
  const chips = Array.from(row.querySelectorAll(".chip"));
  chips.forEach((chip, idx) => {
    if (!chip.dataset.origOrder) {
      chip.dataset.origOrder = String(idx);
    }
    if (!chip.dataset.baseLabel) {
      chip.dataset.baseLabel = chip.textContent.trim();
    }
    const nodeId = chip.dataset.node || "mac_local";
    const r = getNodeReadiness(nodeId);
    chip.classList.toggle("is-disabled", !r.enabled);
    chip.classList.toggle("is-prepare", r.enabled && r.state === "prepare");
    chip.setAttribute("aria-disabled", r.enabled ? "false" : "true");
    const base = escapeHtml(chip.dataset.baseLabel);
    if (!r.enabled) {
      chip.innerHTML = `<span>${base}</span><span class="chip-status-badge is-disabled">${escapeHtml(r.label)}</span>`;
    } else if (r.state === "prepare") {
      chip.innerHTML = `<span>${base}</span><span class="chip-status-badge is-prepare">${escapeHtml(r.label)}</span>`;
    } else {
      chip.textContent = chip.dataset.baseLabel;
    }
  });

  // Order enabled chips ahead of disabled chips (preserving original order within each group)
  // so active enabled targets sit immediately visible at the left on mobile viewports.
  const ordered = [...chips].sort((a, b) => {
    const da = a.classList.contains("is-disabled") ? 1 : 0;
    const db = b.classList.contains("is-disabled") ? 1 : 0;
    if (da !== db) return da - db;
    return Number(a.dataset.origOrder || 0) - Number(b.dataset.origOrder || 0);
  });
  for (const chip of ordered) {
    row.appendChild(chip);
  }

  // Auto-select first enabled preset if currently selected preset or node targets a disabled node
  const nodeSel = $(kind === "image" ? "img-node" : "vid-node");
  const activeChip = row.querySelector(".chip.active");
  const activeDisabled = !activeChip || activeChip.classList.contains("is-disabled");
  const curNodeDisabled = nodeSel?.value ? !getNodeReadiness(nodeSel.value).enabled : true;

  if (activeDisabled || curNodeDisabled) {
    const firstEnabled = ordered.find((c) => !c.classList.contains("is-disabled"));
    if (firstEnabled) {
      applyStudioPresetChip(firstEnabled, kind);
    }
  } else if (activeChip) {
    activeChip.scrollIntoView?.({ inline: "nearest", block: "nearest" });
  }
}

export function syncStudioNodeSelects() {
  const nodes = Array.isArray(state.nodes) ? state.nodes : [];
  const options = [];
  const seen = new Set();

  if (nodes.length) {
    const order = { remote_ssh: 0, local_mac: 1, colab_gate: 2 };
    const sorted = [...nodes].sort((a, b) => {
      const enDiff = Number(b.enabled !== false) - Number(a.enabled !== false);
      if (enDiff !== 0) return enDiff;
      return (order[canonicalNodeKind(a.kind)] ?? 9) - (order[canonicalNodeKind(b.kind)] ?? 9);
    });
    for (const n of sorted) {
      const kind = canonicalNodeKind(n.kind);
      if (kind === "openai_provider") continue;
      const val = kind === "colab_gate" ? n.id || "colab" : n.id || (kind === "local_mac" ? "mac_local" : "");
      if (!val || seen.has(val)) continue;
      seen.add(val);
      const r = getNodeReadiness(val);
      const baseLabel =
        n.label || (kind === "local_mac" ? t("node.mac_mlx", "本机 Mac MLX") : kind === "colab_gate" ? t("node.colab_gpu", "Colab 弹性云端 GPU") : val);
      options.push({
        value: val,
        kind,
        enabled: r.enabled,
        readiness: r.state,
        label: `${baseLabel} · ${r.label}`,
      });
    }
  }

  if (!options.some((o) => o.enabled)) {
    const fallbackMac = {
      value: "mac_local",
      kind: "local_mac",
      enabled: true,
      readiness: "ready",
      label: `${t("node.mac_mlx", "本机 Mac MLX")} · ${t("studio.readiness_ready", "可运行")}`,
    };
    if (!seen.has("mac_local")) options.unshift(fallbackMac);
  }

  for (const id of ["img-node", "vid-node"]) {
    const sel = $(id);
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = "";
    for (const item of options) {
      const opt = document.createElement("option");
      opt.value = item.value;
      opt.textContent = item.label;
      opt.disabled = !item.enabled;
      opt.dataset.kind = item.kind;
      sel.appendChild(opt);
    }
    const prevValid = prev && options.some((item) => item.value === prev && item.enabled);
    if (prevValid) {
      sel.value = prev;
    } else {
      const firstEnabled = options.find((item) => item.enabled);
      if (firstEnabled) sel.value = firstEnabled.value;
    }
  }

  decorateStudioPresetChips("img-presets", "image");
  decorateStudioPresetChips("vid-presets", "video");
  hooks.syncStudioCapabilities?.();
}

const COLAB_PRIORITY_PRESETS = ["A100", "G4,A100", "G4,H100,A100"];

function parseColabOrderCsv(str) {
  const seen = new Set();
  const out = [];
  for (const raw of String(str || "").split(",")) {
    const tok = raw.trim().toUpperCase();
    if (tok && !seen.has(tok)) {
      seen.add(tok);
      out.push(tok);
    }
  }
  return out;
}

function syncColabPriorityCustomVisibility() {
  const sel = $("node-colab-priority-preset");
  const wrap = $("node-colab-priority-custom-wrap");
  if (!sel || !wrap) return;
  wrap.classList.toggle("hidden", sel.value !== "custom");
}

function renderColabWorkbenchHtml(node) {
  const cw = state.colabWorkbench || {};
  const cState = normalizeStatusKey(cw.state || node.status || (node.enabled ? "sleeping" : "disabled"));
  const nodeOrder = Array.isArray(node.accelerator_order) && node.accelerator_order.length ? node.accelerator_order : null;
  const candidates =
    nodeOrder ||
    (Array.isArray(cw.accelerator_candidates) && cw.accelerator_candidates.length
      ? cw.accelerator_candidates
      : ["G4", "H100", "A100"]);
  const fallbackSecs = node.fallback_timeout_secs ?? cw.fallback_timeout_secs ?? 60;
  const idleMin = node.idle_timeout_min ?? cw.idle_timeout_min ?? 10;
  const activeAcc = (cw.accelerator || "").toUpperCase();
  const chainHtml = candidates
    .map((acc) => {
      const isAct = activeAcc && activeAcc.includes(String(acc).toUpperCase());
      return `<span class="colab-gpu-chip${isAct ? " active" : ""}">${escapeHtml(acc)}</span>`;
    })
    .join(`<span class="colab-chain-arrow">→</span>`);

  const isSleeping = !node.enabled || ["sleeping", "offline", "stopped", "disabled"].includes(cState);
  const canWake = node.enabled && !["ready", "waking"].includes(cState);

  const vlm = cw.vlm || {};
  const vlmState = normalizeStatusKey(vlm.state || vlm.status || (vlm.loaded ? "loaded" : vlm.sleeping ? "sleeping" : "stopped"));
  const vlmModel = vlm.model || "colab-vlm";
  const workflows = extractColabWorkflows(cw);
  const workbenchUrl = node.base_url || "http://127.0.0.1:18788";

  const wfListHtml = workflows.length
    ? workflows
        .map((w) => {
          const name = typeof w === "string" ? w : w.label || w.name || w.id || "workflow";
          const wfId = typeof w === "string" ? "" : w.id && w.id !== name ? w.id : "";
          const desc = typeof w === "string" ? "" : w.kind || w.task || w.description || "";
          return `<div class="colab-wf-row">
            <span class="colab-wf-name">${escapeHtml(name)}</span>
            <span class="colab-wf-meta">${escapeHtml([wfId, desc].filter(Boolean).join(" · "))}</span>
          </div>`;
        })
        .join("")
    : `<div class="node-foot" style="padding:6px 2px">${escapeHtml(t("colab.no_workflows", "暂无可用工作流（请先探测或唤醒网关）"))}</div>`;

  return `<div class="colab-workbench" data-colab-panel>
    <div class="colab-control-row">
      <div class="colab-chain">
        <span class="node-meta-k" style="margin-right:4px">${escapeHtml(t("colab.priority_label", "GPU 优先级"))}</span>
        ${chainHtml}
      </div>
      <div class="inline-actions">
        <button type="button" class="btn-soft" data-colab-act="wake" ${canWake ? "" : "disabled"}>${escapeHtml(t("action.wake", "唤醒"))}</button>
        <button type="button" class="btn-soft" data-colab-act="stop" ${isSleeping ? "disabled" : ""}>${escapeHtml(t("action.stop", "休眠"))}</button>
      </div>
    </div>
    <div class="colab-policy-row">
      <span class="pill">${escapeHtml(t("colab.fallback_badge", "单卡探测"))} ${escapeHtml(String(fallbackSecs))}s</span>
      <span class="pill">${escapeHtml(t("colab.idle_badge", "空闲自动释放"))} ${escapeHtml(String(idleMin))} min</span>
    </div>
    <div class="colab-vlm-bar">
      <div class="inline-actions">
        <strong style="font-size:12px">${escapeHtml(t("colab.vlm_title", "Colab 远端 VLM"))}</strong>
        <span class="mono-pill">${escapeHtml(vlmModel)}</span>
        ${pill(vlmState)}
      </div>
      <div class="inline-actions">
        <button type="button" class="btn-soft" data-colab-vlm="load">${escapeHtml(t("colab.vlm_load", "加载 VLM"))}</button>
        <button type="button" class="btn-soft" data-colab-vlm="sleep">${escapeHtml(t("colab.vlm_sleep", "休眠 VLM"))}</button>
      </div>
    </div>
    <div class="colab-autowake-hint">⚡ ${escapeHtml(t("colab.autowake_hint", "收到 colab/<模型> 请求时自动唤醒"))}</div>
    <div class="node-foot hidden" data-colab-status></div>
    <details class="colab-wf-details">
      <summary>
        <span>${escapeHtml(t("colab.workflows", "可用 Colab 工作流"))} (${workflows.length})</span>
      </summary>
      <div class="colab-wf-list">${wfListHtml}</div>
    </details>
    <div class="node-foot-row colab-workbench-foot">
      <a class="link-btn" href="${escapeAttr(safeUrl(workbenchUrl, { allowExternal: true }))}" target="_blank" rel="noopener">${escapeHtml(t("colab.open_workbench", "打开工作台 ↗"))}</a>
    </div>
  </div>`;
}

export function renderComputeNodes() {
  const grid = $("compute-nodes-grid");
  if (!grid) return;
  const load = getLoadState("nodes");
  renderLoadNotice($("nodes-error-banner"), load.error, {
    resource: "nodes",
    title: t("error.nodes_title"),
    cached: load.hasValue,
  });
  if (!load.hasValue) return;
  if (!state.nodes.length) {
    grid.innerHTML = `<div class="surface empty-canvas"><div class="empty-title">${escapeHtml(
      t("nodes.empty", "暂未配置算力节点")
    )}</div></div>`;
    return;
  }
  const order = { local_mac: 0, remote_ssh: 1, colab_gate: 2, openai_provider: 3 };
  const sorted = [...state.nodes].sort((a, b) => {
    const ka = order[canonicalNodeKind(a.kind)] ?? 9;
    const kb = order[canonicalNodeKind(b.kind)] ?? 9;
    if (ka !== kb) return ka - kb;
    if (Boolean(b.builtin) !== Boolean(a.builtin)) return b.builtin ? 1 : -1;
    return String(a.id).localeCompare(String(b.id));
  });

  grid.innerHTML = sorted
    .map((n) => {
      const kind = canonicalNodeKind(n.kind);
      const isBuiltin = Boolean(n.builtin) || n.id === "mac_local";
      const isCloud = kind === "openai_provider";
      const kindLabel = t(`nodes.kind.${kind}`, kind);
      const kicker =
        kind === "local_mac"
          ? "LOCAL · APPLE SILICON"
          : kind === "remote_ssh"
          ? "REMOTE SSH · CUDA"
          : kind === "colab_gate"
          ? "ELASTIC CLOUD · COLAB GATE"
          : "CLOUD PROVIDER · OPENAI API";
      const statusStr = n.enabled === false ? "disabled" : n.status || "online";
      const endpoint = n.ssh_host || n.base_url || (kind === "local_mac" ? "127.0.0.1 (Local)" : "-");
      const caps = Array.isArray(n.capabilities) ? n.capabilities : [];
      const cacheParts = [];
      if (kind === "colab_gate") {
        const ord = Array.isArray(n.accelerator_order) && n.accelerator_order.length ? n.accelerator_order : ["G4", "H100", "A100"];
        cacheParts.push(ord.join(" → "));
        cacheParts.push(`${n.fallback_timeout_secs ?? 60}s`);
        cacheParts.push(`${n.idle_timeout_min ?? 10}m idle`);
      } else if (isCloud) {
        if (n.preset && n.preset !== "custom") cacheParts.push(n.preset);
        if (n.has_api_key && n.masked_api_key) {
          cacheParts.push(t("nodes.cloud.key_saved", { masked: n.masked_api_key }, `已保存 ${n.masked_api_key}`));
        } else {
          cacheParts.push(t("nodes.cloud.key_missing", "未配置密钥"));
        }
        const exposedCount = Array.isArray(n.exposed_models) ? n.exposed_models.length : 0;
        cacheParts.push(`${exposedCount} models`);
      } else {
        if (n.model_cache_dir) cacheParts.push(n.model_cache_dir);
        if (n.model_cache_max_gb) cacheParts.push(`${n.model_cache_max_gb} GB`);
        if (n.idle_ttl != null) cacheParts.push(`TTL ${n.idle_ttl}s`);
      }
      const cloudSampleModels =
        isCloud && Array.isArray(n.exposed_models) && n.exposed_models.length
          ? n.exposed_models.slice(0, 4).join(" · ") +
            (n.exposed_models.length > 4 ? ` (+${n.exposed_models.length - 4})` : "")
          : "";
      const defaultModels = [n.default_image_model, n.default_video_model]
        .filter(Boolean)
        .map((m) => m.split("/").pop())
        .join(" · ");
      const probe = state.nodeProbes[n.id];
      const probeHtml = probe
        ? `<div class="probe-banner ${probe.reachable ? "ok" : "fail"}">
            <div class="probe-banner-head">
              <span>${probe.reachable ? escapeHtml(t("nodes.probe.reachable", "连通成功")) : escapeHtml(t("nodes.probe.unreachable", "不可达"))}</span>
              <span>${probe.latency_ms != null ? `${probe.latency_ms} ms` : ""}</span>
            </div>
            <div>${escapeHtml(probe.summary || "")}</div>
          </div>`
        : "";

      return `<article class="surface compute-node-card${n.enabled === false ? " is-disabled" : ""}" data-node-card="${escapeAttr(n.id)}">
        <div class="compute-node-head">
          <div>
            <div class="node-kicker">${kicker}</div>
            <div class="compute-node-title-row">
              <span class="compute-node-title">${escapeHtml(n.label || n.id)}</span>
              <span class="mono-pill">${escapeHtml(n.id)}</span>
              <span class="pill">${escapeHtml(kindLabel)}</span>
            </div>
          </div>
          ${pill(statusStr)}
        </div>

        <div class="node-meta-well">
          <div class="node-meta-item">
            <span class="node-meta-k">${escapeHtml(t("nodes.field.endpoint", "连接地址"))}</span>
            <span class="node-meta-v mono-input">${escapeHtml(endpoint)}</span>
          </div>
          <div class="node-meta-item">
            <span class="node-meta-k">${escapeHtml(isCloud ? t("nodes.field.api_key", "密钥状态") : t("nodes.field.cache", "缓存与策略"))}</span>
            <span class="node-meta-v node-meta-tokens">${
              cacheParts.length
                ? cacheParts.map((part) => `<span class="meta-token">${escapeHtml(part)}</span>`).join('<span class="meta-sep">·</span>')
                : "-"
            }</span>
          </div>
          ${cloudSampleModels ? `<div class="node-meta-item wide"><span class="node-meta-k">${escapeHtml(t("nodes.field.models", "已聚合模型"))}</span><span class="node-meta-v mono-input" style="font-size:11.5px">${escapeHtml(cloudSampleModels)}</span></div>` : ""}
          ${defaultModels ? `<div class="node-meta-item wide"><span class="node-meta-k">${escapeHtml(t("nodes.field.defaults", "默认模型"))}</span><span class="node-meta-v">${escapeHtml(defaultModels)}</span></div>` : ""}
          ${!isCloud && n.detail && String(n.detail).trim() !== String(endpoint).trim() ? `<div class="node-meta-item wide"><span class="node-meta-v" style="color:var(--text-secondary);font-weight:400">${escapeHtml(n.detail)}</span></div>` : ""}
        </div>

        ${caps.length ? `<div class="cap-row">${caps.map((c) => `<span class="cap-tag">${escapeHtml(c)}</span>`).join("")}</div>` : ""}

        ${kind === "colab_gate" ? renderColabWorkbenchHtml(n) : ""}
        ${probeHtml}

        <div class="node-actions-bar">
          <div class="inline-actions">
            <button type="button" class="btn-soft" data-node-probe="${escapeAttr(n.id)}">${escapeHtml(
        isCloud ? t("nodes.cloud.probe_fetch", "探测并拉取模型") : t("nodes.action.probe", "连通性探测")
      )}</button>
            <button type="button" class="btn-soft" data-node-edit="${escapeAttr(n.id)}">${escapeHtml(t("nodes.action.configure", "配置"))}</button>
          </div>
          ${isBuiltin ? "" : `<button type="button" class="danger-link" data-node-delete="${escapeAttr(n.id)}">${escapeHtml(t("nodes.action.delete", "删除"))}</button>`}
        </div>
      </article>`;
    })
    .join("");

  // Attach 0.8s amber hold-to-confirm on Colab wake buttons (stop/sleep remains single-click)
  for (const h of colabWakeHolds) h.destroy();
  colabWakeHolds = [];
  for (const wakeBtn of grid.querySelectorAll('button[data-colab-act="wake"]')) {
    const handle = attachHoldToConfirm(wakeBtn, {
      durationMs: 800,
      tone: "amber",
      getHoldHint: () => t("motion.hold_colab_wake", "按住 0.8 秒唤醒 Colab"),
      getCancelMessage: () => t("motion.hold_cancelled", "已松开，未触发高风险操作，请按住 0.8 秒确认"),
      getConfirmedMessage: () => t("motion.hold_confirmed", "已确认执行"),
      onConfirm: () => executeColabActionButton(wakeBtn, "wake"),
    });
    colabWakeHolds.push(handle);
  }
}

async function executeColabActionButton(colabAct, act) {
  const panel = colabAct.closest("[data-colab-panel]");
  const statusEl = panel?.querySelector("[data-colab-status]");
  colabAct.disabled = true;
  if (statusEl) {
    statusEl.textContent = `${act}...`;
    statusEl.classList.remove("hidden");
  }
  try {
    await apiJson(`/api/colab/${act}`, { method: "POST", body: "{}" });
    await refreshNodes();
    hooks.markOverviewDirty();
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = err.message;
      statusEl.classList.remove("hidden");
    }
    showToast({ message: err.message, type: "error" });
  } finally {
    if (colabAct.isConnected) colabAct.disabled = false;
  }
}

async function probeNodeById(nodeId, btn) {
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = t("nodes.action.testing", "探测中...");
  try {
    const res = await apiJson(`/api/nodes/${encodeURIComponent(nodeId)}/probe`, { method: "POST", body: "{}" });
    state.nodeProbes[nodeId] = res;
    const node = state.nodes.find((x) => x.id === nodeId);
    if (node && canonicalNodeKind(node.kind) === "colab_gate") {
      await refreshColabWorkbench();
    }
    if (node && canonicalNodeKind(node.kind) === "openai_provider" && res?.reachable) {
      await Promise.all([refreshNodes(), refreshV1Models()]);
    } else {
      renderComputeNodes();
    }
  } catch (err) {
    state.nodeProbes[nodeId] = { ok: false, reachable: false, summary: err.message };
    renderComputeNodes();
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

async function deleteNodeById(nodeId) {
  const ok = await confirmDialog(
    t("nodes.delete_confirm", "确定要删除算力节点吗？此操作将从配置中移除该节点。"),
    { confirmLabel: t("action.delete", "删除") }
  );
  if (!ok) return;
  await apiJson(`/api/nodes/${encodeURIComponent(nodeId)}`, { method: "DELETE" });
  delete state.nodeProbes[nodeId];
  showToast({ message: t("toast.node_deleted", "算力节点已移除"), type: "ok" });
  await Promise.all([refreshNodes(), refreshV1Models()]);
  hooks.markOverviewDirty();
}

function applyCloudPreset(presetId, { forceOverwrite = false } = {}) {
  const p = CLOUD_PROVIDER_PRESETS[presetId] || CLOUD_PROVIDER_PRESETS.custom;
  state.nodeModal.preset = p.id;
  $("node-cloud-presets")?.querySelectorAll("button[data-cloud-preset]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cloudPreset === p.id);
  });
  if (state.nodeModal.mode === "create" || forceOverwrite) {
    state.nodeModal.discoveredModels = null;
    if (p.id !== "custom") {
      $("node-label").value = p.label;
      $("node-base-url").value = p.base_url;
      if (!state.nodeModal.idTouched) {
        $("node-id").value = p.slug;
        $("node-id-preview").textContent = `id: ${p.slug}`;
      }
    } else if (forceOverwrite) {
      $("node-label").value = "";
      $("node-base-url").value = "";
      if (!state.nodeModal.idTouched) {
        $("node-id").value = "custom_cloud";
        $("node-id-preview").textContent = "id: custom_cloud";
      }
    }
  }
}

function setNodeModalKind(kind) {
  state.nodeModal.kind = kind;
  $("node-type-grid")?.querySelectorAll(".node-type-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.nodeKind === kind);
  });
  const isRemote = kind === "remote_ssh";
  const isColab = kind === "colab_gate";
  const isCloud = kind === "openai_provider";
  $("node-field-ssh")?.classList.toggle("hidden", !isRemote);
  $("node-field-url")?.classList.toggle("hidden", isRemote);
  $("node-colab-config")?.classList.toggle("hidden", !isColab);
  $("node-cloud-presets-wrap")?.classList.toggle("hidden", !isCloud);
  $("node-cloud-config")?.classList.toggle("hidden", !isCloud);
  $("node-field-idle-ttl")?.classList.toggle("hidden", isColab || isCloud);
  $("node-field-cache-dir")?.classList.toggle("hidden", isColab || isCloud);
  $("node-field-cache-max")?.classList.toggle("hidden", isColab || isCloud);
  $("node-field-hf-endpoint")?.classList.toggle("hidden", isCloud);
  $("node-field-default-img")?.classList.toggle("hidden", isCloud);
  $("node-field-default-vid")?.classList.toggle("hidden", isCloud);
  const testBtn = $("btn-node-test");
  if (testBtn) {
    testBtn.textContent = isCloud
      ? t("nodes.cloud.probe_fetch", "探测并拉取模型")
      : t("nodes.wizard.test", "测试连通性");
  }
  if (isColab) syncColabPriorityCustomVisibility();
  if (state.nodeModal.mode === "create") {
    if (isCloud) {
      applyCloudPreset(state.nodeModal.preset || "openai", { forceOverwrite: true });
      return;
    }
    if (isColab && !$("node-base-url").value.trim()) $("node-base-url").value = "http://127.0.0.1:18788";
    if (isRemote && !$("node-cache-dir").value.trim()) $("node-cache-dir").value = "~/.cache/mira/models";
    if (isRemote && !$("node-cache-max-gb").value.trim()) $("node-cache-max-gb").value = "80";
    syncDerivedNodeId();
  }
}

function setNodeWizardStep(step) {
  $("node-step-1")?.classList.toggle("hidden", step !== 1);
  $("node-step-2")?.classList.toggle("hidden", step !== 2);
  $("node-step-ind-1")?.classList.toggle("active", step === 1);
  $("node-step-ind-2")?.classList.toggle("active", step === 2);
  if (step === 2) {
    if (state.nodeModal.kind === "openai_provider" && state.nodeModal.preset !== "custom") {
      $("node-api-key")?.focus();
    } else {
      $("node-label")?.focus();
    }
  }
}

function syncDerivedNodeId() {
  if (state.nodeModal.mode !== "create" || state.nodeModal.idTouched) return;
  if (state.nodeModal.kind === "openai_provider" && state.nodeModal.preset && state.nodeModal.preset !== "custom") {
    const p = CLOUD_PROVIDER_PRESETS[state.nodeModal.preset];
    if (p && $("node-label").value.trim() === p.label) {
      $("node-id").value = p.slug;
      $("node-id-preview").textContent = `id: ${p.slug}`;
      return;
    }
  }
  const slug = slugifyNodeId($("node-label").value, state.nodeModal.kind);
  $("node-id").value = slug;
  $("node-id-preview").textContent = `id: ${slug}`;
}

function resetCloudModalSecretControls(existingNode = null) {
  const keyInput = $("node-api-key");
  const badge = $("node-api-key-badge");
  const clearWrap = $("node-clear-key-wrap");
  const clearCb = $("node-clear-api-key");
  if (keyInput) keyInput.value = "";
  if (clearCb) clearCb.checked = false;

  if (existingNode && existingNode.has_api_key && existingNode.masked_api_key) {
    if (badge) {
      badge.textContent = t("nodes.cloud.key_saved", { masked: existingNode.masked_api_key }, `已保存 ${existingNode.masked_api_key}`);
      badge.classList.remove("hidden");
    }
    if (keyInput) {
      keyInput.placeholder = t(
        "nodes.cloud.api_key_keep_placeholder",
        { masked: existingNode.masked_api_key },
        `留空保持已存密钥 (${existingNode.masked_api_key}) 不变`
      );
    }
    clearWrap?.classList.remove("hidden");
  } else {
    badge?.classList.add("hidden");
    if (keyInput) {
      keyInput.placeholder = t("nodes.cloud.api_key_placeholder", "粘贴服务商 API Key（不会写入 mira.toml）");
    }
    clearWrap?.classList.add("hidden");
  }
}

export function openCloudProviderModal(initialPreset = "openai") {
  openNodeModal(null);
  state.nodeModal.preset = initialPreset;
  setNodeModalKind("openai_provider");
  setNodeWizardStep(2);
}

export function openNodeModal(existingNode = null) {
  const banner = $("node-probe-banner");
  banner.className = "probe-banner hidden";
  banner.innerHTML = "";
  $("node-adv-details").open = false;

  if (existingNode) {
    const kind = canonicalNodeKind(existingNode.kind);
    const isBuiltin = Boolean(existingNode.builtin) || existingNode.id === "mac_local";
    const preset = existingNode.preset || (CLOUD_PROVIDER_PRESETS[existingNode.id] ? existingNode.id : "custom");
    state.nodeModal = {
      mode: "edit",
      kind,
      preset,
      editingId: existingNode.id,
      builtin: isBuiltin,
      idTouched: true,
      discoveredModels: null,
    };
    $("node-modal-title").textContent = t("nodes.wizard.edit_title", "配置算力节点");
    $("node-wizard-steps").classList.add("hidden");
    $("btn-node-back").classList.add("hidden");
    $("node-id").value = existingNode.id || "";
    $("node-id").readOnly = true;
    $("node-id-preview").textContent = `id: ${existingNode.id}`;
    $("node-label").value = existingNode.label || existingNode.id || "";
    $("node-ssh-host").value = existingNode.ssh_host || "";
    $("node-base-url").value = existingNode.base_url || "";
    $("node-enabled").checked = existingNode.enabled !== false;
    $("node-idle-ttl").value = existingNode.idle_ttl != null ? String(existingNode.idle_ttl) : "";
    $("node-cache-dir").value = existingNode.model_cache_dir || "";
    $("node-cache-max-gb").value = existingNode.model_cache_max_gb != null ? String(existingNode.model_cache_max_gb) : "";
    $("node-hf-endpoint").value = existingNode.hf_endpoint || "";
    $("node-default-img").value = existingNode.default_image_model || "";
    $("node-default-vid").value = existingNode.default_video_model || "";
    if ($("node-cloud-models")) {
      $("node-cloud-models").value = Array.isArray(existingNode.models) ? existingNode.models.join(", ") : "";
    }
    resetCloudModalSecretControls(existingNode);
    $("node-cloud-presets")?.querySelectorAll("button[data-cloud-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.cloudPreset === preset);
    });
    const orderArr =
      Array.isArray(existingNode.accelerator_order) && existingNode.accelerator_order.length
        ? existingNode.accelerator_order.map((x) => String(x).trim().toUpperCase()).filter(Boolean)
        : ["G4", "H100", "A100"];
    const orderCsv = orderArr.join(",");
    if (COLAB_PRIORITY_PRESETS.includes(orderCsv)) {
      $("node-colab-priority-preset").value = orderCsv;
      $("node-colab-priority-custom").value = orderCsv;
    } else {
      $("node-colab-priority-preset").value = "custom";
      $("node-colab-priority-custom").value = orderCsv;
    }
    $("node-colab-fallback-timeout").value = String(existingNode.fallback_timeout_secs ?? 60);
    $("node-colab-idle-timeout").value = String(existingNode.idle_timeout_min ?? 10);
    setNodeModalKind(kind);
    setNodeWizardStep(2);
    openModal("node-modal", { focusEl: kind === "openai_provider" ? $("node-api-key") : $("node-label") });
  } else {
    state.nodeModal = {
      mode: "create",
      kind: "remote_ssh",
      preset: "openai",
      editingId: null,
      builtin: false,
      idTouched: false,
      discoveredModels: null,
    };
    $("node-modal-title").textContent = t("nodes.wizard.add_title", "添加算力节点");
    $("node-wizard-steps").classList.remove("hidden");
    $("btn-node-back").classList.remove("hidden");
    $("node-id").readOnly = false;
    $("node-id").value = "remote_gpu";
    $("node-id-preview").textContent = "id: remote_gpu";
    $("node-label").value = "";
    $("node-ssh-host").value = "";
    $("node-base-url").value = "http://127.0.0.1:18788";
    $("node-enabled").checked = true;
    $("node-idle-ttl").value = "300";
    $("node-cache-dir").value = "~/.cache/mira/models";
    $("node-cache-max-gb").value = "80";
    $("node-hf-endpoint").value = "";
    $("node-default-img").value = "Tongyi-MAI/Z-Image-Turbo";
    $("node-default-vid").value = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    if ($("node-cloud-models")) $("node-cloud-models").value = "";
    resetCloudModalSecretControls(null);
    $("node-colab-priority-preset").value = "G4,A100";
    $("node-colab-priority-custom").value = "G4,A100";
    $("node-colab-fallback-timeout").value = "60";
    $("node-colab-idle-timeout").value = "10";
    setNodeModalKind("remote_ssh");
    setNodeWizardStep(1);
    openModal("node-modal", { focusEl: $("btn-node-next") });
  }
}

function collectNodeDraft() {
  const kind = state.nodeModal.kind;
  const isCloud = kind === "openai_provider";
  const isColab = kind === "colab_gate";
  const label = $("node-label").value.trim();
  const id = $("node-id").value.trim() || slugifyNodeId(label, kind);
  const idleRaw = $("node-idle-ttl").value.trim();
  const cacheMaxRaw = $("node-cache-max-gb").value.trim();
  let acceleratorOrder = null;
  let fallbackTimeoutSecs = null;
  let idleTimeoutMin = null;
  if (isColab) {
    const presetVal = $("node-colab-priority-preset")?.value || "G4,H100,A100";
    const csv = presetVal === "custom" ? $("node-colab-priority-custom")?.value || "" : presetVal;
    const parsed = parseColabOrderCsv(csv);
    acceleratorOrder = parsed.length ? parsed : ["G4", "H100", "A100"];
    const fbRaw = $("node-colab-fallback-timeout")?.value.trim();
    const idRaw = $("node-colab-idle-timeout")?.value.trim();
    const fbNum = fbRaw ? parseInt(fbRaw, 10) : 60;
    const idNum = idRaw ? parseInt(idRaw, 10) : 10;
    fallbackTimeoutSecs = Number.isFinite(fbNum) && fbNum > 0 ? fbNum : 60;
    idleTimeoutMin = Number.isFinite(idNum) && idNum > 0 ? idNum : 10;
  }
  const apiKeyVal = isCloud ? ($("node-api-key")?.value || "").trim() : "";
  const clearKey = isCloud && Boolean($("node-clear-api-key")?.checked) && !apiKeyVal;
  const modelsCsv = isCloud ? ($("node-cloud-models")?.value || "").trim() : "";
  return {
    id,
    kind,
    preset: isCloud ? state.nodeModal.preset || "custom" : undefined,
    label: label || id,
    enabled: $("node-enabled").checked,
    ssh_host: kind === "remote_ssh" ? $("node-ssh-host").value.trim() || null : null,
    base_url: kind !== "remote_ssh" ? $("node-base-url").value.trim() || null : null,
    api_key: isCloud && apiKeyVal ? apiKeyVal : undefined,
    clear_api_key: clearKey ? true : undefined,
    models: isCloud ? modelsCsv : undefined,
    discovered_models:
      isCloud && Array.isArray(state.nodeModal.discoveredModels) ? state.nodeModal.discoveredModels : undefined,
    idle_ttl: !isColab && !isCloud && idleRaw !== "" ? parseInt(idleRaw, 10) : null,
    model_cache_dir: !isColab && !isCloud ? $("node-cache-dir").value.trim() || null : null,
    model_cache_max_gb: !isColab && !isCloud && cacheMaxRaw !== "" ? parseFloat(cacheMaxRaw) : null,
    hf_endpoint: !isCloud ? $("node-hf-endpoint").value.trim() || null : null,
    default_image_model: !isCloud ? $("node-default-img").value.trim() || null : null,
    default_video_model: !isCloud ? $("node-default-vid").value.trim() || null : null,
    accelerator_order: acceleratorOrder,
    fallback_timeout_secs: fallbackTimeoutSecs,
    idle_timeout_min: idleTimeoutMin,
  };
}

function renderModalProbeBanner(res) {
  const banner = $("node-probe-banner");
  const ok = Boolean(res?.reachable);
  banner.className = `probe-banner ${ok ? "ok" : "fail"}`;
  const fetchedModels = Array.isArray(res?.details?.models) ? res.details.models : [];
  if (ok && state.nodeModal.kind === "openai_provider") {
    state.nodeModal.discoveredModels = fetchedModels;
  }
  const details =
    res?.details && typeof res.details === "object"
      ? Object.entries(res.details)
          .filter(([k, v]) => k !== "models" && v != null && v !== "")
          .slice(0, 4)
          .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
          .join(" · ")
      : "";
  const modelsPreview = fetchedModels.length
    ? `<div class="node-foot">${escapeHtml(
        t("nodes.cloud.fetched_preview", { count: fetchedModels.length }, `已获取 ${fetchedModels.length} 个上游模型`)
      )}: <span class="mono-input">${escapeHtml(
        fetchedModels.slice(0, 6).join(", ") + (fetchedModels.length > 6 ? ` (+${fetchedModels.length - 6})` : "")
      )}</span></div>`
    : "";
  banner.innerHTML = `<div class="probe-banner-head">
      <span>${ok ? escapeHtml(t("nodes.probe.reachable", "连通成功")) : escapeHtml(t("nodes.probe.unreachable", "不可达"))}</span>
      <span>${res?.latency_ms != null ? `${res.latency_ms} ms` : ""}</span>
    </div>
    <div>${escapeHtml(res?.summary || "")}</div>
    ${modelsPreview}
    ${details ? `<div class="node-foot">${escapeHtml(details)}</div>` : ""}`;
}

function validatedNodeDraft() {
  const draft = collectNodeDraft();
  const ssh = draft.kind === "remote_ssh";
  const needsUrl = draft.kind === "colab_gate" || draft.kind === "openai_provider";
  if ((ssh && !draft.ssh_host) || (needsUrl && !draft.base_url)) {
    const field = ssh ? t("nodes.wizard.ssh_host") : t("nodes.wizard.base_url");
    renderModalProbeBanner({ reachable: false, summary: t("nodes.required", { field }) });
    $(ssh ? "node-ssh-host" : "node-base-url").focus();
    return null;
  }
  return draft;
}

async function testNodeDraft() {
  const draft = validatedNodeDraft();
  if (!draft) return;
  const btn = $("btn-node-test");
  const isCloud = draft.kind === "openai_provider";
  btn.disabled = true;
  btn.textContent = t("nodes.action.testing", "探测中...");
  try {
    const res = await apiJson("/api/nodes/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(draft),
    });
    if (res.reachable === false) res.summary = `${res.summary || ""} ${t("nodes.probe_hint")}`;
    renderModalProbeBanner(res);
  } catch (err) {
    renderModalProbeBanner({ reachable: false, summary: err.message });
  } finally {
    btn.disabled = false;
    btn.textContent = isCloud
      ? t("nodes.cloud.probe_fetch", "探测并拉取模型")
      : t("nodes.wizard.test", "测试连通性");
  }
}

async function saveNodeDraft(e) {
  e.preventDefault();
  const draft = validatedNodeDraft();
  if (!draft?.id || $("btn-node-save").disabled) return;
  const btn = $("btn-node-save");
  btn.disabled = true;
  btn.textContent = t("nodes.action.saving", "保存中...");
  try {
    const isEdit = state.nodeModal.mode === "edit" && state.nodeModal.editingId;
    const url = isEdit ? `/api/nodes/${encodeURIComponent(state.nodeModal.editingId)}` : "/api/nodes";
    await apiJson(url, {
      method: isEdit ? "PUT" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(draft),
    });
    closeModal("node-modal");
    showToast({ message: t("toast.node_saved", "算力节点已保存"), type: "ok" });
    await Promise.all([refreshNodes(), refreshV1Models(), refreshModels()]);
    hooks.markOverviewDirty();
  } catch (err) {
    renderModalProbeBanner({ reachable: false, summary: err.message });
  } finally {
    btn.disabled = false;
    btn.textContent = t("nodes.wizard.save", "保存节点");
  }
}

async function copyClientOpenAiConfig() {
  let baseUrl = `${window.location.origin}/v1`;
  try {
    const resp = await fetch("/.well-known/mira.json", { cache: "no-store" });
    if (resp.ok) {
      const wk = await resp.json();
      if (typeof wk?.openai_base_url === "string" && wk.openai_base_url.trim()) {
        baseUrl = wk.openai_base_url.trim();
      }
    }
  } catch {
    // Fall back to current window origin /v1
  }
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(baseUrl);
    } else {
      const ta = document.createElement("textarea");
      ta.value = baseUrl;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showToast({
      message: t(
        "nodes.copy_client_toast",
        { url: baseUrl },
        `已复制 Base URL: ${baseUrl}（请在客户端配置 mira.toml 中的 Bearer API Key）`
      ),
      type: "ok",
    });
  } catch {
    showToast({ message: t("toast.copy_failed", "复制失败"), type: "error" });
  }
}

/* --- Agent Workflows (stored cleanly in state.workflows) --- */
export function renderWorkflowsTable() {
  const tbody = $("workflows-tbody");
  if (!tbody) return;
  const list = Array.isArray(state.workflows) ? state.workflows : [];
  const load = getLoadState("workflows");
  renderLoadNotice($("workflows-error-banner"), load.error, {
    resource: "workflows",
    title: t("error.workflows_title", "无法加载历史工作流"),
    cached: load.hasValue,
  });
  if (load.error && !load.hasValue) {
    tbody.innerHTML = "";
    return;
  }

  tbody.innerHTML = list.length
    ? list
        .map(
          (w) => `<tr>
            <td class="mono-input">${escapeHtml(w.job_id)}</td>
            <td>${escapeHtml(w.name)}</td>
            <td>${pill(w.status)}</td>
            <td>${w.duration_ms ? `${(w.duration_ms / 1000).toFixed(1)}s` : "-"}</td>
            <td><button type="button" class="link-btn" data-wf-load="${escapeAttr(w.id)}">${escapeHtml(t("flows.load_script", "载入"))}</button></td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="5" class="empty-row">${escapeHtml(t("flows.empty", "暂无历史工作流"))}</td></tr>`;
}

export async function refreshWorkflows() {
  const finish = beginLoad("workflows");
  try {
    const data = await apiJson("/api/workflows");
    if (!Array.isArray(data?.workflows)) throw new Error("Invalid workflow list");
    if (!finish()) return;
    state.workflows = data.workflows;
    renderWorkflowsTable();
  } catch (e) {
    if (!finish(e)) return;
    renderWorkflowsTable();
  }
}

async function runCustomWorkflow() {
  const script = $("wf-script").value;
  const name = $("wf-name").value.trim() || "workflow.py";
  if (!script.trim()) return;
  $("btn-wf-run").disabled = true;
  $("wf-status").textContent = t("flows.submitting", "提交中...");
  const logEl = $("wf-logs");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  try {
    const res = await apiJson("/api/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, script, modality: "workflow" }),
    });
    $("wf-status").textContent = `${t("status.running", "运行中")} ${res.job_id}`;
    watchJobEvents(res.job_id, {
      onLog(d) {
        logEl.textContent += (d.message || "") + "\n";
        logEl.scrollTop = logEl.scrollHeight;
      },
      onFinish(d) {
        $("btn-wf-run").disabled = false;
        const st = normalizeStatusKey(d.data?.status || d.kind || "done");
        $("wf-status").textContent = t(`status.${st}`, st);
        refreshWorkflows();
        hooks.markOverviewDirty();
      },
    });
  } catch (err) {
    $("btn-wf-run").disabled = false;
    $("wf-status").textContent = submissionError(err);
    showToast({ message: $("wf-status").textContent, type: "error" });
  }
}

export function bindModelsNodesEvents() {
  $("models-tabs")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    $("models-tabs").querySelectorAll(".seg-tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    document.querySelectorAll(".models-pane").forEach((p) => p.classList.toggle("active", p.id === `mtab-${b.dataset.mtab}`));
    if (b.dataset.mtab === "nodes") refreshNodes();
    if (b.dataset.mtab === "local") {
      refreshModels();
      refreshCatalog(false);
    }
    if (b.dataset.mtab === "flows") refreshWorkflows();
  });

  // Compute Nodes modal & Cloud Provider presets
  $("btn-refresh-nodes")?.addEventListener("click", refreshNodes);
  $("btn-add-node")?.addEventListener("click", () => openNodeModal(null));
  $("btn-add-cloud-provider")?.addEventListener("click", () => openCloudProviderModal("openai"));
  $("btn-catalog-add-cloud")?.addEventListener("click", () => openCloudProviderModal("openai"));
  $("btn-copy-openai-config")?.addEventListener("click", copyClientOpenAiConfig);
  $("btn-catalog-copy-openai")?.addEventListener("click", copyClientOpenAiConfig);
  $("btn-node-close")?.addEventListener("click", () => closeModal("node-modal"));
  $("node-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "node-modal") closeModal("node-modal");
  });
  $("node-type-grid")?.addEventListener("click", (e) => {
    const card = e.target.closest(".node-type-card");
    if (card) setNodeModalKind(card.dataset.nodeKind);
  });
  $("node-cloud-presets")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-cloud-preset]");
    if (btn) applyCloudPreset(btn.dataset.cloudPreset, { forceOverwrite: true });
  });
  $("btn-node-next")?.addEventListener("click", () => setNodeWizardStep(2));
  $("btn-node-back")?.addEventListener("click", () => setNodeWizardStep(1));
  $("node-label")?.addEventListener("input", syncDerivedNodeId);
  $("node-id")?.addEventListener("input", () => {
    state.nodeModal.idTouched = true;
    $("node-id-preview").textContent = `id: ${$("node-id").value.trim() || "..."}`;
  });
  $("node-colab-priority-preset")?.addEventListener("change", syncColabPriorityCustomVisibility);
  $("btn-node-test")?.addEventListener("click", testNodeDraft);
  $("node-step-2")?.addEventListener("submit", saveNodeDraft);

  $("compute-nodes-grid")?.addEventListener("click", async (e) => {
    const probeBtn = e.target.closest("button[data-node-probe]");
    if (probeBtn) {
      await probeNodeById(probeBtn.dataset.nodeProbe, probeBtn);
      return;
    }
    const editBtn = e.target.closest("button[data-node-edit]");
    if (editBtn) {
      const node = state.nodes.find((x) => x.id === editBtn.dataset.nodeEdit);
      if (node) openNodeModal(node);
      return;
    }
    const delBtn = e.target.closest("button[data-node-delete]");
    if (delBtn) {
      delBtn.disabled = true;
      try {
        await deleteNodeById(delBtn.dataset.nodeDelete);
      } catch (err) {
        showToast({ message: err.message, type: "error" });
      } finally {
        if (delBtn.isConnected) delBtn.disabled = false;
      }
      return;
    }
    const colabAct = e.target.closest("button[data-colab-act]");
    if (colabAct) {
      const act = colabAct.dataset.colabAct;
      // Wake uses 0.8s hold-to-confirm; stop (sleep) remains instant single-click
      if (act === "wake") return;
      await executeColabActionButton(colabAct, act);
      return;
    }
    const colabVlm = e.target.closest("button[data-colab-vlm]");
    if (colabVlm) {
      const act = colabVlm.dataset.colabVlm;
      const panel = colabVlm.closest("[data-colab-panel]");
      const nodeCardId = colabVlm.closest("[data-node-card]")?.dataset.nodeCard;
      const statusEl = panel?.querySelector("[data-colab-status]");
      colabVlm.disabled = true;
      if (statusEl) {
        statusEl.textContent = `VLM ${act}...`;
        statusEl.classList.remove("hidden");
      }
      try {
        const res = await apiJson(`/api/colab/vlm/${act}`, { method: "POST", body: "{}" });
        await refreshColabWorkbench();
        renderComputeNodes();
        const freshCard = nodeCardId ? document.querySelector(`[data-node-card="${CSS.escape(nodeCardId)}"]`) : null;
        const freshStatus = freshCard?.querySelector("[data-colab-status]");
        if (freshStatus && (res?.message || res?.state || res?.status)) {
          freshStatus.textContent = res.message || `VLM: ${res.state || res.status}`;
          freshStatus.classList.remove("hidden");
        }
      } catch (err) {
        if (statusEl) {
          statusEl.textContent = err.message;
          statusEl.classList.remove("hidden");
        }
        showToast({ message: err.message, type: "error" });
      } finally {
        colabVlm.disabled = false;
      }
    }
  });

  // Model Center & Integrated WSL LRU Cache
  $("btn-refresh-models")?.addEventListener("click", rescanModels);
  $("btn-catalog-refresh-wsl")?.addEventListener("click", () => refreshCatalog(true));
  if ($("btn-colab-prepare")) {
    colabPrepareHold?.destroy();
    colabPrepareHold = attachHoldToConfirm($("btn-colab-prepare"), {
      durationMs: 800,
      tone: "amber",
      getHoldHint: () => t("motion.hold_colab_prepare", "按住 0.8 秒同步 GDrive 权重"),
      getCancelMessage: () => t("motion.hold_cancelled", "已松开，未触发高风险操作，请按住 0.8 秒确认"),
      getConfirmedMessage: () => t("motion.hold_confirmed", "已确认执行"),
      onConfirm: () => {
        void runColabPrepare();
      },
    });
  }
  $("btn-add-model")?.addEventListener("click", openAddModelModal);
  $("btn-add-model-close")?.addEventListener("click", closeAddModelModal);
  $("btn-add-model-cancel")?.addEventListener("click", closeAddModelModal);
  $("add-model-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "add-model-modal") closeAddModelModal();
  });
  $("add-model-mode-switch")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-add-mode]");
    if (!btn) return;
    setAddModelMode(btn.dataset.addMode);
    if (btn.dataset.addMode === "import") {
      if ($("add-model-modality")) $("add-model-modality").value = "chat";
      $("add-model-import-path")?.focus();
    } else {
      $("add-model-repo")?.focus();
    }
  });
  $("add-model-node-grid")?.addEventListener("click", (e) => {
    const card = e.target.closest(".add-node-card");
    if (card) setAddModelNode(card.dataset.addNode);
  });
  $("add-model-modality")?.addEventListener("change", renderAddModelExamples);
  $("add-model-examples")?.addEventListener("click", (e) => {
    const ex = e.target.closest("button[data-example-repo]");
    if (!ex) return;
    resetDownloadPreview();
    $("add-model-repo").value = ex.dataset.exampleRepo;
    $("add-model-repo").focus();
  });
  for (const id of ["add-model-repo", "add-model-revision", "add-model-source", "add-model-modality", "add-model-download"]) {
    $(id)?.addEventListener("input", resetDownloadPreview);
  }
  $("download-preview-files")?.addEventListener("change", (e) => {
    if (e.target.matches("input[type='checkbox'][data-dl-file]")) {
      updateDownloadPreviewSelectedSummary();
    }
  });
  $("add-model-form")?.addEventListener("submit", submitAddModel);

  // Model Detail Drawer
  $("btn-model-detail-close")?.addEventListener("click", () => closeModal("model-detail-modal"));
  $("model-detail-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "model-detail-modal") closeModal("model-detail-modal");
  });
  $("model-detail-body")?.addEventListener("click", (e) => {
    const evalRow = e.target.closest(".detail-eval-row[data-detail-eval-run]");
    if (evalRow) {
      openEvalCenterModal({
        mode: "single",
        node: evalRow.dataset.detailEvalNode,
        modelId: evalRow.dataset.detailEvalModel,
        runId: evalRow.dataset.detailEvalRun,
      });
    }
  });
  $("model-detail-footer")?.addEventListener("click", async (e) => {
    const testBtn = e.target.closest("button[data-detail-test-id]");
    if (testBtn) {
      openEvalCenterModal({
        mode: "single",
        node: testBtn.dataset.detailTestNode,
        modelId: testBtn.dataset.detailTestId,
      });
      return;
    }
    const defBtn = e.target.closest("button[data-detail-default]");
    if (defBtn) {
      defBtn.disabled = true;
      try {
        await setDefaultChatModel(defBtn.dataset.detailDefault);
      } catch (err) {
        showToast({ message: err.message, type: "error" });
      } finally {
        if (defBtn.isConnected) defBtn.disabled = false;
      }
      return;
    }
    const delBtn = e.target.closest("button[data-detail-delete-id]");
    if (delBtn) {
      await openDeletePlanModal(delBtn.dataset.detailDeleteNode, delBtn.dataset.detailDeleteId);
    }
  });

  // Model Test Center & Comparison Modal
  $("btn-eval-center-close")?.addEventListener("click", () => closeModal("eval-center-modal"));
  $("eval-center-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "eval-center-modal") closeModal("eval-center-modal");
  });
  $("eval-mode-switch")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-eval-mode]");
    if (btn) setEvalMode(btn.dataset.evalMode);
  });
  $("eval-suite-select")?.addEventListener("change", (e) => {
    $("eval-scenarios-wrap")?.classList.toggle("hidden", e.target.value !== "scenario");
  });
  $("btn-eval-run")?.addEventListener("click", runModelEval);
  $("btn-eval-cancel")?.addEventListener("click", () => {
    if (activeEvalJobId) {
      apiJson(`/api/jobs/${encodeURIComponent(activeEvalJobId)}/cancel`, { method: "POST" });
    }
  });
  $("btn-eval-compare-run")?.addEventListener("click", runEvalComparison);
  $("btn-compare-selected")?.addEventListener("click", () => {
    if (selectedCompareModels.size < 2) {
      showToast({ message: t("catalog.compare_need_two", "请先勾选至少 2 个模型进行对比"), type: "error" });
      return;
    }
    openEvalCenterModal({ mode: "compare" });
  });
  $("catalog-select-all")?.addEventListener("change", (e) => {
    const checked = Boolean(e.target.checked);
    document.querySelectorAll("#models-tbody input.catalog-row-check[data-select-model-id]").forEach((cb) => {
      cb.checked = checked;
      selectEvalTarget(cb);
    });
    syncCompareSelectedButton();
  });

  // Two-Phase Safe Delete Preview Modal
  $("btn-delete-plan-close")?.addEventListener("click", () => closeModal("delete-plan-modal"));
  $("btn-delete-plan-cancel")?.addEventListener("click", () => closeModal("delete-plan-modal"));
  $("delete-plan-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "delete-plan-modal") closeModal("delete-plan-modal");
  });
  $("delete-plan-files")?.addEventListener("change", fetchDeletePlan);
  $("delete-plan-permanent")?.addEventListener("change", fetchDeletePlan);
  if ($("btn-delete-plan-confirm")) {
    deleteConfirmHold?.destroy();
    deleteConfirmHold = attachHoldToConfirm($("btn-delete-plan-confirm"), {
      durationMs: 800,
      tone: "danger",
      isArmed: isDeletePlanPhysicalArmed,
      getHoldHint: () =>
        $("delete-plan-permanent")?.checked
          ? t("motion.hold_delete_permanent", "按住 0.8 秒永久删除")
          : t("motion.hold_delete_files", "按住 0.8 秒删除磁盘文件"),
      getCancelMessage: () => t("motion.hold_cancelled", "已松开，未触发高风险操作，请按住 0.8 秒确认"),
      getConfirmedMessage: () => t("motion.hold_confirmed", "已确认执行"),
      onConfirm: () => {
        void executeDeletePlan();
      },
    });
  }

  // Modality, State & Search Filters
  $("catalog-modality-filter")?.addEventListener("change", (e) => {
    catalogModalityFilter = e.target.value || "all";
    renderModelsTable();
  });
  $("catalog-state-filter")?.addEventListener("change", (e) => {
    catalogStateFilter = e.target.value || "all";
    renderModelsTable();
  });
  $("catalog-search-input")?.addEventListener("input", (e) => {
    catalogSearchQuery = e.target.value || "";
    renderModelsTable();
  });

  // Close open row "More" menus when clicking outside
  document.addEventListener("click", (e) => {
    const inside = e.target.closest(".row-more-menu");
    document.querySelectorAll(".row-more-menu[open]").forEach((el) => {
      if (el !== inside) el.removeAttribute("open");
    });
  });

  const cancelCatalogJob = () => {
    if (state.activeCatalogJobId) {
      apiJson(`/api/jobs/${encodeURIComponent(state.activeCatalogJobId)}/cancel`, { method: "POST" });
    }
  };
  $("btn-catalog-job-cancel")?.addEventListener("click", cancelCatalogJob);
  $("btn-add-model-job-cancel")?.addEventListener("click", cancelCatalogJob);
  $("btn-catalog-job-pause")?.addEventListener("click", () => controlDownloadJob("pause"));
  $("btn-add-model-job-pause")?.addEventListener("click", () => controlDownloadJob("pause"));
  $("btn-catalog-job-resume")?.addEventListener("click", () => controlDownloadJob("resume"));
  $("btn-add-model-job-resume")?.addEventListener("click", () => controlDownloadJob("resume"));
  $("btn-catalog-job-retry")?.addEventListener("click", () => controlDownloadJob("retry"));
  $("btn-add-model-job-retry")?.addEventListener("click", () => controlDownloadJob("retry"));

  $("catalog-filter-pills")?.addEventListener("click", (e) => {
    const pillBtn = e.target.closest("button[data-catalog-filter]");
    if (!pillBtn) return;
    state.catalogFilter = pillBtn.dataset.catalogFilter || "all";
    $("catalog-filter-pills").querySelectorAll("button[data-catalog-filter]").forEach((b) => {
      const isSelected = b.dataset.catalogFilter === state.catalogFilter;
      b.classList.toggle("active", isSelected);
      b.setAttribute("aria-selected", isSelected ? "true" : "false");
    });
    renderModelsTable();
    if (state.catalogFilter === "wsl_cuda" && hasEnabledRemoteSshNode()) refreshWslCache(false);
  });

  $("mac-energy-pills")?.addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-gpu-share]");
    if (!btn || gpuShareBusy) return;
    const target = normalizeGpuShare(btn.dataset.gpuShare);
    gpuShareBusy = true;
    syncGpuSharePills();
    try {
      const res = await apiJson("/api/llm/gpu-share", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gpu_share: target }),
      });
      if (res.failed?.length || res.persisted === false) {
        showToast({ message: t("toast.gpu_share_incomplete"), type: "error" });
      } else {
        gpuShare = { target, actual: null, mixed: false };
        showToast({ message: t("toast.gpu_share_saved", { target }), type: "ok" });
      }
    } catch (err) {
      showToast({ message: err?.message || t("toast.gpu_share_failed"), type: "error" });
    } finally {
      gpuShareBusy = false;
      syncGpuSharePills();
      await refreshModels();
    }
  });

  $("models-tbody")?.addEventListener("change", (e) => {
    const cb = e.target.closest("input.catalog-row-check[data-select-model-id]");
    if (!cb) return;
    selectEvalTarget(cb);
    syncCompareSelectedButton();
  });

  $("models-tbody")?.addEventListener("click", async (e) => {
    const emptyAct = e.target.closest("button[data-empty-act]");
    if (emptyAct) {
      const act = emptyAct.dataset.emptyAct;
      if (act === "scan") {
        emptyAct.disabled = true;
        try {
          if (!(await rescanModels())) return;
          showToast({
            message: t("catalog.scan_done", { count: state.models.length }, `扫描完成，发现 ${state.models.length} 个本机模型`),
            type: "ok",
          });
        } catch (err) {
          showToast({ message: err.message, type: "error" });
        } finally {
          if (emptyAct.isConnected) emptyAct.disabled = false;
        }
      } else if (act === "import") {
        openAddModelModal();
        setAddModelMode("import");
        requestAnimationFrame(() => $("add-model-import-path")?.focus());
      } else if (act === "show-all") {
        state.catalogFilter = "all";
        catalogModalityFilter = "all";
        catalogStateFilter = "all";
        catalogSearchQuery = "";
        if ($("catalog-modality-filter")) $("catalog-modality-filter").value = "all";
        if ($("catalog-state-filter")) $("catalog-state-filter").value = "all";
        if ($("catalog-search-input")) $("catalog-search-input").value = "";
        $("catalog-filter-pills")?.querySelectorAll("button[data-catalog-filter]").forEach((b) => {
          const isAll = b.dataset.catalogFilter === "all";
          b.classList.toggle("active", isAll);
          b.setAttribute("aria-selected", isAll ? "true" : "false");
        });
        renderModelsTable();
      }
      return;
    }

    const testBtn = e.target.closest("button[data-model-test-id]");
    if (testBtn) {
      openEvalCenterModal({
        mode: "single",
        node: testBtn.dataset.modelTestNode,
        modelId: testBtn.dataset.modelTestId,
        runId: testBtn.dataset.evalOpenRun || null,
      });
      return;
    }

    const detailBtn = e.target.closest("button[data-model-detail-id]");
    if (detailBtn) {
      openModelDetailDrawer(detailBtn.dataset.modelDetailNode, detailBtn.dataset.modelDetailId);
      return;
    }

    const cloudEditBtn = e.target.closest("button[data-cloud-node-edit]");
    if (cloudEditBtn) {
      const node = state.nodes.find((x) => x.id === cloudEditBtn.dataset.cloudNodeEdit);
      if (node) openNodeModal(node);
      return;
    }

    const useBtn = e.target.closest("button[data-model-use-id]");
    if (useBtn) {
      useModelInStudio(useBtn.dataset.modelUseId, useBtn.dataset.modelUseMod, useBtn.dataset.modelUseNode);
      return;
    }

    const defBtn = e.target.closest("button[data-model-default]");
    if (defBtn) {
      defBtn.closest(".row-more-menu")?.removeAttribute("open");
      defBtn.disabled = true;
      try {
        await setDefaultChatModel(defBtn.dataset.modelDefault);
      } catch (err) {
        showToast({ message: err.message, type: "error" });
      } finally {
        if (defBtn.isConnected) defBtn.disabled = false;
      }
      return;
    }

    const delPlanBtn = e.target.closest("button[data-delete-plan-id]");
    if (delPlanBtn) {
      delPlanBtn.closest(".row-more-menu")?.removeAttribute("open");
      await openDeletePlanModal(delPlanBtn.dataset.deletePlanNode, delPlanBtn.dataset.deletePlanId);
      return;
    }

    const btn = e.target.closest("button[data-mact]");
    if (!btn) return;
    btn.closest(".row-more-menu")?.removeAttribute("open");
    btn.disabled = true;
    try {
      await apiJson(`/api/models/${encodeURIComponent(btn.dataset.mid)}/${encodeURIComponent(btn.dataset.mact)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: btn.dataset.mact === "pin" ? JSON.stringify({ pinned: btn.dataset.pinned === "true" }) : "{}",
      });
      await Promise.all([refreshModels(), refreshCatalog(false)]);
    } catch (err) {
      showToast({ message: err.message, type: "error" });
    } finally {
      if (btn.isConnected) btn.disabled = false;
    }
  });

  $("btn-cache-refresh")?.addEventListener("click", () => refreshWslCache(false));
  $("btn-cache-prune")?.addEventListener("click", () => refreshWslCache(true));
  $("btn-wf-run")?.addEventListener("click", runCustomWorkflow);

  $("workflows-tbody")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-wf-load]");
    if (!btn) return;
    const wf = state.workflows.find((x) => x.id === btn.dataset.wfLoad);
    if (wf) {
      $("wf-name").value = wf.name;
      $("wf-script").value = wf.script_source;
      showToast({ message: t("flows.loaded_script", { name: wf.name }, `已载入 ${wf.name}`), type: "ok", durationMs: 1800 });
    }
  });
}
