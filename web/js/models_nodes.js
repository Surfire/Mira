import { state, $, escapeHtml, escapeAttr, canonicalNodeKind, hooks, modelsFingerprint } from "./state.js";
import { t, modalityLabel, pill, normalizeStatusKey } from "./i18n.js";
import { apiJson, safeUrl, watchJobEvents } from "./api.js";
import { openModal, closeModal, showToast, confirmDialog } from "./modal.js";

let pendingSelectRefresh = false;
let currentGpuShare = 100;
let gpuShareBusy = false;

function normalizeGpuShare(raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) return 100;
  return Math.max(50, Math.min(100, Math.round(n)));
}

function activeEnergyPreset(share) {
  const v = normalizeGpuShare(share);
  if (v >= 88) return 100;
  if (v >= 63) return 75;
  return 50;
}

function syncGpuSharePills(share = currentGpuShare) {
  const group = $("mac-energy-pills");
  if (!group) return;
  const preset = activeEnergyPreset(share);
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
  const selectIds = ["chat-model-a", "chat-model-b", "img-enhance-model", "vid-enhance-model"];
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

  const selA = $("chat-model-a");
  const selB = $("chat-model-b");
  if (!selA || !selB) return;

  const curA = selA.value;
  const curB = selB.value;

  const chatEntries = [];
  const seen = new Set();

  for (const m of state.models) {
    if (!m.model_id || seen.has(m.model_id)) continue;
    seen.add(m.model_id);
    chatEntries.push({ id: m.model_id, label: m.model_id.split("/").pop() });
  }

  let hasColabEntry = false;
  for (const m of state.v1Models) {
    const id = String(m?.id || "");
    if (!id || seen.has(id)) continue;
    if (m.owned_by === "colab-vlm" || id.startsWith("colab/")) {
      seen.add(id);
      hasColabEntry = true;
      const shortName = id.replace(/^colab\//, "");
      const suffix =
        m.on_demand === false ? t("status.ready", "就绪") : t("chat.on_demand", "按需唤醒");
      chatEntries.push({ id, label: `⚡ Colab · ${shortName} (${suffix})` });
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
          label: `⚡ Colab · ${shortName} (${t("chat.on_demand", "按需唤醒")})`,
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
    chatEntries.push({ id, label: `★ ${shortName}` });
  }

  selA.innerHTML = "";
  selB.innerHTML = `<option value="">${escapeHtml(t("chat.single_model", "单模型"))}</option>`;

  for (const entry of chatEntries) {
    const optA = document.createElement("option");
    optA.value = entry.id;
    optA.textContent = entry.label;
    selA.appendChild(optA);

    const optB = document.createElement("option");
    optB.value = entry.id;
    optB.textContent = t("chat.compare_option", { label: entry.label }, `+ 对比 ${entry.label}`);
    selB.appendChild(optB);
  }

  if (curA && chatEntries.some((e) => e.id === curA)) selA.value = curA;
  if (curB && chatEntries.some((e) => e.id === curB)) selB.value = curB;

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
  if (state.catalogLoaded) return state.catalog;
  return state.models.map((m) => ({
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
}

function renderCatalogCounts(items) {
  let mac = 0;
  let wsl = 0;
  let colab = 0;
  for (const item of items) {
    const fk = catalogNodeMeta(item.node).filterKey;
    if (fk === "mac_local") mac += 1;
    else if (fk === "wsl_cuda") wsl += 1;
    else if (fk === "colab") colab += 1;
  }
  if ($("catalog-count-all")) $("catalog-count-all").textContent = String(items.length);
  if ($("catalog-count-mac")) $("catalog-count-mac").textContent = String(mac);
  if ($("catalog-count-wsl")) $("catalog-count-wsl").textContent = String(wsl);
  if ($("catalog-count-colab")) $("catalog-count-colab").textContent = String(colab);
}

function buildModelRowCells(m, splashById) {
  const nMeta = catalogNodeMeta(m.node);
  const splash = nMeta.filterKey === "mac_local" ? splashById.get(m.id) || splashById.get(m.repo_or_url) : null;
  const isSplash = Boolean(splash) || (nMeta.filterKey === "mac_local" && m.source === "discovered" && m.modality === "chat");
  const status = normalizeStatusKey(splash ? splash.state : m.status || "stopped");
  const isPinned = splash ? Boolean(splash.pinned) : Boolean(m.pinned);
  const displayName = m.name || m.id || m.repo_or_url || "--";
  const repoLine = m.repo_or_url && m.repo_or_url !== displayName ? m.repo_or_url : "";
  const splashDetail = splash
    ? [splash.family, splash.port ? `:${splash.port}` : "", splash.inflight ? `inflight ${splash.inflight}` : ""]
        .filter(Boolean)
        .join(" · ")
    : "";
  const detailLine = m.detail || splashDetail;
  const sizeTxt = m.size_gb != null && Number.isFinite(Number(m.size_gb)) ? `${Number(m.size_gb).toFixed(2)} GB` : "--";

  const actions = [];
  if (isSplash) {
    const mid = splash?.model_id || m.id;
    actions.push(
      `<button type="button" class="btn-soft" data-mact="pin" data-mid="${escapeAttr(mid)}" data-pinned="${!isPinned}">${escapeHtml(
        isPinned ? t("action.unpin", "取消常驻") : t("action.pin", "常驻")
      )}</button>`
    );
    // Hide invalid state transitions: no Load on loaded, no Release on released/stopped
    if (status !== "loaded") {
      actions.push(
        `<button type="button" class="btn-soft" data-mact="load" data-mid="${escapeAttr(mid)}">${escapeHtml(
          t("action.load", "加载")
        )}</button>`
      );
    }
    if (status === "loaded" || status === "running") {
      actions.push(
        `<button type="button" class="btn-soft" data-mact="release" data-mid="${escapeAttr(mid)}">${escapeHtml(
          t("action.release", "释放")
        )}</button>`
      );
    }
  }
  if (m.deletable) {
    actions.push(
      `<button type="button" class="btn-ghost-danger" data-cat-del-id="${escapeAttr(m.id)}" data-cat-del-node="${escapeAttr(
        m.node
      )}" data-cat-del-source="${escapeAttr(m.source || "")}">${escapeHtml(t("action.delete", "删除"))}</button>`
    );
  }

  return `<td>
      <div class="catalog-model-cell">
        <div class="catalog-model-title">
          <span>${escapeHtml(displayName)}</span>
          ${isPinned ? '<span class="pill pill-amber">PIN</span>' : ""}
          ${m.source === "custom" ? `<span class="pill">${escapeHtml(t("catalog.badge_custom", "自定义"))}</span>` : ""}
        </div>
        ${repoLine ? `<div class="catalog-model-repo">${escapeHtml(repoLine)}</div>` : ""}
        ${detailLine ? `<div class="catalog-model-detail">${escapeHtml(detailLine)}</div>` : ""}
      </div>
    </td>
    <td><span class="catalog-node-badge ${nMeta.cls}">${escapeHtml(nMeta.label)}</span></td>
    <td><span class="pill">${escapeHtml(modalityLabel(m.modality || "chat"))}</span></td>
    <td class="catalog-size-cell">${escapeHtml(sizeTxt)}</td>
    <td data-col-status>${pill(status)}</td>
    <td data-col-actions><div class="inline-actions">${actions.join("") || '<span class="node-foot">--</span>'}</div></td>`;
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

  const filter = state.catalogFilter || "all";
  $("wsl-cache-inline")?.classList.toggle("hidden", filter !== "wsl_cuda");
  $("mac-energy-inline")?.classList.toggle("hidden", filter !== "all" && filter !== "mac_local");
  syncCatalogToolbarButtons();

  // Skip offscreen table rebuild if patchOnly and Models view isn't visible
  if (patchOnly && state.activeView !== "models") return;

  const visible =
    filter === "all"
      ? items
      : items.filter((m) => {
          const meta = catalogNodeMeta(m.node);
          return meta.key === filter || meta.filterKey === filter;
        });

  if (!visible.length) {
    if (items.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-row">
        <div class="catalog-empty-state">
          <div class="catalog-empty-title">${escapeHtml(t("catalog.empty_no_models", "尚未发现本机或远端模型"))}</div>
          <div class="catalog-empty-sub">${escapeHtml(t("catalog.empty_no_models_sub", "扫描本机已缓存的 MLX / Splash 权重，或直接添加新模型后即可开始对话与创作。"))}</div>
          <div class="inline-actions catalog-empty-actions">
            <button type="button" class="btn-cta" data-empty-act="scan">${escapeHtml(t("catalog.action_scan_local", "扫描本机模型"))}</button>
            <button type="button" class="btn-soft" data-empty-act="add">${escapeHtml(t("catalog.add_model", "+ 添加新模型"))}</button>
            <button type="button" class="btn-soft" data-empty-act="chat">${escapeHtml(t("catalog.action_back_chat", "返回对话"))}</button>
          </div>
        </div>
      </td></tr>`;
    } else {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-row">
        <div class="catalog-empty-state">
          <div class="catalog-empty-title">${escapeHtml(t("catalog.empty", "当前筛选下暂无模型"))}</div>
          <div class="inline-actions catalog-empty-actions">
            <button type="button" class="btn-soft" data-empty-act="show-all">${escapeHtml(t("catalog.action_show_all", "查看全部模型"))}</button>
            <button type="button" class="btn-soft" data-empty-act="add">${escapeHtml(t("catalog.add_model", "+ 添加新模型"))}</button>
          </div>
        </div>
      </td></tr>`;
    }
    return;
  }

  if (patchOnly) {
    const existingRows = new Map(
      Array.from(tbody.querySelectorAll("tr[data-mid]")).map((tr) => [tr.dataset.mid, tr])
    );
    if (existingRows.size === visible.length && visible.every((m) => existingRows.has(String(m.id)))) {
      for (const m of visible) {
        const tr = existingRows.get(String(m.id));
        if (!tr) continue;
        const nextHtml = buildModelRowCells(m, splashById);
        if (tr.dataset.rowHash !== nextHtml) {
          tr.innerHTML = nextHtml;
          tr.dataset.rowHash = nextHtml;
        }
      }
      return;
    }
  }

  tbody.innerHTML = visible
    .map((m) => {
      const cells = buildModelRowCells(m, splashById);
      return `<tr data-mid="${escapeAttr(m.id)}">${cells}</tr>`;
    })
    .join("");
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
  try {
    const data = await apiJson("/v1/models");
    state.v1Models = Array.isArray(data?.data) ? data.data : [];
    populateModelSelects();
  } catch (e) {
    console.warn("v1/models fetch failed", e);
  }
}

export async function refreshModels() {
  try {
    const data = await apiJson("/api/models");
    state.models = data.models || [];
    currentGpuShare = normalizeGpuShare(data.gpu_share ?? 100);
    syncGpuSharePills(currentGpuShare);
    state.lastModelsFingerprint = modelsFingerprint(state.models);
    populateModelSelects();
    renderModelsTable();
  } catch (e) {
    console.error(e);
  }
}

export async function refreshCatalog(refreshWsl = false) {
  const wslBtn = $("btn-catalog-refresh-wsl");
  if (refreshWsl && wslBtn) wslBtn.disabled = true;
  try {
    const url = refreshWsl ? "/api/catalog?refresh_wsl=true" : "/api/catalog";
    const data = await apiJson(url);
    state.catalog = Array.isArray(data.models) ? data.models : [];
    state.catalogSummary = data.summary || null;
    state.catalogLoaded = true;
    renderModelsTable();
    renderCustomStudioChips();
    populateModelSelects();
  } catch (e) {
    console.warn("catalog fetch failed", e);
    renderModelsTable();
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

function formatByteSize(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "";
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${Math.round(n)} B`;
}

function formatTransferRate(bps) {
  const n = Number(bps);
  if (!Number.isFinite(n) || n <= 0) return "";
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB/s`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KB/s`;
  return `${Math.round(n)} B/s`;
}

function formatEtaDuration(seconds) {
  const s = Math.round(Number(seconds));
  if (!Number.isFinite(s) || s < 0) return "";
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function formatTransferSummary(data) {
  if (!data || typeof data !== "object") return "";
  const parts = [];
  if (data.progress_pct != null && Number.isFinite(Number(data.progress_pct))) {
    parts.push(`${Math.min(100, Math.max(0, Number(data.progress_pct))).toFixed(1)}%`);
  }
  const hasDl = data.downloaded_bytes != null && Number.isFinite(Number(data.downloaded_bytes));
  const hasTot = data.total_size_bytes != null && Number.isFinite(Number(data.total_size_bytes)) && Number(data.total_size_bytes) > 0;
  if (hasDl && hasTot) {
    parts.push(`${formatByteSize(data.downloaded_bytes)} / ${formatByteSize(data.total_size_bytes)}`);
  } else if (hasDl && Number(data.downloaded_bytes) > 0) {
    parts.push(formatByteSize(data.downloaded_bytes));
  }
  if (data.bytes_per_second != null && Number(data.bytes_per_second) > 0) {
    parts.push(formatTransferRate(data.bytes_per_second));
  }
  if (data.eta_seconds != null && Number.isFinite(Number(data.eta_seconds)) && Number(data.eta_seconds) > 0) {
    const etaStr = formatEtaDuration(data.eta_seconds);
    if (etaStr) parts.push(t("catalog.transfer_eta", { eta: etaStr }, `ETA ${etaStr}`));
  }
  return hasDl || hasTot || (data.bytes_per_second != null && Number(data.bytes_per_second) > 0)
    ? parts.join(" · ")
    : "";
}

function watchCatalogJob(jobId, opts = {}) {
  const showInModal = Boolean(opts.showInModal);
  if (state.activeCatalogWatch) {
    state.activeCatalogWatch.close();
    state.activeCatalogWatch = null;
  }
  state.activeCatalogJobId = jobId;
  hooks.updateGlobalJobsBadge?.();

  const targets = [
    {
      monitor: $("catalog-job-monitor"),
      step: $("catalog-job-step"),
      transfer: $("catalog-job-transfer"),
      bar: $("catalog-job-bar"),
      logs: $("catalog-job-logs"),
      cancelBtn: $("btn-catalog-job-cancel"),
    },
  ];
  if (showInModal) {
    targets.push({
      monitor: $("add-model-job-monitor"),
      step: $("add-model-job-step"),
      transfer: $("add-model-job-transfer"),
      bar: $("add-model-job-bar"),
      logs: $("add-model-job-logs"),
      cancelBtn: $("btn-add-model-job-cancel"),
    });
  }

  for (const el of targets) {
    el.monitor?.classList.remove("hidden");
    if (el.logs) el.logs.textContent = "";
    if (el.transfer) {
      el.transfer.textContent = "";
      el.transfer.classList.add("hidden");
    }
    if (el.bar) el.bar.style.width = "4%";
    if (el.step) el.step.textContent = `${jobId} ...`;
    el.cancelBtn?.classList.remove("hidden");
  }

  state.activeCatalogWatch = watchJobEvents(jobId, {
    onLog(d) {
      for (const el of targets) {
        if (!el.logs) continue;
        el.logs.textContent += (d.message || "") + "\n";
        el.logs.scrollTop = el.logs.scrollHeight;
      }
    },
    onStatus(d) {
      const transferText = formatTransferSummary(d.data);
      for (const el of targets) {
        if (el.step && d.message) el.step.textContent = d.message;
        if (el.transfer) {
          if (transferText) {
            el.transfer.textContent = transferText;
            el.transfer.classList.remove("hidden");
          }
        }
        if (el.bar && d.data?.progress_pct != null) {
          el.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
        }
      }
    },
    onFinish(d) {
      state.activeCatalogWatch = null;
      state.activeCatalogJobId = null;
      const st = normalizeStatusKey(d.data?.status || d.kind || "done");
      for (const el of targets) {
        el.cancelBtn?.classList.add("hidden");
        if (el.step) el.step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
        if (el.bar && d.kind === "done") el.bar.style.width = "100%";
      }
      refreshCatalog(false);
      hooks.markOverviewDirty();
      hooks.updateGlobalJobsBadge?.();
      if (typeof opts.onDone === "function") opts.onDone(d);
    },
  });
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

async function deleteCatalogItem(node, id, source) {
  const deleteFiles = source === "cached";
  const msg = deleteFiles
    ? t("catalog.delete_files_confirm", "确定要删除该缓存模型及其磁盘权重文件吗？")
    : t("catalog.delete_confirm", "确定要从模型中心移除该自定义模型吗？");
  const ok = await confirmDialog(msg, { confirmLabel: t("action.delete", "删除") });
  if (!ok) return;
  const qs = `node=${encodeURIComponent(node)}&id=${encodeURIComponent(id)}&delete_files=${deleteFiles}`;
  await apiJson(`/api/catalog/item?${qs}`, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ node, id, delete_files: deleteFiles }),
  });
  showToast({ message: t("toast.model_removed", "已移除模型"), type: "ok" });
  await refreshCatalog(false);
}

const ADD_MODEL_EXAMPLES = {
  mac_local: {
    chat: ["Qwen/Qwen3-8B-MLX-4bit", "mlx-community/Qwen2.5-14B-Instruct-4bit"],
    image: ["nativ-community/MiniMax-H3-Image-8bit", "cguldogan/MiniMax-H3-Image-MLX-4bit"],
    video: ["PipeNetwork/MiniMax-H3-MLX-8bit"],
    music: ["mlx-community/MiniMax-Music3-8bit", "mlx-community/MiniMax-Music3-4bit"],
  },
  wsl_cuda: {
    chat: ["Qwen/Qwen2.5-7B-Instruct"],
    image: ["Tongyi-MAI/Z-Image-Turbo", "black-forest-labs/FLUX.1-schnell"],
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
  const list = ADD_MODEL_EXAMPLES[exampleGroup]?.[mod] || ADD_MODEL_EXAMPLES.mac_local.image;
  if (repoInput && list.length) repoInput.placeholder = `e.g. ${list[0]}`;
  wrap.innerHTML = list
    .map((ex) => `<button type="button" class="example-chip" data-example-repo="${escapeAttr(ex)}">${escapeHtml(ex)}</button>`)
    .join("");
}

let hubSearchTimer = null;
let hubSearchSeq = 0;
let hubInspectTimer = null;
let hubInspectSeq = 0;
let lastHubSearchResults = [];

function renderFitBadgeHtml(fit) {
  const status = fit?.status || "unknown";
  const labelMap = {
    fits: t("catalog.fit_fits", "适配"),
    tight: t("catalog.fit_tight", "偏紧"),
    too_large: t("catalog.fit_too_large", "超出显存"),
    unknown: t("catalog.fit_unknown", "未知适配"),
  };
  const label = labelMap[status] || labelMap.unknown;
  const title = fit?.reason ? ` title="${escapeAttr(fit.reason)}"` : "";
  return `<span class="fit-badge fit-${escapeAttr(status)}"${title}>${escapeHtml(label)}</span>`;
}

function setHubSearchStatus(text, isWarn = false) {
  const el = $("add-model-search-status");
  if (!el) return;
  if (!text) {
    el.textContent = "";
    el.className = "hub-search-status hidden";
    return;
  }
  el.textContent = text;
  el.className = `hub-search-status${isWarn ? " is-warn" : ""}`;
}

function renderAddModelSearchResults(items, selectedRepo = "") {
  const listEl = $("add-model-search-results");
  if (!listEl) return;
  lastHubSearchResults = Array.isArray(items) ? items : [];
  if (!lastHubSearchResults.length) {
    listEl.innerHTML = "";
    listEl.classList.add("hidden");
    return;
  }
  listEl.innerHTML = lastHubSearchResults
    .map((item, idx) => {
      const isSelected = selectedRepo && item.repo_id === selectedRepo;
      const sizeLabel =
        item.total_size_bytes != null && item.total_size_bytes > 0
          ? formatByteSize(item.total_size_bytes)
          : t("catalog.size_unknown", "体积未知");
      const quantBadge = item.quantization
        ? `<span class="hub-tag">${escapeHtml(item.quantization)}</span>`
        : "";
      const srcBadge = item.source
        ? `<span class="hub-tag">${escapeHtml(item.source === "modelscope" ? "ModelScope" : "HF")}</span>`
        : "";
      const variantsHtml =
        Array.isArray(item.variants) && item.variants.length > 0
          ? `<div class="hub-variants-row">${item.variants
              .slice(0, 4)
              .map(
                (v) =>
                  `<span class="hub-tag" title="${escapeAttr(v.filename)}">${escapeHtml(
                    v.quantization || v.filename
                  )} · ${escapeHtml(formatByteSize(v.size_bytes))}</span>`
              )
              .join("")}</div>`
          : "";
      const reasonText = item.fit?.reason ? escapeHtml(item.fit.reason) : "";
      return `<button type="button" class="hub-result-card${isSelected ? " selected" : ""}" role="option" aria-selected="${
        isSelected ? "true" : "false"
      }" data-hub-idx="${idx}">
        <div class="hub-result-head">
          <span class="hub-result-repo">${escapeHtml(item.repo_id)}</span>
          <span class="hub-result-badges">${srcBadge}${quantBadge}${renderFitBadgeHtml(item.fit)}</span>
        </div>
        <div class="hub-result-meta">
          <span>${escapeHtml(sizeLabel)}</span>
          <span>${reasonText}</span>
        </div>
        ${variantsHtml}
      </button>`;
    })
    .join("");
  listEl.classList.remove("hidden");
}

function renderInspectPreview(item, opts = {}) {
  const el = $("add-model-inspect-preview");
  if (!el) return;
  if (opts.loading) {
    el.innerHTML = `<span>${escapeHtml(t("catalog.inspect_loading", "正在检查权重体积与硬件适配..."))}</span>`;
    el.classList.remove("hidden");
    return;
  }
  if (!item) {
    el.innerHTML = "";
    el.classList.add("hidden");
    return;
  }
  const sizeLabel =
    item.total_size_bytes != null && item.total_size_bytes > 0
      ? formatByteSize(item.total_size_bytes)
      : t("catalog.size_unknown", "体积未知");
  const quantBadge = item.quantization ? `<span class="hub-tag">${escapeHtml(item.quantization)}</span>` : "";
  const warnHtml = opts.degraded
    ? `<div>${escapeHtml(t("catalog.inspect_offline", "暂无法获取远端体积元数据，仍可直接注册并开始下载。"))}</div>`
    : "";
  const variantsHtml =
    Array.isArray(item.variants) && item.variants.length > 0
      ? `<div class="hub-variants-row">${item.variants
          .slice(0, 5)
          .map(
            (v) =>
              `<span class="hub-tag">${escapeHtml(v.quantization || v.filename)} · ${escapeHtml(
                formatByteSize(v.size_bytes)
              )}</span>`
          )
          .join("")}</div>`
      : "";
  el.innerHTML = `
    <div class="hub-inspect-row">
      <span><strong>${escapeHtml(sizeLabel)}</strong> ${quantBadge}</span>
      <span>${renderFitBadgeHtml(item.fit)}</span>
    </div>
    ${item.fit?.reason ? `<div>${escapeHtml(item.fit.reason)}</div>` : ""}
    ${variantsHtml}
    ${warnHtml}
  `;
  el.classList.remove("hidden");
}

async function runAddModelSearch(explicitQuery = null) {
  const query = (explicitQuery != null ? explicitQuery : $("add-model-search")?.value || "").trim();
  if (!query) {
    setHubSearchStatus("");
    renderAddModelSearchResults([]);
    return;
  }
  const seq = ++hubSearchSeq;
  const node = $("add-model-node")?.value || "mac_local";
  const modality = $("add-model-modality")?.value || "chat";
  setHubSearchStatus(t("catalog.search_loading", "正在检索 ModelScope 与 HuggingFace..."), false);

  try {
    const qs = new URLSearchParams({ q: query, modality, node, limit: "10" });
    const res = await apiJson(`/api/catalog/search?${qs.toString()}`);
    if (seq !== hubSearchSeq) return;
    if (res?.degraded) {
      renderAddModelSearchResults([]);
      setHubSearchStatus(
        t("catalog.search_offline", "当前无法连接上游模型搜索，您仍可在下方直接填写仓库 ID 或 HTTPS 直链继续下载。"),
        true
      );
      return;
    }
    const items = Array.isArray(res?.results) ? res.results : [];
    const currentRepo = $("add-model-repo")?.value?.trim() || "";
    renderAddModelSearchResults(items, currentRepo);
    if (!items.length) {
      setHubSearchStatus(
        t("catalog.search_empty", "未找到匹配模型，您仍可在下方直接填写仓库 ID 或直链 URL。"),
        false
      );
    } else {
      const srcLabel = res.source === "modelscope" ? "ModelScope" : "HuggingFace";
      setHubSearchStatus(t("catalog.search_source_hint", { source: srcLabel }, `结果来源：${srcLabel}`), false);
    }
  } catch {
    if (seq !== hubSearchSeq) return;
    renderAddModelSearchResults([]);
    setHubSearchStatus(
      t("catalog.search_offline", "当前无法连接上游模型搜索，您仍可在下方直接填写仓库 ID 或 HTTPS 直链继续下载。"),
      true
    );
  }
}

function scheduleAddModelSearch() {
  if (hubSearchTimer) clearTimeout(hubSearchTimer);
  const query = ($("add-model-search")?.value || "").trim();
  if (!query) {
    setHubSearchStatus("");
    renderAddModelSearchResults([]);
    return;
  }
  hubSearchTimer = setTimeout(() => {
    hubSearchTimer = null;
    runAddModelSearch();
  }, 320);
}

async function runAddModelInspect(repoValue = null) {
  const repo = (repoValue != null ? repoValue : $("add-model-repo")?.value || "").trim();
  if (!repo || (!repo.includes("/") && !repo.startsWith("https://"))) {
    renderInspectPreview(null);
    return;
  }
  const seq = ++hubInspectSeq;
  const node = $("add-model-node")?.value || "mac_local";
  const modality = $("add-model-modality")?.value || "chat";
  renderInspectPreview(null, { loading: true });

  try {
    const qs = new URLSearchParams({ repo, node, modality });
    const res = await apiJson(`/api/catalog/inspect?${qs.toString()}`);
    if (seq !== hubInspectSeq) return;
    if (res?.item) {
      renderInspectPreview(res.item, { degraded: Boolean(res.degraded) });
    } else {
      renderInspectPreview(null);
    }
  } catch {
    if (seq !== hubInspectSeq) return;
    renderInspectPreview(null);
  }
}

function scheduleAddModelInspect() {
  if (hubInspectTimer) clearTimeout(hubInspectTimer);
  const repo = ($("add-model-repo")?.value || "").trim();
  if (!repo || (!repo.includes("/") && !repo.startsWith("https://"))) {
    renderInspectPreview(null);
    return;
  }
  hubInspectTimer = setTimeout(() => {
    hubInspectTimer = null;
    runAddModelInspect();
  }, 450);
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
  $("add-model-node-grid")?.querySelectorAll(".add-node-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.addNode === normalized);
  });
  renderAddModelExamples();
  if (($("add-model-search")?.value || "").trim()) {
    runAddModelSearch();
  }
  if (($("add-model-repo")?.value || "").trim()) {
    runAddModelInspect();
  }
}

export function openAddModelModal(opts = {}) {
  const options = opts && typeof opts === "object" && !(opts instanceof Event) ? opts : {};
  const targets = renderAddModelNodeCards();
  const filter = options.node || state.catalogFilter;
  const initialNode =
    targets.some((item) => item.id === filter)
      ? filter
      : filter === "wsl_cuda"
      ? targets.find((item) => item.id !== "mac_local" && item.id !== "colab")?.id || targets[0]?.id || "mac_local"
      : targets[0]?.id || "mac_local";
  const initialModality = ["chat", "image", "video", "music"].includes(options.modality)
    ? options.modality
    : "image";

  if ($("add-model-search")) $("add-model-search").value = options.query || "";
  if ($("add-model-repo")) $("add-model-repo").value = "";
  if ($("add-model-name")) $("add-model-name").value = "";
  if ($("add-model-steps")) $("add-model-steps").value = "";
  if ($("add-model-guidance")) $("add-model-guidance").value = "";
  if ($("add-model-download")) $("add-model-download").checked = true;
  if ($("add-model-adv")) $("add-model-adv").open = false;
  setHubSearchStatus("");
  renderAddModelSearchResults([]);
  renderInspectPreview(null);
  $("add-model-feedback")?.classList.add("hidden");
  $("add-model-job-monitor")?.classList.add("hidden");

  if ($("add-model-modality")) $("add-model-modality").value = initialModality;
  setAddModelNode(initialNode);
  renderAddModelExamples();
  openModal("add-model-modal", { focusEl: $("add-model-search") || $("add-model-repo") });

  const initialQuery = options.query || (initialModality === "chat" ? "qwen mlx" : "");
  if (initialQuery && $("add-model-search")) {
    $("add-model-search").value = initialQuery;
    runAddModelSearch(initialQuery);
  }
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
    download_now: Boolean($("add-model-download").checked),
  };

  const btn = $("btn-add-model-submit");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = t("catalog.add_submitting", "正在提交...");
  $("add-model-feedback")?.classList.add("hidden");

  try {
    const res = await apiJson("/api/catalog/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await refreshCatalog(false);
    if (res?.job_id) {
      showAddModelFeedback(true, `${t("catalog.add_saved", "模型已添加到模型中心")} · ${res.job_id}`);
      watchCatalogJob(res.job_id, { showInModal: true });
    } else {
      showAddModelFeedback(true, t("catalog.add_saved", "模型已添加到模型中心"));
      setTimeout(() => closeAddModelModal(), 650);
    }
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
  return kind === "colab_gate" ? "colab_cloud" : "remote_gpu";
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
  const grid = $("compute-nodes-grid");
  if (!grid) return;
  try {
    const data = await apiJson("/api/nodes");
    state.nodes = data.nodes || [];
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
    grid.innerHTML = `<div class="surface empty-canvas"><div class="empty-title">${escapeHtml(
      t("nodes.empty", "暂未配置算力节点")
    )}</div><div class="empty-sub">${escapeHtml(e.message)}</div></div>`;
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
  if (!state.nodes.length) {
    grid.innerHTML = `<div class="surface empty-canvas"><div class="empty-title">${escapeHtml(
      t("nodes.empty", "暂未配置算力节点")
    )}</div></div>`;
    return;
  }
  const order = { local_mac: 0, remote_ssh: 1, colab_gate: 2 };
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
      const kindLabel = t(`nodes.kind.${kind}`, kind);
      const kicker =
        kind === "local_mac" ? "LOCAL · APPLE SILICON" : kind === "remote_ssh" ? "REMOTE SSH · CUDA" : "ELASTIC CLOUD · COLAB GATE";
      const statusStr = n.enabled === false ? "disabled" : n.status || "online";
      const endpoint = n.ssh_host || n.base_url || (kind === "local_mac" ? "127.0.0.1 (Local)" : "-");
      const caps = Array.isArray(n.capabilities) ? n.capabilities : [];
      const cacheParts = [];
      if (kind === "colab_gate") {
        const ord = Array.isArray(n.accelerator_order) && n.accelerator_order.length ? n.accelerator_order : ["G4", "H100", "A100"];
        cacheParts.push(ord.join(" → "));
        cacheParts.push(`${n.fallback_timeout_secs ?? 60}s`);
        cacheParts.push(`${n.idle_timeout_min ?? 10}m idle`);
      } else {
        if (n.model_cache_dir) cacheParts.push(n.model_cache_dir);
        if (n.model_cache_max_gb) cacheParts.push(`${n.model_cache_max_gb} GB`);
        if (n.idle_ttl != null) cacheParts.push(`TTL ${n.idle_ttl}s`);
      }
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
            <span class="node-meta-k">${escapeHtml(t("nodes.field.cache", "缓存与策略"))}</span>
            <span class="node-meta-v node-meta-tokens">${
              cacheParts.length
                ? cacheParts.map((part) => `<span class="meta-token">${escapeHtml(part)}</span>`).join('<span class="meta-sep">·</span>')
                : "-"
            }</span>
          </div>
          ${defaultModels ? `<div class="node-meta-item wide"><span class="node-meta-k">${escapeHtml(t("nodes.field.defaults", "默认模型"))}</span><span class="node-meta-v">${escapeHtml(defaultModels)}</span></div>` : ""}
          ${n.detail && String(n.detail).trim() !== String(endpoint).trim() ? `<div class="node-meta-item wide"><span class="node-meta-v" style="color:var(--text-secondary);font-weight:400">${escapeHtml(n.detail)}</span></div>` : ""}
        </div>

        ${caps.length ? `<div class="cap-row">${caps.map((c) => `<span class="cap-tag">${escapeHtml(c)}</span>`).join("")}</div>` : ""}

        ${kind === "colab_gate" ? renderColabWorkbenchHtml(n) : ""}
        ${probeHtml}

        <div class="node-actions-bar">
          <div class="inline-actions">
            <button type="button" class="btn-soft" data-node-probe="${escapeAttr(n.id)}">${escapeHtml(t("nodes.action.probe", "连通性探测"))}</button>
            <button type="button" class="btn-soft" data-node-edit="${escapeAttr(n.id)}">${escapeHtml(t("nodes.action.configure", "配置"))}</button>
          </div>
          ${isBuiltin ? "" : `<button type="button" class="danger-link" data-node-delete="${escapeAttr(n.id)}">${escapeHtml(t("nodes.action.delete", "删除"))}</button>`}
        </div>
      </article>`;
    })
    .join("");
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
    renderComputeNodes();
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
  await refreshNodes();
  hooks.markOverviewDirty();
}

function setNodeModalKind(kind) {
  state.nodeModal.kind = kind;
  $("node-type-grid")?.querySelectorAll(".node-type-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.nodeKind === kind);
  });
  const isRemote = kind === "remote_ssh";
  const isColab = kind === "colab_gate";
  $("node-field-ssh")?.classList.toggle("hidden", !isRemote);
  $("node-field-url")?.classList.toggle("hidden", isRemote);
  $("node-colab-config")?.classList.toggle("hidden", !isColab);
  $("node-field-idle-ttl")?.classList.toggle("hidden", isColab);
  $("node-field-cache-dir")?.classList.toggle("hidden", isColab);
  $("node-field-cache-max")?.classList.toggle("hidden", isColab);
  if (isColab) syncColabPriorityCustomVisibility();
  if (state.nodeModal.mode === "create") {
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
  if (step === 2) $("node-label")?.focus();
}

function syncDerivedNodeId() {
  if (state.nodeModal.mode !== "create" || state.nodeModal.idTouched) return;
  const slug = slugifyNodeId($("node-label").value, state.nodeModal.kind);
  $("node-id").value = slug;
  $("node-id-preview").textContent = `id: ${slug}`;
}

export function openNodeModal(existingNode = null) {
  const banner = $("node-probe-banner");
  banner.className = "probe-banner hidden";
  banner.innerHTML = "";
  $("node-adv-details").open = false;

  if (existingNode) {
    const kind = canonicalNodeKind(existingNode.kind);
    const isBuiltin = Boolean(existingNode.builtin) || existingNode.id === "mac_local";
    state.nodeModal = { mode: "edit", kind, editingId: existingNode.id, builtin: isBuiltin, idTouched: true };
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
    openModal("node-modal", { focusEl: $("node-label") });
  } else {
    state.nodeModal = { mode: "create", kind: "remote_ssh", editingId: null, builtin: false, idTouched: false };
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
  const label = $("node-label").value.trim();
  const id = $("node-id").value.trim() || slugifyNodeId(label, kind);
  const idleRaw = $("node-idle-ttl").value.trim();
  const cacheMaxRaw = $("node-cache-max-gb").value.trim();
  let acceleratorOrder = null;
  let fallbackTimeoutSecs = null;
  let idleTimeoutMin = null;
  if (kind === "colab_gate") {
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
  return {
    id,
    kind,
    label: label || id,
    enabled: $("node-enabled").checked,
    ssh_host: kind === "remote_ssh" ? $("node-ssh-host").value.trim() || null : null,
    base_url: kind !== "remote_ssh" ? $("node-base-url").value.trim() || null : null,
    idle_ttl: kind !== "colab_gate" && idleRaw !== "" ? parseInt(idleRaw, 10) : null,
    model_cache_dir: kind !== "colab_gate" ? $("node-cache-dir").value.trim() || null : null,
    model_cache_max_gb: kind !== "colab_gate" && cacheMaxRaw !== "" ? parseFloat(cacheMaxRaw) : null,
    hf_endpoint: $("node-hf-endpoint").value.trim() || null,
    default_image_model: $("node-default-img").value.trim() || null,
    default_video_model: $("node-default-vid").value.trim() || null,
    accelerator_order: acceleratorOrder,
    fallback_timeout_secs: fallbackTimeoutSecs,
    idle_timeout_min: idleTimeoutMin,
  };
}

function renderModalProbeBanner(res) {
  const banner = $("node-probe-banner");
  const ok = Boolean(res?.reachable);
  banner.className = `probe-banner ${ok ? "ok" : "fail"}`;
  const details =
    res?.details && typeof res.details === "object"
      ? Object.entries(res.details)
          .filter(([, v]) => v != null && v !== "")
          .slice(0, 4)
          .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
          .join(" · ")
      : "";
  banner.innerHTML = `<div class="probe-banner-head">
      <span>${ok ? escapeHtml(t("nodes.probe.reachable", "连通成功")) : escapeHtml(t("nodes.probe.unreachable", "不可达"))}</span>
      <span>${res?.latency_ms != null ? `${res.latency_ms} ms` : ""}</span>
    </div>
    <div>${escapeHtml(res?.summary || "")}</div>
    ${details ? `<div class="node-foot">${escapeHtml(details)}</div>` : ""}`;
}

async function testNodeDraft() {
  const btn = $("btn-node-test");
  btn.disabled = true;
  btn.textContent = t("nodes.action.testing", "探测中...");
  try {
    const draft = collectNodeDraft();
    const res = await apiJson("/api/nodes/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(draft),
    });
    renderModalProbeBanner(res);
  } catch (err) {
    renderModalProbeBanner({ reachable: false, summary: err.message });
  } finally {
    btn.disabled = false;
    btn.textContent = t("nodes.wizard.test", "测试连通性");
  }
}

async function saveNodeDraft(e) {
  e.preventDefault();
  const draft = collectNodeDraft();
  if (!draft.id) return;
  if (draft.kind === "remote_ssh" && !draft.ssh_host) {
    renderModalProbeBanner({ reachable: false, summary: `${t("nodes.wizard.ssh_host", "SSH 主机别名")} required` });
    $("node-ssh-host").focus();
    return;
  }
  if (draft.kind === "colab_gate" && !draft.base_url) {
    renderModalProbeBanner({ reachable: false, summary: `${t("nodes.wizard.base_url", "网关 Base URL")} required` });
    $("node-base-url").focus();
    return;
  }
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
    await refreshNodes();
    hooks.markOverviewDirty();
  } catch (err) {
    renderModalProbeBanner({ reachable: false, summary: err.message });
  } finally {
    btn.disabled = false;
    btn.textContent = t("nodes.wizard.save", "保存节点");
  }
}

/* --- Agent Workflows (stored cleanly in state.workflows) --- */
export async function refreshWorkflows() {
  try {
    const data = await apiJson("/api/workflows");
    const list = data.workflows || [];
    state.workflows = list;
    const tbody = $("workflows-tbody");
    if (!tbody) return;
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
  } catch (e) {
    console.error("workflows load failed", e);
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
    $("wf-status").textContent = err.message;
    showToast({ message: err.message, type: "error" });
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

  // Compute Nodes modal
  $("btn-refresh-nodes")?.addEventListener("click", refreshNodes);
  $("btn-add-node")?.addEventListener("click", () => openNodeModal(null));
  $("btn-node-close")?.addEventListener("click", () => closeModal("node-modal"));
  $("node-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "node-modal") closeModal("node-modal");
  });
  $("node-type-grid")?.addEventListener("click", (e) => {
    const card = e.target.closest(".node-type-card");
    if (card) setNodeModalKind(card.dataset.nodeKind);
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
        colabAct.disabled = false;
      }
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
  $("btn-refresh-models")?.addEventListener("click", () => {
    refreshModels();
    refreshCatalog(false);
    refreshV1Models();
  });
  $("btn-catalog-refresh-wsl")?.addEventListener("click", () => refreshCatalog(true));
  $("btn-colab-prepare")?.addEventListener("click", runColabPrepare);
  $("btn-add-model")?.addEventListener("click", () => openAddModelModal());
  $("btn-add-model-close")?.addEventListener("click", closeAddModelModal);
  $("btn-add-model-cancel")?.addEventListener("click", closeAddModelModal);
  $("add-model-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "add-model-modal") closeAddModelModal();
  });
  $("add-model-node-grid")?.addEventListener("click", (e) => {
    const card = e.target.closest(".add-node-card");
    if (card) setAddModelNode(card.dataset.addNode);
  });
  $("add-model-modality")?.addEventListener("change", () => {
    renderAddModelExamples();
    if (($("add-model-search")?.value || "").trim()) {
      runAddModelSearch();
    }
  });
  $("add-model-search")?.addEventListener("input", scheduleAddModelSearch);
  $("add-model-search")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (hubSearchTimer) {
        clearTimeout(hubSearchTimer);
        hubSearchTimer = null;
      }
      runAddModelSearch();
    }
  });
  $("btn-add-model-search")?.addEventListener("click", () => {
    if (hubSearchTimer) {
      clearTimeout(hubSearchTimer);
      hubSearchTimer = null;
    }
    runAddModelSearch();
  });
  $("add-model-search-results")?.addEventListener("click", (e) => {
    const card = e.target.closest(".hub-result-card[data-hub-idx]");
    if (!card) return;
    const item = lastHubSearchResults[Number(card.dataset.hubIdx)];
    if (!item) return;
    if ($("add-model-repo")) $("add-model-repo").value = item.repo_id;
    if ($("add-model-name")) $("add-model-name").value = item.name || "";
    renderAddModelSearchResults(lastHubSearchResults, item.repo_id);
    renderInspectPreview(item, { degraded: false });
  });
  $("add-model-repo")?.addEventListener("input", scheduleAddModelInspect);
  $("add-model-examples")?.addEventListener("click", (e) => {
    const ex = e.target.closest("button[data-example-repo]");
    if (!ex) return;
    $("add-model-repo").value = ex.dataset.exampleRepo;
    $("add-model-repo").focus();
    runAddModelInspect(ex.dataset.exampleRepo);
  });
  $("add-model-form")?.addEventListener("submit", submitAddModel);

  const cancelCatalogJob = () => {
    if (state.activeCatalogJobId) {
      apiJson(`/api/jobs/${encodeURIComponent(state.activeCatalogJobId)}/cancel`, { method: "POST" });
    }
  };
  $("btn-catalog-job-cancel")?.addEventListener("click", cancelCatalogJob);
  $("btn-add-model-job-cancel")?.addEventListener("click", cancelCatalogJob);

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
    if (target === activeEnergyPreset(currentGpuShare) && target === currentGpuShare) return;

    const prev = currentGpuShare;
    gpuShareBusy = true;
    syncGpuSharePills(target);
    try {
      const res = await apiJson("/api/llm/gpu-share", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gpu_share: target }),
      });
      currentGpuShare = normalizeGpuShare(res?.gpu_share ?? target);
      showToast({
        message: t("toast.gpu_share_updated", { pct: currentGpuShare }, `Splash GPU 占比已调整为 ${currentGpuShare}%`),
        type: "ok",
      });
    } catch (err) {
      currentGpuShare = prev;
      showToast({
        message: err?.message || t("toast.gpu_share_failed", "更新 GPU 占比失败"),
        type: "error",
      });
    } finally {
      gpuShareBusy = false;
      syncGpuSharePills(currentGpuShare);
    }
  });

  $("models-tbody")?.addEventListener("click", async (e) => {
    const emptyAct = e.target.closest("button[data-empty-act]");
    if (emptyAct) {
      const act = emptyAct.dataset.emptyAct;
      if (act === "scan") {
        emptyAct.disabled = true;
        try {
          const data = await apiJson("/api/models?refresh=true");
          state.models = data.models || [];
          currentGpuShare = normalizeGpuShare(data.gpu_share ?? 100);
          syncGpuSharePills(currentGpuShare);
          state.lastModelsFingerprint = modelsFingerprint(state.models);
          await Promise.all([refreshCatalog(false), refreshV1Models()]);
          renderModelsTable();
          showToast({
            message: t("catalog.scan_done", { count: state.models.length }, `扫描完成，发现 ${state.models.length} 个本机模型`),
            type: "ok",
          });
        } catch (err) {
          showToast({ message: err.message, type: "error" });
        } finally {
          if (emptyAct.isConnected) emptyAct.disabled = false;
        }
      } else if (act === "add") {
        openAddModelModal();
      } else if (act === "chat") {
        hooks.switchView("chat");
      } else if (act === "show-all") {
        state.catalogFilter = "all";
        $("catalog-filter-pills")?.querySelectorAll("button[data-catalog-filter]").forEach((b) => {
          const isAll = b.dataset.catalogFilter === "all";
          b.classList.toggle("active", isAll);
          b.setAttribute("aria-selected", isAll ? "true" : "false");
        });
        renderModelsTable();
      }
      return;
    }
    const delBtn = e.target.closest("button[data-cat-del-id]");
    if (delBtn) {
      delBtn.disabled = true;
      try {
        await deleteCatalogItem(delBtn.dataset.catDelNode, delBtn.dataset.catDelId, delBtn.dataset.catDelSource);
      } catch (err) {
        showToast({ message: err.message, type: "error" });
      } finally {
        if (delBtn.isConnected) delBtn.disabled = false;
      }
      return;
    }
    const btn = e.target.closest("button[data-mact]");
    if (!btn) return;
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
