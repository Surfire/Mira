const state = {
  locale: localStorage.getItem("mira.locale") || "zh-CN",
  theme: localStorage.getItem("mira.theme") || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  dict: {},
  models: [],
  v1Models: [],
  colabEnabled: false,
  catalog: [],
  catalogSummary: null,
  catalogFilter: "all",
  catalogLoaded: false,
  activeCatalogJobId: null,
  activeCatalogEs: null,
  nodes: [],
  colabWorkbench: null,
  nodeProbes: {},
  nodeModal: { mode: "create", kind: "remote_ssh", editingId: null, builtin: false, idTouched: false },
  enhanceUndo: { image: null, video: null },
  voices: [],
  chatHistory: [],
  attachedImageDataUrl: null,
  imgRefDataUrl: null,
  imgRefs: [],
  vidRefDataUrl: null,
  vidRefs: [],
  galleryById: {},
  imageGalleryIds: [],
  imageLightboxIndex: -1,
  currentMetaJobId: null,
  lastSrt: "",
  imgSize: "1024x1024",
  vidSize: "832x480",
  musicModel: "mlx-community/MiniMax-Music3-8bit",
  musicDur: 30,
  musicChips: { genre: null, vocal: null, tempo: null },
  musicUndo: null,
  musicInspireIdx: 0,
  ledgerCollapsed: localStorage.getItem("mira.ledgerCollapsed") !== "false",
  overviewCharts: null,
  lastOverviewSummary: null,
  versionInfo: {
    name: "Mira",
    version: "0.1.0-rc.1",
    slogan_zh: "用爱与 Gemini 打造",
    slogan_en: "Crafted with ♥ and Gemini",
    repo: "https://github.com/Surfire/Mira",
    license: "MIT",
  },
  updateInfo: null,
  activeJobs: { image: null, video: null, music: null },
};

const $ = (id) => document.getElementById(id);
const views = ["overview", "chat", "image", "video", "music", "voice", "models"];

function authHeaders(extra = {}) {
  const h = { ...extra };
  const inputVal = $("api-key-input")?.value.trim();
  const k = inputVal || localStorage.getItem("mira.apiKey") || "";
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    credentials: "same-origin",
    ...opts,
    headers: authHeaders(opts.headers || {}),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
  return data;
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("mira.theme", theme);
}

function modalityLabel(m) {
  if (state.locale !== "zh-CN") return m;
  const map = { chat: "对话", vision: "识图", image: "生图", video: "生视频", music: "音乐", voice: "语音", tts: "配音", asr: "转写", workflow: "工作流" };
  return map[m] || m;
}

async function loadLocale(loc) {
  state.locale = loc;
  localStorage.setItem("mira.locale", loc);
  document.documentElement.lang = loc;
  $("btn-locale").textContent = loc === "zh-CN" ? "EN" : "中";
  try {
    state.dict = await fetch(`/api/i18n/${loc}`).then((r) => r.json());
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (state.dict[k]) el.textContent = state.dict[k];
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const k = el.dataset.i18nPlaceholder;
      if (state.dict[k]) el.placeholder = state.dict[k];
    });
    populateModelSelects();
    applyLedgerCollapseState();
    renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
    renderAboutModal();
    if (state.updateInfo) renderUpdateStatus(state.updateInfo);
    if (state.models.length || state.catalog.length) renderModelsTable();
    if (state.catalog.length) renderCustomStudioChips();
    if (state.nodes.length) renderComputeNodes();
    renderAddModelExamples();
    const activeView = document.querySelector(".view.active")?.id?.replace("view-", "");
    if (activeView === "image" || activeView === "video" || activeView === "music") {
      refreshGallery(activeView);
    }
  } catch (e) {
    console.warn("i18n load failed", e);
  }
}

function t(key, fallback) {
  return state.dict[key] || fallback || key;
}

function switchView(name) {
  if (!views.includes(name)) return;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "models") {
    refreshNodes();
    refreshModels();
    refreshCatalog(false);
    refreshWorkflows();
  } else if (name === "voice" && state.voices.length === 0) {
    refreshVoices();
  } else if (name === "image" || name === "video" || name === "music") {
    refreshGallery(name);
  }
}

function pill(st) {
  const label = t(`status.${st}`, st);
  if (["loaded", "succeeded", "online", "ready", "drive_verified", "cached"].includes(st)) return `<span class="pill pill-green">${escapeHtml(label)}</span>`;
  if (["released", "running", "waking", "sleeping", "asleep", "remote"].includes(st)) return `<span class="pill pill-amber">${escapeHtml(label)}</span>`;
  if (["failed", "offline"].includes(st)) return `<span class="pill pill-red">${escapeHtml(label)}</span>`;
  return `<span class="pill">${escapeHtml(label)}</span>`;
}

function renderTelemetry(snap) {
  if (!snap) return;
  const mac = snap.mac || {};
  const used = mac.used_gb ?? 0;
  const total = mac.total_gb ?? 0;
  const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  $("mac-mem-main").textContent = `${used.toFixed(1)} / ${total.toFixed(0)} GB`;
  $("mac-mem-bar").style.width = `${pct.toFixed(1)}%`;
  $("mac-mem-sub").textContent = state.locale === "zh-CN"
    ? `联动内存 ${(mac.wired_gb ?? 0).toFixed(1)} GB · 压缩 ${(mac.compressed_gb ?? 0).toFixed(1)} GB`
    : `Wired ${(mac.wired_gb ?? 0).toFixed(1)} GB · Compressed ${(mac.compressed_gb ?? 0).toFixed(1)} GB`;
  $("mac-thermal").textContent = mac.thermal_state === "nominal" ? (state.locale === "zh-CN" ? "正常" : "Nominal") : (mac.thermal_state || "normal");

  const wsl = snap.wsl || {};
  const wBadge = $("wsl-badge");
  if (!wsl.enabled) {
    wBadge.className = "pill";
    wBadge.textContent = t("status.disabled", "未启用");
    $("wsl-vram-stat").textContent = "--";
  } else if (wsl.reachable) {
    wBadge.className = wsl.active_job_id ? "pill pill-amber" : "pill pill-green";
    wBadge.textContent = wsl.active_job_id ? t("status.running", "运行中") : t("status.online", "在线");
    $("wsl-gpu-main").textContent = (wsl.gpu_name || "WSL CUDA").replace("NVIDIA GeForce ", "");
    $("wsl-vram-stat").textContent = `${Math.round(wsl.vram_used_mb)} / ${Math.round(wsl.vram_total_mb)} MiB`;
    const vPct = wsl.vram_total_mb > 0 ? Math.min(100, (wsl.vram_used_mb / wsl.vram_total_mb) * 100) : 0;
    $("wsl-vram-bar").style.width = `${vPct.toFixed(1)}%`;
    $("wsl-gpu-sub").textContent = `${Math.round(wsl.gpu_util_pct)}% · ${Math.round(wsl.temp_c)}°C · ${wsl.power_w.toFixed(1)} W`;
  } else {
    wBadge.className = "pill pill-red";
    wBadge.textContent = t("status.offline", "离线");
    $("wsl-vram-stat").textContent = "--";
  }

  const colab = snap.colab || {};
  const prevColabEnabled = state.colabEnabled;
  state.colabEnabled = Boolean(colab.enabled);
  const cBadge = $("colab-badge");
  cBadge.className = colab.state === "ready" ? "pill pill-green" : colab.enabled ? "pill pill-amber" : "pill";
  cBadge.textContent = t(`status.${colab.state || "disabled"}`, colab.state || "disabled");
  $("colab-cu-main").textContent = colab.cu_balance != null ? `${colab.cu_balance.toFixed(1)} CU` : (colab.enabled ? "已接入" : "未启用");
  const todayTxt = colab.cu_today != null ? `今日 ${colab.cu_today.toFixed(2)} CU` : "";
  $("colab-sub").textContent = [colab.gpu_model || colab.profile, todayTxt].filter(Boolean).join(" · ") || (colab.enabled ? "18788 Gate 已就绪" : "可在 mira.toml 启用 Colab 节点");
  const isSleeping = !colab.enabled || colab.state === "sleeping" || colab.state === "asleep" || colab.state === "offline";
  $("btn-colab-stop").disabled = isSleeping;
  $("btn-colab-wake").disabled = !colab.enabled || colab.state === "ready" || colab.state === "waking";

  if (Array.isArray(snap.models)) {
    state.models = snap.models;
    populateModelSelects();
    renderModelsTable();
  } else if (prevColabEnabled !== state.colabEnabled) {
    populateModelSelects();
  }
}

function isColabNodeEnabled() {
  if (state.colabEnabled) return true;
  if (state.v1Models.some((m) => m.owned_by === "colab-vlm" || String(m.id || "").startsWith("colab/"))) return true;
  return state.nodes.some((n) => canonicalNodeKind(n.kind) === "colab_gate" && n.enabled !== false);
}

function populateModelSelects() {
  const selA = $("chat-model-a");
  const selB = $("chat-model-b");
  if (!selA || !selB) return;
  const curA = selA.value;
  const curB = selB.value;
  const zh = state.locale === "zh-CN";
  selA.innerHTML = "";
  selB.innerHTML = `<option value="">${zh ? "单模型" : "Single"}</option>`;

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
      const suffix = m.on_demand === false
        ? (zh ? "已就绪" : "Ready")
        : (zh ? "按需唤醒" : "On-Demand");
      chatEntries.push({ id, label: `⚡ Colab · ${shortName} (${suffix})` });
    }
  }

  if (!hasColabEntry && isColabNodeEnabled()) {
    const reported = state.colabWorkflows?.vlm?.model;
    if (reported) {
      const id = reported.startsWith("colab/") ? reported : `colab/${reported}`;
      if (!seen.has(id)) {
        seen.add(id);
        const shortName = id.replace(/^colab\//, "");
        chatEntries.push({
          id,
          label: zh ? `⚡ Colab · ${shortName} (按需唤醒)` : `⚡ Colab · ${shortName} (On-Demand)`,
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

  for (const entry of chatEntries) {
    const optA = document.createElement("option");
    optA.value = entry.id;
    optA.textContent = entry.label;
    selA.appendChild(optA);

    const optB = document.createElement("option");
    optB.value = entry.id;
    optB.textContent = zh ? `+ 对比 ${entry.label}` : `+ Compare ${entry.label}`;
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

function catalogNodeMeta(node) {
  const k = String(node || "").toLowerCase();
  if (k === "mac_local" || k === "local_mac") return { key: "mac_local", cls: "is-mac", label: t("catalog.node_mac", "本机 Mac"), short: "Mac" };
  if (k === "colab" || k === "colab_gate") return { key: "colab", cls: "is-colab", label: t("catalog.node_colab", "云端 Colab"), short: "Colab" };
  return { key: "wsl_cuda", cls: "is-wsl", label: t("catalog.node_wsl", "远端 WSL"), short: "WSL" };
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
    const k = catalogNodeMeta(item.node).key;
    if (k === "mac_local") mac += 1;
    else if (k === "wsl_cuda") wsl += 1;
    else if (k === "colab") colab += 1;
  }
  if ($("catalog-count-all")) $("catalog-count-all").textContent = String(items.length);
  if ($("catalog-count-mac")) $("catalog-count-mac").textContent = String(mac);
  if ($("catalog-count-wsl")) $("catalog-count-wsl").textContent = String(wsl);
  if ($("catalog-count-colab")) $("catalog-count-colab").textContent = String(colab);
}

function renderModelsTable() {
  const tbody = $("models-tbody");
  if (!tbody) return;
  const splashById = new Map(state.models.map((m) => [m.model_id, m]));
  const items = getEffectiveCatalogItems();
  renderCatalogCounts(items);

  const filter = state.catalogFilter || "all";
  const visible = filter === "all"
    ? items
    : items.filter((m) => catalogNodeMeta(m.node).key === filter);

  if (!visible.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">${escapeHtml(t("catalog.empty", "当前筛选下暂无模型"))}</td></tr>`;
    return;
  }

  tbody.innerHTML = visible
    .map((m) => {
      const nMeta = catalogNodeMeta(m.node);
      const splash = nMeta.key === "mac_local" ? (splashById.get(m.id) || splashById.get(m.repo_or_url)) : null;
      const isSplash = Boolean(splash) || (nMeta.key === "mac_local" && m.source === "discovered" && m.modality === "chat");
      const status = splash ? splash.state : (m.status || "stopped");
      const isPinned = splash ? Boolean(splash.pinned) : Boolean(m.pinned);
      const displayName = m.name || m.id || m.repo_or_url || "--";
      const repoLine = m.repo_or_url && m.repo_or_url !== displayName ? m.repo_or_url : "";
      const splashDetail = splash ? [splash.family, splash.port ? `:${splash.port}` : "", splash.inflight ? `inflight ${splash.inflight}` : ""].filter(Boolean).join(" · ") : "";
      const detailLine = m.detail || splashDetail;
      const sizeTxt = m.size_gb != null && Number.isFinite(Number(m.size_gb)) ? `${Number(m.size_gb).toFixed(2)} GB` : "--";

      const actions = [];
      if (isSplash) {
        const mid = splash?.model_id || m.id;
        actions.push(
          `<button class="btn-soft" data-mact="pin" data-mid="${escapeAttr(mid)}" data-pinned="${!isPinned}">${isPinned ? t("action.unpin", "取消常驻") : t("action.pin", "常驻")}</button>`,
          `<button class="btn-soft" data-mact="load" data-mid="${escapeAttr(mid)}">${t("action.load", "加载")}</button>`,
          `<button class="btn-soft" data-mact="release" data-mid="${escapeAttr(mid)}">${t("action.release", "释放")}</button>`
        );
      }
      if (m.deletable) {
        actions.push(
          `<button class="btn-danger-soft" data-cat-del-id="${escapeAttr(m.id)}" data-cat-del-node="${escapeAttr(m.node)}" data-cat-del-source="${escapeAttr(m.source || "")}">${t("action.delete", "删除")}</button>`
        );
      }

      return `<tr>
        <td>
          <div class="catalog-model-cell">
            <div class="catalog-model-title">
              <span>${escapeHtml(displayName)}</span>
              ${isPinned ? '<span class="pill pill-amber">PIN</span>' : ""}
              ${m.source === "custom" ? `<span class="pill pill-amber">${escapeHtml(t("catalog.badge_custom", "自定义"))}</span>` : ""}
            </div>
            ${repoLine ? `<div class="catalog-model-repo">${escapeHtml(repoLine)}</div>` : ""}
            ${detailLine ? `<div class="catalog-model-detail">${escapeHtml(detailLine)}</div>` : ""}
          </div>
        </td>
        <td><span class="catalog-node-badge ${nMeta.cls}">${escapeHtml(nMeta.label)}</span></td>
        <td><span class="pill">${escapeHtml(modalityLabel(m.modality || "chat"))}</span></td>
        <td class="catalog-size-cell">${escapeHtml(sizeTxt)}</td>
        <td>${pill(status)}</td>
        <td><div class="inline-actions">${actions.join("") || '<span class="node-foot">--</span>'}</div></td>
      </tr>`;
    })
    .join("");
}

function renderCustomStudioChips() {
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
      btn.className = m.source === "custom" ? "chip chip-custom" : (nMeta.key === "colab" ? "chip chip-colab" : "chip");
      btn.dataset.dynamicChip = "true";
      btn.dataset.node = nMeta.key;
      btn.dataset.model = modelRef;
      const lowModel = String(modelRef).toLowerCase();
      if (cfg.modality === "image") {
        btn.dataset.steps = String(m.default_steps ?? (lowModel.includes("minimax-h3") ? 6 : 8));
        btn.dataset.guidance = String(m.default_guidance ?? (lowModel.includes("minimax-h3") ? 1.0 : 0.0));
      } else if (cfg.modality === "video") {
        const isWslH3 = nMeta.key === "wsl_cuda" && (lowModel.includes("minimax-h3") || lowModel.includes("sulphur"));
        btn.dataset.steps = String(m.default_steps ?? (lowModel.includes("ref2v") ? 4 : isWslH3 ? 8 : 24));
        if (m.default_guidance != null) btn.dataset.guidance = String(m.default_guidance);
        btn.dataset.frames = isWslH3 ? "73" : "49";
        btn.dataset.fps = "24";
        btn.dataset.size = isWslH3 ? "832x480" : "1280x704";
      }
      if (prevActiveModel && prevActiveModel === modelRef) btn.classList.add("active");
      btn.textContent = label;
      if (m.source === "builtin" && nMeta.key === "wsl_cuda") {
        const firstNonWsl = row.querySelector(".chip:not([data-node='wsl_cuda'])");
        if (firstNonWsl) row.insertBefore(btn, firstNonWsl);
        else row.appendChild(btn);
      } else {
        row.appendChild(btn);
      }
    }
  }
}

function applyLedgerCollapseState() {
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

function toggleLedgerCollapse() {
  state.ledgerCollapsed = !state.ledgerCollapsed;
  localStorage.setItem("mira.ledgerCollapsed", state.ledgerCollapsed ? "true" : "false");
  applyLedgerCollapseState();
}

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

function renderMemoryChart(series) {
  const el = $("chart-memory");
  const pillsEl = $("chart-memory-pills");
  if (!el || !pillsEl) return;
  const rows = Array.isArray(series) ? series : [];
  const macPts = rows
    .filter((r) => /mac|local|apple/i.test(String(r.node || "")))
    .map((r) => ({ ts: parseChartTs(r.ts), val: Number(r.used_gb) || 0, total: Number(r.total_gb) || 0 }))
    .sort((a, b) => a.ts - b.ts);
  const wslPts = rows
    .filter((r) => /wsl|cuda|remote|gpu/i.test(String(r.node || "")))
    .map((r) => ({ ts: parseChartTs(r.ts), val: Number(r.used_gb) || 0, total: Number(r.total_gb) || 0 }))
    .sort((a, b) => a.ts - b.ts);

  const pills = [];
  if (macPts.length) {
    const lastMac = macPts[macPts.length - 1];
    pills.push(`<span class="chart-pill is-green">Mac ${lastMac.val.toFixed(1)} GB</span>`);
  }
  if (wslPts.length) {
    const lastWsl = wslPts[wslPts.length - 1];
    pills.push(`<span class="chart-pill is-amber">WSL ${lastWsl.val.toFixed(1)} GB</span>`);
  }
  pillsEl.innerHTML = pills.join("");

  if (!macPts.length && !wslPts.length) {
    el.innerHTML = `<div class="chart-empty">${escapeHtml(t("charts.empty", "暂无采样数据"))}</div>`;
    return;
  }

  const allVals = [...macPts, ...wslPts].map((p) => p.val);
  const maxVal = Math.max(...allVals, 1);
  const maxY = Math.max(8, Math.ceil((maxVal * 1.18) / 8) * 8);
  const W = 340, H = 122, L = 34, R = 332, T = 10, B = 100;
  const plotW = R - L, plotH = B - T;

  const buildPath = (pts) => {
    if (!pts.length) return { line: "", area: "", last: null };
    const coords = pts.map((p, i) => {
      const x = pts.length === 1 ? L + plotW / 2 : L + (i / (pts.length - 1)) * plotW;
      const y = B - Math.min(1, Math.max(0, p.val / maxY)) * plotH;
      return [x, y];
    });
    const line = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const area = coords.length > 1
      ? `${L},${B} ${line} ${coords[coords.length - 1][0].toFixed(1)},${B}`
      : "";
    return { line, area, last: coords[coords.length - 1] };
  };

  const macSvg = buildPath(macPts);
  const wslSvg = buildPath(wslPts);
  const allTs = [...macPts, ...wslPts].map((p) => p.ts).filter(Boolean).sort((a, b) => a - b);
  const tStart = allTs.length ? fmtShortClock(allTs[0]) : "";
  const tEnd = allTs.length ? fmtShortClock(allTs[allTs.length - 1]) : "";
  const midYVal = Math.round(maxY / 2);

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.memory_title", "节点资源趋势"))}">
    <line class="chart-grid-line" x1="${L}" y1="${T}" x2="${R}" y2="${T}" />
    <line class="chart-grid-line" x1="${L}" y1="${(T + B) / 2}" x2="${R}" y2="${(T + B) / 2}" />
    <line class="chart-grid-line" x1="${L}" y1="${B}" x2="${R}" y2="${B}" />
    <text class="chart-axis-text" x="${L - 4}" y="${T + 3}" text-anchor="end">${maxY}G</text>
    <text class="chart-axis-text" x="${L - 4}" y="${(T + B) / 2 + 3}" text-anchor="end">${midYVal}G</text>
    <text class="chart-axis-text" x="${L - 4}" y="${B + 3}" text-anchor="end">0G</text>
    ${macSvg.area ? `<polygon points="${macSvg.area}" fill="var(--green)" fill-opacity="0.11" />` : ""}
    ${wslSvg.area ? `<polygon points="${wslSvg.area}" fill="var(--amber)" fill-opacity="0.14" />` : ""}
    ${macSvg.line ? `<polyline points="${macSvg.line}" fill="none" stroke="var(--green)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
    ${wslSvg.line ? `<polyline points="${wslSvg.line}" fill="none" stroke="var(--amber)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
    ${macSvg.last ? `<circle cx="${macSvg.last[0].toFixed(1)}" cy="${macSvg.last[1].toFixed(1)}" r="3.2" fill="var(--green)" />` : ""}
    ${wslSvg.last ? `<circle cx="${wslSvg.last[0].toFixed(1)}" cy="${wslSvg.last[1].toFixed(1)}" r="3.2" fill="var(--amber)" />` : ""}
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
}

function renderModalityChart(modalityCounts, summary) {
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
    { key: "image", label: t("mod.image", "生图"), val: counts.image, color: "#D48A34" },
    { key: "video", label: t("mod.video", "生视频"), val: counts.video, color: "#B87222" },
    { key: "music", label: t("mod.music", "音乐"), val: counts.music, color: "var(--green)" },
    { key: "voice", label: t("mod.voice", "语音 · 转写"), val: counts.voice, color: "#6F8A73" },
  ];
  const total = rows.reduce((acc, r) => acc + r.val, 0);
  pillsEl.innerHTML = `<span class="chart-pill">${total}</span>`;

  if (total === 0) {
    el.innerHTML = `<div class="chart-empty">${escapeHtml(t("charts.empty", "暂无采样数据"))}</div>`;
    return;
  }

  const maxVal = Math.max(...rows.map((r) => r.val), 1);
  const W = 340, H = 136, labelX = 76, trackX = 82, trackW = 220;
  const barRows = rows
    .map((r, idx) => {
      const y = 8 + idx * 25;
      const bw = r.val > 0 ? Math.max(4, (r.val / maxVal) * trackW) : 0;
      return `<text class="chart-bar-label" x="${labelX}" y="${y + 12}" text-anchor="end">${escapeHtml(r.label)}</text>
        <rect x="${trackX}" y="${y + 3}" width="${trackW}" height="12" rx="4" fill="var(--well-bg)" />
        ${bw > 0 ? `<rect x="${trackX}" y="${y + 3}" width="${bw.toFixed(1)}" height="12" rx="4" fill="${r.color}" />` : ""}
        <text class="chart-bar-val" x="${trackX + trackW + 8}" y="${y + 12}" text-anchor="start">${r.val}</text>`;
    })
    .join("");

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.modality_title", "模态产出分布"))}">${barRows}</svg>`;
}

function renderLlmChart(series) {
  const el = $("chart-llm");
  const pillsEl = $("chart-llm-pills");
  if (!el || !pillsEl) return;

  const pts = (Array.isArray(series) ? series : [])
    .filter((r) => r.tok_per_sec != null && Number(r.tok_per_sec) > 0)
    .map((r) => ({
      ts: parseChartTs(r.ts),
      tps: Number(r.tok_per_sec) || 0,
      ttft: r.ttft_ms != null && Number(r.ttft_ms) > 0 ? Number(r.ttft_ms) : null,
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
  ].filter(Boolean).join("");

  const maxY = Math.max(20, Math.ceil((peakTps * 1.18) / 10) * 10);
  const maxTtft = ttftPts.length ? Math.ceil((Math.max(...ttftPts.map((p) => p.ttft), 50) * 1.18) / 10) * 10 : 100;
  const hasTtft = ttftPts.length > 0;
  const W = 340, H = 122, L = 34, R = hasTtft ? 302 : 332, T = 10, B = 100;
  const plotW = R - L, plotH = B - T;

  const coords = pts.map((p, i) => {
    const x = pts.length === 1 ? L + plotW / 2 : L + (i / (pts.length - 1)) * plotW;
    const y = B - Math.min(1, Math.max(0, p.tps / maxY)) * plotH;
    const ty = p.ttft != null ? B - Math.min(1, Math.max(0, p.ttft / maxTtft)) * plotH : null;
    return { x, y, ty };
  });

  const line = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const area = coords.length > 1 ? `${L},${B} ${line} ${coords[coords.length - 1].x.toFixed(1)},${B}` : "";
  const ttftLine = coords.filter((c) => c.ty != null).map((c) => `${c.x.toFixed(1)},${c.ty.toFixed(1)}`).join(" ");
  const dots = coords.map((c) => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="2.6" fill="var(--amber)" />`).join("");
  const rightAxis = hasTtft
    ? `<text class="chart-axis-text is-green" x="${R + 4}" y="${T + 3}" text-anchor="start">${maxTtft}ms</text>
       <text class="chart-axis-text is-green" x="${R + 4}" y="${(T + B) / 2 + 3}" text-anchor="start">${Math.round(maxTtft / 2)}ms</text>
       <text class="chart-axis-text is-green" x="${R + 4}" y="${B + 3}" text-anchor="start">0</text>`
    : "";

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeAttr(t("charts.llm_title", "文本推理性能走势"))}">
    <line class="chart-grid-line" x1="${L}" y1="${T}" x2="${R}" y2="${T}" />
    <line class="chart-grid-line" x1="${L}" y1="${(T + B) / 2}" x2="${R}" y2="${(T + B) / 2}" />
    <line class="chart-grid-line" x1="${L}" y1="${B}" x2="${R}" y2="${B}" />
    <text class="chart-axis-text" x="${L - 4}" y="${T + 3}" text-anchor="end">${maxY}</text>
    <text class="chart-axis-text" x="${L - 4}" y="${(T + B) / 2 + 3}" text-anchor="end">${Math.round(maxY / 2)}</text>
    <text class="chart-axis-text" x="${L - 4}" y="${B + 3}" text-anchor="end">0</text>
    ${rightAxis}
    ${area ? `<polygon points="${area}" fill="var(--amber)" fill-opacity="0.14" />` : ""}
    ${ttftLine && coords.filter((c) => c.ty != null).length > 1 ? `<polyline points="${ttftLine}" fill="none" stroke="var(--green)" stroke-width="1.5" stroke-dasharray="3 3" stroke-linecap="round" />` : ""}
    ${coords.length > 1 ? `<polyline points="${line}" fill="none" stroke="var(--amber)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
    ${dots}
    <text class="chart-axis-text" x="${L}" y="${H - 4}" text-anchor="start">#1</text>
    ${pts.length > 1 ? `<text class="chart-axis-text" x="${R}" y="${H - 4}" text-anchor="end">#${pts.length}</text>` : ""}
  </svg>
  <div class="chart-legend">
    <div class="chart-legend-items">
      <span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--amber)"></span>tok/s (左轴)</span>
      ${hasTtft ? `<span class="chart-legend-item"><span class="chart-legend-dot" style="background:var(--green)"></span>TTFT ms (右轴)</span>` : ""}
    </div>
    <span>${pts.length} ${state.locale === "zh-CN" ? "次" : "runs"}</span>
  </div>`;
}

function renderOverviewCharts(charts, summary) {
  renderMemoryChart(charts?.memory_series || []);
  renderModalityChart(charts?.modality_counts || [], summary);
  renderLlmChart(charts?.llm_series || []);
}

async function refreshOverview() {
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
    if (data.summary) {
      const s = data.summary;
      const byMod = {};
      for (const row of s.by_modality || []) byMod[row.modality] = row;
      const chatCnt = (byMod.chat?.total_jobs || 0) + (byMod.vision?.total_jobs || 0);
      const imgCnt = byMod.image?.succeeded_jobs || 0;
      const vidCnt = byMod.video?.succeeded_jobs || 0;
      const musCnt = byMod.music?.succeeded_jobs || 0;
      const voiceCnt = (byMod.tts?.total_jobs || 0) + (byMod.asr?.total_jobs || 0);
      const mediaTotal = imgCnt + vidCnt + musCnt;

      $("kpi-total-jobs").textContent = s.total_jobs ?? 0;
      $("kpi-24h-sub").textContent = state.locale === "zh-CN" ? `近 24 小时 ${s.last_24h_jobs ?? 0} 次` : `Last 24h: ${s.last_24h_jobs ?? 0}`;
      $("kpi-tokens").textContent = (s.total_completion_tokens ?? 0).toLocaleString();
      $("kpi-speed-sub").textContent = s.avg_tok_per_sec
        ? (state.locale === "zh-CN" ? `均速 ${s.avg_tok_per_sec.toFixed(1)} tok/s` : `Avg ${s.avg_tok_per_sec.toFixed(1)} tok/s`)
        : (state.locale === "zh-CN" ? "暂无速率样本" : "No speed samples");
      $("kpi-ttft").textContent = s.avg_ttft_ms ? `${Math.round(s.avg_ttft_ms)} ms` : "--";
      $("kpi-text-jobs-sub").textContent = state.locale === "zh-CN" ? `对话与识图 ${chatCnt} 次` : `Chat & Vision: ${chatCnt}`;
      $("kpi-gpu-sec").textContent = `${(s.total_gpu_seconds ?? 0).toFixed(1)}s`;
      $("kpi-media-sub").textContent = state.locale === "zh-CN" ? `媒体产出 ${mediaTotal} 件` : `Media outputs: ${mediaTotal}`;

      $("mod-chat-cnt").textContent = chatCnt;
      $("mod-image-cnt").textContent = imgCnt;
      $("mod-video-cnt").textContent = vidCnt;
      $("mod-music-cnt").textContent = musCnt;
      $("mod-voice-cnt").textContent = voiceCnt;
    }

    renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);

    const jobs = data.recent_jobs || [];
    const totalCount = data.summary?.total_jobs ?? jobs.length;
    if ($("ledger-count-badge")) $("ledger-count-badge").textContent = String(totalCount);
    applyLedgerCollapseState();

    $("ledger-tbody").innerHTML = jobs.length
      ? jobs
          .map((j) => {
            const speed = j.tok_per_sec
              ? `${j.tok_per_sec.toFixed(1)} tok/s${j.ttft_ms ? ` · ${j.ttft_ms}ms` : ""}`
              : j.rtf
              ? `RTF ${j.rtf.toFixed(2)}`
              : j.duration_ms
              ? `${(j.duration_ms / 1000).toFixed(1)}s`
              : "-";
            const vram = j.peak_vram_mb ? `${Math.round(j.peak_vram_mb)} MiB${j.avg_power_w ? ` · ${j.avg_power_w.toFixed(0)}W` : ""}` : "-";
            return `<tr>
              <td class="mono-input">${escapeHtml(j.id)}</td>
              <td><span class="pill">${escapeHtml(modalityLabel(j.modality))}</span></td>
              <td>${escapeHtml(j.node)}</td>
              <td>${escapeHtml(j.model)}</td>
              <td>${pill(j.status)}</td>
              <td>${escapeHtml(speed)}</td>
              <td>${escapeHtml(vram)}</td>
              <td>${j.status !== "running" ? `<button class="danger-link" data-del-job="${escapeAttr(j.id)}">${escapeHtml(t("action.delete", "删除"))}</button>` : ""}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="8" class="empty-sub" style="text-align:center;padding:24px">${t("ledger.empty", "暂无任务记录")}</td></tr>`;
  } catch (e) {
    console.error("overview refresh failed", e);
  }
}

function buildAudioDownloadUrl(baseUrl, fmt = "flac") {
  if (!baseUrl) return "#";
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}format=${encodeURIComponent(fmt)}`;
}

async function refreshGallery(modality) {
  const stageId = modality === "image" ? "img-preview" : modality === "video" ? "vid-preview" : "music-preview";
  const stage = $(stageId);
  if (!stage) return;
  try {
    const data = await apiJson(`/api/gallery?modality=${modality}&limit=24`);
    const items = data.items || [];
    for (const it of items) state.galleryById[it.job_id] = it;
    if (modality === "image") {
      state.imageGalleryIds = items.map((it) => it.job_id);
    }
    if (!items.length) {
      stage.innerHTML = `<div class="empty-canvas"><div class="empty-title">${modality === "image" ? "作品画廊" : modality === "video" ? "视频放映台" : "音乐曲库"}</div><div class="empty-sub">暂无本地归档资产。</div></div>`;
      return;
    }
    if (modality === "music") {
      stage.innerHTML = `<div class="music-list">${items
        .map((it) => {
          const mediaUrl = safeUrl(it.media_url);
          const flacUrl = safeUrl(buildAudioDownloadUrl(mediaUrl, "flac"));
          return `<div class="music-item">
            <div class="asset-foot"><strong>${escapeHtml((it.model || "").split("/").pop())}</strong><span>${it.gen_sec ? `${escapeHtml(it.gen_sec)}s` : ""}</span></div>
            <div class="asset-prompt">${escapeHtml(it.prompt || it.job_id)}</div>
            <audio src="${escapeAttr(mediaUrl)}" controls style="width:100%"></audio>
            <div class="asset-foot">
              <span class="mono-input">${escapeHtml(it.job_id)}</span>
              <div class="inline-actions">
                <button class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${escapeHtml(t("action.details", "详情"))}</button>
                <div class="format-download-group" data-music-dl-group>
                  <select class="format-select" data-music-fmt-select data-base-url="${escapeAttr(mediaUrl)}" aria-label="Audio format">
                    <option value="flac" selected>${escapeHtml(t("format.flac", "FLAC 无损"))}</option>
                    <option value="m4a">${escapeHtml(t("format.m4a", "M4A 音频"))}</option>
                    <option value="mp3">${escapeHtml(t("format.mp3", "MP3 320k"))}</option>
                    <option value="wav">${escapeHtml(t("format.wav", "WAV 原档"))}</option>
                  </select>
                  <a class="link-btn" data-music-dl-link href="${escapeAttr(flacUrl)}" download>${escapeHtml(t("action.download", "下载"))}</a>
                </div>
                <button class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="music">${escapeHtml(t("action.delete", "删除"))}</button>
              </div>
            </div>
          </div>`;
        })
        .join("")}</div>`;
      return;
    }
    stage.innerHTML = `<div class="gallery-grid">${items
      .map((it) => {
        const isVideo = modality === "video";
        const mediaUrl = safeUrl(it.media_url);
        const isPortrait = isVideo && it.width && it.height && Number(it.height) > Number(it.width);
        const mediaClass = isVideo ? `asset-media is-video ${isPortrait ? "is-portrait" : "is-landscape"}` : "asset-media";
        const media =
          modality === "image"
            ? `<button type="button" class="img-preview-trigger" data-image-lightbox="${escapeAttr(it.job_id)}" aria-label="${escapeAttr(t("lightbox.image_title", "图片预览"))}"><img src="${escapeAttr(mediaUrl)}" loading="lazy" alt="asset" /></button>`
            : `<video src="${escapeAttr(mediaUrl)}" controls preload="metadata" playsinline></video>`;
        const shortModel = (it.model || "").split("/").pop();
        const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
        const perf = [dim, it.steps ? `${it.steps}步` : "", it.gen_sec ? `${it.gen_sec}s` : ""].filter(Boolean).join(" · ");
        const refTag = it.has_input_image ? `<span class="pill pill-amber">${modality === "image" ? "I2I" : "I2V"}</span>` : "";
        const theaterBtn = isVideo
          ? `<button class="link-btn" data-continue-video="${escapeAttr(it.job_id)}">尾帧续拍</button><button class="link-btn" data-video-lightbox="${escapeAttr(it.job_id)}">${escapeHtml(t("action.theater_play", "放大播放"))}</button>`
          : "";
        return `<article class="asset-card">
          <div class="${mediaClass}">${media}</div>
          <div class="asset-body">
            <div class="asset-tags"><span class="pill">${escapeHtml(shortModel)}</span>${refTag}</div>
            <div class="asset-prompt" title="${escapeAttr(it.prompt)}">${escapeHtml(it.prompt || it.job_id)}</div>
            <div class="asset-foot">
              <span>${escapeHtml(perf || it.job_id)}</span>
              <div class="inline-actions">
                ${theaterBtn}
                <button class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${escapeHtml(t("action.details", "详情"))}</button>
                <a class="link-btn" href="${escapeAttr(mediaUrl)}" download>${escapeHtml(t("action.download", "下载"))}</a>
                <button class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="${escapeAttr(modality)}">${escapeHtml(t("action.delete", "删除"))}</button>
              </div>
            </div>
          </div>
        </article>`;
      })
      .join("")}</div>`;

    if (modality === "video") {
      stage.querySelectorAll(".asset-media.is-video video").forEach((vid) => {
        vid.addEventListener("loadedmetadata", () => {
          if (vid.videoWidth && vid.videoHeight) {
            const box = vid.closest(".asset-media");
            if (!box) return;
            const portrait = vid.videoHeight > vid.videoWidth;
            box.classList.toggle("is-portrait", portrait);
            box.classList.toggle("is-landscape", !portrait);
          }
        });
      });
    }
  } catch (e) {
    console.error("gallery load failed", e);
  }
}

function openVideoLightbox(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  const video = $("lightbox-video");
  const shortModel = (it.model || "").split("/").pop();
  const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
  $("lightbox-meta-pill").textContent = [shortModel, dim].filter(Boolean).join(" · ");
  $("lightbox-caption").textContent = it.prompt || "";
  $("btn-lightbox-download").href = it.media_url;
  video.src = it.media_url;
  $("video-lightbox").classList.remove("hidden");
  video.play().catch(() => {});
}

function closeVideoLightbox() {
  const modal = $("video-lightbox");
  if (!modal || modal.classList.contains("hidden")) return;
  const video = $("lightbox-video");
  video.pause();
  video.removeAttribute("src");
  video.load();
  modal.classList.add("hidden");
}

function renderImageLightboxAt(idx) {
  const ids = state.imageGalleryIds;
  if (!ids.length) return;
  const normalized = ((idx % ids.length) + ids.length) % ids.length;
  const jobId = ids[normalized];
  const it = state.galleryById[jobId];
  if (!it) return;
  state.imageLightboxIndex = normalized;

  const shortModel = (it.model || "").split("/").pop();
  const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
  const steps = it.steps ? `${it.steps}步` : "";
  $("img-lightbox-counter").textContent = `${normalized + 1} / ${ids.length}`;
  $("img-lightbox-meta-pill").textContent = [shortModel, dim, steps].filter(Boolean).join(" · ");
  $("img-lightbox-caption").textContent = it.prompt || it.job_id;
  $("btn-img-lightbox-download").href = it.media_url;
  $("lightbox-image").src = it.media_url;
  $("btn-img-lightbox-prev").disabled = ids.length <= 1;
  $("btn-img-lightbox-next").disabled = ids.length <= 1;
}

function openImageLightbox(jobId) {
  let idx = state.imageGalleryIds.indexOf(jobId);
  if (idx < 0) {
    state.imageGalleryIds = [jobId];
    idx = 0;
  }
  renderImageLightboxAt(idx);
  $("image-lightbox").classList.remove("hidden");
}

function stepImageLightbox(delta) {
  const modal = $("image-lightbox");
  if (!modal || modal.classList.contains("hidden") || state.imageGalleryIds.length <= 1) return;
  renderImageLightboxAt(state.imageLightboxIndex + delta);
}

function closeImageLightbox() {
  const modal = $("image-lightbox");
  if (!modal || modal.classList.contains("hidden")) return;
  $("lightbox-image").removeAttribute("src");
  modal.classList.add("hidden");
}

async function useLightboxImageAsRef() {
  const jobId = state.imageGalleryIds[state.imageLightboxIndex];
  const it = state.galleryById[jobId];
  if (!it?.media_url) return;
  try {
    const resp = await fetch(it.media_url, { headers: authHeaders() });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("读取图片失败"));
      reader.readAsDataURL(blob);
    });
    if (state.imgRefs.length >= 4) state.imgRefs.pop();
    state.imgRefs.push({ name: `${jobId}.png`, dataUrl });
    renderImageRefs();
    closeImageLightbox();
    switchView("image");
    $("img-prompt").focus();
  } catch (err) {
    alert(err.message || "设为参考图失败");
  }
}

function openMetaModal(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  state.currentMetaJobId = jobId;
  const m = it.metadata || {};
  const dim = it.width && it.height ? `${it.width} × ${it.height}` : "-";
  const pairs = [
    ["模型", it.model],
    ["执行节点", it.node],
    ["任务编号", it.job_id],
    ["创建时间", (it.created_at || "").replace("T", " ").slice(0, 19)],
    ["分辨率", dim],
    ["步数 / CFG", [it.steps != null ? `${it.steps} 步` : null, it.guidance != null ? `CFG ${it.guidance}` : null].filter(Boolean).join(" · ") || "-"],
    ["随机种子", it.seed != null ? String(it.seed) : "-"],
    ["耗时", [it.load_sec != null ? `加载 ${it.load_sec}s` : null, it.gen_sec != null ? `生成 ${it.gen_sec}s` : null, it.warm_hit ? "热命中" : null].filter(Boolean).join(" · ") || (it.duration_ms ? `${(it.duration_ms / 1000).toFixed(1)}s` : "-")],
    ["显存 / 功耗", [it.peak_vram_mb ? `${Math.round(it.peak_vram_mb)} MiB` : null, it.avg_power_w ? `${it.avg_power_w.toFixed(0)} W` : null].filter(Boolean).join(" · ") || "-"],
    ["LoRA / 量化", [it.lora || "无", m.quant ? `Quant: ${m.quant}` : null].filter(Boolean).join(" · ")],
  ];
  if (it.modality === "video") {
    pairs.push(["帧数 / 帧率", `${it.num_frames || "-"} 帧 · ${it.fps || "-"} fps`]);
  }
  if (it.has_input_image) {
    const strFmt = it.strength != null ? Number(it.strength).toFixed(2) : "0.65";
    pairs.push(["参考图模式", it.modality === "image" ? `I2I (强度 ${strFmt})` : "I2V 首帧驱动"]);
  }
  const gridHtml = `<div class="meta-grid">${pairs
    .map(([k, v]) => `<div class="meta-kv"><span class="meta-k">${escapeHtml(k)}</span><span class="meta-v">${escapeHtml(v)}</span></div>`)
    .join("")}</div>`;
  const safeRefUrl = it.ref_image_url ? safeUrl(it.ref_image_url) : "";
  const refHtml = safeRefUrl
    ? `<div><div class="meta-k" style="margin-bottom:4px">参考原图</div><img class="meta-ref-thumb" src="${escapeAttr(safeRefUrl)}" alt="ref" /></div>`
    : "";
  const promptHtml = `<div><div class="meta-k" style="margin-bottom:4px">提示词</div><div class="meta-text-block">${escapeHtml(it.prompt || "(空)")}</div></div>`;
  const negHtml = it.negative_prompt
    ? `<div><div class="meta-k" style="margin-bottom:4px">负向提示词</div><div class="meta-text-block">${escapeHtml(it.negative_prompt)}</div></div>`
    : "";
  $("meta-body").innerHTML = gridHtml + refHtml + promptHtml + negHtml;
  const isMusic = it.modality === "music";
  $("meta-music-format-wrap").classList.toggle("hidden", !isMusic);
  $("btn-meta-download").classList.toggle("hidden", isMusic);
  if (isMusic) {
    const sel = $("meta-music-format");
    sel.value = "flac";
    sel.dataset.baseUrl = it.media_url;
    $("btn-meta-music-download").href = buildAudioDownloadUrl(it.media_url, "flac");
  } else {
    $("btn-meta-download").href = it.media_url;
  }
  $("btn-meta-reuse").classList.toggle("hidden", !["image", "video", "music"].includes(it.modality));
  $("meta-modal").classList.remove("hidden");
}

function reuseMetaParams() {
  const it = state.galleryById[state.currentMetaJobId];
  if (!it) return;
  if (it.modality === "image") {
    switchView("image");
    $("img-prompt").value = it.prompt || "";
    $("img-model").value = it.model || "Tongyi-MAI/Z-Image-Turbo";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("img-node").options).some((o) => o.value === normNode)) $("img-node").value = normNode;
    if (it.steps) $("img-steps").value = it.steps;
    if (it.guidance != null) $("img-guidance").value = it.guidance;
    if (it.seed != null) $("img-seed").value = it.seed;
    if (it.strength != null) $("img-strength").value = Number(it.strength).toFixed(2);
    $("img-lora").value = it.lora || "";
    $("img-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.imgSize = `${it.width}x${it.height}`;
      $("img-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.imgSize));
    }
  } else if (it.modality === "video") {
    switchView("video");
    $("vid-prompt").value = it.prompt || "";
    $("vid-model").value = it.model || "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("vid-node").options).some((o) => o.value === normNode)) $("vid-node").value = normNode;
    if (it.steps) $("vid-steps").value = it.steps;
    if (it.guidance != null) $("vid-guidance").value = it.guidance;
    if (it.seed != null) $("vid-seed").value = it.seed;
    if (it.num_frames) $("vid-frames").value = it.num_frames;
    if (it.fps) $("vid-fps").value = it.fps;
    $("vid-lora").value = it.lora || "";
    $("vid-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.vidSize = `${it.width}x${it.height}`;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.vidSize));
    }
  } else if (it.modality === "music") {
    switchView("music");
    $("music-prompt").value = it.prompt || "";
    if (it.metadata?.lyrics != null) $("music-lyrics").value = it.metadata.lyrics;
  }
  $("meta-modal").classList.add("hidden");
}

async function deleteJobAsset(jobId, modality) {
  await apiJson(`/api/jobs/${jobId}`, { method: "DELETE" });
  refreshOverview();
  if (modality) refreshGallery(modality);
}

async function refreshV1Models() {
  try {
    const data = await apiJson("/v1/models");
    state.v1Models = Array.isArray(data?.data) ? data.data : [];
    populateModelSelects();
  } catch (e) {
    console.warn("v1/models fetch failed", e);
  }
}

async function refreshModels() {
  try {
    const data = await apiJson("/api/models");
    state.models = data.models || [];
    populateModelSelects();
    renderModelsTable();
  } catch (e) {
    console.error(e);
  }
}

async function refreshCatalog(refreshWsl = false) {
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

function watchCatalogJob(jobId, opts = {}) {
  const showInModal = Boolean(opts.showInModal);
  if (state.activeCatalogEs) {
    try { state.activeCatalogEs.close(); } catch { /* noop */ }
    state.activeCatalogEs = null;
  }
  state.activeCatalogJobId = jobId;

  const targets = [
    {
      monitor: $("catalog-job-monitor"),
      step: $("catalog-job-step"),
      bar: $("catalog-job-bar"),
      logs: $("catalog-job-logs"),
      cancelBtn: $("btn-catalog-job-cancel"),
    },
  ];
  if (showInModal) {
    targets.push({
      monitor: $("add-model-job-monitor"),
      step: $("add-model-job-step"),
      bar: $("add-model-job-bar"),
      logs: $("add-model-job-logs"),
      cancelBtn: $("btn-add-model-job-cancel"),
    });
  }

  for (const el of targets) {
    el.monitor?.classList.remove("hidden");
    if (el.logs) el.logs.textContent = "";
    if (el.bar) el.bar.style.width = "4%";
    if (el.step) el.step.textContent = `${jobId} ...`;
    el.cancelBtn?.classList.remove("hidden");
  }

  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  state.activeCatalogEs = es;

  es.addEventListener("log", (ev) => {
    const d = JSON.parse(ev.data);
    for (const el of targets) {
      if (!el.logs) continue;
      el.logs.textContent += (d.message || "") + "\n";
      el.logs.scrollTop = el.logs.scrollHeight;
    }
  });
  es.addEventListener("status", (ev) => {
    const d = JSON.parse(ev.data);
    for (const el of targets) {
      if (el.step && d.message) el.step.textContent = d.message;
      if (el.bar && d.data?.progress_pct != null) {
        el.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
      }
    }
  });
  const finish = (ev) => {
    es.close();
    if (state.activeCatalogEs === es) state.activeCatalogEs = null;
    state.activeCatalogJobId = null;
    const d = JSON.parse(ev.data);
    const st = d.data?.status || d.kind || "done";
    for (const el of targets) {
      el.cancelBtn?.classList.add("hidden");
      if (el.step) el.step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
      if (el.bar && d.kind === "done") el.bar.style.width = "100%";
    }
    refreshCatalog(false);
    refreshOverview();
    if (typeof opts.onDone === "function") opts.onDone(d);
  };
  es.addEventListener("done", finish);
  es.addEventListener("error", (ev) => {
    if (ev.data) finish(ev);
  });
}

async function runColabPrepare() {
  const btn = $("btn-colab-prepare");
  if (btn) btn.disabled = true;
  try {
    const res = await apiJson("/api/colab/prepare", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const jobId = res?.job_id || res?.id;
    if (jobId) {
      watchCatalogJob(jobId, {
        showInModal: false,
        onDone: () => { if (btn) btn.disabled = false; },
      });
    } else {
      if (btn) btn.disabled = false;
      refreshCatalog(false);
    }
  } catch (err) {
    if (btn) btn.disabled = false;
    alert(err.message);
  }
}

async function deleteCatalogItem(node, id, source) {
  const deleteFiles = source === "cached";
  const msg = deleteFiles
    ? t("catalog.delete_files_confirm", "确定要删除该缓存模型及其磁盘权重文件吗？")
    : t("catalog.delete_confirm", "确定要从模型中心移除该自定义模型吗？");
  if (!confirm(msg)) return;
  const qs = `node=${encodeURIComponent(node)}&id=${encodeURIComponent(id)}&delete_files=${deleteFiles}`;
  await apiJson(`/api/catalog/item?${qs}`, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ node, id, delete_files: deleteFiles }),
  });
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

function renderAddModelExamples() {
  const wrap = $("add-model-examples");
  const repoInput = $("add-model-repo");
  if (!wrap) return;
  const node = $("add-model-node")?.value || "mac_local";
  const mod = $("add-model-modality")?.value || "image";
  const list = ADD_MODEL_EXAMPLES[node]?.[mod] || ADD_MODEL_EXAMPLES.mac_local.image;
  if (repoInput && list.length) repoInput.placeholder = `e.g. ${list[0]}`;
  wrap.innerHTML = list
    .map((ex) => `<button type="button" class="example-chip" data-example-repo="${escapeAttr(ex)}">${escapeHtml(ex)}</button>`)
    .join("");
}

function setAddModelNode(node) {
  const normalized = ["mac_local", "wsl_cuda", "colab"].includes(node) ? node : "mac_local";
  if ($("add-model-node")) $("add-model-node").value = normalized;
  $("add-model-node-grid")?.querySelectorAll(".add-node-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.addNode === normalized);
  });
  renderAddModelExamples();
}

function openAddModelModal() {
  const initialNode = ["mac_local", "wsl_cuda", "colab"].includes(state.catalogFilter) ? state.catalogFilter : "mac_local";
  setAddModelNode(initialNode);
  if ($("add-model-modality")) $("add-model-modality").value = "image";
  if ($("add-model-repo")) $("add-model-repo").value = "";
  if ($("add-model-name")) $("add-model-name").value = "";
  if ($("add-model-steps")) $("add-model-steps").value = "";
  if ($("add-model-guidance")) $("add-model-guidance").value = "";
  if ($("add-model-download")) $("add-model-download").checked = true;
  if ($("add-model-adv")) $("add-model-adv").open = false;
  $("add-model-feedback")?.classList.add("hidden");
  $("add-model-job-monitor")?.classList.add("hidden");
  renderAddModelExamples();
  $("add-model-modal")?.classList.remove("hidden");
  $("add-model-repo")?.focus();
}

function closeAddModelModal() {
  $("add-model-modal")?.classList.add("hidden");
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
      setTimeout(() => {
        if (!$("add-model-modal")?.classList.contains("hidden")) closeAddModelModal();
      }, 650);
    }
  } catch (err) {
    showAddModelFeedback(false, err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

/* --- Compute Nodes Manager & Guided Onboarding --- */
function canonicalNodeKind(raw) {
  const k = String(raw || "").toLowerCase();
  if (k === "local_mac" || k === "mac_local" || k === "local") return "local_mac";
  if (k === "colab_gate" || k === "colab-gate" || k === "colab") return "colab_gate";
  return "remote_ssh";
}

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

async function refreshNodes() {
  const grid = $("compute-nodes-grid");
  if (!grid) return;
  try {
    const data = await apiJson("/api/nodes");
    state.nodes = data.nodes || [];
    const hasColab = state.nodes.some((n) => canonicalNodeKind(n.kind) === "colab_gate");
    if (hasColab) await refreshColabWorkbench();
    renderComputeNodes();
    syncStudioNodeSelects();
    populateModelSelects();
  } catch (e) {
    grid.innerHTML = `<div class="surface empty-canvas"><div class="empty-title">${escapeHtml(t("nodes.empty", "暂未配置算力节点"))}</div><div class="empty-sub">${escapeHtml(e.message)}</div></div>`;
  }
}

function syncStudioNodeSelects() {
  const selectable = state.nodes.filter((n) => n.enabled !== false && canonicalNodeKind(n.kind) !== "colab_gate");
  if (!selectable.length) return;
  for (const id of ["img-node", "vid-node"]) {
    const sel = $(id);
    if (!sel) continue;
    const prev = sel.value;
    const existingVals = new Set(Array.from(sel.options).map((o) => o.value));
    for (const n of selectable) {
      if (!existingVals.has(n.id)) {
        const opt = document.createElement("option");
        opt.value = n.id;
        opt.textContent = n.label || n.id;
        sel.appendChild(opt);
      }
    }
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) sel.value = prev;
  }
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
  const cState = cw.state || node.status || (node.enabled ? "sleeping" : "disabled");
  const nodeOrder = Array.isArray(node.accelerator_order) && node.accelerator_order.length ? node.accelerator_order : null;
  const candidates = nodeOrder
    || (Array.isArray(cw.accelerator_candidates) && cw.accelerator_candidates.length ? cw.accelerator_candidates : ["G4", "H100", "A100"]);
  const fallbackSecs = node.fallback_timeout_secs ?? cw.fallback_timeout_secs ?? 60;
  const idleMin = node.idle_timeout_min ?? cw.idle_timeout_min ?? 10;
  const activeAcc = (cw.accelerator || "").toUpperCase();
  const chainHtml = candidates
    .map((acc) => {
      const isAct = activeAcc && activeAcc.includes(String(acc).toUpperCase());
      return `<span class="colab-gpu-chip${isAct ? " active" : ""}">${escapeHtml(acc)}</span>`;
    })
    .join(`<span class="colab-chain-arrow">→</span>`);

  const isSleeping = !node.enabled || ["sleeping", "asleep", "offline", "stopped", "disabled"].includes(cState);
  const canWake = node.enabled && !["ready", "waking"].includes(cState);

  const vlm = cw.vlm || {};
  const vlmState = vlm.state || vlm.status || (vlm.loaded ? "loaded" : vlm.sleeping ? "sleeping" : "stopped");
  const vlmModel = vlm.model || "colab-vlm";
  const workflows = extractColabWorkflows(cw);
  const workbenchUrl = node.base_url || "http://127.0.0.1:18788";

  const wfListHtml = workflows.length
    ? workflows
        .map((w) => {
          const name = typeof w === "string" ? w : (w.label || w.name || w.id || "workflow");
          const wfId = typeof w === "string" ? "" : (w.id && w.id !== name ? w.id : "");
          const desc = typeof w === "string" ? "" : (w.kind || w.task || w.description || "");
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
    <div class="node-foot-row" style="padding-top:2px">
      <span class="node-foot">${escapeHtml(workbenchUrl)}</span>
      <a class="link-btn" href="${escapeAttr(safeUrl(workbenchUrl, { allowExternal: true }))}" target="_blank" rel="noopener">${escapeHtml(t("colab.open_workbench", "打开工作台 ↗"))}</a>
    </div>
  </div>`;
}

function renderComputeNodes() {
  const grid = $("compute-nodes-grid");
  if (!grid) return;
  if (!state.nodes.length) {
    grid.innerHTML = `<div class="surface empty-canvas"><div class="empty-title">${escapeHtml(t("nodes.empty", "暂未配置算力节点"))}</div></div>`;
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
      const kindBadgeClass = kind === "local_mac" ? "pill-green" : kind === "remote_ssh" ? "pill-amber" : "pill";
      const kindLabel = t(`nodes.kind.${kind}`, kind);
      const kicker = kind === "local_mac" ? "LOCAL · APPLE SILICON" : kind === "remote_ssh" ? "REMOTE SSH · CUDA" : "ELASTIC CLOUD · COLAB GATE";
      const statusStr = n.enabled === false ? "disabled" : (n.status || "online");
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
      const defaultModels = [n.default_image_model, n.default_video_model].filter(Boolean).map((m) => m.split("/").pop()).join(" · ");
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
              <span class="pill ${kindBadgeClass}">${escapeHtml(kindLabel)}</span>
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
            <span class="node-meta-v">${escapeHtml(cacheParts.join(" · ") || "-")}</span>
          </div>
          ${defaultModels ? `<div class="node-meta-item wide"><span class="node-meta-k">${escapeHtml(t("nodes.field.defaults", "默认模型"))}</span><span class="node-meta-v">${escapeHtml(defaultModels)}</span></div>` : ""}
          ${n.detail ? `<div class="node-meta-item wide"><span class="node-meta-v" style="color:var(--text-secondary);font-weight:400">${escapeHtml(n.detail)}</span></div>` : ""}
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
  if (!confirm(t("nodes.delete_confirm", "确定要删除算力节点吗？此操作将从配置中移除该节点。"))) return;
  await apiJson(`/api/nodes/${encodeURIComponent(nodeId)}`, { method: "DELETE" });
  delete state.nodeProbes[nodeId];
  await refreshNodes();
  refreshOverview();
}

function setNodeModalKind(kind) {
  state.nodeModal.kind = kind;
  $("node-type-grid").querySelectorAll(".node-type-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.nodeKind === kind);
  });
  const isRemote = kind === "remote_ssh";
  const isColab = kind === "colab_gate";
  $("node-field-ssh").classList.toggle("hidden", !isRemote);
  $("node-field-url").classList.toggle("hidden", isRemote);
  $("node-colab-config")?.classList.toggle("hidden", !isColab);
  $("node-field-idle-ttl")?.classList.toggle("hidden", isColab);
  $("node-field-cache-dir").classList.toggle("hidden", isColab);
  $("node-field-cache-max").classList.toggle("hidden", isColab);
  if (isColab) syncColabPriorityCustomVisibility();
  if (state.nodeModal.mode === "create") {
    if (isColab && !$("node-base-url").value.trim()) {
      $("node-base-url").value = "http://127.0.0.1:18788";
    }
    if (isRemote && !$("node-cache-dir").value.trim()) {
      $("node-cache-dir").value = "~/.cache/mira/models";
    }
    if (isRemote && !$("node-cache-max-gb").value.trim()) {
      $("node-cache-max-gb").value = "80";
    }
    syncDerivedNodeId();
  }
}

function setNodeWizardStep(step) {
  $("node-step-1").classList.toggle("hidden", step !== 1);
  $("node-step-2").classList.toggle("hidden", step !== 2);
  $("node-step-ind-1").classList.toggle("active", step === 1);
  $("node-step-ind-2").classList.toggle("active", step === 2);
  if (step === 2) $("node-label").focus();
}

function syncDerivedNodeId() {
  if (state.nodeModal.mode !== "create" || state.nodeModal.idTouched) return;
  const slug = slugifyNodeId($("node-label").value, state.nodeModal.kind);
  $("node-id").value = slug;
  $("node-id-preview").textContent = `id: ${slug}`;
}

function openNodeModal(existingNode = null) {
  const banner = $("node-probe-banner");
  banner.classList.add("hidden");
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
    const orderArr = Array.isArray(existingNode.accelerator_order) && existingNode.accelerator_order.length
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
  }
  $("node-modal").classList.remove("hidden");
}

function collectNodeDraft() {
  const kind = state.nodeModal.kind;
  const label = $("node-label").value.trim();
  const id = ($("node-id").value.trim() || slugifyNodeId(label, kind));
  const idleRaw = $("node-idle-ttl").value.trim();
  const cacheMaxRaw = $("node-cache-max-gb").value.trim();
  let acceleratorOrder = null;
  let fallbackTimeoutSecs = null;
  let idleTimeoutMin = null;
  if (kind === "colab_gate") {
    const presetVal = $("node-colab-priority-preset")?.value || "G4,H100,A100";
    const csv = presetVal === "custom" ? ($("node-colab-priority-custom")?.value || "") : presetVal;
    const parsed = parseColabOrderCsv(csv);
    acceleratorOrder = parsed.length ? parsed : ["G4", "H100", "A100"];
    const fbRaw = $("node-colab-fallback-timeout")?.value.trim();
    const idRaw = $("node-colab-idle-timeout")?.value.trim();
    const fbNum = fbRaw ? parseInt(fbRaw, 10) : 60;
    const idNum = idRaw ? parseInt(idRaw, 10) : 10;
    fallbackTimeoutSecs = Number.isFinite(fbNum) && fbNum > 0 ? fbNum : 60;
    idleTimeoutMin = Number.isFinite(idNum) && idNum > 0 ? idNum : 10;
  }
  const payload = {
    id,
    kind,
    label: label || id,
    enabled: $("node-enabled").checked,
    ssh_host: kind === "remote_ssh" ? ($("node-ssh-host").value.trim() || null) : null,
    base_url: kind !== "remote_ssh" ? ($("node-base-url").value.trim() || null) : null,
    idle_ttl: kind !== "colab_gate" && idleRaw !== "" ? parseInt(idleRaw, 10) : null,
    model_cache_dir: kind !== "colab_gate" ? ($("node-cache-dir").value.trim() || null) : null,
    model_cache_max_gb: kind !== "colab_gate" && cacheMaxRaw !== "" ? parseFloat(cacheMaxRaw) : null,
    hf_endpoint: $("node-hf-endpoint").value.trim() || null,
    default_image_model: $("node-default-img").value.trim() || null,
    default_video_model: $("node-default-vid").value.trim() || null,
    accelerator_order: acceleratorOrder,
    fallback_timeout_secs: fallbackTimeoutSecs,
    idle_timeout_min: idleTimeoutMin,
  };
  return payload;
}

function renderModalProbeBanner(res) {
  const banner = $("node-probe-banner");
  const ok = Boolean(res?.reachable);
  banner.className = `probe-banner ${ok ? "ok" : "fail"}`;
  const details = res?.details && typeof res.details === "object"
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
    $("node-modal").classList.add("hidden");
    await refreshNodes();
    refreshOverview();
  } catch (err) {
    renderModalProbeBanner({ reachable: false, summary: err.message });
  } finally {
    btn.disabled = false;
    btn.textContent = t("nodes.wizard.save", "保存节点");
  }
}

/* --- AI Prompt Optimizer (Image & Video Studios) --- */
async function enhancePrompt(modality) {
  const prefix = modality === "image" ? "img" : "vid";
  const promptEl = $(`${prefix}-prompt`);
  const negEl = $(`${prefix}-neg`);
  const modelEl = $(`${prefix}-model`);
  const chatSel = $(`${prefix}-enhance-model`);
  const btn = $(`btn-${prefix}-enhance`);
  const undoBtn = $(`btn-${prefix}-undo-enhance`);
  const metaEl = $(`${prefix}-enhance-meta`);

  const rawPrompt = promptEl.value.trim();
  if (!rawPrompt) {
    metaEl.textContent = t("enhance.need_prompt", "请先输入基础提示词再优化");
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
    promptEl.focus();
    return;
  }

  btn.disabled = true;
  btn.textContent = t("enhance.working", "优化中...");
  metaEl.classList.add("hidden");
  metaEl.classList.remove("is-error");

  try {
    const res = await apiJson("/api/prompts/enhance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: rawPrompt,
        modality,
        target_model: modelEl.value.trim(),
        chat_model: chatSel.value || null,
        has_reference_image: Boolean(modality === "image" ? state.imgRefDataUrl : state.vidRefDataUrl),
        language: state.locale,
      }),
    });

    const prevNeg = negEl.value;
    const negWasEmpty = !prevNeg.trim();
    state.enhanceUndo[modality] = {
      prompt: promptEl.value,
      neg: prevNeg,
      negFilled: Boolean(negWasEmpty && res.negative_prompt),
    };

    if (res.enhanced_prompt) promptEl.value = res.enhanced_prompt;
    if (negWasEmpty && res.negative_prompt) negEl.value = res.negative_prompt;

    undoBtn.classList.remove("hidden");
    const shortChat = (res.chat_model || "").split("/").pop();
    const sec = res.duration_ms != null ? `${(res.duration_ms / 1000).toFixed(1)}s` : "";
    metaEl.textContent = [shortChat, sec].filter(Boolean).join(" · ");
    metaEl.classList.toggle("hidden", !metaEl.textContent);
  } catch (err) {
    metaEl.textContent = err.message;
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
  } finally {
    btn.disabled = false;
    btn.textContent = t("enhance.btn", "✨ 优化提示词");
  }
}

function undoEnhancePrompt(modality) {
  const prefix = modality === "image" ? "img" : "vid";
  const saved = state.enhanceUndo[modality];
  if (!saved) return;
  $(`${prefix}-prompt`).value = saved.prompt;
  if (saved.negFilled) $(`${prefix}-neg`).value = saved.neg;
  state.enhanceUndo[modality] = null;
  $(`btn-${prefix}-undo-enhance`).classList.add("hidden");
  const metaEl = $(`${prefix}-enhance-meta`);
  metaEl.textContent = "";
  metaEl.classList.add("hidden");
}

async function refreshVoices() {
  try {
    const data = await apiJson("/api/voices");
    state.voices = data.voices || [];
    $("tts-voice").innerHTML = state.voices
      .map((v) => {
        const hasTag = v.name.toLowerCase().includes(`(${v.mode.toLowerCase()})`) || (v.mode === "custom" && v.name.toLowerCase().includes("customvoice"));
        const label = hasTag ? v.name : `${v.name} (${v.mode})`;
        return `<option value="${escapeAttr(v.id)}">${escapeHtml(label)}</option>`;
      })
      .join("");
  } catch (e) {
    console.error(e);
  }
}

async function refreshWorkflows() {
  try {
    const data = await apiJson("/api/workflows");
    const list = data.workflows || [];
    $("workflows-tbody").innerHTML = list.length
      ? list
          .map(
            (w) => `<tr>
            <td class="mono-input">${escapeHtml(w.job_id)}</td>
            <td>${escapeHtml(w.name)}</td>
            <td>${pill(w.status)}</td>
            <td>${w.duration_ms ? `${(w.duration_ms / 1000).toFixed(1)}s` : "-"}</td>
            <td><button class="link-btn" data-wf-load="${escapeAttr(w.id)}">载入</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="empty-sub" style="text-align:center;padding:20px">暂无历史工作流</td></tr>`;
    window.__miraWorkflows = list;
  } catch (e) {
    console.error(e);
  }
}

async function streamCompletion(model, messages, targetEl, metricsEl) {
  const t0 = performance.now();
  let ttft = null;
  let content = "";
  let tokens = 0;
  let usageTokens = null;

  const resp = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      model,
      messages,
      stream: true,
      temperature: parseFloat($("chat-temp").value || "0.7"),
      max_tokens: parseInt($("chat-max-tokens").value || "1024", 10),
      reasoning_effort: $("chat-reasoning").value,
    }),
  });
  if (!resp.ok) {
    targetEl.textContent = `Error (${resp.status}): ${await resp.text()}`;
    return "";
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const raw of lines) {
      const line = raw.trim();
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") continue;
      try {
        const chunk = JSON.parse(payload);
        if (chunk.usage?.completion_tokens) usageTokens = chunk.usage.completion_tokens;
        const delta = chunk.choices?.[0]?.delta;
        const piece = delta?.content || delta?.reasoning_content || "";
        if (piece) {
          if (ttft === null) ttft = Math.round(performance.now() - t0);
          content += piece;
          tokens += 1;
          targetEl.textContent = content;
        }
      } catch {}
    }
    const elapsedSec = Math.max(0.05, (performance.now() - t0) / 1000);
    const decodeSec = Math.max(0.05, elapsedSec - (ttft || 0) / 1000);
    const shown = usageTokens || tokens;
    metricsEl.textContent = `TTFT ${ttft ?? "-"} ms · ${(shown / decodeSec).toFixed(1)} tok/s · ${shown} tok`;
  }
  refreshOverview();
  return content;
}

async function handleChatSubmit(e) {
  e.preventDefault();
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text && !state.attachedImageDataUrl) return;
  const modelA = $("chat-model-a").value;
  const modelB = $("chat-model-b").value;
  if (!modelA) return;

  const feed = $("chat-feed");
  if (feed.querySelector(".empty-canvas")) feed.innerHTML = "";

  const userContent = state.attachedImageDataUrl
    ? [{ type: "text", text: text || "Describe this image." }, { type: "image_url", image_url: { url: state.attachedImageDataUrl } }]
    : text;

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.innerHTML = `<div class="msg-body"></div>`;
  userDiv.querySelector(".msg-body").textContent = text || "[已附图片]";
  feed.appendChild(userDiv);

  const messages = [];
  const sys = $("chat-system").value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of state.chatHistory.slice(-10)) messages.push(h);
  messages.push({ role: "user", content: userContent });

  input.value = "";
  clearAttachedImage();
  $("btn-chat-send").disabled = true;

  try {
    if (modelB && modelB !== modelA) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      wrap.innerHTML = `
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelA.split("/").pop())}</strong><span class="m-a">...</span></div><div class="msg-body b-a"></div></div>
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelB.split("/").pop())}</strong><span class="m-b">...</span></div><div class="msg-body b-b"></div></div>`;
      feed.appendChild(wrap);
      feed.scrollTop = feed.scrollHeight;
      const ansA = await streamCompletion(modelA, messages, wrap.querySelector(".b-a"), wrap.querySelector(".m-a"));
      await streamCompletion(modelB, messages, wrap.querySelector(".b-b"), wrap.querySelector(".m-b"));
      state.chatHistory.push({ role: "user", content: userContent }, { role: "assistant", content: ansA });
    } else {
      const box = document.createElement("div");
      box.className = "msg";
      box.innerHTML = `<div class="msg-head"><strong>${escapeHtml(modelA.split("/").pop())}</strong><span class="m-a">...</span></div><div class="msg-body"></div>`;
      feed.appendChild(box);
      feed.scrollTop = feed.scrollHeight;
      const ans = await streamCompletion(modelA, messages, box.querySelector(".msg-body"), box.querySelector(".m-a"));
      state.chatHistory.push({ role: "user", content: userContent }, { role: "assistant", content: ans });
    }
  } finally {
    $("btn-chat-send").disabled = false;
    feed.scrollTop = feed.scrollHeight;
  }
}

function clearAttachedImage() {
  state.attachedImageDataUrl = null;
  $("chat-image-file").value = "";
  $("chat-image-preview").classList.add("hidden");
  $("chat-image-preview").innerHTML = "";
}

function renderImageRefs() {
  const p = $("img-ref-preview");
  state.imgRefDataUrl = state.imgRefs[0]?.dataUrl || null;
  if (!state.imgRefs.length) {
    p.classList.add("hidden");
    p.innerHTML = "";
    return;
  }
  p.classList.remove("hidden");
  p.innerHTML =
    state.imgRefs
      .map(
        (r, i) =>
          `<div style="display:inline-flex;align-items:center;gap:6px;margin-right:10px"><img src="${r.dataUrl}" /><span class="pill pill-amber">&lt;Picture ${i + 1}&gt;</span><span>${escapeHtml(r.name)}</span><button type="button" class="link-btn" data-rm-img-ref="${i}">×</button></div>`
      )
      .join("") +
    (state.imgRefs.length > 1 ? `<button type="button" class="link-btn" id="btn-rm-img-ref-all">清空</button>` : "");
  p.querySelectorAll("button[data-rm-img-ref]").forEach((btn) => {
    btn.onclick = () => {
      state.imgRefs.splice(Number(btn.dataset.rmImgRef), 1);
      renderImageRefs();
    };
  });
  const clrAll = $("btn-rm-img-ref-all");
  if (clrAll) clrAll.onclick = () => clearStudioRef("image");
}

function renderVideoRefs() {
  const p = $("vid-ref-preview");
  state.vidRefDataUrl = state.vidRefs[0]?.dataUrl || null;
  if (!state.vidRefs.length) {
    p.classList.add("hidden");
    p.innerHTML = "";
    return;
  }
  p.classList.remove("hidden");
  p.innerHTML =
    state.vidRefs
      .map(
        (r, i) =>
          `<div style="display:inline-flex;align-items:center;gap:6px;margin-right:10px"><img src="${r.dataUrl}" /><span class="pill pill-amber">${state.vidRefs.length > 1 ? `&lt;Picture ${i + 1}&gt;` : "首帧 / 参考图"}</span><span>${escapeHtml(r.name)}</span><button type="button" class="link-btn" data-rm-vid-ref="${i}">×</button></div>`
      )
      .join("") +
    (state.vidRefs.length > 1 ? `<button type="button" class="link-btn" id="btn-rm-vid-ref-all">清空</button>` : "");
  p.querySelectorAll("button[data-rm-vid-ref]").forEach((btn) => {
    btn.onclick = () => {
      state.vidRefs.splice(Number(btn.dataset.rmVidRef), 1);
      renderVideoRefs();
    };
  });
  const clrAll = $("btn-rm-vid-ref-all");
  if (clrAll) clrAll.onclick = () => clearStudioRef("video");
}

function setVideoRefFrame(dataUrl, label) {
  state.vidRefs = [{ name: label, dataUrl }];
  renderVideoRefs();
}

async function continueFromVideoLastFrame(jobId) {
  const it = state.galleryById[jobId];
  if (!it?.media_url) return;
  try {
    const vid = document.createElement("video");
    vid.crossOrigin = "anonymous";
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = "auto";
    vid.src = it.media_url;
    await new Promise((resolve, reject) => {
      vid.onloadedmetadata = resolve;
      vid.onerror = () => reject(new Error("无法加载视频以提取尾帧"));
    });
    const targetTime = Math.max(0, (vid.duration || 0.2) - 0.08);
    await new Promise((resolve, reject) => {
      vid.onseeked = resolve;
      vid.onerror = () => reject(new Error("视频定位尾帧失败"));
      vid.currentTime = targetTime;
    });
    const canvas = document.createElement("canvas");
    canvas.width = vid.videoWidth || 832;
    canvas.height = vid.videoHeight || 480;
    canvas.getContext("2d").drawImage(vid, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/png");
    switchView("video");
    setVideoRefFrame(dataUrl, `尾帧续拍 (I2V) · ${jobId}`);
    $("vid-prompt").focus();
  } catch (err) {
    alert(err.message || "提取尾帧失败");
  }
}

function clearStudioRef(kind) {
  if (kind === "image") {
    state.imgRefDataUrl = null;
    state.imgRefs = [];
    $("img-ref-file").value = "";
    $("img-ref-preview").classList.add("hidden");
    $("img-ref-preview").innerHTML = "";
  } else {
    state.vidRefDataUrl = null;
    state.vidRefs = [];
    $("vid-ref-file").value = "";
    $("vid-ref-preview").classList.add("hidden");
    $("vid-ref-preview").innerHTML = "";
  }
}

function watchJob(jobId, els, onDone) {
  els.monitor.classList.remove("hidden");
  els.logs.textContent = "";
  els.bar.style.width = "3%";
  els.step.textContent = `任务 ${jobId} 运行中...`;
  els.cancelBtn?.classList.remove("hidden");

  const es = new EventSource(`/api/jobs/${jobId}/events`);
  es.addEventListener("log", (ev) => {
    const d = JSON.parse(ev.data);
    els.logs.textContent += d.message + "\n";
    els.logs.scrollTop = els.logs.scrollHeight;
  });
  es.addEventListener("status", (ev) => {
    const d = JSON.parse(ev.data);
    els.step.textContent = d.message;
    if (d.data?.progress_pct != null) els.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
  });
  es.addEventListener("telemetry", (ev) => {
    const d = JSON.parse(ev.data);
    if (d.data && els.gpu) {
      els.gpu.textContent = `VRAM ${Math.round(d.data.vram_used_mb)}/${Math.round(d.data.vram_total_mb)} MiB · ${Math.round(d.data.temp_c)}°C · ${d.data.power_w.toFixed(0)}W`;
    }
  });
  const finish = (ev) => {
    es.close();
    els.cancelBtn?.classList.add("hidden");
    const d = JSON.parse(ev.data);
    els.step.textContent = `${t(`status.${d.data?.status || d.kind}`, d.data?.status || d.kind)} · ${d.message}`;
    if (d.kind === "done") els.bar.style.width = "100%";
    refreshOverview();
    onDone(d);
  };
  es.addEventListener("done", finish);
  es.addEventListener("error", (ev) => { if (ev.data) finish(ev); });
}

async function runImageGen() {
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const [w, h] = state.imgSize.split("x").map(Number);
  $("btn-img-gen").disabled = true;
  try {
    const res = await apiJson("/api/images/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        node: $("img-node").value,
        model: $("img-model").value.trim(),
        width: w,
        height: h,
        steps: parseInt($("img-steps").value, 10),
        guidance: parseFloat($("img-guidance").value),
        seed: parseInt($("img-seed").value, 10),
        lora: $("img-lora").value.trim() || null,
        lora_scale: parseFloat($("img-lora-scale").value),
        negative_prompt: $("img-neg").value.trim() || null,
        input_image_base64: state.imgRefs[0]?.dataUrl || state.imgRefDataUrl || null,
        input_images_base64: state.imgRefs.map((r) => r.dataUrl),
        strength: parseFloat($("img-strength").value || "0.65"),
        encoder: $("img-encoder")?.value || "auto",
      }),
    });
    state.activeJobs.image = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("img-monitor"), step: $("img-step-text"), gpu: $("img-gpu-live"), bar: $("img-progress-bar"), logs: $("img-logs"), cancelBtn: $("btn-img-cancel") },
      (d) => {
        $("btn-img-gen").disabled = false;
        refreshGallery("image");
        void d;
      }
    );
  } catch (err) {
    $("btn-img-gen").disabled = false;
    alert(err.message);
  }
}

async function runVideoGen() {
  const prompt = $("vid-prompt").value.trim();
  if (!prompt) return;
  const [w, h] = state.vidSize.split("x").map(Number);
  $("btn-vid-gen").disabled = true;
  try {
    const res = await apiJson("/api/videos/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        node: $("vid-node").value,
        model: $("vid-model").value.trim(),
        width: w,
        height: h,
        num_frames: parseInt($("vid-frames").value, 10),
        fps: parseInt($("vid-fps").value, 10),
        steps: parseInt($("vid-steps").value, 10),
        guidance: parseFloat($("vid-guidance").value),
        seed: parseInt($("vid-seed").value, 10),
        lora: $("vid-lora").value.trim() || null,
        negative_prompt: $("vid-neg").value.trim() || null,
        input_image_base64: state.vidRefs[0]?.dataUrl || state.vidRefDataUrl || null,
        input_images_base64: state.vidRefs.map((r) => r.dataUrl),
        encoder: $("vid-encoder")?.value || "auto",
      }),
    });
    state.activeJobs.video = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("vid-monitor"), step: $("vid-step-text"), gpu: $("vid-gpu-live"), bar: $("vid-progress-bar"), logs: $("vid-logs"), cancelBtn: $("btn-vid-cancel") },
      (d) => {
        $("btn-vid-gen").disabled = false;
        refreshGallery("video");
        void d;
      }
    );
  } catch (err) {
    $("btn-vid-gen").disabled = false;
    alert(err.message);
  }
}

/* --- Music Studio AI Songwriter, Style Chips & Random Inspiration --- */
const MUSIC_CHIP_META = {
  genre: {
    indie_folk: { zh: "独立民谣", en: "Indie Folk", tag: "Warm acoustic indie folk, fingerpicked acoustic guitar, soft upright piano" },
    city_pop: { zh: "City Pop", en: "City Pop", tag: "Retro 80s Japanese City Pop, glossy Rhodes electric piano, funky slap bass, breezy groove" },
    guofeng: { zh: "国风抒情", en: "Guofeng Ballad", tag: "Cinematic Chinese Guofeng ballad, expressive guzheng, bamboo dizi flute, lush orchestral strings" },
    lofi: { zh: "Lo-Fi", en: "Lo-Fi", tag: "Chill Lo-Fi hip-hop beats, warm dusty vinyl texture, mellow jazz Rhodes chords" },
    cinematic: { zh: "影视配乐", en: "Cinematic Score", tag: "Sweeping orchestral cinematic soundtrack, soaring strings, warm brass swell, resonant percussion" },
    electronic: { zh: "电子氛围", en: "Ambient Synth", tag: "Dreamy ambient synthwave, shimmering arpeggios, wide atmospheric pads, crisp electronic pulse" },
  },
  vocal: {
    female: { zh: "温柔女声", en: "Soft Female Vocal", tag: "intimate gentle female vocal" },
    male: { zh: "磁性男声", en: "Warm Male Vocal", tag: "warm husky baritone male vocal" },
    cantonese: { zh: "粤语人声", en: "Cantonese Vocal", tag: "expressive Cantonese vocal, classic Hong Kong pop timbre" },
    instrumental: { zh: "纯音乐", en: "Instrumental", tag: "pure instrumental arrangement, no vocals" },
  },
  tempo: {
    slow: { zh: "慢板", en: "Slow", tag: "slow tender ballad tempo, 72 BPM" },
    medium: { zh: "中板", en: "Medium", tag: "relaxed mid-tempo groove, 96 BPM" },
    upbeat: { zh: "轻快", en: "Upbeat", tag: "upbeat bright energetic tempo, 122 BPM" },
  },
};

const MUSIC_INSPIRATIONS = [
  {
    titleZh: "夏夜雨后单车民谣",
    titleEn: "Summer Rain Indie Folk",
    idea: "夏夜雨后骑着单车穿过橘色路灯回家的温柔心情",
    genre: "indie_folk",
    vocal: "female",
    tempo: "medium",
    instrumental: false,
    duration: 60,
    prompt: "Warm acoustic indie folk, 94 BPM, fingerpicked acoustic guitar, soft upright piano, subtle brush drums, intimate Mandarin female vocal, nostalgic summer evening warmth",
    lyrics: `[Intro]
(轻柔木吉他分解和弦与夏夜微风)

[Verse]
阵雨刚刚停在街角便利店门口
积水倒映着橘黄路灯轻轻颤抖
单车链条转动着未说完的温柔
晚风把湿漉漉的发梢吹向身后

[Chorus]
踩着星光慢慢往回家的路走
所有疲惫都融化在夏夜的微风
如果时间能停在这首歌的节奏
就让今晚的月色陪我多停留一分钟

[Bridge]
远处高架桥的车灯连成一条银河
耳边回响着那句轻轻的晚安承诺

[Outro]
(吉他渐弱，轻声哼唱收尾)`,
  },
  {
    titleZh: "霓虹海滨 City Pop",
    titleEn: "Neon Coastline City Pop",
    idea: "傍晚沿着海滨公路开车兜风，粉色晚霞与霓虹闪烁的复古浪漫",
    genre: "city_pop",
    vocal: "female",
    tempo: "upbeat",
    instrumental: false,
    duration: 60,
    prompt: "Retro 80s Japanese City Pop, 118 BPM, glossy Rhodes electric piano, funky slap bass, crisp snare groove, shimmering synth brass, breezy Mandarin female vocal",
    lyrics: `[Intro]
(复古合成器铜管与轻快贝斯律动切入)

[Verse]
晚霞把海平面染成微醺的粉红
摇下车窗听见海浪拍打着节奏
收音机正播放八十年代的旧梦
后视镜里的城市亮起霓虹闪烁

[Chorus]
沿着海岸线一直开到夜色尽头
把烦恼丢进咸咸海风里随波漂流
心跳跟着复古鼓点自由地舞动
这一刻你就是夏夜最亮的霓虹

[Bridge]
挡风玻璃映出漫天流动的星河
副驾驶的笑声让夜色不再寂寞

[Outro]
(电钢琴solo与贝斯律动缓缓淡出)`,
  },
  {
    titleZh: "江南烟雨国风抒情",
    titleEn: "Misty Jiangnan Guofeng",
    idea: "烟雨朦胧的江南古镇，石板桥边一袭青衫遥望故人的思念",
    genre: "guofeng",
    vocal: "male",
    tempo: "slow",
    instrumental: false,
    duration: 60,
    prompt: "Cinematic Chinese Guofeng ballad, 74 BPM, expressive guzheng plucks, melancholic bamboo dizi flute, sweeping strings, warm husky Mandarin male vocal, poetic atmosphere",
    lyrics: `[Intro]
(古筝流水泛音，竹笛悠远吹响)

[Verse]
细雨打湿青石板与画舫船篷
远山如墨晕开在江南的朦胧
折一枝柳色寄给渡口的秋风
灯火阑珊处谁曾与我共茶浓

[Chorus]
烟雨落满桥头，旧梦何处重逢
一曲离愁随流水淌过岁月匆匆
哪怕山海相隔，心事仍与你相通
待来年春风再起，仍记初见惊鸿

[Bridge]
檐下风铃轻响，翻开泛黄的诗行
墨迹未干处，仍是那年星河滚烫

[Outro]
(竹笛与弦乐渐远，余韵悠长)`,
  },
  {
    titleZh: "午夜港风粤语情歌",
    titleEn: "Midnight Hong Kong Cantonese Ballad",
    idea: "凌晨维港渡轮与叮叮车灯影中，克制而深情的粤语思念",
    genre: "indie_folk",
    vocal: "cantonese",
    tempo: "slow",
    instrumental: false,
    duration: 60,
    prompt: "Classic Hong Kong Cantonese pop ballad, 76 BPM, warm grand piano, lush acoustic strings, soft electric guitar fills, expressive emotional Cantonese vocal",
    lyrics: `[Intro]
(清澈钢琴独奏与温暖弦乐铺垫)

[Verse]
夜色轻轻落喺维港嘅微风里
街灯拉长我独自归家嘅背影
叮叮车声穿过霓虹闪烁嘅城
脑海依然记得你温柔嘅笑声

[Chorus]
纵使岁月匆匆流走唔肯暂停
仍想为你留住这一刻最真心情
夜深人静听见海浪轻声回应
你系我生命里最温柔嘅风景

[Bridge]
如果某天街角再次与你擦肩
愿这一句保重仍能温暖彼此心田

[Outro]
(钢琴轻缓收束，人声低吟渐隐)`,
  },
  {
    titleZh: "Midnight Rain Lo-Fi (EN)",
    titleEn: "Midnight Rain Lo-Fi (EN)",
    idea: "Late-night study session by a rain-streaked window with warm tea and quiet hope",
    genre: "lofi",
    vocal: "female",
    tempo: "medium",
    instrumental: false,
    duration: 60,
    prompt: "Chill Lo-Fi indie pop, 88 BPM, warm vinyl crackle, mellow Rhodes chords, soft muted bass, airy intimate English female vocal, cozy midnight rain atmosphere",
    lyrics: `[Intro]
(Soft rain drops and warm vinyl Rhodes chords)

[Verse]
Raindrops trace a silver line across the glass
Streetlights blur in amber while the hours pass
Steam curls slowly upward from a porcelain cup
Quiet little melodies to lift my spirit up

[Chorus]
Hold on to the midnight glow, breathe it in slow
Every scattered thought can find a gentle flow
Underneath the falling rain we are safe and warm
Finding little pockets of peace inside the storm

[Bridge]
Pages turn in rhythm with the distant train
Tomorrow waits in sunlight past the windowpane

[Outro]
(Mellow Rhodes chords fade with gentle rain)`,
  },
  {
    titleZh: "Starlight Horizon Synthwave (EN)",
    titleEn: "Starlight Horizon Synthwave (EN)",
    idea: "Cruising beneath a starry desert sky toward a glowing golden sunrise",
    genre: "electronic",
    vocal: "male",
    tempo: "upbeat",
    instrumental: false,
    duration: 60,
    prompt: "Dreamy melodic synthwave, 118 BPM, shimmering analog arpeggios, wide atmospheric pads, crisp retro drums, soaring warm English male vocal, cinematic horizon feel",
    lyrics: `[Intro]
(Shimmering analog synth arpeggios rising over wide pads)

[Verse]
Headlights cutting through the silver desert night
Countless constellations burning clear and bright
Every mile behind us turns to fading dust
Chasing down a skyline built on hope and trust

[Chorus]
We are racing toward the starlight horizon
Feel the midnight pulse begin to rise again
Hands up to the wind beneath the open sky
Watch the golden morning wake and come alive

[Bridge]
Static clears away and every shadow breaks
A brand new song is waiting as the sunrise wakes

[Outro]
(Soaring synth lead and warm pads fading into dawn)`,
  },
];

function setMusicDuration(dur) {
  const allowed = [15, 30, 60, 120];
  let best = 30;
  let minDiff = Infinity;
  const target = Number(dur) || 30;
  for (const d of allowed) {
    const diff = Math.abs(d - target);
    if (diff < minDiff) {
      minDiff = diff;
      best = d;
    }
  }
  state.musicDur = best;
  $("music-dur-group")?.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.dur, 10) === best);
  });
}

function syncMusicChipUi() {
  for (const group of ["genre", "vocal", "tempo"]) {
    const row = $(`music-${group}-chips`);
    if (!row) continue;
    row.querySelectorAll(".style-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === state.musicChips[group]);
    });
  }
}

function applyMusicChipsToPrompt() {
  const parts = [];
  if (state.musicChips.genre && MUSIC_CHIP_META.genre[state.musicChips.genre]) {
    parts.push(MUSIC_CHIP_META.genre[state.musicChips.genre].tag);
  }
  if (state.musicChips.tempo && MUSIC_CHIP_META.tempo[state.musicChips.tempo]) {
    parts.push(MUSIC_CHIP_META.tempo[state.musicChips.tempo].tag);
  }
  if (state.musicChips.vocal && MUSIC_CHIP_META.vocal[state.musicChips.vocal]) {
    parts.push(MUSIC_CHIP_META.vocal[state.musicChips.vocal].tag);
  }
  if (parts.length) {
    $("music-prompt").value = parts.join(", ");
  }
}

function saveMusicUndoSnapshot() {
  state.musicUndo = {
    prompt: $("music-prompt").value,
    lyrics: $("music-lyrics").value,
    instrumental: $("music-instrumental").checked,
    duration: state.musicDur,
    chips: { ...state.musicChips },
  };
}

function undoMusicCompose() {
  const saved = state.musicUndo;
  if (!saved) return;
  $("music-prompt").value = saved.prompt;
  $("music-lyrics").value = saved.lyrics;
  $("music-instrumental").checked = Boolean(saved.instrumental);
  setMusicDuration(saved.duration);
  state.musicChips = { ...(saved.chips || { genre: null, vocal: null, tempo: null }) };
  syncMusicChipUi();
  state.musicUndo = null;
  $("btn-music-undo")?.classList.add("hidden");
  const metaEl = $("music-ai-meta");
  if (metaEl) {
    metaEl.textContent = "";
    metaEl.classList.add("hidden");
    metaEl.classList.remove("is-error");
  }
}

async function generateMusicWithAi() {
  const btn = $("btn-music-ai");
  const undoBtn = $("btn-music-undo");
  const metaEl = $("music-ai-meta");
  const rawIdea = $("music-idea").value.trim();
  const chipGenre = state.musicChips.genre ? MUSIC_CHIP_META.genre[state.musicChips.genre] : null;
  const chipVocal = state.musicChips.vocal ? MUSIC_CHIP_META.vocal[state.musicChips.vocal] : null;
  const chipTempo = state.musicChips.tempo ? MUSIC_CHIP_META.tempo[state.musicChips.tempo] : null;
  const locKey = state.locale === "zh-CN" ? "zh" : "en";
  const fallbackIdea = [chipGenre?.[locKey], chipVocal?.[locKey], chipTempo?.[locKey]].filter(Boolean).join(" · ")
    || $("music-prompt").value.trim()
    || (state.locale === "zh-CN" ? "温柔治愈的独立民谣歌曲" : "Warm healing acoustic song");

  btn.disabled = true;
  btn.textContent = t("music.ai_working", "作曲写词中...");
  metaEl.classList.add("hidden");
  metaEl.classList.remove("is-error");

  try {
    const res = await apiJson("/api/prompts/music", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        idea: rawIdea || fallbackIdea,
        genre: chipGenre ? chipGenre[locKey] : null,
        mood: null,
        vocal: chipVocal ? chipVocal[locKey] : ($("music-instrumental").checked ? (state.locale === "zh-CN" ? "纯音乐" : "Instrumental") : null),
        tempo: chipTempo ? chipTempo[locKey] : null,
        language: state.locale,
        chat_model: null,
      }),
    });

    saveMusicUndoSnapshot();
    if (res.prompt) $("music-prompt").value = res.prompt;
    if (res.lyrics != null) $("music-lyrics").value = res.lyrics;
    if (typeof res.instrumental === "boolean") {
      $("music-instrumental").checked = res.instrumental;
      if (res.instrumental) {
        state.musicChips.vocal = "instrumental";
        syncMusicChipUi();
      } else if (state.musicChips.vocal === "instrumental") {
        state.musicChips.vocal = null;
        syncMusicChipUi();
      }
    }
    if (res.duration_sec) setMusicDuration(res.duration_sec);

    undoBtn.classList.remove("hidden");
    const shortChat = (res.chat_model || "").split("/").pop();
    const sec = res.duration_ms != null ? `${(res.duration_ms / 1000).toFixed(1)}s` : "";
    metaEl.textContent = [shortChat, sec].filter(Boolean).join(" · ");
    metaEl.classList.toggle("hidden", !metaEl.textContent);
  } catch (err) {
    metaEl.textContent = err.message;
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
  } finally {
    btn.disabled = false;
    btn.textContent = t("music.ai_compose", "✨ AI 作曲写词");
  }
}

function applyRandomMusicInspiration() {
  saveMusicUndoSnapshot();
  const tpl = MUSIC_INSPIRATIONS[state.musicInspireIdx % MUSIC_INSPIRATIONS.length];
  state.musicInspireIdx = (state.musicInspireIdx + 1) % MUSIC_INSPIRATIONS.length;

  state.musicChips = { genre: tpl.genre, vocal: tpl.vocal, tempo: tpl.tempo };
  syncMusicChipUi();
  $("music-idea").value = tpl.idea;
  $("music-prompt").value = tpl.prompt;
  $("music-lyrics").value = tpl.lyrics;
  $("music-instrumental").checked = Boolean(tpl.instrumental);
  setMusicDuration(tpl.duration);

  $("btn-music-undo")?.classList.remove("hidden");
  const metaEl = $("music-ai-meta");
  if (metaEl) {
    metaEl.textContent = `🎲 ${state.locale === "zh-CN" ? tpl.titleZh : tpl.titleEn}`;
    metaEl.classList.remove("hidden", "is-error");
  }
}

/* --- Version Pill, Auto-Update Check & About Mira Modal --- */
function formatVersionTag(ver) {
  const s = String(ver || "").trim();
  if (!s) return "v0.1.0-rc.1";
  return s.startsWith("v") ? s : `v${s}`;
}

function renderAboutModal() {
  const info = state.versionInfo || {};
  const tag = formatVersionTag(info.version);
  if ($("sidebar-version-text")) $("sidebar-version-text").textContent = tag;
  if ($("about-version-badge")) $("about-version-badge").textContent = tag;
  if ($("about-slogan")) {
    $("about-slogan").textContent = state.locale === "zh-CN"
      ? (info.slogan_zh || t("about.slogan", "用爱与 Gemini 打造"))
      : (info.slogan_en || t("about.slogan", "Crafted with ♥ and Gemini"));
  }
  if ($("about-license-badge")) {
    $("about-license-badge").textContent = info.license
      ? (state.locale === "zh-CN" ? `${info.license} 开源协议` : `${info.license} License`)
      : t("about.license", "MIT 开源协议");
  }
  if ($("about-repo-link") && info.repo) {
    $("about-repo-link").href = safeUrl(info.repo, { allowExternal: true });
  }
}

async function loadVersionInfo() {
  try {
    const data = await apiJson("/api/version");
    if (data && typeof data === "object") {
      state.versionInfo = { ...state.versionInfo, ...data };
    }
  } catch {
    // Keep built-in fallback version metadata
  }
  renderAboutModal();
}

function renderUpdateStatus(info, errMsg = null) {
  const statusEl = $("about-update-status");
  const notesEl = $("about-release-notes");
  const dotEl = $("sidebar-update-dot");
  if (!statusEl || !notesEl) return;

  statusEl.className = "about-update-msg";
  notesEl.classList.add("hidden");
  notesEl.textContent = "";

  if (errMsg) {
    statusEl.classList.add("is-err");
    statusEl.textContent = errMsg;
    return;
  }
  if (!info) {
    statusEl.textContent = "";
    return;
  }

  if (dotEl) dotEl.classList.toggle("hidden", !info.update_available);

  if (info.update_available) {
    statusEl.classList.add("is-update");
    const latestTag = formatVersionTag(info.latest);
    const safeRelease = safeUrl(info.release_url, { allowExternal: true });
    const linkHtml = safeRelease
      ? ` <a class="link-btn" href="${escapeAttr(safeRelease)}" target="_blank" rel="noopener">${escapeHtml(t("about.open_release", "查看 Release ↗"))}</a>`
      : "";
    statusEl.innerHTML = `${escapeHtml(t("about.update_available", "发现新版本"))}: <strong class="mono-input">${escapeHtml(latestTag)}</strong>${linkHtml}`;
    if (info.release_notes) {
      notesEl.textContent = String(info.release_notes).trim().slice(0, 600);
      notesEl.classList.remove("hidden");
    }
  } else if (info.status === "no_releases") {
    statusEl.classList.add("is-ok");
    statusEl.textContent = `✓ ${t("about.no_releases", "当前为最新开发版（尚未发布正式 Release）")}`;
  } else {
    statusEl.classList.add("is-ok");
    const curTag = formatVersionTag(info.current || state.versionInfo?.version);
    statusEl.textContent = `✓ ${t("about.up_to_date", "当前已是最新版本")} (${curTag})`;
  }
}

async function checkForUpdates(force = true) {
  const btn = $("btn-check-update");
  const statusEl = $("about-update-status");
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("about.checking", "正在检查更新...");
  }
  if (statusEl) {
    statusEl.className = "about-update-msg";
    statusEl.textContent = t("about.checking", "正在检查更新...");
  }
  try {
    const res = await apiJson(`/api/update/check${force ? "?force=true" : ""}`);
    state.updateInfo = res;
    renderUpdateStatus(res);
  } catch (err) {
    renderUpdateStatus(null, err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = t("about.check_update", "检查更新");
    }
  }
}

function openAboutModal() {
  renderAboutModal();
  if (state.updateInfo) {
    renderUpdateStatus(state.updateInfo);
  } else {
    renderUpdateStatus(null);
  }
  $("about-modal").classList.remove("hidden");
}

async function runMusicGen() {
  const prompt = $("music-prompt").value.trim();
  if (!prompt) return;
  $("btn-music-gen").disabled = true;
  try {
    const res = await apiJson("/api/music/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        model: state.musicModel,
        lyrics: $("music-lyrics").value,
        instrumental: $("music-instrumental").checked,
        duration_sec: state.musicDur,
        steps: 30,
      }),
    });
    state.activeJobs.music = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("music-monitor"), step: $("music-step-text"), gpu: null, bar: $("music-progress-bar"), logs: $("music-logs"), cancelBtn: $("btn-music-cancel") },
      (d) => {
        $("btn-music-gen").disabled = false;
        refreshGallery("music");
        void d;
      }
    );
  } catch (err) {
    $("btn-music-gen").disabled = false;
    alert(err.message);
  }
}

async function runTts() {
  const input = $("tts-text").value.trim();
  if (!input) return;
  $("btn-tts-run").disabled = true;
  $("tts-status").textContent = "合成中...";
  try {
    const res = await apiJson("/api/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input,
        voice: $("tts-voice").value,
        language: $("tts-lang").value,
        temperature: parseFloat($("tts-temp").value),
        seed: parseInt($("tts-seed").value, 10),
        loudnorm: $("tts-loudnorm").checked,
        verify_asr: $("tts-verify-asr").checked,
        max_retries: parseInt($("tts-retries").value, 10),
      }),
    });
    $("tts-result").classList.remove("hidden");
    const safeAudio = safeUrl(res.artifact_url);
    $("tts-audio").src = safeAudio;
    $("tts-meta").innerHTML = `<span>${escapeHtml(res.duration_sec)}s · RTF ${escapeHtml(res.rtf)}</span><a class="link-btn" href="${escapeAttr(safeAudio)}" download>下载 WAV</a>`;
    const diffBox = $("tts-diff-box");
    if (res.verification) {
      diffBox.classList.remove("hidden");
      const v = res.verification;
      const simPct = Number(v.similarity || 0) * 100;
      const badge = `<span class="pill ${v.passed ? "pill-green" : "pill-amber"}">复听 ${escapeHtml(simPct.toFixed(1))}% (${escapeHtml(v.attempts)}x)</span>`;
      const allowedOps = new Set(["equal", "delete", "insert", "replace"]);
      const spans = (v.diff || [])
        .map((s) => `<span class="diff-${allowedOps.has(s.op) ? s.op : "equal"}">${escapeHtml(s.text)}</span>`)
        .join("");
      diffBox.innerHTML = `<div class="node-foot-row"><span>ASR 核字对比</span>${badge}</div><div style="margin-top:6px">${spans}</div>`;
    } else {
      diffBox.classList.add("hidden");
    }
    $("tts-status").textContent = "";
    refreshOverview();
  } catch (err) {
    $("tts-status").textContent = err.message;
  } finally {
    $("btn-tts-run").disabled = false;
  }
}

async function runAsr() {
  const file = $("asr-file").files?.[0];
  if (!file) return;
  $("btn-asr-run").disabled = true;
  $("asr-status").textContent = "转写中...";
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("language", $("asr-lang").value);
    const res = await apiJson("/api/voice/transcribe", { method: "POST", body: fd });
    $("asr-output").value = res.text || "";
    state.lastSrt = res.srt || "";
    $("asr-status").textContent = `${res.duration_sec}s · RTF ${res.rtf}`;
    refreshOverview();
  } catch (err) {
    $("asr-status").textContent = err.message;
  } finally {
    $("btn-asr-run").disabled = false;
  }
}

async function refreshWslCache(prune = false) {
  $("wsl-cache-summary").textContent = prune ? "正在清理 WSL 缓存..." : "正在读取 WSL 缓存...";
  try {
    const res = await apiJson(prune ? "/api/wsl/cache" : "/api/wsl/cache?prune=false", { method: prune ? "POST" : "GET" });
    const pct = res.max_gb > 0 ? Math.min(100, (res.total_gb / res.max_gb) * 100) : 0;
    $("wsl-cache-track").classList.remove("hidden");
    $("wsl-cache-bar").style.width = `${pct.toFixed(1)}%`;
    $("wsl-cache-summary").textContent = `已用 ${res.total_gb} / ${res.max_gb} GB（共 ${res.entries.length} 个模型）`;
    $("wsl-cache-list").innerHTML = res.entries.length
      ? res.entries.map((e) => `<div class="cache-row"><span>${escapeHtml(e.name.replace("models--", "").replace(/--/g, "/"))}</span><strong>${(e.size_mb / 1024).toFixed(2)} GB</strong></div>`).join("")
      : `<div class="empty-sub">缓存为空</div>`;
  } catch (err) {
    $("wsl-cache-summary").textContent = err.message;
  }
}

async function runCustomWorkflow() {
  const script = $("wf-script").value;
  const name = $("wf-name").value.trim() || "workflow.py";
  if (!script.trim()) return;
  $("btn-wf-run").disabled = true;
  $("wf-status").textContent = "提交中...";
  const logEl = $("wf-logs");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  try {
    const res = await apiJson("/api/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, script, modality: "workflow" }),
    });
    $("wf-status").textContent = `运行中 ${res.job_id}`;
    const es = new EventSource(`/api/jobs/${res.job_id}/events`);
    es.addEventListener("log", (ev) => {
      const d = JSON.parse(ev.data);
      logEl.textContent += d.message + "\n";
      logEl.scrollTop = logEl.scrollHeight;
    });
    const done = (ev) => {
      es.close();
      $("btn-wf-run").disabled = false;
      const d = JSON.parse(ev.data);
      $("wf-status").textContent = t(`status.${d.data?.status || d.kind}`, d.kind);
      refreshWorkflows();
      refreshOverview();
    };
    es.addEventListener("done", done);
    es.addEventListener("error", (ev) => { if (ev.data) done(ev); });
  } catch (err) {
    $("btn-wf-run").disabled = false;
    $("wf-status").textContent = err.message;
  }
}

function connectTelemetrySse() {
  const es = new EventSource("/api/telemetry/stream");
  es.addEventListener("telemetry", (ev) => {
    $("sse-text").textContent = t("status.live", "实时连接");
    try { renderTelemetry(JSON.parse(ev.data)); } catch {}
  });
  es.onerror = () => { $("sse-text").textContent = t("status.reconnecting", "重连中..."); };
}

function escapeHtml(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function escapeAttr(s) { return escapeHtml(s).replace(/'/g, "&#39;"); }
function safeUrl(raw, { allowExternal = false } = {}) {
  const s = String(raw ?? "").trim();
  if (!s) return "";
  if (s.startsWith("/") && !s.startsWith("//")) return s;
  if (s.startsWith("blob:") || s.startsWith("data:image/")) return s;
  if (allowExternal) {
    try {
      const u = new URL(s);
      if (u.protocol === "http:" || u.protocol === "https:") return u.href;
    } catch {}
  }
  return "";
}

function bindEvents() {
  $("main-nav").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchView(btn.dataset.view);
  });
  window.addEventListener("keydown", (e) => {
    const imgModal = $("image-lightbox");
    const imgOpen = imgModal && !imgModal.classList.contains("hidden");
    if (imgOpen && e.key === "ArrowLeft") {
      e.preventDefault();
      stepImageLightbox(-1);
      return;
    }
    if (imgOpen && e.key === "ArrowRight") {
      e.preventDefault();
      stepImageLightbox(1);
      return;
    }
    if (e.key === "Escape") {
      closeImageLightbox();
      closeVideoLightbox();
      $("meta-modal").classList.add("hidden");
      $("node-modal").classList.add("hidden");
      $("about-modal").classList.add("hidden");
      closeAddModelModal();
      return;
    }
    if ((e.metaKey || e.altKey) && e.key >= "1" && e.key <= "7") {
      e.preventDefault();
      switchView(views[Number(e.key) - 1]);
    }
  });

  $("btn-theme").addEventListener("click", () => setTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-locale").addEventListener("click", () => loadLocale(state.locale === "zh-CN" ? "en-US" : "zh-CN"));
  $("btn-settings").addEventListener("click", () => $("settings-popover").classList.toggle("hidden"));
  $("btn-about-mira").addEventListener("click", openAboutModal);
  $("btn-about-close").addEventListener("click", () => $("about-modal").classList.add("hidden"));
  $("about-modal").addEventListener("click", (e) => {
    if (e.target.id === "about-modal") $("about-modal").classList.add("hidden");
  });
  $("btn-check-update").addEventListener("click", () => checkForUpdates(true));

  $("btn-refresh-overview").addEventListener("click", refreshOverview);
  $("btn-toggle-ledger").addEventListener("click", toggleLedgerCollapse);
  $("btn-probe-wsl").addEventListener("click", async () => { await apiJson("/api/wsl/probe"); refreshOverview(); });
  $("btn-wsl-unload").addEventListener("click", async () => { await apiJson("/api/wsl/unload", { method: "POST" }); refreshOverview(); });
  $("btn-colab-probe").addEventListener("click", async () => { await apiJson("/api/colab/status"); refreshOverview(); });
  $("btn-colab-wake").addEventListener("click", async () => {
    try { await apiJson("/api/colab/wake", { method: "POST", body: "{}" }); refreshOverview(); } catch (e) { alert(e.message); }
  });
  $("btn-colab-stop").addEventListener("click", async () => {
    try { await apiJson("/api/colab/stop", { method: "POST", body: "{}" }); refreshOverview(); } catch (e) { alert(e.message); }
  });

  // Global delegated one-click delete, metadata inspector, video lightbox, and music format selector
  document.addEventListener("click", async (e) => {
    const imgLbBtn = e.target.closest("[data-image-lightbox]");
    if (imgLbBtn) {
      openImageLightbox(imgLbBtn.dataset.imageLightbox);
      return;
    }
    const contBtn = e.target.closest("button[data-continue-video]");
    if (contBtn) {
      await continueFromVideoLastFrame(contBtn.dataset.continueVideo);
      return;
    }
    const lbBtn = e.target.closest("button[data-video-lightbox]");
    if (lbBtn) {
      openVideoLightbox(lbBtn.dataset.videoLightbox);
      return;
    }
    const metaBtn = e.target.closest("button[data-meta-job]");
    if (metaBtn) {
      openMetaModal(metaBtn.dataset.metaJob);
      return;
    }
    const btn = e.target.closest("button[data-del-job]");
    if (!btn) return;
    const jid = btn.dataset.delJob;
    const mod = btn.dataset.delMod || null;
    btn.disabled = true;
    try {
      await deleteJobAsset(jid, mod);
    } catch (err) {
      alert(err.message);
      btn.disabled = false;
    }
  });

  document.addEventListener("change", (e) => {
    const fmtSel = e.target.closest("select[data-music-fmt-select]");
    if (fmtSel) {
      const group = fmtSel.closest("[data-music-dl-group]");
      const link = group?.querySelector("a[data-music-dl-link]");
      if (link) link.href = buildAudioDownloadUrl(fmtSel.dataset.baseUrl, fmtSel.value);
    }
  });

  $("meta-music-format").addEventListener("change", (e) => {
    const sel = e.target;
    $("btn-meta-music-download").href = buildAudioDownloadUrl(sel.dataset.baseUrl, sel.value);
  });
  $("btn-meta-close").addEventListener("click", () => $("meta-modal").classList.add("hidden"));
  $("btn-meta-reuse").addEventListener("click", reuseMetaParams);
  $("meta-modal").addEventListener("click", (e) => {
    if (e.target.id === "meta-modal") $("meta-modal").classList.add("hidden");
  });

  $("btn-lightbox-close").addEventListener("click", closeVideoLightbox);
  $("video-lightbox").addEventListener("click", (e) => {
    if (e.target.id === "video-lightbox") closeVideoLightbox();
  });

  $("btn-img-lightbox-close").addEventListener("click", closeImageLightbox);
  $("btn-img-lightbox-prev").addEventListener("click", () => stepImageLightbox(-1));
  $("btn-img-lightbox-next").addEventListener("click", () => stepImageLightbox(1));
  $("btn-img-lightbox-ref").addEventListener("click", useLightboxImageAsRef);
  $("btn-img-lightbox-meta").addEventListener("click", () => {
    const jid = state.imageGalleryIds[state.imageLightboxIndex];
    if (jid) {
      closeImageLightbox();
      openMetaModal(jid);
    }
  });
  $("image-lightbox").addEventListener("click", (e) => {
    if (e.target.id === "image-lightbox") closeImageLightbox();
  });

  // Compute Nodes Manager & Guided Onboarding Modal
  $("btn-refresh-nodes").addEventListener("click", refreshNodes);
  $("btn-add-node").addEventListener("click", () => openNodeModal(null));
  $("btn-node-close").addEventListener("click", () => $("node-modal").classList.add("hidden"));
  $("node-modal").addEventListener("click", (e) => {
    if (e.target.id === "node-modal") $("node-modal").classList.add("hidden");
  });
  $("node-type-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".node-type-card");
    if (!card) return;
    setNodeModalKind(card.dataset.nodeKind);
  });
  $("btn-node-next").addEventListener("click", () => setNodeWizardStep(2));
  $("btn-node-back").addEventListener("click", () => setNodeWizardStep(1));
  $("node-label").addEventListener("input", syncDerivedNodeId);
  $("node-id").addEventListener("input", () => {
    state.nodeModal.idTouched = true;
    $("node-id-preview").textContent = `id: ${$("node-id").value.trim() || "..."}`;
  });
  $("node-colab-priority-preset").addEventListener("change", syncColabPriorityCustomVisibility);
  $("btn-node-test").addEventListener("click", testNodeDraft);
  $("node-step-2").addEventListener("submit", saveNodeDraft);

  $("compute-nodes-grid").addEventListener("click", async (e) => {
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
        alert(err.message);
        delBtn.disabled = false;
      }
      return;
    }
    const colabAct = e.target.closest("button[data-colab-act]");
    if (colabAct) {
      const act = colabAct.dataset.colabAct;
      const panel = colabAct.closest("[data-colab-panel]");
      const statusEl = panel?.querySelector("[data-colab-status]");
      colabAct.disabled = true;
      if (statusEl) { statusEl.textContent = `${act}...`; statusEl.classList.remove("hidden"); }
      try {
        await apiJson(`/api/colab/${act}`, { method: "POST", body: "{}" });
        await refreshNodes();
        refreshOverview();
      } catch (err) {
        if (statusEl) { statusEl.textContent = err.message; statusEl.classList.remove("hidden"); }
        else alert(err.message);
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
      if (statusEl) { statusEl.textContent = `VLM ${act}...`; statusEl.classList.remove("hidden"); }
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
        if (statusEl) { statusEl.textContent = err.message; statusEl.classList.remove("hidden"); }
        else alert(err.message);
      } finally {
        colabVlm.disabled = false;
      }
    }
  });

  // Drawers
  $("btn-chat-opts").addEventListener("click", () => $("chat-opts-drawer").classList.toggle("hidden"));
  $("btn-img-opts").addEventListener("click", () => $("img-opts-drawer").classList.toggle("hidden"));
  $("btn-vid-opts").addEventListener("click", () => $("vid-opts-drawer").classList.toggle("hidden"));
  $("btn-tts-opts").addEventListener("click", () => $("tts-opts-drawer").classList.toggle("hidden"));

  // Presets & segmented controls
  $("img-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("img-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("img-node").options).some((o) => o.value === c.dataset.node)) {
      $("img-node").value = c.dataset.node;
    }
    if (c.dataset.model) $("img-model").value = c.dataset.model;
    if (c.dataset.steps != null && c.dataset.steps !== "") $("img-steps").value = c.dataset.steps;
    if (c.dataset.guidance != null && c.dataset.guidance !== "") $("img-guidance").value = c.dataset.guidance;
  });
  $("img-ratio-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("img-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.imgSize = b.dataset.size;
  });

  $("vid-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("vid-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("vid-node").options).some((o) => o.value === c.dataset.node)) {
      $("vid-node").value = c.dataset.node;
    }
    if (c.dataset.model) $("vid-model").value = c.dataset.model;
    if (c.dataset.steps != null && c.dataset.steps !== "") $("vid-steps").value = c.dataset.steps;
    if (c.dataset.guidance != null && c.dataset.guidance !== "") $("vid-guidance").value = c.dataset.guidance;
    if (c.dataset.frames) $("vid-frames").value = c.dataset.frames;
    if (c.dataset.fps) $("vid-fps").value = c.dataset.fps;
    if (c.dataset.size) {
      state.vidSize = c.dataset.size;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.size === state.vidSize));
    }
  });
  $("vid-ratio-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.vidSize = b.dataset.size;
  });

  $("music-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("music-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.musicModel = c.dataset.model;
  });
  $("music-dur-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("music-dur-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.musicDur = parseInt(b.dataset.dur, 10);
  });
  $("music-tags").addEventListener("click", (e) => {
    const b = e.target.closest(".tag-chip");
    if (!b) return;
    const ta = $("music-lyrics");
    ta.value = `${ta.value.trimEnd()}\n${b.textContent}\n`;
    ta.focus();
  });
  $("music-style-chips").addEventListener("click", (e) => {
    const btn = e.target.closest(".style-chip");
    const row = btn?.closest("[data-chip-group]");
    if (!btn || !row) return;
    const group = row.dataset.chipGroup;
    const val = btn.dataset.val;
    state.musicChips[group] = state.musicChips[group] === val ? null : val;
    if (group === "vocal") {
      $("music-instrumental").checked = state.musicChips.vocal === "instrumental";
    }
    syncMusicChipUi();
    applyMusicChipsToPrompt();
  });
  $("music-instrumental").addEventListener("change", (e) => {
    if (e.target.checked) {
      state.musicChips.vocal = "instrumental";
    } else if (state.musicChips.vocal === "instrumental") {
      state.musicChips.vocal = null;
    }
    syncMusicChipUi();
  });
  $("btn-music-ai").addEventListener("click", generateMusicWithAi);
  $("btn-music-undo").addEventListener("click", undoMusicCompose);
  $("btn-music-inspire").addEventListener("click", applyRandomMusicInspiration);
  $("music-idea").addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      generateMusicWithAi();
    }
  });

  // Voice & Models tabs
  $("voice-tabs").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    $("voice-tabs").querySelectorAll(".seg-tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    document.querySelectorAll(".voice-pane").forEach((p) => p.classList.toggle("active", p.id === `vtab-${b.dataset.vtab}`));
  });
  $("models-tabs").addEventListener("click", (e) => {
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
    if (b.dataset.mtab === "cache") refreshWslCache(false);
    if (b.dataset.mtab === "flows") refreshWorkflows();
  });

  // Chat
  $("chat-form").addEventListener("submit", handleChatSubmit);
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("chat-form").requestSubmit();
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("btn-chat-clear").addEventListener("click", () => {
    state.chatHistory = [];
    $("chat-feed").innerHTML = `<div class="empty-canvas"><div class="empty-title">已清空会话</div></div>`;
    clearAttachedImage();
  });
  $("chat-image-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.attachedImageDataUrl = reader.result;
      const p = $("chat-image-preview");
      p.classList.remove("hidden");
      p.innerHTML = `<img src="${reader.result}" /><span>${escapeHtml(f.name)}</span><button class="link-btn" id="btn-rm-img">移除</button>`;
      $("btn-rm-img").onclick = clearAttachedImage;
    };
    reader.readAsDataURL(f);
  });
  $("img-ref-file").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []).slice(0, Math.max(1, 4 - state.imgRefs.length));
    if (!files.length) return;
    for (const f of files) {
      const reader = new FileReader();
      reader.onload = () => {
        if (state.imgRefs.length < 4) {
          state.imgRefs.push({ name: f.name, dataUrl: reader.result });
          renderImageRefs();
        }
      };
      reader.readAsDataURL(f);
    }
    e.target.value = "";
  });
  $("vid-ref-file").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []).slice(0, Math.max(1, 4 - state.vidRefs.length));
    if (!files.length) return;
    for (const f of files) {
      const reader = new FileReader();
      reader.onload = () => {
        if (state.vidRefs.length < 4) {
          state.vidRefs.push({ name: f.name, dataUrl: reader.result });
          renderVideoRefs();
        }
      };
      reader.readAsDataURL(f);
    }
    e.target.value = "";
  });

  // Studio actions
  $("btn-img-enhance").addEventListener("click", () => enhancePrompt("image"));
  $("btn-img-undo-enhance").addEventListener("click", () => undoEnhancePrompt("image"));
  $("btn-vid-enhance").addEventListener("click", () => enhancePrompt("video"));
  $("btn-vid-undo-enhance").addEventListener("click", () => undoEnhancePrompt("video"));
  $("btn-img-gen").addEventListener("click", runImageGen);
  $("btn-img-cancel").addEventListener("click", () => state.activeJobs.image && apiJson(`/api/jobs/${state.activeJobs.image}/cancel`, { method: "POST" }));
  $("btn-vid-gen").addEventListener("click", runVideoGen);
  $("btn-vid-cancel").addEventListener("click", () => state.activeJobs.video && apiJson(`/api/jobs/${state.activeJobs.video}/cancel`, { method: "POST" }));
  $("btn-music-gen").addEventListener("click", runMusicGen);
  $("btn-music-cancel").addEventListener("click", () => state.activeJobs.music && apiJson(`/api/jobs/${state.activeJobs.music}/cancel`, { method: "POST" }));

  $("btn-tts-run").addEventListener("click", runTts);
  $("btn-asr-run").addEventListener("click", runAsr);
  $("btn-voice-unload").addEventListener("click", async () => { await apiJson("/api/voice/unload", { method: "POST" }); $("tts-status").textContent = "语音模型已释放"; });
  $("btn-asr-copy").addEventListener("click", () => navigator.clipboard.writeText($("asr-output").value));
  $("btn-asr-srt").addEventListener("click", () => {
    if (!state.lastSrt) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([state.lastSrt], { type: "text/plain;charset=utf-8" }));
    a.download = "transcript.srt";
    a.click();
  });

  $("btn-refresh-models").addEventListener("click", () => {
    refreshModels();
    refreshCatalog(false);
    refreshV1Models();
  });
  $("btn-catalog-refresh-wsl").addEventListener("click", () => refreshCatalog(true));
  $("btn-colab-prepare").addEventListener("click", runColabPrepare);
  $("btn-add-model").addEventListener("click", openAddModelModal);
  $("btn-add-model-close").addEventListener("click", closeAddModelModal);
  $("btn-add-model-cancel").addEventListener("click", closeAddModelModal);
  $("add-model-modal").addEventListener("click", (e) => {
    if (e.target.id === "add-model-modal") closeAddModelModal();
  });
  $("add-model-node-grid").addEventListener("click", (e) => {
    const card = e.target.closest(".add-node-card");
    if (card) setAddModelNode(card.dataset.addNode);
  });
  $("add-model-modality").addEventListener("change", renderAddModelExamples);
  $("add-model-examples").addEventListener("click", (e) => {
    const ex = e.target.closest("button[data-example-repo]");
    if (!ex) return;
    $("add-model-repo").value = ex.dataset.exampleRepo;
    $("add-model-repo").focus();
  });
  $("add-model-form").addEventListener("submit", submitAddModel);
  const cancelCatalogJob = () => {
    if (state.activeCatalogJobId) apiJson(`/api/jobs/${encodeURIComponent(state.activeCatalogJobId)}/cancel`, { method: "POST" });
  };
  $("btn-catalog-job-cancel").addEventListener("click", cancelCatalogJob);
  $("btn-add-model-job-cancel").addEventListener("click", cancelCatalogJob);

  $("catalog-filter-pills").addEventListener("click", (e) => {
    const pillBtn = e.target.closest("button[data-catalog-filter]");
    if (!pillBtn) return;
    state.catalogFilter = pillBtn.dataset.catalogFilter || "all";
    $("catalog-filter-pills").querySelectorAll("button[data-catalog-filter]").forEach((b) => {
      b.classList.toggle("active", b.dataset.catalogFilter === state.catalogFilter);
    });
    renderModelsTable();
  });

  $("models-tbody").addEventListener("click", async (e) => {
    const delBtn = e.target.closest("button[data-cat-del-id]");
    if (delBtn) {
      delBtn.disabled = true;
      try {
        await deleteCatalogItem(delBtn.dataset.catDelNode, delBtn.dataset.catDelId, delBtn.dataset.catDelSource);
      } catch (err) {
        alert(err.message);
      } finally {
        if (delBtn.isConnected) delBtn.disabled = false;
      }
      return;
    }
    const btn = e.target.closest("button[data-mact]");
    if (!btn) return;
    btn.disabled = true;
    try {
      await apiJson(`/api/models/${btn.dataset.mid}/${btn.dataset.mact}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: btn.dataset.mact === "pin" ? JSON.stringify({ pinned: btn.dataset.pinned === "true" }) : "{}",
      });
      await Promise.all([refreshModels(), refreshCatalog(false)]);
    } catch (err) { alert(err.message); } finally { btn.disabled = false; }
  });

  $("btn-cache-refresh").addEventListener("click", () => refreshWslCache(false));
  $("btn-cache-prune").addEventListener("click", () => refreshWslCache(true));
  $("btn-wf-run").addEventListener("click", runCustomWorkflow);
  $("workflows-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-wf-load]");
    if (!btn) return;
    const wf = (window.__miraWorkflows || []).find((x) => x.id === btn.dataset.wfLoad);
    if (wf) { $("wf-name").value = wf.name; $("wf-script").value = wf.script_source; }
  });
}

(async function init() {
  setTheme(state.theme);
  const apiInput = $("api-key-input");
  if (apiInput) {
    const savedKey = localStorage.getItem("mira.apiKey") || "";
    apiInput.value = savedKey;
    apiInput.addEventListener("input", () => {
      const v = apiInput.value.trim();
      if (v) localStorage.setItem("mira.apiKey", v);
      else localStorage.removeItem("mira.apiKey");
    });
  }
  bindEvents();
  applyLedgerCollapseState();
  await loadLocale(state.locale);
  await Promise.all([refreshOverview(), refreshVoices(), refreshNodes(), refreshV1Models(), refreshCatalog(false), loadVersionInfo()]);
  connectTelemetrySse();
})();
