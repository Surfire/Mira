export const VIEWS = ["overview", "chat", "image", "video", "music", "voice", "models"];

export const LOAD_RESOURCES = [
  "overview",
  "charts",
  "v1Models",
  "models",
  "catalog",
  "workflows",
  "gallery:image",
  "gallery:video",
  "gallery:music",
  "voices",
];

function createLoadEntry() {
  return { status: "idle", error: null, hasValue: false, pending: false, updatedAt: 0 };
}

export const $ = (id) => document.getElementById(id);

export const state = {
  locale: localStorage.getItem("mira.locale") || "zh-CN",
  theme:
    localStorage.getItem("mira.theme") ||
    (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  dict: {},
  activeView: "overview",
  overviewDirty: false,
  lastTelemetrySnap: null,
  lastModelsFingerprint: "",
  modelsSampledAt: 0,
  models: [],
  v1Models: [],
  colabEnabled: false,
  catalog: [],
  catalogSummary: null,
  catalogFilter: "all",
  catalogLoaded: false,
  activeCatalogJobId: null,
  activeCatalogWatch: null,
  nodes: [],
  workflows: [],
  colabWorkbench: null,
  nodeProbes: {},
  nodeModal: { mode: "create", kind: "remote_ssh", editingId: null, builtin: false, idTouched: false },
  enhanceUndo: { image: null, video: null },
  voices: [],
  chatHistory: [],
  chatSessions: [],
  activeChatSessionId: null,
  attachedImageDataUrl: null,
  imgRefs: [],
  vidRefs: [],
  galleryById: {},
  galleryItems: { image: [], video: [], music: [] },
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
  selectedMusicJobId: null,
  ledgerCollapsed: localStorage.getItem("mira.ledgerCollapsed") !== "false",
  disabledNodesExpanded: false,
  vidIntent: "t2v",
  currentJobDetailId: null,
  currentVideoLightboxJobId: null,
  overviewCharts: null,
  lastOverviewSummary: null,
  lastOverviewToday: null,
  lastOverviewActiveJobs: [],
  lastOverviewRecentJobs: [],
  pendingDeletedJobIds: new Set(),
  versionInfo: {
    name: "Mira",
    version: "0.2.1",
    slogan_zh: "用爱与 Gemini 打造",
    slogan_en: "Crafted with ♥ and Gemini",
    repo: "https://github.com/Surfire/Mira",
    license: "MIT",
  },
  updateInfo: null,
  activeJobs: { image: null, video: null, music: null },
  loadStatus: Object.fromEntries(LOAD_RESOURCES.map((k) => [k, createLoadEntry()])),
};

export function getLoadState(resource) {
  if (!state.loadStatus[resource]) {
    state.loadStatus[resource] = createLoadEntry();
  }
  return state.loadStatus[resource];
}

export function setLoadState(resource, status, error = null) {
  const prev = getLoadState(resource);
  const nextError = status === "error" ? error || null : null;
  state.loadStatus[resource] = {
    status,
    error: nextError,
    hasValue: Boolean(prev.hasValue || status === "ok"),
    pending: status === "loading",
    updatedAt: Date.now(),
  };
  return state.loadStatus[resource];
}

// Each resource accepts results only from its latest request.
export function beginLoad(resource) {
  const prev = getLoadState(resource);
  const load = {
    status: "loading",
    error: prev.error,
    hasValue: Boolean(prev.hasValue),
    pending: true,
    updatedAt: Date.now(),
  };
  state.loadStatus[resource] = load;
  return (error = null) => {
    if (state.loadStatus[resource] !== load) return false;
    load.pending = false;
    load.error = error || null;
    load.status = error ? "error" : "ok";
    load.hasValue = Boolean(load.hasValue || !error);
    load.updatedAt = Date.now();
    return true;
  };
}

// Cross-module hooks populated during boot to avoid circular imports
export const hooks = {
  switchView: () => {},
  setTheme: () => {},
  refreshOverview: () => Promise.resolve(),
  markOverviewDirty: () => {},
  refreshGallery: () => Promise.resolve(),
  refreshModels: () => Promise.resolve(),
  refreshCatalog: () => Promise.resolve(),
  refreshV1Models: () => Promise.resolve(),
  refreshNodes: () => Promise.resolve(),
  refreshWorkflows: () => Promise.resolve(),
  refreshVoices: () => Promise.resolve(),
  populateModelSelects: () => {},
  renderModelsTable: () => {},
  openMetaModal: () => {},
  openAboutModal: () => {},
  openAddModelModal: () => {},
  openNodeModal: () => {},
  renderOverviewCharts: () => {},
  renderAboutModal: () => {},
  renderUpdateStatus: () => {},
  renderCustomStudioChips: () => {},
  renderComputeNodes: () => {},
  syncStudioNodeSelects: () => {},
  syncStudioCapabilities: () => {},
  renderAddModelExamples: () => {},
  applyLedgerCollapseState: () => {},
  setAttachedImage: () => {},
  openJobById: () => Promise.resolve(),
  openJobDetailModal: () => {},
  retryFetchJob: () => Promise.resolve(),
  updateGlobalJobsBadge: () => {},
  openTaskDrawer: () => Promise.resolve(),
  refreshTaskDrawer: () => Promise.resolve(),
  syncMobileTopbarTitle: () => {},
  closeMobileNav: () => {},
  syncOverviewOnboarding: () => {},
  openSettingsPopover: () => {},
};

export function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function escapeAttr(s) {
  return escapeHtml(s).replace(/'/g, "&#39;");
}

export function canonicalNodeKind(raw) {
  const k = String(raw || "").toLowerCase();
  if (k === "local_mac" || k === "mac_local" || k === "local") return "local_mac";
  if (k === "colab_gate" || k === "colab-gate" || k === "colab") return "colab_gate";
  return "remote_ssh";
}

export function formatVersionTag(ver) {
  const s = String(ver || "").trim();
  if (!s) return "v0.2.1";
  return s.startsWith("v") ? s : `v${s}`;
}

// The streamed and HTTP snapshots refer to the same sampling clock.
export function applyModelSnapshot(models, sampledAt) {
  if (!Array.isArray(models)) return false;
  const at = Date.parse(sampledAt);
  if (at < state.modelsSampledAt) return false;
  if (Number.isFinite(at)) state.modelsSampledAt = at;
  const fp = models
    .map((m) => `${m.model_id || ""}:${m.state || ""}:${m.pinned ? 1 : 0}:${m.inflight || 0}:${m.is_default ? 1 : 0}`)
    .join("|");
  const changed = fp !== state.lastModelsFingerprint;
  state.lastModelsFingerprint = fp;
  state.models = models;
  return changed;
}
