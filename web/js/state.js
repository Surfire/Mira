export const VIEWS = ["overview", "chat", "image", "video", "music", "voice", "models"];

const loads = new Map();
const initialLoad = { error: null, hasValue: false, pending: false };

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
  chatModelEntries: [],
  chatModelA: localStorage.getItem("mira.chatModelA") || "",
  chatModelB: "",
  chatCompareMode: false,
  chatReasoning: "none",
  chatRailCollapsed: localStorage.getItem("mira.chatRailCollapsed") === "true",
  attachedImageDataUrl: null,
  imgRefs: [],
  vidRefs: [],
  galleryById: {},
  galleryItems: {},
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
    version: "",
    slogan_zh: "用爱与 Gemini 打造",
    slogan_en: "Crafted with ♥ and Gemini",
    repo: "https://github.com/Surfire/Mira",
    license: "MIT",
  },
  updateInfo: null,
  activeJobs: { image: null, video: null, music: null },
};

export function getLoadState(resource) {
  return loads.get(resource) ?? initialLoad;
}

// Each resource accepts results only from its latest request.
export function beginLoad(resource) {
  const load = { ...getLoadState(resource), pending: true };
  loads.set(resource, load);
  return (error = null) => {
    if (loads.get(resource) !== load) return false;
    load.pending = false;
    load.error = error;
    load.hasValue ||= !error;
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
  retryChatSessionList: () => {},
  syncChatModels: () => {},
  selectChatModel: () => {},
  openJobById: () => Promise.resolve(),
  openJobDetailModal: () => {},
  retryFetchJob: () => Promise.resolve(),
  updateGlobalJobsBadge: () => {},
  openTaskDrawer: () => Promise.resolve(),
  refreshTaskDrawer: () => Promise.resolve(),
  syncMobileTopbarTitle: () => {},
  closeMobileNav: () => {},
  syncOverviewOnboarding: () => {},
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
  if (!s) return "—";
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
