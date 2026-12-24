import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { apiJson, authHeaders, apiError, responseError } from "./api.js";
import { recoveryHint } from "./errors.js";
import { renderMarkdown, createMarkdownStreamRenderer } from "./markdown.js";
import { showToast, confirmDialog } from "./modal.js";

const LEGACY_SESSIONS_KEY = "mira.chatSessions.v2";
const MIGRATED_FLAG_KEY = "mira.chatMigrated.v1";
const ACTIVE_SESSION_KEY = "mira.activeChatSessionId";
const MODEL_PREF_KEY = "mira.chatModelA";
const RAIL_COLLAPSED_KEY = "mira.chatRailCollapsed";
const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;
const MAX_THUMB_CHARS = 160_000;

let activeControllers = [];
let autoScrollLocked = false;
let pendingComposerFocusOnReturn = false;
let modelPickerTarget = "A"; // "A" | "B"

let activeSessionData = {
  session: makeDraftSession(),
  messages: [],
};
let isDraftSession = true;
let sidebarSearchQuery = "";
let sidebarSearchTimer = null;
let systemPromptSaveTimer = null;
let renamingSessionId = null;
let chatInitPromise = null;

function makeDraftSession() {
  const now = new Date().toISOString();
  return {
    id: null,
    title: "",
    system_prompt: "",
    active_leaf_id: null,
    model_a: null,
    model_b: null,
    pinned: false,
    created_at: now,
    updated_at: now,
    message_count: 0,
  };
}

export function hasActiveStream() {
  return activeControllers.length > 0;
}

// The Mac app may discard a hidden WebView when this returns false.
export function hasPendingChatWork() {
  return hasActiveStream() || Boolean(systemPromptSaveTimer);
}

function getSelectedModelMeta(modelId) {
  if (!modelId) return null;
  return state.models.find((m) => m.model_id === modelId) || null;
}

function getChatEntry(modelId) {
  if (!modelId) return null;
  return (state.chatModelEntries || []).find((e) => e.id === modelId) || null;
}

function hasAvailableChatModel() {
  return Array.isArray(state.chatModelEntries) && state.chatModelEntries.length > 0;
}

// Discovery may report Colab before local models. Never infer consent to send history off-device.
function defaultLocalChatModel(exclude = "") {
  const local = (state.chatModelEntries || []).filter(
    (e) => e.group === "local" && !e.id.startsWith("colab/") && e.id !== exclude
  );
  return (local.find((e) => e.isDefault) || local.find((e) => e.state === "ready") || local[0])?.id || "";
}

function shortModelName(modelId) {
  const entry = getChatEntry(modelId);
  if (entry?.label) return entry.label;
  return String(modelId || "").split("/").pop();
}

export function validateChatPreflight({
  requireInput = false,
  text = "",
  imageDataUrl = null,
  modelA,
  modelB,
} = {}) {
  if (requireInput && !String(text || "").trim() && !imageDataUrl) {
    return { ok: false, reason: "empty_input", message: "" };
  }

  const resolvedA =
    modelA !== undefined ? String(modelA || "").trim() : String(state.chatModelA || "").trim();
  const resolvedB =
    modelB !== undefined
      ? String(modelB || "").trim()
      : state.chatCompareMode
        ? String(state.chatModelB || "").trim()
        : "";

  if (!resolvedA || (modelA === undefined && !getChatEntry(resolvedA))) {
    return {
      ok: false,
      reason: "no_model",
      message: resolvedA
        ? t("chat.model_unavailable", { model: resolvedA }, `模型 ${resolvedA} 暂不可用。请选择其他模型。`)
        : t("chat.no_model", "请先选择一个对话模型"),
    };
  }

  if (modelB === undefined && state.chatCompareMode && !resolvedB) {
    return {
      ok: false,
      reason: "invalid_compare_model",
      message: t("chat.pick_compare_model", "选择对比模型"),
    };
  }

  if (resolvedB) {
    if (resolvedB === resolvedA) {
      return {
        ok: false,
        reason: "same_compare_model",
        message: t(
          "chat.compare_same_model",
          "对比模型不能与主模型相同，请选择不同的模型或切回单模型"
        ),
      };
    }
    if (modelB === undefined && !getChatEntry(resolvedB)) {
      return {
        ok: false,
        reason: "invalid_compare_model",
        message: t("chat.model_unavailable", { model: resolvedB }, `模型 ${resolvedB} 暂不可用。请选择其他模型。`),
      };
    }
  }

  return {
    ok: true,
    modelA: resolvedA,
    modelB: resolvedB,
    isCompare: Boolean(resolvedB),
  };
}

function handlePreflightFailure(check) {
  if (!check || check.ok || check.reason === "empty_input") return;
  if (check.reason === "no_model") {
    syncChatModelReadiness();
    return;
  }
  if (check.message) {
    showToast({ message: check.message, type: "error" });
  }
}

function getReasoningSpec(modelId = state.chatModelA) {
  const meta = getSelectedModelMeta(modelId);
  const supported =
    Array.isArray(meta?.reasoning_efforts) && meta.reasoning_efforts.length > 0
      ? meta.reasoning_efforts
      : ["none", "low", "medium", "high"];
  const defaultEffort = meta?.default_reasoning_effort || supported[0] || "none";
  const supportsNone = supported.includes("none");
  return { supported, defaultEffort, supportsNone };
}

function reasoningLabel(effort, supportsNone) {
  switch (effort) {
    case "none":
      return t("chat.reasoning_none", "快速直出");
    case "low":
      return supportsNone
        ? t("chat.reasoning_low", "轻度思考")
        : t("chat.reasoning_low_fast", "低思考 · 快速");
    case "medium":
      return t("chat.reasoning_medium", "中度思考");
    case "high":
      return t("chat.reasoning_high", "深度思考");
    case "xhigh":
      return t("chat.reasoning_xhigh", "极深思考");
    default:
      return effort;
  }
}

function reasoningDesc(effort, supportsNone) {
  switch (effort) {
    case "none":
      return t("chat.reasoning_desc_none", "不启用思考链，响应最快");
    case "low":
      return supportsNone
        ? t("chat.reasoning_desc_low", "简短推理，兼顾速度与质量")
        : t("chat.reasoning_desc_low_fast", "默认快速档（保留轻度思考）");
    case "medium":
      return t("chat.reasoning_desc_medium", "均衡推理，适合日常复杂任务");
    case "high":
      return t("chat.reasoning_desc_high", "深度推理，适合编程与数学");
    case "xhigh":
      return t("chat.reasoning_desc_xhigh", "极限思考预算，复杂难题专用");
    default:
      return "";
  }
}

export function syncChatReasoningOptions() {
  const { supported, defaultEffort, supportsNone } = getReasoningSpec(state.chatModelA);
  if (!state.chatReasoning || !supported.includes(state.chatReasoning)) {
    state.chatReasoning = defaultEffort;
  }
  const labelEl = $("chat-reasoning-label");
  if (labelEl) {
    labelEl.textContent = reasoningLabel(state.chatReasoning, supportsNone);
  }
  const pop = $("chat-reasoning-popover");
  if (pop && !pop.classList.contains("hidden")) {
    renderReasoningPopover();
  }
}

function renderReasoningPopover() {
  const pop = $("chat-reasoning-popover");
  if (!pop) return;
  const { supported, supportsNone } = getReasoningSpec(state.chatModelA);
  pop.innerHTML = supported
    .map((effort) => {
      const active = state.chatReasoning === effort;
      return `<button type="button" class="chat-popover-item${active ? " is-selected" : ""}" role="option" aria-selected="${active ? "true" : "false"}" data-pick-reasoning="${escapeAttr(effort)}">
        <span class="chat-reasoning-opt-copy">
          <span>${escapeHtml(reasoningLabel(effort, supportsNone))}</span>
          <span class="chat-reasoning-opt-desc">${escapeHtml(reasoningDesc(effort, supportsNone))}</span>
        </span>
        ${active ? `<span class="chat-popover-check" aria-hidden="true">✓</span>` : ""}
      </button>`;
    })
    .join("");
}

function syncModelButtonsUi() {
  const entries = state.chatModelEntries || [];
  const hasModels = entries.length > 0;
  const entryA = getChatEntry(state.chatModelA);
  const labelA = $("chat-model-a-label");
  const dotA = $("chat-model-a-dot");
  if (labelA) {
    labelA.textContent =
      entryA?.label ||
      (state.chatModelA ? shortModelName(state.chatModelA) : hasModels ? t("chat.choose_model", "请选择对话模型") : t("chat.no_models_option", "暂无可用对话模型"));
  }
  if (dotA) {
    dotA.classList.toggle("is-ready", entryA?.state === "ready");
    dotA.classList.toggle("is-loading", entryA?.state === "loading");
  }

  const compareToggle = $("btn-chat-compare-toggle");
  if (compareToggle) {
    compareToggle.classList.toggle("is-active", Boolean(state.chatCompareMode));
    compareToggle.setAttribute("aria-pressed", state.chatCompareMode ? "true" : "false");
    compareToggle.disabled = !hasModels;
  }
  const comparePill = $("chat-compare-pill");
  if (comparePill) {
    comparePill.classList.toggle("hidden", !state.chatCompareMode);
  }
  const labelB = $("chat-model-b-label");
  if (labelB) {
    const entryB = getChatEntry(state.chatModelB);
    labelB.textContent =
      entryB?.label ||
      (state.chatModelB ? shortModelName(state.chatModelB) : t("chat.pick_compare_model", "选择对比模型"));
  }
}

export function syncChatModelReadiness() {
  syncModelButtonsUi();
  syncChatReasoningOptions();
  const check = validateChatPreflight();
  const notice = $("chat-empty-model-notice");
  if (notice) notice.classList.toggle("hidden", check.ok);
  const noticeText = $("chat-empty-model-notice-text");
  if (!check.ok && noticeText) {
    noticeText.textContent =
      state.chatModelA || hasAvailableChatModel()
        ? check.message
        : t("chat.no_model_notice", "配置对话模型后即可发送。草稿会保留。");
  }
  const reasoningBtn = $("btn-chat-reasoning");
  if (reasoningBtn) reasoningBtn.disabled = check.reason === "no_model";
  setStreamingUi(hasActiveStream(), check.ok);
  syncWelcomeText();
}

export function syncChatModels() {
  if (!state.chatModelA) state.chatModelA = defaultLocalChatModel(state.chatModelB);
  syncChatModelReadiness();
  const pop = $("chat-model-popover");
  if (pop && !pop.classList.contains("hidden")) {
    renderModelPopover(modelPickerTarget);
  }
}

export function selectChatModel(preferredId, fallbackId = "") {
  const entries = state.chatModelEntries || [];
  let chosen = "";
  if (preferredId && entries.some((e) => e.id === preferredId)) chosen = preferredId;
  else if (fallbackId && entries.some((e) => e.id === fallbackId)) chosen = fallbackId;
  if (!chosen) return;

  state.chatModelA = chosen;
  try {
    localStorage.setItem(MODEL_PREF_KEY, chosen);
  } catch {
    // noop
  }
  if (state.chatModelB === chosen) {
    state.chatModelB = defaultLocalChatModel(chosen);
  }
  syncChatModelReadiness();
  persistSelectedModels();
}

function renderModelPopover(target = "A") {
  const pop = $("chat-model-popover");
  if (!pop) return;
  const entries = state.chatModelEntries || [];
  const selectedId = target === "B" ? state.chatModelB : state.chatModelA;
  const disabledId = target === "B" ? state.chatModelA : "";

  const groups = [
    { key: "local", title: t("chat.model_group_local", "本机 Mac") },
    { key: "colab", title: t("chat.model_group_colab", "Colab 云端") },
    { key: "custom", title: t("chat.model_group_custom", "自定义") },
  ];

  let html = "";
  for (const g of groups) {
    const list = entries.filter((e) => e.group === g.key);
    if (!list.length) continue;
    html += `<div class="chat-popover-group">${escapeHtml(g.title)}</div>`;
    for (const entry of list) {
      const isSelected = entry.id === selectedId;
      const isDisabled = Boolean(disabledId && entry.id === disabledId);
      const dotCls =
        entry.state === "ready" ? "is-ready" : entry.state === "loading" ? "is-loading" : "";
      const tags = [];
      if (entry.state === "ready") {
        tags.push(`<span class="chat-cap-tag is-ready">${escapeHtml(t("chat.model_state_loaded", "已加载"))}</span>`);
      } else if (entry.state === "loading") {
        tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.model_state_loading", "加载中"))}</span>`);
      } else {
        tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.model_state_cold", "按需加载"))}</span>`);
      }
      if (entry.quant) tags.push(`<span class="chat-cap-tag">${escapeHtml(entry.quant)}</span>`);
      if (entry.supportsVision) tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.cap_vision", "视觉"))}</span>`);
      if (entry.supportsVideo) tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.cap_video", "视频"))}</span>`);

      html += `<button type="button" class="chat-popover-item${isSelected ? " is-selected" : ""}" role="option" aria-selected="${isSelected ? "true" : "false"}" data-pick-model="${escapeAttr(entry.id)}"${isDisabled ? " disabled" : ""}>
        <span class="chat-model-opt-main">
          <span class="c-model-dot ${dotCls}" aria-hidden="true"></span>
          <span class="chat-model-opt-copy">
            <span class="chat-model-opt-name">${escapeHtml(entry.label)}</span>
            <span class="chat-model-opt-tags">${tags.join("")}</span>
          </span>
        </span>
        ${isSelected ? `<span class="chat-popover-check" aria-hidden="true">✓</span>` : ""}
      </button>`;
    }
  }

  if (!entries.length) {
    html += `<div class="chat-session-empty">${escapeHtml(t("chat.no_models_option", "暂无可用对话模型"))}</div>`;
  }

  html += `<div class="chat-popover-sep"></div>
    <button type="button" class="chat-popover-item" data-open-model-center="1">
      <span>${escapeHtml(t("chat.manage_models", "前往模型中心"))}</span>
      <span aria-hidden="true">→</span>
    </button>`;

  pop.innerHTML = html;
}

function closeAllChatPopovers({ blurTrigger = false } = {}) {
  const map = [
    ["chat-model-popover", "btn-chat-model-a"],
    ["chat-model-popover", "btn-chat-model-b"],
    ["chat-reasoning-popover", "btn-chat-reasoning"],
    ["chat-opts-popover", "btn-chat-opts"],
    ["chat-more-popover", "btn-chat-more-menu"],
  ];
  for (const [popId, btnId] of map) {
    $(popId)?.classList.add("hidden");
    const btn = $(btnId);
    if (btn) {
      btn.classList.remove("is-open");
      btn.setAttribute("aria-expanded", "false");
      if (blurTrigger && document.activeElement === btn) btn.blur();
    }
  }
}

function toggleModelPopover(target) {
  const pop = $("chat-model-popover");
  const btn = target === "B" ? $("btn-chat-model-b") : $("btn-chat-model-a");
  if (!pop || !btn) return;
  const wasOpenSame = !pop.classList.contains("hidden") && modelPickerTarget === target;
  closeAllChatPopovers();
  if (wasOpenSame) return;

  modelPickerTarget = target;
  renderModelPopover(target);
  pop.classList.remove("hidden");
  btn.classList.add("is-open");
  btn.setAttribute("aria-expanded", "true");
}

function toggleReasoningPopover() {
  const pop = $("chat-reasoning-popover");
  const btn = $("btn-chat-reasoning");
  if (!pop || !btn) return;
  const wasOpen = !pop.classList.contains("hidden");
  closeAllChatPopovers();
  if (wasOpen) return;

  renderReasoningPopover();
  pop.classList.remove("hidden");
  btn.classList.add("is-open");
  btn.setAttribute("aria-expanded", "true");
}

function toggleOptsPopover() {
  const pop = $("chat-opts-popover");
  const btn = $("btn-chat-opts");
  if (!pop || !btn) return;
  const wasOpen = !pop.classList.contains("hidden");
  closeAllChatPopovers();
  if (wasOpen) return;

  pop.classList.remove("hidden");
  btn.classList.add("is-open");
  btn.setAttribute("aria-expanded", "true");
}

function toggleMorePopover() {
  const pop = $("chat-more-popover");
  const btn = $("btn-chat-more-menu");
  if (!pop || !btn) return;
  const wasOpen = !pop.classList.contains("hidden");
  closeAllChatPopovers();
  if (wasOpen) return;

  const session = activeSessionData.session;
  const hasSaved = !isDraftSession && Boolean(session?.id);
  const hasMsgs = activeSessionData.messages.length > 0;
  const pinBtn = $("btn-chat-menu-pin");
  if (pinBtn) {
    pinBtn.textContent = session?.pinned
      ? t("chat.unpin_session", "取消置顶")
      : t("chat.pin_session", "置顶");
    pinBtn.disabled = !hasSaved;
  }
  const delBtn = $("btn-chat-menu-delete");
  if (delBtn) delBtn.disabled = !hasSaved;
  const renBtn = $("btn-chat-menu-rename");
  if (renBtn) renBtn.disabled = !hasSaved;
  for (const expId of ["btn-chat-menu-export", "btn-chat-menu-export-json", "btn-chat-menu-export-txt"]) {
    const el = $(expId);
    if (el) el.disabled = !hasSaved || !hasMsgs;
  }
  const clrBtn = $("btn-chat-clear");
  if (clrBtn) clrBtn.disabled = !hasMsgs || hasActiveStream();

  pop.classList.remove("hidden");
  btn.classList.add("is-open");
  btn.setAttribute("aria-expanded", "true");
}

function syncOptsOverrideIndicator() {
  const temp = String($("chat-temp")?.value || "0.7").trim();
  const maxTok = String($("chat-max-tokens")?.value || "").trim();
  const sys = String($("chat-system")?.value || "").trim();
  const hasOverride = (temp !== "" && temp !== "0.7") || Boolean(maxTok) || Boolean(sys);
  $("chat-opts-dot")?.classList.toggle("hidden", !hasOverride);
}

function toggleCompareMode() {
  closeAllChatPopovers();
  if (!hasAvailableChatModel()) return;
  if (state.chatCompareMode) {
    state.chatCompareMode = false;
    state.chatModelB = "";
    syncChatModelReadiness();
    persistSelectedModels();
    return;
  }
  state.chatCompareMode = true;
  if (!state.chatModelB || state.chatModelB === state.chatModelA) {
    state.chatModelB = defaultLocalChatModel(state.chatModelA);
  }
  syncChatModelReadiness();
  persistSelectedModels();
  if (!state.chatModelB) {
    toggleModelPopover("B");
  }
}

function openModelCatalogFromChat() {
  closeAllChatPopovers();
  pendingComposerFocusOnReturn = true;
  hooks.switchView("models");
  const localTab = document.querySelector('#models-tabs .seg-tab[data-mtab="local"]');
  if (localTab) localTab.click();
}

export function retryChatSessionList() {
  refreshChatSessions(sidebarSearchQuery).catch(() => {});
}

async function createLightThumbnail(dataUrl, maxDim = 640, quality = 0.78) {
  if (!dataUrl || !dataUrl.startsWith("data:image/")) return null;
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx?.drawImage(img, 0, 0, w, h);
      try {
        const qualities = [quality, 0.62, 0.48];
        let encoded = null;
        for (const q of qualities) {
          encoded = canvas.toDataURL("image/jpeg", q);
          if (encoded.length <= 140_000) break;
        }
        resolve(encoded && encoded.length <= MAX_THUMB_CHARS ? encoded : null);
      } catch {
        resolve(null);
      }
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

function chatErrorFields(val) {
  if (!val?.error) return {};
  return {
    error: true,
    errorMessage: String(val.errorMessage || "").slice(0, 500),
    errorStatus: Number(val.errorStatus) || undefined,
    errorDetail: {
      code: String(val.errorDetail?.code || "").slice(0, 64),
      retryable:
        typeof val.errorDetail?.retryable === "boolean" ? val.errorDetail.retryable : undefined,
      hint: String(val.errorDetail?.hint || "").slice(0, 500),
    },
  };
}

function parseJsonSafe(raw) {
  if (!raw) return null;
  if (typeof raw === "object") return raw;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

function nodeCompare(node) {
  return parseJsonSafe(node?.compare_json || node?.compare);
}

function nodeError(node) {
  if (node?.error === true) {
    return chatErrorFields(node);
  }
  const parsed = parseJsonSafe(node?.error_json);
  if (parsed && parsed.error) {
    return chatErrorFields({
      error: true,
      errorMessage: parsed.errorMessage ?? parsed.message ?? "",
      errorStatus: parsed.errorStatus,
      errorDetail: parsed.errorDetail,
    });
  }
  return null;
}

export function buildActiveBranch(messages, activeLeafId) {
  const list = Array.isArray(messages) ? messages : [];
  const byId = new Map();
  const childrenByParent = new Map();
  for (const m of list) {
    byId.set(m.id, m);
    const pKey = m.parent_id || "__root__";
    if (!childrenByParent.has(pKey)) childrenByParent.set(pKey, []);
    childrenByParent.get(pKey).push(m);
  }
  if (!list.length) {
    return { path: [], byId, childrenByParent };
  }
  let cur = (activeLeafId && byId.get(activeLeafId)) || list[list.length - 1];
  const path = [];
  const visited = new Set();
  while (cur && !visited.has(cur.id)) {
    visited.add(cur.id);
    path.push(cur);
    cur = cur.parent_id ? byId.get(cur.parent_id) : null;
  }
  path.reverse();
  return { path, byId, childrenByParent };
}

function findLatestDescendantLeaf(messages, startNodeId) {
  const { byId, childrenByParent } = buildActiveBranch(messages, startNodeId);
  let cur = byId.get(startNodeId);
  const visited = new Set();
  while (cur && !visited.has(cur.id)) {
    visited.add(cur.id);
    const kids = childrenByParent.get(cur.id);
    if (!kids || !kids.length) break;
    cur = kids[kids.length - 1];
  }
  return cur ? cur.id : startNodeId;
}

function getAncestorsIncluding(messages, nodeId) {
  if (!nodeId) return [];
  return buildActiveBranch(messages, nodeId).path;
}

export function buildHistoryMessagesFromTurns(turns) {
  const list = Array.isArray(turns) ? turns : [];
  let imgCount = 0;
  const result = [];
  for (let i = list.length - 1; i >= 0; i--) {
    const turn = list[i];
    const text = turn.content !== undefined ? turn.content : turn.text || "";
    const thumb = turn.thumb_data || turn.thumb || null;
    const errObj = nodeError(turn);
    if (turn.role === "user") {
      const imgUrl = turn.fullImage || thumb;
      if (imgUrl && imgCount < MAX_HISTORY_IMAGES) {
        imgCount += 1;
        result.unshift({
          role: "user",
          content: [
            { type: "text", text: text || "Describe this image." },
            { type: "image_url", image_url: { url: imgUrl } },
          ],
        });
      } else {
        result.unshift({ role: "user", content: text || "[image]" });
      }
    } else if (turn.role === "assistant" && text && !errObj) {
      // NEVER mix reasoning into chatHistory, and never include broken/failed turns!
      result.unshift({ role: "assistant", content: text });
    }
  }
  return result.slice(-MAX_CONTEXT_MESSAGES);
}

export function rebuildChatHistoryFromSession(sessionOrData) {
  if (Array.isArray(sessionOrData?.turns)) {
    state.chatHistory = buildHistoryMessagesFromTurns(sessionOrData.turns);
    return state.chatHistory;
  }
  const messages = sessionOrData?.messages || activeSessionData.messages || [];
  const leafId = sessionOrData?.session?.active_leaf_id ?? activeSessionData.session?.active_leaf_id;
  const { path } = buildActiveBranch(messages, leafId);
  state.chatHistory = buildHistoryMessagesFromTurns(path);
  return state.chatHistory;
}

function saveActiveSessionIdLocal(id) {
  try {
    if (id) localStorage.setItem(ACTIVE_SESSION_KEY, id);
    else localStorage.removeItem(ACTIVE_SESSION_KEY);
  } catch {
    // noop
  }
}

async function migrateLegacyLocalStorageOnce() {
  let raw = null;
  try {
    if (localStorage.getItem(MIGRATED_FLAG_KEY) === "1") return 0;
    raw = localStorage.getItem(LEGACY_SESSIONS_KEY);
  } catch {
    return 0;
  }
  if (!raw) {
    try {
      localStorage.setItem(MIGRATED_FLAG_KEY, "1");
    } catch {
      // noop
    }
    return 0;
  }

  let parsed = [];
  try {
    parsed = JSON.parse(raw);
  } catch {
    try {
      localStorage.removeItem(LEGACY_SESSIONS_KEY);
      localStorage.setItem(MIGRATED_FLAG_KEY, "1");
    } catch {
      // noop
    }
    return 0;
  }

  if (!Array.isArray(parsed) || !parsed.length) {
    try {
      localStorage.removeItem(LEGACY_SESSIONS_KEY);
      localStorage.setItem(MIGRATED_FLAG_KEY, "1");
    } catch {
      // noop
    }
    return 0;
  }

  let migratedCount = 0;
  let lastMigratedId = null;
  // Import oldest-first so newest ends up on top by updated_at
  for (let i = parsed.length - 1; i >= 0; i--) {
    const legacy = parsed[i];
    const turns = Array.isArray(legacy?.turns) ? legacy.turns : [];
    if (!turns.length) continue;
    const messages = turns.map((turn) => ({
      role: turn.role === "assistant" ? "assistant" : "user",
      content: String(turn.text || ""),
      reasoning: turn.reasoning ? String(turn.reasoning) : null,
      model: turn.model || null,
      metrics: turn.metrics || null,
      compare_json: turn.compare ? JSON.stringify(turn.compare) : null,
      thumb_data: turn.thumb || null,
      error_json: turn.error
        ? JSON.stringify({ error: true, message: turn.errorMessage || "" })
        : null,
    }));
    const updatedIso =
      typeof legacy.updatedAt === "number" && Number.isFinite(legacy.updatedAt) && legacy.updatedAt > 0
        ? new Date(legacy.updatedAt).toISOString()
        : undefined;
    const resp = await apiJson("/api/chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: String(legacy.title || "").slice(0, 200),
        updated_at: updatedIso,
        created_at: updatedIso,
        messages,
      }),
    });
    if (resp?.session?.id) {
      lastMigratedId = resp.session.id;
      migratedCount += 1;
    }
  }

  try {
    localStorage.removeItem(LEGACY_SESSIONS_KEY);
    localStorage.setItem(MIGRATED_FLAG_KEY, "1");
    if (lastMigratedId) localStorage.setItem(ACTIVE_SESSION_KEY, lastMigratedId);
  } catch {
    // noop
  }

  if (migratedCount > 0) {
    showToast({
      message: t(
        "chat.migrated_toast",
        { n: migratedCount },
        `已将 ${migratedCount} 条本地会话迁移至 SQLite`
      ),
      type: "ok",
      durationMs: 3600,
    });
  }
  return migratedCount;
}

async function refreshChatSessions(query = sidebarSearchQuery) {
  const params = new URLSearchParams({ limit: "100", offset: "0" });
  if (query && query.trim()) params.set("q", query.trim());
  const data = await apiJson(`/api/chats?${params.toString()}`);
  state.chatSessions = Array.isArray(data?.sessions) ? data.sessions : [];
  renderChatSidebar();
  return state.chatSessions;
}

function syncSessionInputsFromActive() {
  const sysInput = $("chat-system");
  if (sysInput) {
    sysInput.value = activeSessionData.session?.system_prompt || "";
  }
  const modelA = activeSessionData.session?.model_a;
  if (modelA && getChatEntry(modelA)) {
    state.chatModelA = modelA;
  }
  const modelB = activeSessionData.session?.model_b || "";
  if (modelB && getChatEntry(modelB) && modelB !== state.chatModelA) {
    state.chatModelB = modelB;
    state.chatCompareMode = true;
  } else if (!modelB) {
    state.chatModelB = "";
    state.chatCompareMode = false;
  }
  syncChatModelReadiness();
  syncOptsOverrideIndicator();
  syncTopbarTitle();
}

async function loadChatSessionById(id) {
  const data = await apiJson(`/api/chats/${encodeURIComponent(id)}`);
  activeSessionData = {
    session: data.session,
    messages: Array.isArray(data.messages) ? data.messages : [],
  };
  isDraftSession = false;
  state.activeChatSessionId = data.session.id;
  saveActiveSessionIdLocal(data.session.id);
  syncSessionInputsFromActive();
  renderChatSidebar();
  renderActiveSessionFeed();
  return activeSessionData;
}

async function ensureActiveSessionOnServer({ title = "" } = {}) {
  if (!isDraftSession && activeSessionData.session?.id) {
    return activeSessionData.session;
  }
  const sys = $("chat-system")?.value || activeSessionData.session?.system_prompt || "";
  const modelA = String(state.chatModelA || "").trim() || null;
  const modelB = state.chatCompareMode ? String(state.chatModelB || "").trim() || null : null;
  const data = await apiJson("/api/chats", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: title || activeSessionData.session?.title || "",
      system_prompt: sys,
      model_a: modelA,
      model_b: modelB,
    }),
  });
  activeSessionData = {
    session: data.session,
    messages: Array.isArray(data.messages) ? data.messages : [],
  };
  isDraftSession = false;
  state.activeChatSessionId = data.session.id;
  saveActiveSessionIdLocal(data.session.id);
  syncTopbarTitle();
  await refreshChatSessions();
  return data.session;
}

async function initChatSessions() {
  if (chatInitPromise) return chatInitPromise;
  chatInitPromise = (async () => {
    try {
      await migrateLegacyLocalStorageOnce();
      const sessions = await refreshChatSessions("");
      const savedId = localStorage.getItem(ACTIVE_SESSION_KEY);
      const target =
        (savedId && sessions.find((s) => s.id === savedId)) || sessions[0] || null;
      if (target) {
        await loadChatSessionById(target.id);
      } else {
        activeSessionData = { session: makeDraftSession(), messages: [] };
        isDraftSession = true;
        state.activeChatSessionId = null;
        syncSessionInputsFromActive();
        renderChatSidebar();
        renderActiveSessionFeed();
      }
    } catch (err) {
      console.warn("Failed to initialize chat sessions from SQLite:", err);
      renderChatSidebar();
      renderActiveSessionFeed();
    }
  })();
  return chatInitPromise;
}

function classifySessionGroup(session, startOfTodayMs, sevenDaysAgoMs) {
  if (session.pinned) return "pinned";
  const ts = Date.parse(session.updated_at || session.created_at || "") || 0;
  if (ts >= startOfTodayMs) return "today";
  if (ts >= sevenDaysAgoMs) return "7d";
  return "earlier";
}

function syncTopbarTitle() {
  const titleEl = $("chat-active-title");
  if (!titleEl) return;
  const label = activeSessionData.session?.title || t("chat.new_session", "新对话");
  titleEl.textContent = label;
  const btn = $("btn-chat-title");
  if (btn) btn.title = label;
}

export function renderChatSidebar() {
  const listEl = $("chat-session-list");
  if (!listEl) return;
  const sessions = Array.isArray(state.chatSessions) ? state.chatSessions : [];
  if (!sessions.length) {
    const emptyText = sidebarSearchQuery.trim()
      ? t("chat.search_empty", "未找到匹配的会话")
      : t("chat.no_sessions", "暂无已保存会话");
    listEl.innerHTML = `<div class="chat-session-empty">${escapeHtml(emptyText)}</div>`;
    syncTopbarTitle();
    return;
  }

  const now = new Date();
  const startOfTodayMs = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const sevenDaysAgoMs = startOfTodayMs - 7 * 86_400_000;

  const groupOrder = [
    { key: "pinned", label: t("chat.group_pinned", "已置顶") },
    { key: "today", label: t("chat.group_today", "今天") },
    { key: "7d", label: t("chat.group_7d", "近 7 天") },
    { key: "earlier", label: t("chat.group_earlier", "更早") },
  ];
  const buckets = { pinned: [], today: [], "7d": [], earlier: [] };
  for (const s of sessions) {
    buckets[classifySessionGroup(s, startOfTodayMs, sevenDaysAgoMs)].push(s);
  }

  let html = "";
  let globalIdx = 0;
  for (const g of groupOrder) {
    const rows = buckets[g.key];
    if (!rows.length) continue;
    html += `<div class="chat-session-group-label">${escapeHtml(g.label)}</div>`;
    for (const s of rows) {
      globalIdx += 1;
      const isActive = !isDraftSession && s.id === state.activeChatSessionId;
      const title = s.title || t("chat.untitled_session", { n: globalIdx }, `会话 ${globalIdx}`);
      const isRenaming = renamingSessionId === s.id;
      const pinTitle = s.pinned ? t("chat.unpin_session", "取消置顶") : t("chat.pin_session", "置顶");
      const renTitle = t("chat.rename_session", "重命名");
      const delTitle = t("chat.delete_session", "删除会话");
      html += `<div class="chat-session-item${isActive ? " is-active" : ""}" role="listitem" data-session-id="${escapeAttr(s.id)}">
        <span class="chat-session-title" title="${escapeAttr(title)}">${
          isRenaming
            ? `<input type="text" class="chat-session-rename-input" data-rename-input="${escapeAttr(s.id)}" value="${escapeAttr(s.title || "")}" placeholder="${escapeAttr(t("chat.rename_placeholder", "输入会话标题..."))}" />`
            : escapeHtml(title)
        }</span>
        <div class="chat-session-actions">
          <button type="button" class="chat-session-act-btn${s.pinned ? " is-pinned" : ""}" data-sess-pin="${escapeAttr(s.id)}" title="${escapeAttr(pinTitle)}" aria-label="${escapeAttr(pinTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="${s.pinned ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>
          </button>
          <button type="button" class="chat-session-act-btn" data-sess-rename="${escapeAttr(s.id)}" title="${escapeAttr(renTitle)}" aria-label="${escapeAttr(renTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
          </button>
          <button type="button" class="chat-session-act-btn is-danger" data-sess-delete="${escapeAttr(s.id)}" title="${escapeAttr(delTitle)}" aria-label="${escapeAttr(delTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>
          </button>
        </div>
      </div>`;
    }
  }
  listEl.innerHTML = html;
  syncTopbarTitle();

  if (renamingSessionId) {
    const inp = listEl.querySelector(`input[data-rename-input="${CSS.escape(renamingSessionId)}"]`);
    if (inp) {
      inp.focus();
      inp.select();
    }
  }
}

// Backward-compatible export for web/app.js
export function renderSessionSelect() {
  renderChatSidebar();
}

function isNarrowChatViewport() {
  return window.innerWidth <= 1120;
}

function applyChatRailState() {
  const ws = $("chat-workspace");
  const toggleBtn = $("btn-chat-rail-toggle");
  if (!ws) return;
  const mobile = isNarrowChatViewport();
  const open = mobile ? ws.classList.contains("is-rail-open-mobile") : !state.chatRailCollapsed;
  ws.classList.toggle("is-rail-open-mobile", mobile && open);
  ws.classList.toggle("is-rail-collapsed", !mobile && !open);
  $("chat-rail-backdrop")?.classList.toggle("hidden", !mobile || !open);
  toggleBtn?.setAttribute("aria-expanded", String(open));
  const rail = $("chat-rail");
  if (rail) {
    if (!open && rail.contains(document.activeElement)) toggleBtn?.focus();
    rail.inert = !open;
  }
}

function closeMobileChatSidebar() {
  $("chat-workspace")?.classList.remove("is-rail-open-mobile");
  applyChatRailState();
}

function toggleChatSidebar() {
  if (isNarrowChatViewport()) {
    $("chat-workspace")?.classList.toggle("is-rail-open-mobile");
  } else {
    state.chatRailCollapsed = !state.chatRailCollapsed;
    try {
      localStorage.setItem(RAIL_COLLAPSED_KEY, String(state.chatRailCollapsed));
    } catch {
      // noop
    }
  }
  applyChatRailState();
}

async function downloadExportUrl(url, fallbackFilename, formatLabel) {
  try {
    const resp = await fetch(url, {
      credentials: "same-origin",
      headers: authHeaders(),
    });
    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData?.error?.message || `HTTP ${resp.status}`);
    }
    const cd = resp.headers.get("content-disposition") || "";
    const match = cd.match(/filename="([^"]+)"/i);
    const filename = match ? match[1] : fallbackFilename;
    const blob = await resp.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
    showToast({
      message: t("chat.exported_toast", { format: formatLabel }, `已导出 ${formatLabel}`),
      type: "ok",
      durationMs: 2200,
    });
  } catch (err) {
    showToast({ message: err?.message || "Export failed", type: "error" });
  }
}

function updateJumpPill() {
  const feed = $("chat-feed");
  const pill = $("btn-chat-jump");
  if (!feed || !pill) return;
  const distFromBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight;
  autoScrollLocked = distFromBottom > 32;
  pill.classList.toggle("hidden", !autoScrollLocked);
}

function scrollFeedToBottom(force = false) {
  const feed = $("chat-feed");
  if (!feed) return;
  if (force || !autoScrollLocked) {
    feed.scrollTop = feed.scrollHeight;
    if (force) {
      autoScrollLocked = false;
      $("btn-chat-jump")?.classList.add("hidden");
    }
  }
}

function syncWelcomeText() {
  const titleEl = $("chat-welcome-title");
  const subEl = $("chat-welcome-sub");
  if (!titleEl || !subEl) return;
  const hasModels = hasAvailableChatModel();
  if (hasModels) {
    titleEl.textContent = t("chat.welcome_heading", "有什么可以帮你的？");
    subEl.textContent = t(
      "chat.empty_sub",
      "输入问题、粘贴或拖入图片开始对话，可在下方直接切换模型与思考深度。"
    );
  } else {
    titleEl.textContent = t("chat.empty_title_unconfigured", "尚未加载可用对话模型");
    subEl.textContent = t(
      "chat.empty_sub_unconfigured",
      "请先前往「模型中心」加载本地模型或配置远端对话节点，返回后即可开始对话。"
    );
  }
}

function setEmptyLayoutState(isEmpty) {
  $("chat-main")?.classList.toggle("is-empty", Boolean(isEmpty));
  $("chat-welcome")?.classList.toggle("hidden", !isEmpty);
  $("chat-starter-row")?.classList.toggle("hidden", !isEmpty);
  if (isEmpty) {
    $("btn-chat-jump")?.classList.add("hidden");
  }
}

function renderEmptyFeed() {
  const feed = $("chat-feed");
  if (feed) feed.innerHTML = "";
  setEmptyLayoutState(true);
  syncWelcomeText();
}

export function refreshChatLocale() {
  syncChatReasoningOptions();
  renderChatSidebar();
  syncChatModelReadiness();
  if (!hasActiveStream()) {
    renderActiveSessionFeed();
  }
}

function clearCardErrorBanner(card) {
  card.box.classList.remove("is-error");
  card.actionsEl?.classList.remove("hidden");
  card.box.querySelector(".msg-error-banner")?.remove();
}

function renderCardErrorBanner(card, failure, { retryAction = "regen", compareSide = null } = {}) {
  clearCardErrorBanner(card);
  card.box.classList.add("is-error");
  card.actionsEl?.classList.toggle("hidden", !card.box.dataset.rawText);
  const { errorMessage, errorStatus, errorDetail } =
    typeof failure === "string" ? { errorMessage: failure } : failure || {};
  const missingModel = errorStatus === 404 || errorDetail?.code === "model_not_found";
  const hint = missingModel ? t("error.model_hint") : recoveryHint(errorStatus, errorDetail);
  const banner = document.createElement("div");
  banner.className = "msg-error-banner";
  banner.setAttribute("role", "alert");
  const sideAttr = compareSide ? ` data-compare-side="${escapeAttr(compareSide)}"` : "";
  let action = "";
  if (errorStatus === 401) {
    action = `<button type="button" class="btn-soft" data-open-settings>${escapeHtml(t("action.update_token"))}</button>`;
  } else if (missingModel) {
    action = `<button type="button" class="btn-soft" data-chat-configure>${escapeHtml(t("chat.configure_models"))}</button>`;
  } else if (errorDetail?.retryable ?? (!errorStatus || errorStatus >= 500 || errorStatus === 429 || errorStatus === 408)) {
    action = `<button type="button" class="msg-action-btn is-retry" data-chat-retry="${escapeAttr(retryAction)}"${sideAttr}>${escapeHtml(t("chat.retry"))}</button>`;
  }
  banner.innerHTML = `<span class="inline-error-copy msg-error-text">${escapeHtml(errorMessage || t("status.failed"))}<span>${escapeHtml(hint)}</span></span>${action}`;
  if (card.actionsEl && card.actionsEl.parentNode === card.box) {
    card.box.insertBefore(banner, card.actionsEl);
  } else {
    card.box.appendChild(banner);
  }
}

function populateAssistantCard(card, val, { retryAction = "regen", compareSide = null } = {}) {
  card.metricsEl.textContent = val?.metrics || "";
  if (val?.reasoning) {
    card.thinkingDetails.classList.remove("hidden");
    card.thinkingBody.textContent = val.reasoning;
  } else {
    card.thinkingDetails.classList.add("hidden");
    card.thinkingBody.textContent = "";
  }
  const text = val?.content ?? val?.text ?? "";
  card.bodyEl.innerHTML = text ? renderMarkdown(text) : "";
  card.box.dataset.rawText = text;
  const errObj = nodeError(val);
  if (errObj) {
    renderCardErrorBanner(card, errObj, {
      retryAction,
      compareSide,
    });
  } else {
    clearCardErrorBanner(card);
  }
}

function buildBranchNavHtml(node, siblings) {
  if (!Array.isArray(siblings) || siblings.length <= 1) return "";
  const idx = siblings.findIndex((s) => s.id === node.id);
  if (idx < 0) return "";
  const prevId = idx > 0 ? siblings[idx - 1].id : "";
  const nextId = idx < siblings.length - 1 ? siblings[idx + 1].id : "";
  return `<span class="msg-branch-nav">
    <button type="button" class="msg-branch-btn" data-branch-switch="${escapeAttr(prevId)}" ${!prevId ? "disabled" : ""} title="${escapeAttr(t("chat.branch_prev", "上一版本"))}" aria-label="${escapeAttr(t("chat.branch_prev", "上一版本"))}">‹</button>
    <span>${idx + 1} / ${siblings.length}</span>
    <button type="button" class="msg-branch-btn" data-branch-switch="${escapeAttr(nextId)}" ${!nextId ? "disabled" : ""} title="${escapeAttr(t("chat.branch_next", "下一版本"))}" aria-label="${escapeAttr(t("chat.branch_next", "下一版本"))}">›</button>
  </span>`;
}

function attachComparePickButtons(node, cmp, cardA, cardB) {
  if (!cmp) return;

  const btnA = document.createElement("button");
  btnA.type = "button";
  btnA.className = "msg-action-btn is-pick";
  btnA.dataset.pickSide = "A";

  const btnB = document.createElement("button");
  btnB.type = "button";
  btnB.className = "msg-action-btn is-pick";
  btnB.dataset.pickSide = "B";

  const syncPickedUi = () => {
    const picked = cmp.picked;
    const canPickA = Boolean(cmp.valA?.content);
    const canPickB = Boolean(cmp.valB?.content);
    btnA.disabled = !canPickA;
    btnB.disabled = !canPickB;
    cardA.box.classList.toggle("is-picked", picked === "A");
    cardB.box.classList.toggle("is-picked", picked === "B");
    btnA.classList.toggle("is-selected", picked === "A");
    btnB.classList.toggle("is-selected", picked === "B");
    btnA.textContent =
      picked === "A"
        ? t("chat.picked_badge", { side: "A" }, "✓ 已选用模型 A")
        : t("chat.use_model_a", "采用模型 A");
    btnB.textContent =
      picked === "B"
        ? t("chat.picked_badge", { side: "B" }, "✓ 已选用模型 B")
        : t("chat.use_model_b", "采用模型 B");
  };

  const applyPick = async (side, modelId, val) => {
    if (!val?.content) return;
    cmp.picked = side;
    const compareJsonStr = JSON.stringify(cmp);
    node.compare_json = compareJsonStr;
    node.content = val.content || "";
    node.reasoning = val.reasoning || null;
    node.model = modelId || null;
    node.metrics = val.metrics || null;
    node.error_json =
      val.error && !val.content
        ? JSON.stringify({ error: true, message: val.errorMessage || "" })
        : null;
    syncPickedUi();
    rebuildChatHistoryFromSession(activeSessionData);

    const sid = activeSessionData.session?.id;
    if (sid && node.id) {
      try {
        await apiJson(
          `/api/chats/${encodeURIComponent(sid)}/messages/${encodeURIComponent(node.id)}`,
          {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              content: node.content,
              reasoning: node.reasoning,
              model: node.model,
              metrics: node.metrics,
              compare_json: compareJsonStr,
              error_json: node.error_json,
            }),
          }
        );
      } catch (err) {
        console.warn("Failed to persist compare pick:", err);
      }
    }

    showToast({
      message: t(
        "chat.picked_model",
        { model: String(modelId || "").split("/").pop() },
        `已选用 ${String(modelId || "").split("/").pop()} 继续对话`
      ),
      type: "ok",
      durationMs: 2200,
    });
  };

  btnA.addEventListener("click", () => applyPick("A", cmp.modelA, cmp.valA));
  btnB.addEventListener("click", () => applyPick("B", cmp.modelB, cmp.valB));

  cardA.actionsEl.prepend(btnA);
  cardB.actionsEl.prepend(btnB);
  syncPickedUi();
}

export function extractCleanPromptFromMessage(rawText) {
  let text = String(rawText ?? "");
  text = text.replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, "");
  text = text.replace(/<think\b[^>]*>[\s\S]*$/gi, "");
  text = text.trim();
  const fenceMatch = text.match(/^(?:`{3,}|~{3,})[^\n]*\r?\n([\s\S]*?)\r?\n(?:`{3,}|~{3,})[ \t]*$/);
  if (fenceMatch) {
    text = fenceMatch[1].trim();
  }
  return text.replace(/\n{3,}/g, "\n\n").trim();
}

function createAssistantMessageCard(
  modelId,
  { msgId = "", parentId = "", siblings = null, node = null, showRegenerate = true, streaming = false } = {}
) {
  const box = document.createElement("div");
  box.className = streaming ? "msg is-streaming" : "msg";
  if (msgId) box.dataset.msgId = msgId;
  if (parentId) box.dataset.parentId = parentId;
  const shortName = String(modelId || "Model").split("/").pop();
  const branchNav = node && siblings ? buildBranchNavHtml(node, siblings) : "";
  box.innerHTML = `
    <div class="msg-head">
      <strong>${escapeHtml(shortName)}</strong>
      <span class="msg-metrics">...</span>
    </div>
    <details class="thinking-block hidden">
      <summary>${escapeHtml(t("chat.thinking_label", "思考过程"))}</summary>
      <div class="thinking-body"></div>
    </details>
    <div class="msg-body md-body"></div>
    <div class="msg-actions">
      ${branchNav}
      <button type="button" class="msg-action-btn" data-chat-copy>${escapeHtml(t("chat.copy_msg", "复制"))}</button>
      ${showRegenerate ? `<button type="button" class="msg-action-btn" data-chat-regen>${escapeHtml(t("chat.regenerate", "重新生成"))}</button>` : ""}
      ${msgId ? `<button type="button" class="msg-action-btn" data-chat-fork>${escapeHtml(t("chat.fork", "分叉"))}</button>` : ""}
      <span class="msg-handoff-group">
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="image">${escapeHtml(t("chat.send_to_image", "生图"))}</button>
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="video">${escapeHtml(t("chat.send_to_video", "视频"))}</button>
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="music">${escapeHtml(t("chat.send_to_music", "音乐"))}</button>
      </span>
    </div>`;
  return {
    box,
    metricsEl: box.querySelector(".msg-metrics"),
    thinkingDetails: box.querySelector(".thinking-block"),
    thinkingBody: box.querySelector(".thinking-body"),
    bodyEl: box.querySelector(".msg-body"),
    actionsEl: box.querySelector(".msg-actions"),
  };
}

function createUserMessageCard(node, siblings = null) {
  const div = document.createElement("div");
  div.className = "msg user";
  if (node.id) div.dataset.msgId = node.id;
  if (node.parent_id) div.dataset.parentId = node.parent_id;
  div.dataset.rawText = node.content || "";
  const thumb = node.thumb_data || node.thumb || null;
  const thumbHtml = thumb ? `<img class="msg-thumb" src="${escapeAttr(thumb)}" alt="attached" />` : "";
  const branchNav = siblings ? buildBranchNavHtml(node, siblings) : "";
  div.innerHTML = `${thumbHtml}<div class="msg-body"></div>
    <div class="msg-actions">
      ${branchNav}
      <button type="button" class="msg-action-btn" data-chat-edit>${escapeHtml(t("chat.edit_msg", "编辑"))}</button>
      ${node.id ? `<button type="button" class="msg-action-btn" data-chat-fork>${escapeHtml(t("chat.fork", "分叉"))}</button>` : ""}
      <button type="button" class="msg-action-btn" data-chat-copy>${escapeHtml(t("chat.copy_msg", "复制"))}</button>
    </div>`;
  div.querySelector(".msg-body").textContent =
    node.content || t("chat.attached_image_tag", "[已附图片]");
  return div;
}

function renderActiveSessionFeed() {
  const feed = $("chat-feed");
  if (!feed) return;
  const { path, childrenByParent } = buildActiveBranch(
    activeSessionData.messages,
    activeSessionData.session?.active_leaf_id
  );
  state.chatHistory = buildHistoryMessagesFromTurns(path);

  if (!path.length) {
    renderEmptyFeed();
    return;
  }

  setEmptyLayoutState(false);
  feed.innerHTML = "";
  for (const node of path) {
    const pKey = node.parent_id || "__root__";
    const siblings = childrenByParent.get(pKey) || [node];

    if (node.role === "user") {
      feed.appendChild(createUserMessageCard(node, siblings));
      for (const [model, failure] of node.failedDraft || []) {
        const card = createAssistantMessageCard(model, { parentId: node.id });
        populateAssistantCard(card, failure);
        feed.appendChild(card.box);
      }
      continue;
    }

    const cmp = nodeCompare(node);
    if (cmp && cmp.modelA && cmp.modelB) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      wrap.dataset.msgId = node.id;
      if (node.parent_id) wrap.dataset.parentId = node.parent_id;
      const cardA = createAssistantMessageCard(cmp.modelA, {
        msgId: node.id,
        parentId: node.parent_id || "",
        siblings,
        node,
        showRegenerate: true,
      });
      const cardB = createAssistantMessageCard(cmp.modelB, {
        msgId: node.id,
        parentId: node.parent_id || "",
        showRegenerate: true,
      });
      cardA.box.dataset.compareSide = "A";
      cardB.box.dataset.compareSide = "B";
      populateAssistantCard(cardA, cmp.valA, { retryAction: "compare", compareSide: "A" });
      populateAssistantCard(cardB, cmp.valB, { retryAction: "compare", compareSide: "B" });
      attachComparePickButtons(node, cmp, cardA, cardB);
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
    } else {
      const card = createAssistantMessageCard(node.model || "Assistant", {
        msgId: node.id,
        parentId: node.parent_id || "",
        siblings,
        node,
        showRegenerate: true,
      });
      populateAssistantCard(card, node, { retryAction: "regen" });
      feed.appendChild(card.box);
    }
  }
  scrollFeedToBottom(true);
}

export function setAttachedImage(dataUrl, filename = "image.png") {
  if (!dataUrl || !String(dataUrl).startsWith("data:image/")) return;
  state.attachedImageDataUrl = dataUrl;
  const p = $("chat-image-preview");
  if (!p) return;
  p.classList.remove("hidden");
  p.innerHTML = `<img src="${escapeAttr(dataUrl)}" alt="preview" /><span>${escapeHtml(filename)}</span><button type="button" class="link-btn" id="btn-rm-img" data-i18n="action.remove">${escapeHtml(t("action.remove", "移除"))}</button>`;
  $("btn-rm-img")?.addEventListener("click", clearAttachedImage);
}

export function clearAttachedImage() {
  state.attachedImageDataUrl = null;
  const input = $("chat-image-file");
  if (input) input.value = "";
  const p = $("chat-image-preview");
  if (p) {
    p.classList.add("hidden");
    p.innerHTML = "";
  }
}

function readImageFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read image"));
    reader.readAsDataURL(file);
  });
}

export async function streamCompletion(
  model,
  messages,
  card,
  signal,
  { retryAction = "regen", compareSide = null } = {}
) {
  const t0 = performance.now();
  let ttft = null;
  let content = "";
  let reasoning = "";
  let tokens = 0;
  let usageTokens = null;
  let reportedTps = null;
  let finishReason = null;
  let aborted = false;
  let failed = false;
  let rafId = null;
  let throttleTimer = null;
  let lastRenderAt = 0;
  let dirty = false;

  const formatMetrics = () => {
    const elapsedSec = Math.max(0.05, (performance.now() - t0) / 1000);
    const decodeSec = Math.max(0.05, elapsedSec - (ttft || 0) / 1000);
    const hasExactUsage = typeof usageTokens === "number" && usageTokens > 0;
    const hasReportedTps = typeof reportedTps === "number" && reportedTps > 0;
    const shown = hasExactUsage ? usageTokens : tokens;
    const estPrefix = hasExactUsage ? "" : "~";
    const speedPrefix = hasReportedTps || hasExactUsage ? "" : "~";
    const parts = [`TTFT ${ttft ?? "-"} ms`];
    if (shown > 0 || hasReportedTps) {
      const speed = hasReportedTps ? reportedTps : shown / decodeSec;
      parts.push(`${speedPrefix}${speed.toFixed(1)} tok/s`);
    }
    const estSuffix = !hasExactUsage && shown > 0 ? ` (${t("chat.estimated", "估算")})` : "";
    parts.push(`${estPrefix}${shown} tok${estSuffix}`);
    if (aborted) parts.push(t("chat.stopped", "已停止"));
    else if (finishReason === "length") parts.push(t("chat.truncated_limit", "达上限截断"));
    return parts.join(" · ");
  };

  const mdStream = createMarkdownStreamRenderer(card.bodyEl);

  const flushUi = (isFinal = false) => {
    rafId = null;
    if (throttleTimer) {
      clearTimeout(throttleTimer);
      throttleTimer = null;
    }
    if (!dirty) return;
    dirty = false;
    lastRenderAt = performance.now();
    if (reasoning) {
      card.thinkingDetails.classList.remove("hidden");
      card.thinkingBody.textContent = reasoning;
    }
    if (isFinal === true) mdStream.finalize(content);
    else mdStream.update(content);
    card.box.dataset.rawText = content;
    card.metricsEl.textContent = formatMetrics();
    scrollFeedToBottom(false);
  };

  const scheduleFlush = () => {
    dirty = true;
    const len = content.length + reasoning.length;
    const minIntervalMs = len > 16000 ? 160 : len > 4000 ? 80 : 0;
    if (minIntervalMs === 0) {
      if (!rafId) rafId = requestAnimationFrame(flushUi);
      return;
    }
    if (rafId || throttleTimer) return;
    const waitMs = Math.max(0, minIntervalMs - (performance.now() - lastRenderAt));
    if (waitMs === 0) {
      rafId = requestAnimationFrame(flushUi);
    } else {
      throttleTimer = setTimeout(() => {
        throttleTimer = null;
        if (!rafId) rafId = requestAnimationFrame(flushUi);
      }, waitMs);
    }
  };

  try {
    const modelMeta = getSelectedModelMeta(model);
    const chosenEffort = state.chatReasoning;
    const supportedEfforts = modelMeta?.reasoning_efforts;
    const effectiveReasoning =
      chosenEffort && (!Array.isArray(supportedEfforts) || supportedEfforts.includes(chosenEffort))
        ? chosenEffort
        : modelMeta?.default_reasoning_effort || "none";
    const reqPayload = {
      model,
      messages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("chat-temp")?.value || "0.7"),
      reasoning_effort: effectiveReasoning,
    };
    const rawMaxTokens = $("chat-max-tokens")?.value?.trim();
    if (rawMaxTokens) {
      const parsedMaxTokens = parseInt(rawMaxTokens, 10);
      if (Number.isFinite(parsedMaxTokens) && parsedMaxTokens > 0) {
        reqPayload.max_tokens = parsedMaxTokens;
      }
    }
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      credentials: "same-origin",
      signal,
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(reqPayload),
    });
    if (!resp.ok) throw await responseError(resp);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    const processSseLine = (raw) => {
      const line = raw.trim();
      if (!line.startsWith("data:")) return;
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") return;
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        return;
      }
      if (chunk?.error) throw apiError(chunk);
      if (chunk.usage?.completion_tokens) {
        usageTokens = chunk.usage.completion_tokens;
        dirty = true;
      }
      const tps = chunk.timings?.predicted_per_second ?? chunk.timings?.tokens_per_second;
      if (typeof tps === "number" && Number.isFinite(tps) && tps > 0) {
        reportedTps = tps;
        dirty = true;
      }
      const choice = chunk.choices?.[0];
      if (choice?.finish_reason) finishReason = choice.finish_reason;
      const delta = choice?.delta;
      if (!delta) return;
      const rPiece = delta.reasoning_content || "";
      const cPiece = delta.content || "";
      if (rPiece || cPiece) {
        if (ttft === null) ttft = Math.round(performance.now() - t0);
        if (rPiece) reasoning += rPiece;
        if (cPiece) content += cPiece;
        tokens += 1;
        scheduleFlush();
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const raw of lines) {
        processSseLine(raw);
      }
    }

    buf += decoder.decode();
    if (buf.trim()) {
      for (const raw of buf.split("\n")) {
        processSseLine(raw);
      }
      buf = "";
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      aborted = true;
    } else {
      failed = true;
      const failure = chatErrorFields({
        error: true,
        errorMessage: err.message || t("status.failed"),
        errorStatus: err.status,
        errorDetail: err.data?.error,
      });
      const hasPartial = content.length > 0;
      if (hasPartial || reasoning.length > 0) {
        if (reasoning) {
          card.thinkingDetails.classList.remove("hidden");
          card.thinkingBody.textContent = reasoning;
        }
        mdStream.finalize(content);
        card.box.dataset.rawText = content;
        card.metricsEl.textContent = hasPartial
          ? `${formatMetrics()} · ${t("chat.stream_interrupted", "输出中断")}`
          : t("status.failed", "失败");
      } else {
        card.metricsEl.textContent = err.status ? `HTTP ${err.status}` : t("status.failed");
      }
      renderCardErrorBanner(card, failure, { retryAction, compareSide });
      return {
        content,
        reasoning,
        metrics: card.metricsEl.textContent,
        ...failure,
        partial: hasPartial,
      };
    }
  } finally {
    if (throttleTimer) {
      clearTimeout(throttleTimer);
      throttleTimer = null;
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (!failed) {
      dirty = true;
      flushUi(true);
    }
    card.box.classList.remove("is-streaming");
  }

  return {
    content,
    reasoning,
    metrics: card.metricsEl.textContent,
    error: false,
    errorMessage: "",
    partial: false,
  };
}

function setStreamingUi(isStreaming, modelReady = validateChatPreflight().ok) {
  const send = $("btn-chat-send");
  if (send) send.disabled = isStreaming || !modelReady;
  $("btn-chat-stop")?.classList.toggle("hidden", !isStreaming);
}

export function stopActiveStreams() {
  for (const ctrl of activeControllers) {
    try {
      ctrl.abort();
    } catch {
      // noop
    }
  }
  activeControllers = [];
  setStreamingUi(false);
}

function buildPromptMessagesForUserNode(userNode, fullImageOverride = null) {
  const priorPath = userNode.parent_id
    ? getAncestorsIncluding(activeSessionData.messages, userNode.parent_id)
    : [];
  const priorHistory = buildHistoryMessagesFromTurns(priorPath);
  const messages = [];
  const sys = ($("chat-system")?.value ?? activeSessionData.session?.system_prompt ?? "").trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of priorHistory) messages.push(h);

  const imgUrl = fullImageOverride || userNode.fullImage || userNode.thumb_data || null;
  const userContent = imgUrl
    ? [
        { type: "text", text: userNode.content || "Describe this image." },
        { type: "image_url", image_url: { url: imgUrl } },
      ]
    : userNode.content || "";
  messages.push({ role: "user", content: userContent });
  return messages;
}

async function streamAssistantReplyForUserNode(userNode, { fullImage = null } = {}) {
  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return false;
  }
  const { modelA, modelB, isCompare } = preflight;
  const session = await ensureActiveSessionOnServer();
  const feed = $("chat-feed");
  if (feed.querySelector(".empty-canvas")) feed.innerHTML = "";

  const messages = buildPromptMessagesForUserNode(userNode, fullImage);
  const ctrlA = new AbortController();
  activeControllers = [ctrlA];
  setStreamingUi(true);
  scrollFeedToBottom(true);

  try {
    if (isCompare) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(modelA, {
        parentId: userNode.id,
        showRegenerate: true,
        streaming: true,
      });
      const cardB = createAssistantMessageCard(modelB, {
        parentId: userNode.id,
        showRegenerate: true,
        streaming: true,
      });
      cardA.box.dataset.compareSide = "A";
      cardB.box.dataset.compareSide = "B";
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
      scrollFeedToBottom(true);

      const ctrlB = new AbortController();
      activeControllers = [ctrlA, ctrlB];

      const [resA, resB] = await Promise.allSettled([
        streamCompletion(modelA, messages, cardA, ctrlA.signal, {
          retryAction: "compare",
          compareSide: "A",
        }),
        streamCompletion(modelB, messages, cardB, ctrlB.signal, {
          retryAction: "compare",
          compareSide: "B",
        }),
      ]);

      const valA =
        resA.status === "fulfilled"
          ? resA.value
          : {
              content: "",
              reasoning: "",
              metrics: t("status.failed", "失败"),
              error: true,
              errorMessage: "Stream error",
            };
      const valB =
        resB.status === "fulfilled"
          ? resB.value
          : {
              content: "",
              reasoning: "",
              metrics: t("status.failed", "失败"),
              error: true,
              errorMessage: "Stream error",
            };

      const bothEmptyFailed = Boolean(valA.error && !valA.content && valB.error && !valB.content);
      if (bothEmptyFailed) {
        userNode.failedDraft = [
          [modelA, valA],
          [modelB, valB],
        ];
        renderCardErrorBanner(cardA, valA, { retryAction: "regen" });
        renderCardErrorBanner(cardB, valB, { retryAction: "regen" });
      } else {
        const compare = {
          modelA,
          valA: {
            content: valA.content || "",
            reasoning: valA.reasoning || "",
            metrics: valA.metrics || "",
            ...chatErrorFields(valA),
          },
          modelB,
          valB: {
            content: valB.content || "",
            reasoning: valB.reasoning || "",
            metrics: valB.metrics || "",
            ...chatErrorFields(valB),
          },
          picked: null,
        };
        const primaryVal =
          !valA.error && valA.content ? valA : !valB.error && valB.content ? valB : valA;
        const primaryModel = primaryVal === valB ? modelB : modelA;
        const appended = await apiJson(
          `/api/chats/${encodeURIComponent(session.id)}/messages`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              parent_id: userNode.id,
              role: "assistant",
              content: primaryVal.content || valA.content || valB.content || "",
              reasoning: primaryVal.reasoning || null,
              model: primaryModel,
              metrics: primaryVal.metrics || null,
              compare_json: JSON.stringify(compare),
              error_json:
                valA.error && valB.error
                  ? JSON.stringify({
                      error: true,
                      message: valA.errorMessage || valB.errorMessage || "",
                    })
                  : null,
              set_active_leaf: true,
            }),
          }
        );
        activeSessionData.messages.push(appended.message);
        activeSessionData.session = appended.session;
        renderActiveSessionFeed();
      }
    } else {
      const card = createAssistantMessageCard(modelA, {
        parentId: userNode.id,
        streaming: true,
      });
      feed.appendChild(card.box);
      scrollFeedToBottom(true);

      const res = await streamCompletion(modelA, messages, card, ctrlA.signal, {
        retryAction: "regen",
      });
      if (res.error && !res.content) {
        userNode.failedDraft = [[modelA, res]];
        // Failed before any tokens arrived: do not store broken empty assistant turn
      } else {
        const appended = await apiJson(
          `/api/chats/${encodeURIComponent(session.id)}/messages`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              parent_id: userNode.id,
              role: "assistant",
              content: res.content || "",
              reasoning: res.reasoning || null,
              model: modelA,
              metrics: res.metrics || null,
              error_json: res.error ? JSON.stringify(chatErrorFields(res)) : null,
              set_active_leaf: true,
            }),
          }
        );
        activeSessionData.messages.push(appended.message);
        activeSessionData.session = appended.session;
        renderActiveSessionFeed();
      }
    }

    // Keep newer edits intact if the user started another draft during the request.
    const input = $("chat-input");
    if (
      userNode.failedDraft &&
      session.id === state.activeChatSessionId &&
      input &&
      !input.value &&
      !state.attachedImageDataUrl
    ) {
      input.value = userNode.content || "";
      if (fullImage) setAttachedImage(fullImage);
    }
    await refreshChatSessions();
    hooks.markOverviewDirty();
    return true;
  } finally {
    activeControllers = [];
    setStreamingUi(false);
    scrollFeedToBottom(false);
  }
}

async function runChatTurn(text, imageDataUrl) {
  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return false;
  }

  const autoTitle = (text || t("chat.attached_image_tag", "[已附图片]")).slice(0, 40);
  const session = await ensureActiveSessionOnServer({ title: autoTitle });
  if (!session.title) {
    try {
      const updated = await apiJson(`/api/chats/${encodeURIComponent(session.id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: autoTitle }),
      });
      if (updated?.session) activeSessionData.session = updated.session;
    } catch {
      // non-fatal
    }
  }

  const thumb = imageDataUrl ? await createLightThumbnail(imageDataUrl) : null;
  const parentId = activeSessionData.session.active_leaf_id || null;

  const appendedUser = await apiJson(
    `/api/chats/${encodeURIComponent(session.id)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        parent_id: parentId,
        role: "user",
        content: text,
        thumb_data: thumb,
        set_active_leaf: true,
      }),
    }
  );
  const userNode = { ...appendedUser.message, fullImage: imageDataUrl || null };
  activeSessionData.messages.push(userNode);
  activeSessionData.session = appendedUser.session;
  renderActiveSessionFeed();
  await refreshChatSessions();

  return streamAssistantReplyForUserNode(userNode, { fullImage: imageDataUrl || null });
}

async function regenerateUnderUserNode(userNodeId) {
  if (hasActiveStream()) return;
  const userNode = activeSessionData.messages.find((m) => m.id === userNodeId);
  if (!userNode || userNode.role !== "user") return;

  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  if (userNode.failedDraft) {
    delete userNode.failedDraft;
    const input = $("chat-input");
    if (input && input.value === (userNode.content || "") && state.attachedImageDataUrl === (userNode.fullImage || null)) {
      input.value = "";
      clearAttachedImage();
    }
  }

  // Temporarily set active leaf to userNode so feed shows the exact ancestor path up to userNode
  activeSessionData.session.active_leaf_id = userNode.id;
  renderActiveSessionFeed();
  await streamAssistantReplyForUserNode(userNode, { fullImage: userNode.fullImage || null });
}

async function retryCompareSide(msgId, side, cardBox) {
  if (hasActiveStream()) return;
  const node = activeSessionData.messages.find((m) => m.id === msgId);
  const cmp = nodeCompare(node);
  if (!node || !cmp) {
    if (node?.parent_id) await regenerateUnderUserNode(node.parent_id);
    return;
  }
  const userNode = activeSessionData.messages.find((m) => m.id === node.parent_id);
  if (!userNode || userNode.role !== "user") return;

  const targetModel = side === "B" ? cmp.modelB : cmp.modelA;
  const preflight = validateChatPreflight({ modelA: targetModel, modelB: "" });
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const card = {
    box: cardBox,
    metricsEl: cardBox.querySelector(".msg-metrics"),
    thinkingDetails: cardBox.querySelector(".thinking-block"),
    thinkingBody: cardBox.querySelector(".thinking-body"),
    bodyEl: cardBox.querySelector(".msg-body"),
    actionsEl: cardBox.querySelector(".msg-actions"),
  };
  card.box.classList.add("is-streaming");
  clearCardErrorBanner(card);
  card.bodyEl.innerHTML = "";
  card.metricsEl.textContent = "...";
  card.thinkingDetails.classList.add("hidden");
  card.thinkingBody.textContent = "";
  card.box.dataset.rawText = "";

  const messages = buildPromptMessagesForUserNode(userNode);
  setStreamingUi(true);
  const ctrl = new AbortController();
  activeControllers = [ctrl];
  try {
    const res = await streamCompletion(targetModel, messages, card, ctrl.signal, {
      retryAction: "compare",
      compareSide: side,
    });
    const nextVal = {
      content: res.content || "",
      reasoning: res.reasoning || "",
      metrics: res.metrics || "",
      ...chatErrorFields(res),
    };
    if (side === "B") cmp.valB = nextVal;
    else cmp.valA = nextVal;

    const valA = cmp.valA;
    const valB = cmp.valB;
    if (cmp.picked === side || (!cmp.picked && (!node.content || nodeError(node)))) {
      const chosen =
        cmp.picked === "B"
          ? valB
          : cmp.picked === "A"
            ? valA
            : !valA.error && valA.content
              ? valA
              : !valB.error && valB.content
                ? valB
                : nextVal;
      node.content = chosen.content || "";
      node.reasoning = chosen.reasoning || null;
      node.metrics = chosen.metrics || null;
      node.model = chosen === valB ? cmp.modelB : cmp.modelA;
    }
    node.compare_json = JSON.stringify(cmp);
    node.error_json =
      valA.error && valB.error
        ? JSON.stringify({ error: true, message: valA.errorMessage || valB.errorMessage || "" })
        : null;

    const pickBtn = cardBox.querySelector(`button[data-pick-side="${side}"]`);
    if (pickBtn) pickBtn.disabled = !nextVal.content;

    const sid = activeSessionData.session?.id;
    if (sid) {
      await apiJson(
        `/api/chats/${encodeURIComponent(sid)}/messages/${encodeURIComponent(node.id)}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: node.content,
            reasoning: node.reasoning,
            model: node.model,
            metrics: node.metrics,
            compare_json: node.compare_json,
            error_json: node.error_json,
          }),
        }
      );
    }

    rebuildChatHistoryFromSession(activeSessionData);
    hooks.markOverviewDirty();
  } finally {
    activeControllers = [];
    setStreamingUi(false);
    scrollFeedToBottom(false);
  }
}

async function switchBranchToNode(targetNodeId) {
  if (!targetNodeId || hasActiveStream()) return;
  const leafId = findLatestDescendantLeaf(activeSessionData.messages, targetNodeId);
  activeSessionData.session.active_leaf_id = leafId;
  renderActiveSessionFeed();

  const sid = activeSessionData.session?.id;
  if (sid) {
    try {
      const updated = await apiJson(`/api/chats/${encodeURIComponent(sid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ active_leaf_id: leafId }),
      });
      if (updated?.session) activeSessionData.session = updated.session;
    } catch (err) {
      console.warn("Failed to persist active branch leaf:", err);
    }
  }
}

function openInlineUserEdit(cardEl) {
  if (hasActiveStream()) return;
  const msgId = cardEl?.dataset.msgId;
  const origNode = activeSessionData.messages.find((m) => m.id === msgId);
  if (!origNode || origNode.role !== "user") return;
  if (cardEl.querySelector(".msg-edit-box")) return;

  const bodyEl = cardEl.querySelector(".msg-body");
  const actionsEl = cardEl.querySelector(".msg-actions");
  if (!bodyEl) return;

  bodyEl.classList.add("hidden");
  actionsEl?.classList.add("hidden");

  const editBox = document.createElement("div");
  editBox.className = "msg-edit-box";
  editBox.innerHTML = `<textarea class="msg-edit-textarea" rows="3"></textarea>
    <div class="msg-edit-actions">
      <button type="button" class="btn-soft" data-edit-cancel>${escapeHtml(t("action.cancel", "取消"))}</button>
      <button type="button" class="btn-cta" data-edit-save>${escapeHtml(t("chat.edit_save", "保存并发送"))}</button>
    </div>`;
  const ta = editBox.querySelector("textarea");
  ta.value = origNode.content || "";
  cardEl.insertBefore(editBox, actionsEl || null);
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);

  const cancel = () => {
    editBox.remove();
    bodyEl.classList.remove("hidden");
    actionsEl?.classList.remove("hidden");
  };

  const commit = async () => {
    const newText = ta.value.trim();
    if (!newText && !origNode.thumb_data) {
      cancel();
      return;
    }
    const preflight = validateChatPreflight();
    if (!preflight.ok) {
      handlePreflightFailure(preflight);
      return;
    }
    const sid = activeSessionData.session?.id;
    if (!sid) return;

    const appended = await apiJson(`/api/chats/${encodeURIComponent(sid)}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        parent_id: origNode.parent_id || null,
        role: "user",
        content: newText,
        thumb_data: origNode.thumb_data || null,
        set_active_leaf: true,
      }),
    });
    const newUserNode = appended.message;
    activeSessionData.messages.push(newUserNode);
    activeSessionData.session = appended.session;
    renderActiveSessionFeed();
    await streamAssistantReplyForUserNode(newUserNode);
  };

  editBox.querySelector("[data-edit-cancel]")?.addEventListener("click", cancel);
  editBox.querySelector("[data-edit-save]")?.addEventListener("click", commit);
  ta.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      ev.preventDefault();
      cancel();
    } else if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
      ev.preventDefault();
      commit();
    }
  });
}

async function forkFromNode(nodeId) {
  if (!nodeId || hasActiveStream()) return;
  const sid = activeSessionData.session?.id;
  if (!sid) return;
  try {
    const forked = await apiJson(`/api/chats/${encodeURIComponent(sid)}/fork`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node_id: nodeId }),
    });
    activeSessionData = {
      session: forked.session,
      messages: Array.isArray(forked.messages) ? forked.messages : [],
    };
    isDraftSession = false;
    state.activeChatSessionId = forked.session.id;
    saveActiveSessionIdLocal(forked.session.id);
    syncSessionInputsFromActive();
    await refreshChatSessions();
    renderActiveSessionFeed();
    showToast({
      message: t("chat.forked_toast", "已分叉为新会话"),
      type: "ok",
      durationMs: 2400,
    });
  } catch (err) {
    showToast({ message: err?.message || "Fork failed", type: "error" });
  }
}

async function handleChatSubmit(e) {
  e.preventDefault();
  if (hasActiveStream()) return;
  const input = $("chat-input");
  const text = input?.value?.trim() || "";
  const imgData = state.attachedImageDataUrl;
  const preflight = validateChatPreflight({ requireInput: true, text, imageDataUrl: imgData });
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const activeLeaf = activeSessionData.messages.find(
    (m) => m.id === activeSessionData.session?.active_leaf_id
  );
  if (activeLeaf?.failedDraft) {
    delete activeLeaf.failedDraft;
    renderActiveSessionFeed();
  }
  input.value = "";
  clearAttachedImage();
  await runChatTurn(text, imgData);
}

export function startNewChatSession() {
  if (hasActiveStream()) stopActiveStreams();
  activeSessionData = { session: makeDraftSession(), messages: [] };
  isDraftSession = true;
  state.activeChatSessionId = null;
  saveActiveSessionIdLocal(null);
  syncSessionInputsFromActive();
  renderChatSidebar();
  renderActiveSessionFeed();
  clearAttachedImage();
  closeMobileChatSidebar();
  $("chat-input")?.focus();
}

async function persistSystemPromptNow() {
  const val = $("chat-system")?.value || "";
  activeSessionData.session.system_prompt = val;
  if (isDraftSession) {
    if (!val.trim()) return;
    try {
      await ensureActiveSessionOnServer();
    } catch {
      return;
    }
    return;
  }
  const sid = activeSessionData.session?.id;
  if (!sid) return;
  try {
    const updated = await apiJson(`/api/chats/${encodeURIComponent(sid)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ system_prompt: val }),
    });
    if (updated?.session) activeSessionData.session = updated.session;
  } catch (err) {
    console.warn("Failed to persist system prompt:", err);
  }
}

async function persistSelectedModels() {
  if (isDraftSession || !activeSessionData.session?.id) return;
  const modelA = String(state.chatModelA || "").trim() || null;
  const modelB = state.chatCompareMode ? String(state.chatModelB || "").trim() || null : null;
  try {
    const updated = await apiJson(
      `/api/chats/${encodeURIComponent(activeSessionData.session.id)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_a: modelA, model_b: modelB }),
      }
    );
    if (updated?.session) activeSessionData.session = updated.session;
  } catch {
    // non-fatal
  }
}

async function commitSessionRename(sessionId, newTitle) {
  renamingSessionId = null;
  const trimmed = String(newTitle || "").trim();
  try {
    const updated = await apiJson(`/api/chats/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: trimmed }),
    });
    if (updated?.session && activeSessionData.session?.id === sessionId) {
      activeSessionData.session = updated.session;
    }
    await refreshChatSessions();
  } catch (err) {
    showToast({ message: err?.message || "Rename failed", type: "error" });
    renderChatSidebar();
  }
}

async function deleteSessionById(sessionId) {
  const ok = await confirmDialog(
    t("chat.delete_confirm", "确定永久删除此会话及其所有分支吗？"),
    {
      title: t("chat.delete_session", "删除"),
      confirmLabel: t("chat.delete_session", "删除"),
    }
  );
  if (!ok) return;
  try {
    await apiJson(`/api/chats/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    if (activeSessionData.session?.id === sessionId) {
      if (hasActiveStream()) stopActiveStreams();
      const remaining = await refreshChatSessions();
      if (remaining.length) {
        await loadChatSessionById(remaining[0].id);
      } else {
        startNewChatSession();
      }
    } else {
      await refreshChatSessions();
    }
    showToast({ message: t("chat.deleted_toast", "已删除会话"), type: "ok", durationMs: 2200 });
  } catch (err) {
    showToast({ message: err?.message || "Delete failed", type: "error" });
  }
}

function autoResizeChatInput() {
  const input = $("chat-input");
  if (!input) return;
  input.style.height = "auto";
  input.style.height = `${Math.min(200, Math.max(44, input.scrollHeight))}px`;
}

export function bindChatEvents() {
  applyChatRailState();
  syncChatModelReadiness();
  syncOptsOverrideIndicator();
  renderChatSidebar();
  renderActiveSessionFeed();

  initChatSessions();

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", stopActiveStreams);
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });
  $("btn-chat-configure-models")?.addEventListener("click", openModelCatalogFromChat);

  // Sidebar & topbar controls
  $("btn-chat-new-session")?.addEventListener("click", startNewChatSession);
  $("btn-chat-rail-toggle")?.addEventListener("click", toggleChatSidebar);
  $("btn-chat-rail-close")?.addEventListener("click", toggleChatSidebar);
  $("chat-rail-backdrop")?.addEventListener("click", closeMobileChatSidebar);
  window.addEventListener("resize", applyChatRailState);

  $("btn-chat-export-all")?.addEventListener("click", () => {
    downloadExportUrl("/api/chats/export", "mira-chats-backup.json", "JSON");
  });

  $("chat-session-search")?.addEventListener("input", (e) => {
    sidebarSearchQuery = e.target.value || "";
    if (sidebarSearchTimer) clearTimeout(sidebarSearchTimer);
    sidebarSearchTimer = setTimeout(() => {
      refreshChatSessions(sidebarSearchQuery).catch(() => {});
    }, 220);
  });

  $("btn-chat-title")?.addEventListener("click", () => {
    if (!isDraftSession && activeSessionData.session?.id) {
      renamingSessionId = activeSessionData.session.id;
      renderChatSidebar();
    }
  });

  $("btn-chat-compare-toggle")?.addEventListener("click", toggleCompareMode);
  $("btn-chat-compare-exit")?.addEventListener("click", () => {
    state.chatCompareMode = false;
    state.chatModelB = "";
    syncChatModelReadiness();
    persistSelectedModels();
  });

  // Popover triggers
  $("btn-chat-model-a")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleModelPopover("A");
  });
  $("btn-chat-model-b")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleModelPopover("B");
  });
  $("btn-chat-reasoning")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleReasoningPopover();
  });
  $("btn-chat-opts")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleOptsPopover();
  });
  $("btn-chat-more-menu")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleMorePopover();
  });

  // Model popover selection
  $("chat-model-popover")?.addEventListener("click", (e) => {
    const openCenter = e.target.closest("button[data-open-model-center]");
    if (openCenter) {
      openModelCatalogFromChat();
      return;
    }
    const pick = e.target.closest("button[data-pick-model]");
    if (!pick || pick.disabled) return;
    const id = pick.dataset.pickModel;
    if (modelPickerTarget === "B") {
      state.chatModelB = id;
      state.chatCompareMode = true;
      syncChatModelReadiness();
      persistSelectedModels();
    } else {
      selectChatModel(id);
    }
    closeAllChatPopovers();
  });

  // Reasoning popover selection
  $("chat-reasoning-popover")?.addEventListener("click", (e) => {
    const pick = e.target.closest("button[data-pick-reasoning]");
    if (!pick) return;
    state.chatReasoning = pick.dataset.pickReasoning;
    closeAllChatPopovers();
    syncChatReasoningOptions();
  });

  // Params popover inputs & reset
  for (const id of ["chat-temp", "chat-max-tokens", "chat-system"]) {
    $(id)?.addEventListener("input", syncOptsOverrideIndicator);
  }
  $("btn-chat-opts-reset")?.addEventListener("click", () => {
    if ($("chat-temp")) $("chat-temp").value = "0.7";
    if ($("chat-max-tokens")) $("chat-max-tokens").value = "";
    if ($("chat-system")) $("chat-system").value = "";
    syncOptsOverrideIndicator();
    persistSystemPromptNow();
  });

  // Topbar More menu actions
  $("btn-chat-menu-rename")?.addEventListener("click", () => {
    closeAllChatPopovers();
    if (!isDraftSession && activeSessionData.session?.id) {
      renamingSessionId = activeSessionData.session.id;
      renderChatSidebar();
    }
  });
  $("btn-chat-menu-pin")?.addEventListener("click", async () => {
    closeAllChatPopovers();
    if (isDraftSession || !activeSessionData.session?.id) return;
    const sid = activeSessionData.session.id;
    try {
      const updated = await apiJson(`/api/chats/${encodeURIComponent(sid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: !activeSessionData.session.pinned }),
      });
      if (updated?.session) activeSessionData.session = updated.session;
      await refreshChatSessions();
    } catch (err) {
      showToast({ message: err?.message || "Pin failed", type: "error" });
    }
  });
  const exportActiveFormat = (fmt) => {
    closeAllChatPopovers();
    if (isDraftSession || !activeSessionData.session?.id) return;
    const sid = activeSessionData.session.id;
    downloadExportUrl(
      `/api/chats/${encodeURIComponent(sid)}/export?format=${encodeURIComponent(fmt)}`,
      `mira-chat-${sid}.${fmt}`,
      fmt.toUpperCase()
    );
  };
  $("btn-chat-menu-export")?.addEventListener("click", () => exportActiveFormat("md"));
  $("btn-chat-menu-export-json")?.addEventListener("click", () => exportActiveFormat("json"));
  $("btn-chat-menu-export-txt")?.addEventListener("click", () => exportActiveFormat("txt"));
  $("btn-chat-menu-delete")?.addEventListener("click", async () => {
    closeAllChatPopovers();
    if (!isDraftSession && activeSessionData.session?.id) {
      await deleteSessionById(activeSessionData.session.id);
    }
  });

  $("btn-chat-clear")?.addEventListener("click", async () => {
    closeAllChatPopovers();
    if (hasActiveStream()) stopActiveStreams();
    if (!isDraftSession && activeSessionData.session?.id) {
      await deleteSessionById(activeSessionData.session.id);
    } else {
      startNewChatSession();
    }
  });

  // Sidebar delegated click & rename key handling
  $("chat-session-list")?.addEventListener("click", async (e) => {
    const pinBtn = e.target.closest("button[data-sess-pin]");
    if (pinBtn) {
      e.stopPropagation();
      const sid = pinBtn.dataset.sessPin;
      const cur = state.chatSessions.find((s) => s.id === sid);
      if (!cur) return;
      try {
        const updated = await apiJson(`/api/chats/${encodeURIComponent(sid)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pinned: !cur.pinned }),
        });
        if (updated?.session && activeSessionData.session?.id === sid) {
          activeSessionData.session = updated.session;
        }
        await refreshChatSessions();
      } catch (err) {
        showToast({ message: err?.message || "Pin failed", type: "error" });
      }
      return;
    }

    const renameBtn = e.target.closest("button[data-sess-rename]");
    if (renameBtn) {
      e.stopPropagation();
      renamingSessionId = renameBtn.dataset.sessRename;
      renderChatSidebar();
      return;
    }

    const delBtn = e.target.closest("button[data-sess-delete]");
    if (delBtn) {
      e.stopPropagation();
      await deleteSessionById(delBtn.dataset.sessDelete);
      return;
    }

    if (e.target.closest("input[data-rename-input]")) {
      e.stopPropagation();
      return;
    }

    const item = e.target.closest(".chat-session-item");
    if (item?.dataset.sessionId) {
      if (hasActiveStream()) stopActiveStreams();
      renamingSessionId = null;
      await loadChatSessionById(item.dataset.sessionId);
      closeMobileChatSidebar();
    }
  });

  $("chat-session-list")?.addEventListener("keydown", async (e) => {
    const inp = e.target.closest("input[data-rename-input]");
    if (!inp) return;
    if (e.key === "Enter") {
      e.preventDefault();
      await commitSessionRename(inp.dataset.renameInput, inp.value);
    } else if (e.key === "Escape") {
      e.preventDefault();
      renamingSessionId = null;
      renderChatSidebar();
    }
  });

  $("chat-session-list")?.addEventListener(
    "blur",
    async (e) => {
      const inp = e.target.closest("input[data-rename-input]");
      if (!inp || renamingSessionId !== inp.dataset.renameInput) return;
      await commitSessionRename(inp.dataset.renameInput, inp.value);
    },
    true
  );

  // Welcome starter chips
  $("chat-starter-row")?.addEventListener("click", (e) => {
    const chip = e.target.closest("button[data-starter]");
    if (!chip) return;
    const key = chip.dataset.starter;
    const promptMap = {
      summarize: t(
        "chat.starter_summarize_prompt",
        "请帮我提炼下面这段内容的 3 个核心要点，并指出潜在风险：\n"
      ),
      code: t(
        "chat.starter_code_prompt",
        "请审查下面这段代码，指出潜在 bug、边界条件和更简洁的改写方案：\n"
      ),
      translate: t(
        "chat.starter_translate_prompt",
        "请将下面内容翻译成自然地道的英文/中文，保留专业术语准确性：\n"
      ),
      vision: t(
        "chat.starter_vision_prompt",
        "请详细描述这张图片的内容，并提取关键文字与信息。"
      ),
    };
    const input = $("chat-input");
    if (!input) return;
    const prompt = promptMap[key] || "";
    input.setRangeText(prompt, input.selectionStart, input.selectionEnd, "end");
    autoResizeChatInput();
    input.focus();
    if (key === "vision") {
      $("chat-image-file")?.click();
    }
  });

  // Dismiss popovers on outside click / Escape; ⌘B toggles chat rail
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".chat-popover, .chat-popover-anchor, .chat-menu-anchor")) {
      closeAllChatPopovers();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeAllChatPopovers({ blurTrigger: true });
      closeMobileChatSidebar();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b" && state.activeView === "chat") {
      e.preventDefault();
      toggleChatSidebar();
    }
  });

  // Per-session System Prompt persistence
  const sysInput = $("chat-system");
  if (sysInput) {
    sysInput.addEventListener("input", () => {
      if (systemPromptSaveTimer) clearTimeout(systemPromptSaveTimer);
      systemPromptSaveTimer = setTimeout(() => {
        systemPromptSaveTimer = null;
        persistSystemPromptNow();
      }, 400);
    });
    sysInput.addEventListener("change", () => {
      if (systemPromptSaveTimer) {
        clearTimeout(systemPromptSaveTimer);
        systemPromptSaveTimer = null;
      }
      persistSystemPromptNow();
    });
  }

  const chatViewEl = $("view-chat");
  if (chatViewEl && typeof MutationObserver !== "undefined") {
    const viewObserver = new MutationObserver(() => {
      if (!chatViewEl.classList.contains("active")) {
        closeAllChatPopovers();
        return;
      }
      syncChatModelReadiness();
      applyChatRailState();
      if (pendingComposerFocusOnReturn) {
        pendingComposerFocusOnReturn = false;
        requestAnimationFrame(() => $("chat-input")?.focus());
      }
    });
    viewObserver.observe(chatViewEl, { attributes: true, attributeFilter: ["class"] });
  }

  const chatInput = $("chat-input");
  chatInput?.addEventListener("input", autoResizeChatInput);
  chatInput?.addEventListener("keydown", (e) => {
    if (e.isComposing || $("btn-chat-send")?.disabled) return;
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("chat-form")?.requestSubmit();
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form")?.requestSubmit();
    }
  });

  // Clipboard ⌘V image paste into Chat
  $("chat-input")?.addEventListener("paste", async (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find((it) => it.type.startsWith("image/"));
    if (!imgItem) return;
    e.preventDefault();
    const file = imgItem.getAsFile();
    if (!file) return;
    try {
      const dataUrl = await readImageFile(file);
      setAttachedImage(dataUrl, file.name || "pasted-image.png");
    } catch {
      showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
    }
  });

  // File picker
  $("chat-image-file")?.addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const dataUrl = await readImageFile(f);
      setAttachedImage(dataUrl, f.name);
    } catch {
      showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
    }
  });

  // Drag-and-Drop onto Chat view
  const chatView = $("view-chat");
  const composer = $("chat-form");
  if (chatView) {
    chatView.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
        composer?.classList.add("is-dragover");
      }
    });
    chatView.addEventListener("dragleave", (e) => {
      if (!chatView.contains(e.relatedTarget)) composer?.classList.remove("is-dragover");
    });
    chatView.addEventListener("drop", async (e) => {
      composer?.classList.remove("is-dragover");
      const file = Array.from(e.dataTransfer?.files || []).find((f) => f.type.startsWith("image/"));
      if (!file) return;
      e.preventDefault();
      try {
        const dataUrl = await readImageFile(file);
        setAttachedImage(dataUrl, file.name);
      } catch {
        showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
      }
    });
  }

  // Delegated feed interactions: copy code, copy msg, branch switch, edit, fork, retry, handoff, per-turn regenerate
  $("chat-feed")?.addEventListener("click", async (e) => {
    const codeCopy = e.target.closest("button[data-copy-code]");
    if (codeCopy) {
      const txt =
        codeCopy.closest(".md-code-block, .md-code-wrap")?.querySelector("code")?.textContent || "";
      try {
        await navigator.clipboard.writeText(txt);
        const orig = codeCopy.textContent;
        codeCopy.textContent = t("chat.copied", "已复制");
        setTimeout(() => {
          codeCopy.textContent = orig;
        }, 1200);
      } catch {
        showToast({ message: t("toast.copy_failed", "复制失败"), type: "error" });
      }
      return;
    }

    const branchBtn = e.target.closest("button[data-branch-switch]");
    if (branchBtn && branchBtn.dataset.branchSwitch) {
      await switchBranchToNode(branchBtn.dataset.branchSwitch);
      return;
    }

    const editBtn = e.target.closest("button[data-chat-edit]");
    if (editBtn) {
      const card = editBtn.closest(".msg.user");
      if (card) openInlineUserEdit(card);
      return;
    }

    const forkBtn = e.target.closest("button[data-chat-fork]");
    if (forkBtn) {
      const card = forkBtn.closest(".msg");
      if (card?.dataset.msgId) {
        await forkFromNode(card.dataset.msgId);
      }
      return;
    }

    const msgCopy = e.target.closest("button[data-chat-copy]");
    if (msgCopy) {
      const card = msgCopy.closest(".msg");
      const txt = card?.dataset.rawText || card?.querySelector(".msg-body")?.textContent || "";
      try {
        await navigator.clipboard.writeText(txt);
        showToast({ message: t("chat.copied", "已复制"), type: "ok", durationMs: 1800 });
      } catch {
        showToast({ message: t("toast.copy_failed", "复制失败"), type: "error" });
      }
      return;
    }

    if (e.target.closest("button[data-chat-configure]")) {
      openModelCatalogFromChat();
      return;
    }
    const retryBtn = e.target.closest("button[data-chat-retry]");
    if (retryBtn) {
      const cardBox = retryBtn.closest(".msg");
      const msgId = cardBox?.dataset.msgId;
      const parentId = cardBox?.dataset.parentId;
      if (retryBtn.dataset.chatRetry === "compare" && msgId) {
        const side = retryBtn.dataset.compareSide || cardBox?.dataset.compareSide;
        if (side === "A" || side === "B") {
          await retryCompareSide(msgId, side, cardBox);
          return;
        }
      }
      if (parentId) {
        await regenerateUnderUserNode(parentId);
      }
      return;
    }

    const handoffBtn = e.target.closest("button[data-chat-to-studio]");
    if (handoffBtn) {
      const target = handoffBtn.dataset.chatToStudio;
      const card = handoffBtn.closest(".msg");
      const raw = card?.dataset.rawText || card?.querySelector(".msg-body")?.textContent || "";
      const cleanPrompt = extractCleanPromptFromMessage(raw);
      if (!cleanPrompt) {
        showToast({
          message: t("chat.handoff_empty", "该回复没有可发送的提示词内容"),
          type: "info",
        });
        return;
      }
      const promptId =
        target === "image" ? "img-prompt" : target === "video" ? "vid-prompt" : "music-prompt";
      const promptEl = $(promptId);
      if (promptEl) promptEl.value = cleanPrompt;
      hooks.switchView(target);
      requestAnimationFrame(() => promptEl?.focus());
      const targetName =
        target === "image"
          ? t("nav.image", "生图")
          : target === "video"
            ? t("nav.video", "生视频")
            : t("nav.music", "音乐");
      showToast({
        message: t(
          "chat.handoff_ready",
          { target: targetName },
          `已填入「${targetName}」提示词，可直接生成`
        ),
        type: "ok",
        durationMs: 2400,
      });
      return;
    }

    const regenBtn = e.target.closest("button[data-chat-regen]");
    if (regenBtn) {
      const card = regenBtn.closest(".msg");
      const parentId = card?.dataset.parentId;
      if (parentId) {
        await regenerateUnderUserNode(parentId);
      }
    }
  });
}
