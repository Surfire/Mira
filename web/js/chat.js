import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { recoveryHint } from "./errors.js";
import { apiJson, authHeaders, apiError, responseError } from "./api.js";
import { renderMarkdown, createMarkdownStreamRenderer } from "./markdown.js";
import { showToast, confirmDialog } from "./modal.js";

const LEGACY_SESSIONS_KEY = "mira.chatSessions.v2";
const ACTIVE_SESSION_KEY = "mira.activeChatSessionId";
const MODEL_PREF_KEY = "mira.chatModelA";
const RAIL_COLLAPSED_KEY = "mira.chatRailCollapsed";

const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;
const MAX_THUMB_CHARS = 160_000;
const MAX_DOC_EXCERPT_CHARS = 8_000;
const LARGE_ATTACHMENTS_TOKEN_WARN = 80_000;
const MAX_CLIENT_UPLOAD_BYTES = 16 * 1024 * 1024;

let activeControllers = [];
let autoScrollLocked = false;
let pendingComposerFocusOnReturn = false;
let modelPickerTarget = "A"; // "A" | "B"
let searchQuery = "";
let draftSession = null; // Unpersisted empty session until user sends a message
let loadingSessions = false;
let sessionListError = false;
let openingSession = null;
let editingSessionId = null;

export function hasActiveStream() {
  return activeControllers.length > 0;
}

// The Mac app may discard a hidden WebView when this returns false.
export function hasPendingChatWork() {
  return hasActiveStream() || Boolean(draftSession?._saving) ||
    state.chatSessions.some((session) => session._saving || session._saveError);
}

function makeSessionId() {
  return `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

function getSelectedModelMeta(modelId) {
  if (!modelId) return null;
  return state.models.find((m) => m.model_id === modelId) || null;
}

function getChatEntry(modelId) {
  if (!modelId) return null;
  return state.chatModelEntries.find((e) => e.id === modelId) || null;
}

function hasAvailableChatModel() {
  return Array.isArray(state.chatModelEntries) && state.chatModelEntries.length > 0;
}

// Discovery may report Colab before local models. Never infer consent to send history off-device.
function defaultLocalChatModel(exclude = "") {
  const local = state.chatModelEntries.filter((e) => e.group === "local" && !e.id.startsWith("colab/") && e.id !== exclude);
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
  attachments = null,
  modelA,
  modelB,
} = {}) {
  const hasAttachments =
    Boolean(imageDataUrl) || (Array.isArray(attachments) && attachments.length > 0);
  if (requireInput && !String(text || "").trim() && !hasAttachments) {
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
      message: resolvedA ? t("chat.model_unavailable", { model: resolvedA }) : t("chat.no_model"),
    };
  }

  if (modelB === undefined && state.chatCompareMode && !resolvedB) {
    return { ok: false, reason: "invalid_compare_model", message: t("chat.pick_compare_model") };
  }
  if (resolvedB) {
    if (resolvedB === resolvedA) {
      return {
        ok: false,
        reason: "same_compare_model",
        message: t("chat.compare_same_model", "对比模型不能与主模型相同，请选择不同的模型或切回单模型"),
      };
    }
    if (modelB === undefined && !getChatEntry(resolvedB)) {
      return {
        ok: false,
        reason: "invalid_compare_model",
        message: t("chat.model_unavailable", { model: resolvedB }),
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
  if (check.reason === "no_model") return syncChatModelReadiness();
  if (check.message) showToast({ message: check.message, type: "error" });
}

/* --- Reasoning Effort (Adaptive per Model) --- */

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

/* --- Inline Model Switcher & Compare Mode --- */

function syncModelButtonsUi() {
  const entries = state.chatModelEntries || [];
  const hasModels = entries.length > 0;
  const btnA = $("btn-chat-model-a");
  const dotA = $("chat-model-a-dot");
  const labelA = $("chat-model-a-label");
  const entryA = getChatEntry(state.chatModelA);

  if (btnA) {
    if (hasModels && entryA) delete btnA.dataset.empty;
    else btnA.dataset.empty = "true";
  }
  if (dotA) {
    dotA.className = "c-model-dot";
    if (entryA?.state === "ready") dotA.classList.add("is-ready");
    else if (entryA?.state === "loading") dotA.classList.add("is-loading");
  }
  if (labelA) {
    labelA.textContent = entryA?.label || state.chatModelA ||
      (hasModels ? t("chat.choose_model") : t("chat.no_models_option"));
  }

  const cmpPill = $("chat-compare-pill");
  const cmpToggle = $("btn-chat-compare-toggle");
  const labelB = $("chat-model-b-label");
  const showCompare = Boolean(state.chatCompareMode && hasModels);

  if (cmpPill) cmpPill.classList.toggle("hidden", !showCompare);
  if (cmpToggle) {
    cmpToggle.classList.toggle("is-active", showCompare);
    cmpToggle.setAttribute("aria-pressed", showCompare ? "true" : "false");
  }
  if (labelB) {
    const entryB = getChatEntry(state.chatModelB);
    labelB.textContent = entryB?.label || state.chatModelB || t("chat.pick_compare_model");
  }
}

export function syncChatModelReadiness() {
  syncModelButtonsUi();
  syncChatReasoningOptions();
  const check = validateChatPreflight();
  $("chat-empty-model-notice")?.classList.toggle("hidden", check.ok);
  if (!check.ok) {
    $("chat-empty-model-notice-text").textContent =
      state.chatModelA || hasAvailableChatModel() ? check.message : t("chat.no_model_notice");
  }
  $("btn-chat-reasoning").disabled = check.reason === "no_model";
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
  localStorage.setItem(MODEL_PREF_KEY, chosen);
  if (state.chatModelB === chosen) {
    state.chatModelB = defaultLocalChatModel(chosen);
  }
  syncChatModelReadiness();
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

/* --- Popover Coordination --- */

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

  const session = getActiveSession();
  const pinBtn = $("btn-chat-menu-pin");
  if (pinBtn) {
    pinBtn.textContent = session?.pinned
      ? t("chat.unpin_session", "取消置顶")
      : t("chat.pin_session", "置顶");
    pinBtn.disabled = !session || Boolean(session._draft);
  }
  const delBtn = $("btn-chat-menu-delete");
  if (delBtn) delBtn.disabled = !session || Boolean(session._draft);
  const renBtn = $("btn-chat-menu-rename");
  if (renBtn) renBtn.disabled = !session || Boolean(session._draft);
  const expBtn = $("btn-chat-menu-export");
  if (expBtn) expBtn.disabled = !session || !(session.turns?.length > 0);
  const clrBtn = $("btn-chat-clear");
  if (clrBtn) clrBtn.disabled = !session?.turns?.length || sessionBusy(session);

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

function openModelCatalogFromChat() {
  closeAllChatPopovers();
  pendingComposerFocusOnReturn = true;
  hooks.switchView("models");
  const localTab = document.querySelector('#models-tabs .seg-tab[data-mtab="local"]');
  if (localTab) localTab.click();
}

/* --- SQLite sessions and optional browser history import --- */

function createDraftSession() {
  const now = Date.now();
  return {
    id: makeSessionId(),
    title: "",
    model_id: state.chatModelA || "",
    compare_model_id: state.chatCompareMode ? state.chatModelB || "" : "",
    pinned: false,
    turns: [],
    turn_count: 0,
    preview: "",
    created_at_ms: now,
    updated_at_ms: now,
    _draft: true,
    _loaded: true,
  };
}

function chatErrorFields(val) {
  if (!val?.error) return {};
  return {
    error: true,
    errorMessage: String(val.errorMessage || "").slice(0, 500),
    errorStatus: Number(val.errorStatus) || undefined,
    errorDetail: {
      code: String(val.errorDetail?.code || "").slice(0, 64),
      retryable: typeof val.errorDetail?.retryable === "boolean" ? val.errorDetail.retryable : undefined,
      hint: String(val.errorDetail?.hint || "").slice(0, 500),
    },
  };
}

function compactComparePayload(compare) {
  if (!compare || typeof compare !== "object") return null;
  const compactSide = (val) => {
    return {
      content: String(val?.content || ""),
      reasoning: val?.reasoning ? String(val.reasoning) : "",
      metrics: val?.metrics ? String(val.metrics) : "",
      ...chatErrorFields(val),
    };
  };
  return {
    modelA: compare.modelA || null,
    valA: compactSide(compare.valA),
    modelB: compare.modelB || null,
    valB: compactSide(compare.valB),
    picked: compare.picked === "A" || compare.picked === "B" ? compare.picked : null,
  };
}

function compactDocumentForStorage(doc, maxDocExcerpt = MAX_DOC_EXCERPT_CHARS) {
  if (!doc || typeof doc !== "object") return null;
  const rawBody = String(doc.text ?? doc.excerpt ?? "");
  return {
    id: doc.id || "",
    filename: String(doc.filename || "document.txt").slice(0, 240),
    mimeType: String(doc.mimeType || "text/plain").slice(0, 120),
    charCount: Number(doc.charCount || rawBody.length),
    estimatedTokens: Number(doc.estimatedTokens || 0),
    pageCount: doc.pageCount ?? null,
    truncated: Boolean(doc.truncated),
    warnings: Array.isArray(doc.warnings) ? doc.warnings.slice(0, 4).map((w) => String(w).slice(0, 240)) : [],
    excerpt: maxDocExcerpt > 0 ? rawBody.slice(0, maxDocExcerpt) : "",
  };
}

function compactTurnForApi(turn) {
  const rawThumb = turn.thumb ? String(turn.thumb) : null;
  const safeThumb = rawThumb?.startsWith("data:image/") && rawThumb.length <= MAX_THUMB_CHARS ? rawThumb : null;
  const safeThumbs = Array.isArray(turn.thumbs)
    ? turn.thumbs
        .map((u) => String(u || ""))
        .filter((u) => u.startsWith("data:image/") && u.length <= MAX_THUMB_CHARS)
    : [];
  const out = {
    role: turn.role,
    text: String(turn.text || ""),
    thumb: safeThumb || safeThumbs[0] || null,
    model: turn.model || null,
    metrics: turn.metrics || null,
    reasoning: turn.reasoning ? String(turn.reasoning) : null,
  };
  if (safeThumbs.length > 1) out.thumbs = safeThumbs;
  if (Array.isArray(turn.documents) && turn.documents.length > 0) {
    const compactedDocs = turn.documents
      .map((d) => compactDocumentForStorage(d, MAX_DOC_EXCERPT_CHARS))
      .filter(Boolean);
    if (compactedDocs.length > 0) out.documents = compactedDocs;
  }
  if (turn.error) Object.assign(out, chatErrorFields(turn));
  if (turn.compare) out.compare = compactComparePayload(turn.compare);
  return out;
}

function getActiveSession() {
  if (draftSession && state.activeChatSessionId === draftSession.id) {
    return draftSession;
  }
  const found = state.chatSessions.find((s) => s.id === state.activeChatSessionId);
  if (found) return found;
  if (!draftSession) draftSession = createDraftSession();
  state.activeChatSessionId = draftSession.id;
  return draftSession;
}

function sortSessionsInMemory() {
  state.chatSessions.sort((a, b) => {
    const pDiff = (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0);
    if (pDiff !== 0) return pDiff;
    return (b.updated_at_ms || 0) - (a.updated_at_ms || 0);
  });
}

function rememberSession(session) {
  if (!state.chatSessions.includes(session)) state.chatSessions.unshift(session);
}

function hasPendingAttachments() {
  return Array.isArray(state.attachedFiles) && state.attachedFiles.length > 0;
}

function stashComposer() {
  const current = getActiveSession();
  current._text = $("chat-input").value;
  current._attachments = Array.isArray(state.attachedFiles)
    ? state.attachedFiles.filter((a) => a && !a.loading).map((a) => ({ ...a }))
    : [];
  if (current._text || current._attachments.length || current._reader || current.turns.length) rememberSession(current);
}

function activateSession(session) {
  openingSession = null;
  draftSession = session._draft ? session : null;
  state.activeChatSessionId = session.id;
  if (session._draft) localStorage.removeItem(ACTIVE_SESSION_KEY);
  else localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
  $("chat-input").value = session._text || "";
  autoResizeChatInput();
  clearAttachedFiles();
  if (Array.isArray(session._attachments) && session._attachments.length) {
    state.attachedFiles = session._attachments.map((a) => ({ ...a }));
    renderAttachedFiles();
  } else if (session._image) {
    setAttachedImage(session._image);
  }
  closeMobileChatRail();
  renderSessionList();
  renderActiveSessionFeed();
  syncChatModelReadiness();
}

async function saveSession(session, patch = null, replacement = null) {
  if (session._saving || session._deleting || (!patch && !session._loaded)) return;
  const payload = patch ? { ...patch } : {
    title: session.title,
    model_id: session.model_id,
    compare_model_id: session.compare_model_id,
    pinned: session.pinned,
    turns: (replacement ?? session.turns).filter((turn) => !turn.failedDraft).map(compactTurnForApi),
    created_at_ms: session.created_at_ms,
  };
  if (!session._draft) payload.expected_updated_at_ms = session.updated_at_ms;
  session._saving = true;
  setStreamingUi(hasActiveStream());
  try {
    const { session: saved } = await apiJson(`/api/chat/sessions/${encodeURIComponent(session.id)}`, {
      method: patch ? "PATCH" : "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!Number.isSafeInteger(saved?.updated_at_ms)) throw new Error(t("chat.save_failed"));
    Object.assign(session, patch || {}, saved);
    if (replacement) session.turns = replacement;
    if (!patch) {
      rememberSession(session);
      session._draft = false;
      session._saveError = null;
      if (draftSession === session) draftSession = null;
      if (session.id === state.activeChatSessionId) localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
    }
    sortSessionsInMemory();
    return true;
  } catch (err) {
    if (replacement) {
      showToast({ message: err.message || t("status.failed"), type: "error" });
      return false;
    }
    if (!patch) {
      rememberSession(session);
      session._saveError = err.status === 409 ? "chat.save_copy" : "chat.save_failed";
    }
    showToast({ message: patch ? err.message : t(session._saveError), type: "error" });
    return false;
  } finally {
    session._saving = false;
    setStreamingUi(hasActiveStream());
    renderSessionList();
    syncTopbarTitle();
  }
}

async function retrySave(session) {
  if (!session?._saveError || sessionBusy(session)) return;
  const copy = session._saveError === "chat.save_copy";
  if (copy) {
    const active = session.id === state.activeChatSessionId;
    session.id = makeSessionId();
    session._draft = true;
    session._saveError = "chat.save_failed";
    if (active) state.activeChatSessionId = session.id;
  }
  await saveSession(session);
  if (copy) hydrateSessionsFromServer();
}

async function readSession(id) {
  const { session } = await apiJson(`/api/chat/sessions/${encodeURIComponent(id)}`);
  if (session?.id !== id || !Array.isArray(session.turns) || !Number.isSafeInteger(session.updated_at_ms)) {
    throw new Error(t("chat.load_failed"));
  }
  return session;
}

async function importDestination(original, updated, turns) {
  // A second import must also recognize a previously created conflict copy.
  const suffix = `_local_${updated}`;
  const copy = original.slice(0, 128 - suffix.length) + suffix;
  for (const id of [original, copy]) {
    try {
      const existing = await readSession(id);
      if (JSON.stringify(existing.turns.map(compactTurnForApi)) === JSON.stringify(turns)) return null;
    } catch (err) {
      if (err.status === 404) return id;
      throw err;
    }
  }
  // Neither version is a safe destination. Keep the original browser data untouched.
  throw new Error(t("chat.import_failed"));
}

// The old browser store can outlive a gateway or a deletion. Import only on explicit confirmation.
async function importLocalSessions() {
  const btn = $("btn-chat-import");
  if (!await confirmDialog(t("chat.import_confirm"), {
    title: t("chat.import_local"), confirmLabel: t("chat.import_local"),
  })) return;
  btn.disabled = true;
  try {
    const local = JSON.parse(localStorage.getItem(LEGACY_SESSIONS_KEY));
    const sessions = [];
    for (const item of local) {
      if (!Array.isArray(item.turns) || typeof item.id !== "string" || !/^[a-zA-Z0-9_-]{1,128}$/.test(item.id)) throw new Error();
      if (!item.turns.length) continue;
      const turns = item.turns.map(compactTurnForApi);
      const updated = Number.isSafeInteger(item.updatedAt) ? item.updatedAt : 0;
      const id = await importDestination(item.id, updated, turns);
      if (!id) continue;
      sessions.push({
        id, title: String(item.title || ""), turns,
        model_id: turns.findLast((turn) => turn.model)?.model || "",
        created_at_ms: updated, updated_at_ms: updated,
      });
    }
    let imported = 0;
    if (sessions.length) {
      const res = await apiJson("/api/chat/sessions/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sessions }),
      });
      if (!res.ok || res.imported + res.skipped !== sessions.length) throw new Error();
      if (res.skipped) {
        // Another tab may have created an ID since our read.
        for (const item of sessions) {
          const saved = await readSession(item.id);
          if (JSON.stringify(saved.turns.map(compactTurnForApi)) !== JSON.stringify(item.turns)) throw new Error();
        }
      }
      imported = res.imported;
    }
    showToast({ message: imported ? t("chat.migrated_sessions", { n: imported }) : t("chat.import_unchanged"), type: "ok" });
    await hydrateSessionsFromServer();
  } catch {
    showToast({ message: t("chat.import_failed"), type: "error" });
  } finally {
    btn.disabled = false;
  }
}

export function retryChatSessionList() {
  if (sessionListError) hydrateSessionsFromServer();
}

async function hydrateSessionsFromServer(restoreActive = false) {
  if (loadingSessions) return;
  loadingSessions = true;
  const initial = draftSession;
  try {
    const { sessions } = await apiJson("/api/chat/sessions?limit=500");
    if (!Array.isArray(sessions)) throw new Error(t("chat.load_failed"));
    const byId = new Map(state.chatSessions.map((s) => [s.id, s]));
    for (const row of sessions) {
      if (!byId.has(row.id)) state.chatSessions.push({ ...row, turns: [], _loaded: false });
    }
    sortSessionsInMemory();
    sessionListError = false;
    const savedId = localStorage.getItem(ACTIVE_SESSION_KEY);
    if (restoreActive && initial === draftSession && !initial?.turns.length && !openingSession &&
        !hasActiveStream() && !$("chat-input").value && !hasPendingAttachments() && savedId) {
      await openChatSession(savedId, true);
    }
  } catch {
    sessionListError = true;
  } finally {
    loadingSessions = false;
    renderSessionList();
  }
}

async function openChatSession(sessionId, restoring = false) {
  const target = state.chatSessions.find((s) => s.id === sessionId);
  if (!target || target._deleting || target._saving) return;
  const request = {};
  openingSession = request;
  setStreamingUi(hasActiveStream());
  try {
    if (!target._loaded) {
      const data = await readSession(target.id);
      if (openingSession !== request || !state.chatSessions.includes(target) || target._deleting) return;
      Object.assign(target, data, { _loaded: true });
    }
    if (restoring && ($("chat-input").value || hasPendingAttachments() || draftSession?._reader || hasActiveStream())) return;
  } catch (err) {
    if (openingSession === request) showToast({ message: err.message, type: "error" });
    return;
  } finally {
    if (openingSession === request) openingSession = null;
    setStreamingUi(hasActiveStream());
  }
  if (hasActiveStream()) stopActiveStreams();
  stashComposer();

  // Keep unavailable selections visible until discovery catches up or the user changes them.
  state.chatModelB = target.compare_model_id || "";
  state.chatCompareMode = Boolean(state.chatModelB);
  state.chatModelA = target.model_id || defaultLocalChatModel(state.chatModelB);
  activateSession(target);
}

/* --- Session Sidebar Rendering & Actions --- */

function classifySessionGroup(session, startOfTodayMs, sevenDaysAgoMs) {
  if (session.pinned) return "pinned";
  const ts = session.updated_at_ms || session.created_at_ms || 0;
  if (ts >= startOfTodayMs) return "today";
  if (ts >= sevenDaysAgoMs) return "week";
  return "earlier";
}

export function renderSessionSelect() {
  renderSessionList();
}

function renderSessionList() {
  const listEl = $("chat-session-list");
  if (!listEl) return;

  const retry = sessionListError
    ? `<button type="button" class="link-btn" data-chat-reload>${escapeHtml(t("chat.load_failed"))}</button>`
    : "";
  const q = searchQuery.trim().toLowerCase();
  const filtered = q
    ? state.chatSessions.filter((s) => {
        const hay = `${s.title || ""} ${s.preview || ""} ${s.model_id || ""}`.toLowerCase();
        return hay.includes(q);
      })
    : state.chatSessions;

  if (!filtered.length) {
    const emptyMsg = q
      ? t("chat.no_sessions_match", "没有匹配的会话")
      : t("chat.no_sessions_yet", "暂无历史会话");
    listEl.innerHTML = `${retry}<div class="chat-session-empty">${escapeHtml(emptyMsg)}</div>`;
    return;
  }

  const now = new Date();
  const startOfTodayMs = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const sevenDaysAgoMs = startOfTodayMs - 6 * 24 * 60 * 60 * 1000;

  const buckets = { pinned: [], today: [], week: [], earlier: [] };
  for (const s of filtered) {
    buckets[classifySessionGroup(s, startOfTodayMs, sevenDaysAgoMs)].push(s);
  }

  const groups = [
    { key: "pinned", label: t("chat.group_pinned", "已置顶") },
    { key: "today", label: t("chat.group_today", "今天") },
    { key: "week", label: t("chat.group_7d", "近 7 天") },
    { key: "earlier", label: t("chat.group_earlier", "更早") },
  ];

  let html = retry;
  for (const g of groups) {
    const items = buckets[g.key];
    if (!items.length) continue;
    html += `<div class="chat-session-group-label">${escapeHtml(g.label)}</div>`;
    for (const s of items) {
      const isActive = s.id === state.activeChatSessionId;
      const title = s.title || s.preview || s._text?.slice(0, 36) || t("chat.new_session", "新对话");
      const metaModel = s.model_id ? shortModelName(s.model_id) : "";
      const pinTitle = s.pinned ? t("chat.unpin_session", "取消置顶") : t("chat.pin_session", "置顶");
      const renTitle = t("chat.rename_session", "重命名");
      const delTitle = t("chat.delete_session", "删除会话");

      html += `<div class="chat-session-item${isActive ? " is-active" : ""}" role="listitem" data-session-id="${escapeAttr(s.id)}">
        <div class="chat-session-main">
          <div class="chat-session-title">${escapeHtml(title)}</div>
          ${s._saveError ? `<button type="button" class="link-btn" data-sess-act="save">${escapeHtml(t(s._saveError))}</button>` : ""}
          ${metaModel ? `<div class="chat-session-meta">${escapeHtml(metaModel)}</div>` : ""}
        </div>
        <div class="chat-session-actions">
          <button type="button" ${s._draft ? "disabled" : ""} class="chat-session-act-btn${s.pinned ? " is-pinned" : ""}" data-sess-act="pin" title="${escapeAttr(pinTitle)}" aria-label="${escapeAttr(pinTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="${s.pinned ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>
          </button>
          <button type="button" ${s._draft ? "disabled" : ""} class="chat-session-act-btn" data-sess-act="rename" title="${escapeAttr(renTitle)}" aria-label="${escapeAttr(renTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>
          </button>
          <button type="button" class="chat-session-act-btn is-danger" data-sess-act="delete" title="${escapeAttr(delTitle)}" aria-label="${escapeAttr(delTitle)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg>
          </button>
        </div>
      </div>`;
    }
  }
  listEl.innerHTML = html;
}

function syncTopbarTitle() {
  const titleEl = $("chat-active-title");
  if (!titleEl) return;
  const s = getActiveSession();
  const label = s?.title || t("chat.new_session", "新对话");
  titleEl.textContent = label;
  const btn = $("btn-chat-title");
  if (btn) btn.title = label;
}

function beginInlineRename(sessionId) {
  const session = state.chatSessions.find((s) => s.id === sessionId);
  if (!session || session._draft || sessionBusy(session) || editingSessionId === sessionId) return;
  closeAllChatPopovers();

  // Prefer inline edit inside the topbar if renaming active session, else inside the rail item
  const isActive = session.id === state.activeChatSessionId;
  const host = isActive
    ? $("btn-chat-title")
    : document.querySelector(`.chat-session-item[data-session-id="${CSS.escape(sessionId)}"] .chat-session-title`);
  if (!host) return;

  editingSessionId = sessionId;
  const prevTitle = session.title || "";
  const input = document.createElement("input");
  input.type = "text";
  input.value = prevTitle;
  input.maxLength = 120;
  input.style.cssText =
    "height:28px;padding:0 8px;border-radius:6px;font-size:13px;font-weight:600;width:220px;max-width:100%;";

  let finished = false;
  const finish = async (commit) => {
    if (finished) return;
    finished = true;
    editingSessionId = null;
    const next = input.value.trim();
    if (isActive) {
      host.innerHTML = `<span id="chat-active-title">${escapeHtml((commit && next) || prevTitle || t("chat.new_session", "新对话"))}</span>`;
    } else {
      renderSessionList();
    }
    if (commit && next && next !== prevTitle && !sessionBusy(session)) {
      if (await saveSession(session, { title: next })) {
        showToast({ message: t("chat.session_renamed", "已重命名"), type: "ok", durationMs: 1800 });
      }
    }
    syncTopbarTitle();
  };

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      finish(true);
    } else if (e.key === "Escape") {
      e.preventDefault();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true));

  host.innerHTML = "";
  host.appendChild(input);
  input.focus();
  input.select();
}

function sessionBusy(session) {
  return Boolean(session._saving || session._deleting || openingSession ||
    (session.id === state.activeChatSessionId && hasActiveStream()));
}

function togglePinSession(sessionId) {
  const session = state.chatSessions.find((s) => s.id === sessionId);
  if (!session || session._draft || sessionBusy(session)) return;
  closeAllChatPopovers();
  saveSession(session, { pinned: !session.pinned });
}

async function deleteSessionById(sessionId) {
  const session = state.chatSessions.find((s) => s.id === sessionId);
  if (!session || session._saving || session._deleting) return;
  closeAllChatPopovers();
  const confirmed = await confirmDialog(
    t("chat.delete_confirm", "确定删除该会话及其全部消息？"),
    {
      title: t("chat.delete_session", "删除会话"),
      confirmLabel: t("action.delete", "删除"),
    }
  );
  if (!confirmed || session._saving || session.id !== sessionId) return;
  if (state.activeChatSessionId === sessionId && hasActiveStream()) stopActiveStreams();
  session._deleting = true;
  setStreamingUi(hasActiveStream());
  try {
    if (!session._draft) {
      const path = `/api/chat/sessions/${encodeURIComponent(sessionId)}`;
      await apiJson(`${path}?expected_updated_at_ms=${session.updated_at_ms}`, { method: "DELETE" });
    }
    state.chatSessions = state.chatSessions.filter((row) => row !== session);
    if (state.activeChatSessionId === sessionId) activateSession(createDraftSession());
    else renderSessionList();
    showToast({ message: t("chat.session_deleted", "会话已删除"), type: "ok", durationMs: 2000 });
  } catch (err) {
    showToast({ message: err?.message || t("status.failed", "失败"), type: "error" });
  } finally {
    session._deleting = false;
    setStreamingUi(hasActiveStream());
  }
}

function exportActiveSessionMarkdown() {
  closeAllChatPopovers();
  const session = getActiveSession();
  if (!session?.turns?.length) return;
  const title = session.title || "mira-chat";
  const lines = [`# ${title}`, ""];
  for (const turn of session.turns) {
    if (turn.role === "user") {
      lines.push("## User", "", turn.text || "[image]", "");
    } else if (turn.role === "assistant") {
      lines.push(`## Assistant (${turn.model || "Model"})`, "");
      if (turn.reasoning) {
        lines.push("<details><summary>Reasoning</summary>", "", turn.reasoning, "", "</details>", "");
      }
      lines.push(turn.text || "", "");
    }
  }
  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${title.replace(/[^\w\u4e00-\u9fa5-]+/g, "_").slice(0, 48) || "mira-chat"}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast({ message: t("chat.exported_md", "已导出 Markdown"), type: "ok", durationMs: 2000 });
}

/* --- Sidebar Collapse / Mobile Overlay --- */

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
  if (!open && rail.contains(document.activeElement)) toggleBtn?.focus();
  rail.inert = !open;
}

function closeMobileChatRail() {
  $("chat-workspace")?.classList.remove("is-rail-open-mobile");
  applyChatRailState();
}

function toggleChatRail() {
  if (isNarrowChatViewport()) {
    $("chat-workspace")?.classList.toggle("is-rail-open-mobile");
  } else {
    state.chatRailCollapsed = !state.chatRailCollapsed;
    localStorage.setItem(RAIL_COLLAPSED_KEY, String(state.chatRailCollapsed));
  }
  applyChatRailState();
}

/* --- History Context & Thumbnails --- */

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

function formatTokenCount(tokens) {
  const n = Number(tokens || 0);
  if (!Number.isFinite(n) || n <= 0) return "0";
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10_000 ? 0 : 1)}k`;
  return String(Math.round(n));
}

function getDocFormatBadge(filename, mimeType = "") {
  const name = String(filename || "");
  const dotIdx = name.lastIndexOf(".");
  if (dotIdx > 0 && dotIdx < name.length - 1) {
    const ext = name.slice(dotIdx + 1).toUpperCase();
    if (ext.length <= 5) return ext;
  }
  const mime = String(mimeType || "").toLowerCase();
  if (mime.includes("pdf")) return "PDF";
  if (mime.includes("wordprocessingml")) return "DOCX";
  if (mime.includes("json")) return "JSON";
  if (mime.includes("markdown")) return "MD";
  if (mime.includes("csv")) return "CSV";
  if (mime.includes("xml")) return "XML";
  return "TXT";
}

export function formatDocumentBlock(doc) {
  const safeName = String(doc?.filename || "document.txt").replace(/"/g, "'");
  const attrs = [`filename="${safeName}"`];
  if (doc?.mimeType) {
    attrs.push(`type="${String(doc.mimeType).replace(/"/g, "'")}"`);
  }
  if (doc?.pageCount != null) {
    attrs.push(`pages="${doc.pageCount}"`);
  }
  if (doc?.estimatedTokens != null) {
    attrs.push(`tokens="${doc.estimatedTokens}"`);
  }
  if (doc?.truncated) {
    attrs.push('truncated="true"');
  }
  const body = String(doc?.text ?? doc?.excerpt ?? "");
  return `<attachment ${attrs.join(" ")}>\n${body}\n</attachment>`;
}

export function buildUserMessageContent(text, images = [], documents = []) {
  const docBlocks = (Array.isArray(documents) ? documents : [])
    .filter((d) => d && (d.text || d.excerpt || d.filename))
    .map((d) => formatDocumentBlock(d));
  const promptText = String(text || "").trim();
  const combinedParts = [...docBlocks];
  if (promptText) combinedParts.push(promptText);
  const combinedText = combinedParts.join("\n\n");

  const validImages = (Array.isArray(images) ? images : []).filter(Boolean);
  if (validImages.length > 0) {
    return [
      { type: "text", text: combinedText || "Describe this image." },
      ...validImages.map((url) => ({ type: "image_url", image_url: { url } })),
    ];
  }
  return combinedText || "[image]";
}

function getTurnImages(turn) {
  if (!turn) return [];
  if (Array.isArray(turn.fullImages) && turn.fullImages.length) {
    return turn.fullImages.filter(Boolean);
  }
  if (Array.isArray(turn.thumbs) && turn.thumbs.length) {
    return turn.thumbs.filter(Boolean);
  }
  const single = turn.fullImage || turn.thumb;
  return single ? [single] : [];
}

function getTurnThumbs(turn) {
  if (!turn) return [];
  if (Array.isArray(turn.thumbs) && turn.thumbs.length) {
    return turn.thumbs.filter(Boolean);
  }
  return turn.thumb ? [turn.thumb] : [];
}
export function buildHistoryMessagesFromTurns(turns) {
  const list = Array.isArray(turns) ? turns : [];
  let imgCount = 0;
  const result = [];
  for (let i = list.length - 1; i >= 0; i--) {
    const turn = list[i];
    if (turn.failedDraft) continue;
    if (turn.role === "user") {
      const turnImages = getTurnImages(turn);
      const turnDocs = Array.isArray(turn.documents) ? turn.documents : [];
      let allowedImages = [];
      if (turnImages.length > 0 && imgCount < MAX_HISTORY_IMAGES) {
        imgCount += 1;
        allowedImages = turnImages;
      }
      result.unshift({
        role: "user",
        content: buildUserMessageContent(turn.text, allowedImages, turnDocs),
      });
    } else if (turn.role === "assistant" && turn.text && !turn.error) {
      result.unshift({ role: "assistant", content: turn.text });
    }
  }
  return result.slice(-MAX_CONTEXT_MESSAGES);
}

export function rebuildChatHistoryFromSession(session) {
  state.chatHistory = buildHistoryMessagesFromTurns(session?.turns || []);
  return state.chatHistory;
}

/* --- Feed & Welcome State --- */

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
  if (hasAvailableChatModel()) {
    titleEl.textContent = t("chat.welcome_heading", "有什么可以帮你的？");
    subEl.textContent = t(
      "chat.empty_sub",
      "输入问题、粘贴或拖入图片开始对话，可在下方直接切换模型与思考深度。"
    );
  } else {
    titleEl.textContent = t("chat.empty_title_unconfigured", "尚未加载可用对话模型");
    subEl.textContent = "";
  }
}

function setEmptyLayoutState(isEmpty) {
  $("chat-main")?.classList.toggle("is-empty", Boolean(isEmpty));
  if (isEmpty) {
    $("btn-chat-jump")?.classList.add("hidden");
    syncWelcomeText();
  }
}

export function refreshChatLocale() {
  syncChatModelReadiness();
  renderSessionList();
  syncTopbarTitle();
  if (!hasActiveStream()) {
    renderActiveSessionFeed();
  }
}

/* --- Message Rendering --- */

function clearCardErrorBanner(card) {
  card.box.classList.remove("is-error");
  card.actionsEl?.classList.remove("hidden");
  card.box.querySelector(".msg-error-banner")?.remove();
}

function renderCardErrorBanner(card, failure, { retryAction = "regen", compareSide = null } = {}) {
  clearCardErrorBanner(card);
  card.box.classList.add("is-error");
  card.actionsEl?.classList.toggle("hidden", !card.box.dataset.rawText);
  const { errorMessage, errorStatus, errorDetail } = failure;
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
  } else if (retryAction && (errorDetail?.retryable ?? (!errorStatus || errorStatus >= 500 || errorStatus === 429 || errorStatus === 408))) {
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
  if (val?.error) {
    renderCardErrorBanner(card, val, {
      retryAction,
      compareSide,
    });
  } else {
    clearCardErrorBanner(card);
  }
}

function attachComparePickButtons(session, turn, cardA, cardB) {
  const cmp = turn?.compare;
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

  const applyPick = (side, modelId, val) => {
    if (!val?.content || sessionBusy(session)) return;
    cmp.picked = side;
    turn.text = val.content || "";
    turn.reasoning = val.reasoning || "";
    turn.model = modelId;
    turn.metrics = val.metrics || "";
    turn.error = Boolean(val.error && !val.content);
    syncPickedUi();
    rebuildChatHistoryFromSession(session);
    saveSession(session);
    showToast({
      message: t("chat.picked_model", { model: shortModelName(modelId) }, `已选用 ${shortModelName(modelId)} 继续对话`),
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
  if (fenceMatch) text = fenceMatch[1].trim();
  return text.replace(/\n{3,}/g, "\n\n").trim();
}

function createUserMessageElement(text, thumbsOrThumb, documents = []) {
  const div = document.createElement("div");
  div.className = "msg user";
  const bubble = document.createElement("div");
  bubble.className = "msg-user-bubble";
  const thumbs = (Array.isArray(thumbsOrThumb) ? thumbsOrThumb : thumbsOrThumb ? [thumbsOrThumb] : [])
    .filter((src) => String(src).startsWith("data:image/"));
  const docs = Array.isArray(documents) ? documents : [];
  if (thumbs.length || docs.length) {
    bubble.innerHTML = renderUserMessageAttachmentsHtml(thumbs, docs);
  }
  const fallbackTag = docs.length
    ? t("chat.attached_files_tag", { n: docs.length }, `[已附 ${docs.length} 个文档]`)
    : t("chat.attached_image_tag", "[已附图片]");
  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = text || fallbackTag;
  bubble.appendChild(body);
  div.appendChild(bubble);
  return div;
}

function createAssistantMessageCard(modelId, { turnIndex = -1, showRegenerate = true, streaming = false } = {}) {
  const box = document.createElement("div");
  box.className = streaming ? "msg is-streaming" : "msg";
  box.dataset.turnIndex = String(turnIndex);
  const shortName = shortModelName(modelId || "Model");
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
      <button type="button" class="msg-action-btn" data-chat-copy>${escapeHtml(t("chat.copy_msg", "复制"))}</button>
      ${showRegenerate ? `<button type="button" class="msg-action-btn" data-chat-regen>${escapeHtml(t("chat.regenerate", "重新生成"))}</button>` : ""}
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

function renderUserMessageAttachmentsHtml(thumbs, documents) {
  const thumbHtml = (thumbs || [])
    .map((src) => `<img class="msg-thumb" src="${escapeAttr(src)}" alt="attached" />`)
    .join("");
  const docs = Array.isArray(documents) ? documents : [];
  const docsHtml = docs.length
    ? `<div class="msg-attachments">${docs
        .map((doc) => {
          const badge = getDocFormatBadge(doc.filename, doc.mimeType);
          const metaParts = [];
          if (doc.pageCount != null) {
            metaParts.push(t("chat.doc_pages", { n: doc.pageCount }, `${doc.pageCount} 页`));
          }
          if (doc.estimatedTokens > 0) {
            metaParts.push(`~${formatTokenCount(doc.estimatedTokens)} tok`);
          }
          const meta = metaParts.join(" · ");
          return `<span class="msg-doc-pill"><span class="msg-doc-pill-badge">${escapeHtml(badge)}</span><span class="msg-doc-pill-name" title="${escapeAttr(doc.filename)}">${escapeHtml(doc.filename)}</span>${meta ? `<span class="msg-doc-pill-meta">${escapeHtml(meta)}</span>` : ""}</span>`;
        })
        .join("")}</div>`
    : "";
  return `${thumbHtml}${docsHtml}`;
}

function renderActiveSessionFeed() {
  const feed = $("chat-feed");
  if (!feed) return;
  const session = getActiveSession();
  rebuildChatHistoryFromSession(session);
  syncTopbarTitle();
  if (!session.turns || !session.turns.length) {
    feed.innerHTML = "";
    setEmptyLayoutState(true);
    return;
  }
  setEmptyLayoutState(false);
  feed.innerHTML = "";
  session.turns.forEach((turn, idx) => {
    const showRegenerate = idx === session.turns.length - 1 && session.turns[idx - 1]?.role === "user";
    if (turn.role === "user") {
      const thumbs = getTurnThumbs(turn);
      const docs = Array.isArray(turn.documents) ? turn.documents : [];
      feed.appendChild(createUserMessageElement(turn.text, thumbs, docs));
      for (const [model, failure] of turn.failedDraft || []) {
        const card = createAssistantMessageCard(model, { showRegenerate: false });
        populateAssistantCard(card, failure);
        feed.appendChild(card.box);
      }
    } else if (turn.compare && turn.compare.modelA && turn.compare.modelB) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(turn.compare.modelA, { turnIndex: idx, showRegenerate });
      const cardB = createAssistantMessageCard(turn.compare.modelB, { turnIndex: idx, showRegenerate });
      cardA.box.dataset.compareSide = "A";
      cardB.box.dataset.compareSide = "B";
      populateAssistantCard(cardA, turn.compare.valA, { retryAction: "compare", compareSide: "A" });
      populateAssistantCard(cardB, turn.compare.valB, { retryAction: "compare", compareSide: "B" });
      attachComparePickButtons(session, turn, cardA, cardB);
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
    } else {
      const card = createAssistantMessageCard(turn.model || "Assistant", { turnIndex: idx, showRegenerate });
      populateAssistantCard(card, turn, { retryAction: showRegenerate ? "regen" : null });
      feed.appendChild(card.box);
    }
  });
  scrollFeedToBottom(true);
  requestAnimationFrame(() => scrollFeedToBottom(true));
}

/* --- Image & Document Attachments --- */

function makeAttachmentId(prefix = "att") {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

export function renderAttachedFiles() {
  const p = $("chat-image-preview");
  if (!p) return;
  const items = Array.isArray(state.attachedFiles) ? state.attachedFiles : [];
  if (!items.length) {
    p.classList.add("hidden");
    p.innerHTML = "";
    return;
  }

  p.classList.remove("hidden");
  let totalDocTokens = 0;
  let anyTruncated = false;

  const chipsHtml = items
    .map((item) => {
      if (item.loading) {
        const badge = getDocFormatBadge(item.filename, item.mimeType);
        return `<div class="attach-chip is-loading" data-att-id="${escapeAttr(item.id)}">
          <span class="attach-chip-badge">${escapeHtml(badge)}</span>
          <div class="attach-chip-info">
            <span class="attach-chip-name" title="${escapeAttr(item.filename)}">${escapeHtml(item.filename)}</span>
            <span class="attach-chip-meta">${escapeHtml(t("chat.extracting_doc", "正在解析..."))}</span>
          </div>
        </div>`;
      }
      if (item.kind === "image") {
        return `<div class="attach-chip is-image" data-att-id="${escapeAttr(item.id)}">
          <img src="${escapeAttr(item.dataUrl)}" alt="preview" />
          <div class="attach-chip-info">
            <span class="attach-chip-name" title="${escapeAttr(item.filename)}">${escapeHtml(item.filename)}</span>
            <span class="attach-chip-meta">${escapeHtml(t("chat.attach_image", "图片"))}</span>
          </div>
          <button type="button" class="attach-chip-rm" data-remove-att="${escapeAttr(item.id)}" aria-label="${escapeAttr(t("action.remove", "移除"))}" title="${escapeAttr(t("action.remove", "移除"))}">×</button>
        </div>`;
      }

      totalDocTokens += Number(item.estimatedTokens || 0);
      if (item.truncated) anyTruncated = true;
      const badge = getDocFormatBadge(item.filename, item.mimeType);
      const metaParts = [];
      if (item.pageCount != null) {
        metaParts.push(t("chat.doc_pages", { n: item.pageCount }, `${item.pageCount} 页`));
      }
      metaParts.push(`~${formatTokenCount(item.estimatedTokens)} tok`);
      const warnings = Array.isArray(item.warnings) ? item.warnings : [];
      const hasWarn = warnings.length > 0 || Boolean(item.truncated);
      const warnTitle = warnings.join(" ") || (item.truncated ? t("chat.doc_truncated_badge", "内容已截断") : "");
      return `<div class="attach-chip is-doc${hasWarn ? " has-warning" : ""}" data-att-id="${escapeAttr(item.id)}">
        <span class="attach-chip-badge">${escapeHtml(badge)}</span>
        <div class="attach-chip-info">
          <span class="attach-chip-name" title="${escapeAttr(item.filename)}">${escapeHtml(item.filename)}</span>
          <span class="attach-chip-meta">${escapeHtml(metaParts.join(" · "))}</span>
        </div>
        ${hasWarn ? `<span class="attach-chip-warn" title="${escapeAttr(warnTitle)}" aria-label="${escapeAttr(warnTitle)}">⚠</span>` : ""}
        <button type="button" class="attach-chip-rm" data-remove-att="${escapeAttr(item.id)}" aria-label="${escapeAttr(t("action.remove", "移除"))}" title="${escapeAttr(t("action.remove", "移除"))}">×</button>
      </div>`;
    })
    .join("");

  let warningBarHtml = "";
  if (totalDocTokens >= LARGE_ATTACHMENTS_TOKEN_WARN || anyTruncated) {
    const warnText =
      totalDocTokens >= LARGE_ATTACHMENTS_TOKEN_WARN
        ? t(
            "chat.attachments_large_warning",
            { tokens: formatTokenCount(totalDocTokens) },
            `已附加文档约 ~${formatTokenCount(totalDocTokens)} tokens，请确认当前模型上下文窗口足够。`
          )
        : t("chat.attachments_truncated_warning", "部分超长文档已按上限自动截断。");
    warningBarHtml = `<div class="attach-warning-bar" role="status">⚠ ${escapeHtml(warnText)}</div>`;
  }

  p.innerHTML = `${chipsHtml}${warningBarHtml}`;
  p.querySelectorAll("button[data-remove-att]").forEach((btn) => {
    btn.addEventListener("click", () => removeAttachedFile(btn.dataset.removeAtt));
  });
}

export function removeAttachedFile(id) {
  if (!Array.isArray(state.attachedFiles)) return;
  state.attachedFiles = state.attachedFiles.filter((item) => item.id !== id);
  renderAttachedFiles();
}

export function setAttachedImage(dataUrl, filename = "image.png") {
  if (!dataUrl || !String(dataUrl).startsWith("data:image/")) return;
  if (!Array.isArray(state.attachedFiles)) state.attachedFiles = [];
  const mimeMatch = String(dataUrl).match(/^data:([^;]+);base64,/i);
  state.attachedFiles.push({
    id: makeAttachmentId("img"),
    kind: "image",
    filename: filename || "image.png",
    mimeType: mimeMatch ? mimeMatch[1] : "image/png",
    dataUrl,
  });
  renderAttachedFiles();
}

export function clearAttachedFiles() {
  state.attachedFiles = [];
  const input = $("chat-image-file");
  if (input) input.value = "";
  renderAttachedFiles();
}

export function clearAttachedImage() {
  clearAttachedFiles();
}

function attachImageFile(file) {
  return new Promise((resolve) => {
    const session = getActiveSession();
    const reader = new FileReader();
    session._reader = reader;
    reader.onload = () => {
      const url = String(reader.result || "");
      if (url.startsWith("data:image/")) {
        if (session.id === state.activeChatSessionId) {
          setAttachedImage(url, file.name || "image.png");
        } else {
          if (!Array.isArray(session._attachments)) session._attachments = [];
          const mimeMatch = url.match(/^data:([^;]+);base64,/i);
          session._attachments.push({
            id: makeAttachmentId("img"),
            kind: "image",
            filename: file.name || "image.png",
            mimeType: mimeMatch ? mimeMatch[1] : "image/png",
            dataUrl: url,
          });
        }
      }
      resolve();
    };
    reader.onerror = () => {
      showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
      resolve();
    };
    reader.onloadend = () => {
      if (session._reader === reader) session._reader = null;
    };
    reader.readAsDataURL(file);
  });
}

async function extractAndAttachDocument(file) {
  if (!file) return;
  if (file.size > MAX_CLIENT_UPLOAD_BYTES) {
    showToast({
      message: t(
        "toast.doc_too_large",
        { name: file.name || "file", mb: 16 },
        `文件 ${file.name || "file"} 超过 16 MB 上限`
      ),
      type: "error",
    });
    return;
  }

  const session = getActiveSession();
  if (!Array.isArray(state.attachedFiles)) state.attachedFiles = [];
  const tempId = makeAttachmentId("loading");
  state.attachedFiles.push({
    id: tempId,
    kind: "document",
    filename: file.name || "document.txt",
    mimeType: file.type || "",
    loading: true,
  });
  renderAttachedFiles();

  const removeTempPlaceholder = () => {
    state.attachedFiles = state.attachedFiles.filter((item) => item.id !== tempId);
    if (session.id === state.activeChatSessionId) renderAttachedFiles();
  };

  try {
    const form = new FormData();
    form.append("file", file, file.name || "document.txt");
    const resp = await fetch("/api/chat/attachments/extract", {
      method: "POST",
      credentials: "same-origin",
      headers: authHeaders(),
      body: form,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const errCode = data?.error?.code || "";
      const errMsg = data?.error?.message || `HTTP ${resp.status}`;
      let localized = errMsg;
      if (errCode === "encrypted_pdf") {
        localized = t("toast.doc_encrypted_pdf", { name: file.name }, `无法解析加密 PDF：${file.name}`);
      } else if (errCode === "payload_too_large" || resp.status === 413) {
        localized = t(
          "toast.doc_too_large",
          { name: file.name, mb: 16 },
          `文件 ${file.name} 超过 16 MB 上限`
        );
      } else if (errCode === "unsupported_media_type" || resp.status === 415) {
        localized = t(
          "toast.doc_unsupported",
          { name: file.name },
          `不支持的二进制文件格式：${file.name}`
        );
      } else if (errCode === "zip_bomb_detected") {
        localized = t(
          "toast.doc_zip_bomb",
          { name: file.name },
          `文档 ${file.name} 触发压缩安全限制，已拒绝解析`
        );
      } else {
        localized = t(
          "toast.doc_extract_failed",
          { name: file.name, reason: errMsg },
          `解析 ${file.name} 失败：${errMsg}`
        );
      }
      removeTempPlaceholder();
      showToast({ message: localized, type: "error", durationMs: 4200 });
      return;
    }

    const docItem = {
      id: makeAttachmentId("doc"),
      serverId: data.id || "",
      kind: "document",
      filename: data.filename || file.name || "document.txt",
      mimeType: data.mime_type || file.type || "text/plain",
      text: String(data.text || ""),
      charCount: Number(data.char_count || 0),
      estimatedTokens: Number(data.estimated_tokens || 0),
      pageCount: data.page_count ?? null,
      truncated: Boolean(data.truncated),
      warnings: Array.isArray(data.warnings) ? data.warnings : [],
    };
    if (session.id === state.activeChatSessionId) {
      const idx = state.attachedFiles.findIndex((item) => item.id === tempId);
      if (idx >= 0) {
        state.attachedFiles[idx] = docItem;
      } else {
        state.attachedFiles.push(docItem);
      }
      renderAttachedFiles();
    } else {
      state.attachedFiles = state.attachedFiles.filter((item) => item.id !== tempId);
      if (!Array.isArray(session._attachments)) session._attachments = [];
      session._attachments.push(docItem);
    }

    if (docItem.warnings.length > 0) {
      const isEmptyPdf = docItem.charCount === 0 && docItem.mimeType === "application/pdf";
      showToast({
        message: isEmptyPdf
          ? t(
              "toast.doc_empty_pdf",
              { name: docItem.filename },
              `${docItem.filename} 未提取到文本（可能是扫描件或纯图片 PDF）`
            )
          : docItem.warnings[0],
        type: "info",
        durationMs: 4200,
      });
    }
  } catch (err) {
    removeTempPlaceholder();
    showToast({
      message: t(
        "toast.doc_extract_failed",
        { name: file.name || "file", reason: err?.message || "network error" },
        `解析 ${file.name || "file"} 失败：${err?.message || "network error"}`
      ),
      type: "error",
      durationMs: 4200,
    });
  }
}

async function handleIncomingChatFiles(fileList) {
  const files = Array.from(fileList || []).filter(Boolean);
  if (!files.length) return;
  for (const file of files) {
    if (file.type && file.type.startsWith("image/")) {
      await attachImageFile(file);
    } else {
      await extractAndAttachDocument(file);
    }
  }
}

/* --- Streaming Completion --- */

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
  let sawDone = false;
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
    if (card.box.isConnected) scrollFeedToBottom(false);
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
    const { supported, defaultEffort } = getReasoningSpec(model);
    const chosenEffort = state.chatReasoning;
    const effectiveReasoning =
      chosenEffort && supported.includes(chosenEffort) ? chosenEffort : defaultEffort;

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
      if (!payload) return;
      if (payload === "[DONE]") {
        sawDone = true;
        return;
      }
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        // ignore partial/malformed JSON line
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

    // Flush trailing UTF-8 bytes and any final SSE line lacking a trailing newline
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

  if (aborted && !content) {
    const failure = { error: true, errorMessage: t("chat.stopped") };
    renderCardErrorBanner(card, failure, { retryAction, compareSide });
    return { content, reasoning, metrics: card.metricsEl.textContent, ...failure, partial: false };
  }
  const complete = !aborted && (sawDone || Boolean(finishReason));
  return { content, reasoning, metrics: card.metricsEl.textContent, error: false, errorMessage: "", partial: false, complete };
}

function replacementFailure(result, signal) {
  if (signal.aborted) return { error: true, errorMessage: t("chat.stopped") };
  if (result.error) return result;
  if (!result.complete || !result.content?.trim()) return { error: true, errorMessage: t("chat.stream_interrupted") };
  return null;
}

function setStreamingUi(isStreaming, modelReady = validateChatPreflight().ok) {
  const sendBtn = $("btn-chat-send");
  const stopBtn = $("btn-chat-stop");
  if (sendBtn) {
    sendBtn.classList.toggle("hidden", isStreaming);
    sendBtn.disabled = isStreaming || sessionBusy(getActiveSession()) || !modelReady;
  }
  stopBtn?.classList.toggle("hidden", !isStreaming);
}

function restoreAttachmentsToComposer(attachmentsOrImage, images = [], documents = []) {
  if (Array.isArray(attachmentsOrImage)) {
    state.attachedFiles = attachmentsOrImage
      .filter((a) => a && !a.loading)
      .map((a) => ({ ...a }));
    renderAttachedFiles();
    return;
  }
  const restored = [];
  for (const dataUrl of images) {
    if (!String(dataUrl).startsWith("data:image/")) continue;
    const mimeMatch = String(dataUrl).match(/^data:([^;]+);base64,/i);
    restored.push({
      id: makeAttachmentId("img"),
      kind: "image",
      filename: "image.png",
      mimeType: mimeMatch ? mimeMatch[1] : "image/png",
      dataUrl,
    });
  }
  for (const d of documents) {
    restored.push({
      id: makeAttachmentId("doc"),
      serverId: d.id || "",
      kind: "document",
      filename: d.filename || "document.txt",
      mimeType: d.mimeType || "text/plain",
      text: d.text ?? d.excerpt ?? "",
      charCount: d.charCount ?? String(d.text ?? d.excerpt ?? "").length,
      estimatedTokens: d.estimatedTokens ?? 0,
      pageCount: d.pageCount ?? null,
      truncated: Boolean(d.truncated),
      warnings: Array.isArray(d.warnings) ? d.warnings : [],
    });
  }
  state.attachedFiles = restored;
  renderAttachedFiles();
}

function sameDraftAttachments(currentFiles, submittedAttachments) {
  const cur = Array.isArray(currentFiles) ? currentFiles : [];
  if (Array.isArray(submittedAttachments)) {
    return (
      cur.length === submittedAttachments.length &&
      cur.every((item, idx) => item?.id === submittedAttachments[idx]?.id)
    );
  }
  return cur.length === 0;
}

export function stopActiveStreams() {
  const session = getActiveSession();
  const pending = session.turns.at(-1);

  if (hasActiveStream() && pending?.role === "user" && !pending.failedDraft) {
    // Switching away must not add an unanswered request to the next prompt.
    pending.failedDraft = [[session.model_id, { error: true, errorMessage: t("chat.stopped") }]];
    if (!$("chat-input").value && !hasPendingAttachments()) {
      $("chat-input").value = pending.text;
      autoResizeChatInput();
      const pendingImages = getTurnImages(pending);
      const pendingDocs = Array.isArray(pending.documents) ? pending.documents : [];
      if (pendingImages.length || pendingDocs.length) {
        restoreAttachmentsToComposer(null, pendingImages, pendingDocs);
      }
    }
  }
  for (const ctrl of activeControllers) ctrl.abort();
  activeControllers = [];
  setStreamingUi(false);
}

async function runChatTurn(text, attachmentsOrImage, retryUserIndex = null) {
  const skipAppendUser = retryUserIndex !== null;
  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return false;
  }
  const { modelA, modelB, isCompare } = preflight;

  const session = getActiveSession();
  const feed = $("chat-feed");
  setEmptyLayoutState(false);

  let images = [];
  let documents = [];
  if (typeof attachmentsOrImage === "string" && attachmentsOrImage) {
    images = [attachmentsOrImage];
  } else if (Array.isArray(attachmentsOrImage)) {
    images = attachmentsOrImage
      .filter((a) => a && a.kind === "image" && a.dataUrl)
      .map((a) => a.dataUrl);
    documents = attachmentsOrImage
      .filter((a) => a && a.kind === "document" && !a.loading)
      .map((d) => ({
        id: d.serverId || d.id || "",
        filename: d.filename,
        mimeType: d.mimeType,
        text: d.text ?? d.excerpt ?? "",
        charCount: d.charCount ?? String(d.text ?? d.excerpt ?? "").length,
        estimatedTokens: d.estimatedTokens ?? 0,
        pageCount: d.pageCount ?? null,
        truncated: Boolean(d.truncated),
        warnings: Array.isArray(d.warnings) ? d.warnings : [],
      }));
  } else if (attachmentsOrImage && typeof attachmentsOrImage === "object") {
    images = Array.isArray(attachmentsOrImage.images) ? attachmentsOrImage.images.filter(Boolean) : [];
    documents = Array.isArray(attachmentsOrImage.documents) ? attachmentsOrImage.documents : [];
  }

  const userContent = buildUserMessageContent(text, images, documents);
  const ctrlA = new AbortController();
  activeControllers = [ctrlA];
  setStreamingUi(true);
  const thumbs = !skipAppendUser && images.length
    ? (await Promise.all(images.map((url) => createLightThumbnail(url)))).filter(Boolean)
    : [];
  const primaryThumb = thumbs[0] || null;
  if (ctrlA.signal.aborted) {
    if (activeControllers[0] === ctrlA) {
      activeControllers = [];
      setStreamingUi(false);
      renderActiveSessionFeed();
    }
    return false;
  }

  if (!skipAppendUser) {
    const input = $("chat-input");
    if (input.value.trim() === text && sameDraftAttachments(state.attachedFiles, attachmentsOrImage)) {
      input.value = "";
      autoResizeChatInput();
      clearAttachedFiles();
    }
    feed.querySelectorAll('[data-chat-regen], [data-chat-retry="regen"]').forEach((button) => button.remove());
    feed.appendChild(createUserMessageElement(text, thumbs, documents));

    const fallbackTag = documents.length
      ? t("chat.attached_files_tag", { n: documents.length }, `[已附 ${documents.length} 个文档]`)
      : t("chat.attached_image_tag", "[已附图片]");
    if (!session.title) {
      const titleSeed = text || documents[0]?.filename || fallbackTag;
      session.title = String(titleSeed).replace(/\s+/g, " ").trim().slice(0, 36);
    }
    session.model_id = modelA;
    session.compare_model_id = isCompare ? modelB : "";
    session.turns.push({
      role: "user",
      text,
      thumb: primaryThumb,
      ...(thumbs.length > 1 ? { thumbs } : {}),
      fullImage: images[0] || null,
      ...(images.length > 0 ? { fullImages: images } : {}),
      ...(documents.length > 0 ? { documents } : {}),
    });
    syncTopbarTitle();
  }

  const messages = [];
  const sys = $("chat-system")?.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  const turnIdx = skipAppendUser ? retryUserIndex + 1 : session.turns.length;
  const replacing = turnIdx < session.turns.length;
  for (const h of buildHistoryMessagesFromTurns(session.turns.slice(0, turnIdx - 1))) messages.push(h);
  messages.push({ role: "user", content: userContent });

  scrollFeedToBottom(true);

  let answer;
  try {
    if (isCompare) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(modelA, { turnIndex: turnIdx, showRegenerate: true, streaming: true });
      const cardB = createAssistantMessageCard(modelB, { turnIndex: turnIdx, showRegenerate: true, streaming: true });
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

      if (activeControllers[0] !== ctrlA) return false;
      const valA =
        resA.status === "fulfilled"
          ? resA.value
          : { content: "", reasoning: "", metrics: t("status.failed", "失败"), error: true, errorMessage: "Stream error" };
      const valB =
        resB.status === "fulfilled"
          ? resB.value
          : { content: "", reasoning: "", metrics: t("status.failed", "失败"), error: true, errorMessage: "Stream error" };

      if (replacing) {
        const failureA = replacementFailure(valA, ctrlA.signal);
        const failure = failureA || replacementFailure(valB, ctrlB.signal);
        if (failure) {
          wrap.remove();
          const failed = createAssistantMessageCard(failureA ? modelA : modelB, { showRegenerate: false });
          populateAssistantCard(failed, failure);
          feed.appendChild(failed.box);
          return false;
        }
      }
      const bothEmptyFailed = Boolean(valA.error && !valA.content && valB.error && !valB.content);
      if (bothEmptyFailed) {
        session.turns.at(-1).failedDraft = [[modelA, valA], [modelB, valB]];
        // Do not store broken empty assistant turn; switch both error banners to full-turn retry
        cardA.box.dataset.turnIndex = "-1";
        cardB.box.dataset.turnIndex = "-1";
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
        const primaryVal = !valA.error && valA.content ? valA : !valB.error && valB.content ? valB : valA;
        const primaryModel = primaryVal === valB ? modelB : modelA;
        answer = {
          role: "assistant",
          text: primaryVal.content || valA.content || valB.content || "",
          reasoning: primaryVal.reasoning || "",
          model: primaryModel,
          metrics: primaryVal.metrics || "",
          ...(valA.error && valB.error ? { error: true, errorMessage: valA.errorMessage || valB.errorMessage || "" } : {}),
          compare,
        };
        if (!replacing) attachComparePickButtons(session, answer, cardA, cardB);
      }
    } else {
      const card = createAssistantMessageCard(modelA, { turnIndex: turnIdx, streaming: true });
      feed.appendChild(card.box);
      scrollFeedToBottom(true);

      const res = await streamCompletion(modelA, messages, card, ctrlA.signal, { retryAction: "regen" });
      if (activeControllers[0] !== ctrlA) return false;
      if (replacing) {
        const failure = replacementFailure(res, ctrlA.signal);
        if (failure) {
          renderCardErrorBanner(card, failure);
          return false;
        }
      }
      if (res.error && !res.content) {
        session.turns.at(-1).failedDraft = [[modelA, res]];
        // Failed before any tokens arrived: do not store broken empty assistant turn
        card.box.dataset.turnIndex = "-1";
      } else {
        answer = {
          role: "assistant",
          text: res.content || "",
          reasoning: res.reasoning || "",
          model: modelA,
          metrics: res.metrics || "",
          ...chatErrorFields(res),
        };
      }
    }

    // Keep the original answer and its prompt intact until the replacement is committed.
    if (replacing) {
      const saved = await saveSession(session, null, [...session.turns.slice(0, turnIdx), answer]);
      if (activeControllers[0] === ctrlA) renderActiveSessionFeed();
      hooks.markOverviewDirty();
      return saved;
    }
    if (answer) session.turns.push(answer);
    // Keep newer edits intact if the user started another draft during the request.
    const input = $("chat-input");
    if (session.turns.at(-1)?.failedDraft) {
      if (session.id === state.activeChatSessionId && !input.value && !hasPendingAttachments()) {
        input.value = text;
        autoResizeChatInput();
        if (Array.isArray(attachmentsOrImage) || images.length || documents.length) {
          restoreAttachmentsToComposer(attachmentsOrImage, images, documents);
        }
      }
      return false;
    }
    rebuildChatHistoryFromSession(session);
    await saveSession(session);
    hooks.markOverviewDirty();
    return true;
  } finally {
    if (activeControllers[0] === ctrlA) {
      activeControllers = [];
      setStreamingUi(false);
      scrollFeedToBottom(false);
    }
  }
}

async function retryCompareSide(turnIndex, side, cardBox) {
  const session = getActiveSession();
  if (sessionBusy(session)) return;
  const original = session.turns[turnIndex];
  const turn = original?.compare && { ...original, compare: { ...original.compare } };
  if (!turn?.compare) {
    await regenerateLastTurn();
    return;
  }
  const userTurn = session.turns[turnIndex - 1];
  if (!userTurn || userTurn.role !== "user") {
    await regenerateLastTurn();
    return;
  }
  const targetModel = side === "B" ? turn.compare.modelB : turn.compare.modelA;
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

  const priorHistory = buildHistoryMessagesFromTurns(session.turns.slice(0, turnIndex - 1));
  const messages = [];
  const sys = $("chat-system")?.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of priorHistory) messages.push(h);
  const turnImages = getTurnImages(userTurn);
  const turnDocs = Array.isArray(userTurn.documents) ? userTurn.documents : [];
  messages.push({
    role: "user",
    content: buildUserMessageContent(userTurn.text, turnImages, turnDocs),
  });

  setStreamingUi(true);
  const ctrl = new AbortController();
  activeControllers = [ctrl];
  try {
    const res = await streamCompletion(targetModel, messages, card, ctrl.signal, {
      retryAction: "compare",
      compareSide: side,
    });
    if (activeControllers[0] !== ctrl) return;
    const failure = replacementFailure(res, ctrl.signal);
    if (failure) {
      populateAssistantCard(card, side === "B" ? original.compare.valB : original.compare.valA);
      renderCardErrorBanner(card, failure, { retryAction: "compare", compareSide: side });
      return;
    }
    const nextVal = {
      content: res.content || "",
      reasoning: res.reasoning || "",
      metrics: res.metrics || "",
      ...chatErrorFields(res),
    };
    if (side === "B") turn.compare.valB = nextVal;
    else turn.compare.valA = nextVal;

    const valA = turn.compare.valA;
    const valB = turn.compare.valB;
    if (turn.compare.picked === side || (!turn.compare.picked && (!turn.text || turn.error))) {
      const chosen =
        turn.compare.picked === "B"
          ? valB
          : turn.compare.picked === "A"
            ? valA
            : !valA.error && valA.content
              ? valA
              : !valB.error && valB.content
                ? valB
                : nextVal;
      turn.text = chosen.content || "";
      turn.reasoning = chosen.reasoning || "";
      turn.metrics = chosen.metrics || "";
      turn.model = chosen === valB ? turn.compare.modelB : turn.compare.modelA;
    }
    turn.error = Boolean(valA.error && valB.error);

    const replacement = session.turns.slice();
    replacement[turnIndex] = turn;
    await saveSession(session, null, replacement);
    if (activeControllers[0] === ctrl) renderActiveSessionFeed();
    hooks.markOverviewDirty();
  } finally {
    if (activeControllers[0] === ctrl) {
      activeControllers = [];
      setStreamingUi(false);
      scrollFeedToBottom(false);
    }
  }
}

function autoResizeChatInput() {
  const input = $("chat-input");
  if (!input) return;
  input.style.height = "auto";
  input.style.height = `${Math.min(200, Math.max(44, input.scrollHeight))}px`;
}

async function handleChatSubmit(e) {
  e.preventDefault();
  if (sessionBusy(getActiveSession())) return;
  const pendingAttachments = Array.isArray(state.attachedFiles) ? state.attachedFiles : [];
  if (pendingAttachments.some((item) => item.loading)) {
    showToast({
      message: t("toast.doc_extracting_wait", "正在解析附件，请稍候再发送"),
      type: "info",
    });
    return;
  }
  closeAllChatPopovers();
  const input = $("chat-input");
  const text = input?.value?.trim() || "";
  const attachments = pendingAttachments.slice();
  const preflight = validateChatPreflight({ requireInput: true, text, attachments });
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const session = getActiveSession();
  if (session.turns.at(-1)?.failedDraft) {
    session.turns.pop();
    renderActiveSessionFeed();
  }
  await runChatTurn(text, attachments);
}

async function regenerateLastTurn() {
  const session = getActiveSession();
  if (sessionBusy(session)) return;
  if (!session.turns.length) return;
  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  let lastUserIdx = session.turns.length - 1;
  while (lastUserIdx >= 0 && session.turns[lastUserIdx].role === "assistant") {
    lastUserIdx -= 1;
  }
  const lastUser = lastUserIdx >= 0 ? session.turns[lastUserIdx] : null;
  if (!lastUser || lastUser.role !== "user") return;

  if (lastUser.failedDraft) {
    delete lastUser.failedDraft;
    const currentFiles = Array.isArray(state.attachedFiles) ? state.attachedFiles : [];
    const curImages = currentFiles
      .filter((a) => a && a.kind === "image" && a.dataUrl)
      .map((a) => a.dataUrl);
    const curDocs = currentFiles.filter((a) => a && a.kind === "document" && !a.loading);
    const turnImages = getTurnImages(lastUser);
    const turnDocs = Array.isArray(lastUser.documents) ? lastUser.documents : [];
    const sameImages =
      curImages.length === turnImages.length &&
      curImages.every((url, idx) => url === turnImages[idx]);
    const sameDocs =
      curDocs.length === turnDocs.length &&
      curDocs.every(
        (doc, idx) =>
          doc.filename === turnDocs[idx]?.filename &&
          String(doc.text ?? doc.excerpt ?? "") === String(turnDocs[idx]?.text ?? turnDocs[idx]?.excerpt ?? "")
      );
    if ($("chat-input").value === lastUser.text && sameImages && sameDocs) {
      $("chat-input").value = "";
      clearAttachedFiles();
    }
  }
  renderActiveSessionFeed();
  await runChatTurn(
    lastUser.text,
    {
      images: getTurnImages(lastUser),
      documents: Array.isArray(lastUser.documents) ? lastUser.documents : [],
    },
    lastUserIdx
  );
}

export function startNewChatSession() {
  if (hasActiveStream()) stopActiveStreams();
  closeAllChatPopovers();
  stashComposer();
  activateSession(createDraftSession());
  $("chat-input")?.focus();
}

function toggleCompareMode() {
  closeAllChatPopovers();
  if (!hasAvailableChatModel()) return;
  if (state.chatCompareMode) {
    state.chatCompareMode = false;
    state.chatModelB = "";
    syncChatModelReadiness();
    return;
  }
  state.chatCompareMode = true;
  if (!state.chatModelB || state.chatModelB === state.chatModelA) {
    state.chatModelB = defaultLocalChatModel(state.chatModelA);
  }
  syncChatModelReadiness();
  if (!state.chatModelB) {
    toggleModelPopover("B");
  }
}

export function bindChatEvents() {
  draftSession = createDraftSession();
  state.activeChatSessionId = draftSession.id;
  applyChatRailState();
  syncChatModelReadiness();
  syncOptsOverrideIndicator();
  renderSessionList();
  renderActiveSessionFeed();

  // Hydrate SQLite sessions asynchronously without blocking first paint
  hydrateSessionsFromServer(true);
  const importBtn = $("btn-chat-import");
  const legacy = localStorage.getItem(LEGACY_SESSIONS_KEY);
  if (legacy && legacy !== "[]") importBtn.classList.remove("hidden");
  importBtn.addEventListener("click", importLocalSessions);

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", () => {
    for (const controller of activeControllers) controller.abort();
  });
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });
  $("btn-chat-configure-models")?.addEventListener("click", openModelCatalogFromChat);

  // Sidebar & topbar controls
  $("btn-chat-new-session")?.addEventListener("click", startNewChatSession);
  $("btn-chat-rail-toggle")?.addEventListener("click", toggleChatRail);
  $("btn-chat-rail-close")?.addEventListener("click", toggleChatRail);
  $("chat-rail-backdrop")?.addEventListener("click", closeMobileChatRail);
  window.addEventListener("resize", applyChatRailState);

  $("chat-session-search")?.addEventListener("input", (e) => {
    searchQuery = e.target.value || "";
    renderSessionList();
  });

  $("btn-chat-title")?.addEventListener("click", () => {
    const session = getActiveSession();
    if (session && !session._draft) beginInlineRename(session.id);
  });

  $("btn-chat-compare-toggle")?.addEventListener("click", toggleCompareMode);
  $("btn-chat-compare-exit")?.addEventListener("click", () => {
    state.chatCompareMode = false;
    state.chatModelB = "";
    syncChatModelReadiness();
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
  });

  // Topbar More menu actions
  $("btn-chat-menu-rename")?.addEventListener("click", () => {
    const s = getActiveSession();
    if (s && !s._draft) beginInlineRename(s.id);
  });
  $("btn-chat-menu-pin")?.addEventListener("click", () => {
    const s = getActiveSession();
    if (s && !s._draft) togglePinSession(s.id);
  });
  $("btn-chat-menu-export")?.addEventListener("click", exportActiveSessionMarkdown);
  $("btn-chat-menu-delete")?.addEventListener("click", () => {
    const s = getActiveSession();
    if (s && !s._draft) deleteSessionById(s.id);
  });
  $("btn-chat-clear")?.addEventListener("click", async () => {
    closeAllChatPopovers();
    const session = getActiveSession();
    if (!session.turns.length || sessionBusy(session)) return;
    const confirmed = await confirmDialog(t("chat.clear_confirm"), {
      title: t("action.clear"), confirmLabel: t("action.clear"),
    });
    if (!confirmed || getActiveSession() !== session || sessionBusy(session)) return;
    if (session._draft) {
      session.turns = [];
      session.preview = "";
      session._saveError = null;
    } else if (!await saveSession(session, null, [])) {
      return;
    }
    if (getActiveSession() === session) renderActiveSessionFeed();
  });

  // Session sidebar list delegation
  $("chat-session-list")?.addEventListener("click", (e) => {
    if (e.target.closest("[data-chat-reload]")) return hydrateSessionsFromServer();
    const item = e.target.closest(".chat-session-item");
    if (!item) return;
    const sessionId = item.dataset.sessionId;
    if (!sessionId) return;

    const actBtn = e.target.closest("button[data-sess-act]");
    if (actBtn) {
      e.stopPropagation();
      const act = actBtn.dataset.sessAct;
      if (act === "save") retrySave(state.chatSessions.find((s) => s.id === sessionId));
      else if (act === "pin") togglePinSession(sessionId);
      else if (act === "rename") beginInlineRename(sessionId);
      else if (act === "delete") deleteSessionById(sessionId);
      return;
    }

    if (sessionId !== state.activeChatSessionId) {
      openChatSession(sessionId);
    } else {
      openingSession = null;
      setStreamingUi(hasActiveStream());
      closeMobileChatRail();
    }
  });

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
      closeMobileChatRail();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b" && state.activeView === "chat") {
      e.preventDefault();
      toggleChatRail();
    }
  });

  // Return-from-Model-Center focus & lazy refresh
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

  // Textarea keyboard & auto-resize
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

  // Clipboard ⌘V image or file paste into Chat
  chatInput?.addEventListener("paste", async (e) => {
    const dt = e.clipboardData;
    const directFiles = Array.from(dt?.files || []).filter(Boolean);
    const itemFiles = directFiles.length
      ? directFiles
      : Array.from(dt?.items || [])
          .filter((it) => it.kind === "file")
          .map((it) => it.getAsFile())
          .filter(Boolean);
    if (!itemFiles.length) return;
    e.preventDefault();
    await handleIncomingChatFiles(itemFiles);
  });

  // File picker (multiple images + documents)
  $("chat-image-file")?.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    if (!files.length) return;
    await handleIncomingChatFiles(files);
  });

  // Drag-and-Drop onto Chat view (images + documents)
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
      const files = Array.from(e.dataTransfer?.files || []);
      if (!files.length) return;
      e.preventDefault();
      await handleIncomingChatFiles(files);
    });
  }

  // Delegated Copy code block, Copy message, Regenerate, Studio handoff
  $("chat-feed")?.addEventListener("click", async (e) => {
    const codeCopy = e.target.closest("button[data-copy-code]");
    if (codeCopy) {
      const txt = codeCopy.closest(".md-code-block, .md-code-wrap")?.querySelector("code")?.textContent || "";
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
      if (retryBtn.dataset.chatRetry === "compare") {
        const cardBox = retryBtn.closest(".msg");
        const turnIdx = Number(cardBox?.dataset.turnIndex ?? -1);
        const side = retryBtn.dataset.compareSide || cardBox?.dataset.compareSide;
        if (Number.isInteger(turnIdx) && turnIdx >= 0 && (side === "A" || side === "B")) {
          await retryCompareSide(turnIdx, side, cardBox);
          return;
        }
      }
      await regenerateLastTurn();
      return;
    }

    const handoffBtn = e.target.closest("button[data-chat-to-studio]");
    if (handoffBtn) {
      const target = handoffBtn.dataset.chatToStudio;
      const card = handoffBtn.closest(".msg");
      const raw = card?.dataset.rawText || card?.querySelector(".msg-body")?.textContent || "";
      const cleanPrompt = extractCleanPromptFromMessage(raw);
      if (!cleanPrompt) {
        showToast({ message: t("chat.handoff_empty", "该回复没有可发送的提示词内容"), type: "info" });
        return;
      }
      const promptId = target === "image" ? "img-prompt" : target === "video" ? "vid-prompt" : "music-prompt";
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
        message: t("chat.handoff_ready", { target: targetName }, `已填入「${targetName}」提示词，可直接生成`),
        type: "ok",
        durationMs: 2400,
      });
      return;
    }

    const regenBtn = e.target.closest("button[data-chat-regen]");
    if (regenBtn) {
      await regenerateLastTurn();
    }
  });
}
