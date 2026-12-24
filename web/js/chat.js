import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { authHeaders, apiError, responseError } from "./api.js";
import { recoveryHint } from "./errors.js";
import { renderMarkdown, createMarkdownStreamRenderer } from "./markdown.js";
import { showToast } from "./modal.js";

const SESSIONS_KEY = "mira.chatSessions.v2";
const MAX_SESSIONS = 16;
const MAX_PERSISTED_MSGS = 60;
const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;
const MAX_STORAGE_CHARS = 1_800_000;
const MAX_THUMB_CHARS = 160_000;
const MAX_DOC_EXCERPT_CHARS = 8_000;
const LARGE_ATTACHMENTS_TOKEN_WARN = 80_000;
const MAX_CLIENT_UPLOAD_BYTES = 16 * 1024 * 1024;

let activeControllers = [];
let autoScrollLocked = false;
let isSyncingModelSelect = false;
let pendingComposerFocusOnReturn = false;

export function hasActiveStream() {
  return activeControllers.length > 0;
}

function hasAvailableChatModel(selA = $("chat-model-a")) {
  if (!selA || !selA.options) return false;
  return Array.from(selA.options).some((opt) => Boolean(String(opt.value || "").trim()) && !opt.dataset?.emptyPlaceholder);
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

  const selA = $("chat-model-a");
  const selB = $("chat-model-b");
  const resolvedA =
    modelA !== undefined ? String(modelA || "").trim() : String(selA?.value || "").trim();
  const resolvedB =
    modelB !== undefined ? String(modelB || "").trim() : String(selB?.value || "").trim();

  if (!resolvedA) {
    return {
      ok: false,
      reason: "no_model",
      message: t("chat.no_model", "请先选择一个对话模型"),
    };
  }

  if (resolvedB) {
    if (resolvedB === resolvedA) {
      return {
        ok: false,
        reason: "same_compare_model",
        message: t("chat.compare_same_model", "对比模型不能与主模型相同，请选择不同的模型或切回单模型"),
      };
    }
    if (modelB === undefined && selB?.options) {
      const hasOptionB = Array.from(selB.options).some((opt) => String(opt.value || "").trim() === resolvedB);
      if (!hasOptionB) {
        return {
          ok: false,
          reason: "invalid_compare_model",
          message: t("chat.no_model", "请先选择一个对话模型"),
        };
      }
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

function getSelectedModelMeta(modelId) {
  if (!modelId) return null;
  return state.models.find((m) => m.model_id === modelId) || null;
}

export function syncChatReasoningOptions() {
  const select = $("chat-reasoning");
  if (!select) return;
  const activeModelId = String($("chat-model-a")?.value || "").trim();
  const meta = getSelectedModelMeta(activeModelId);
  const supported =
    Array.isArray(meta?.reasoning_efforts) && meta.reasoning_efforts.length > 0
      ? meta.reasoning_efforts
      : ["none", "low", "medium", "high"];
  const defaultEffort = meta?.default_reasoning_effort || supported[0] || "none";
  const supportsNone = supported.includes("none");
  const prevValue = select.value;

  const labelFor = (effort) => {
    switch (effort) {
      case "none":
        return t("chat.reasoning_none", "快速直出");
      case "low":
        return supportsNone
          ? t("chat.reasoning_low", "轻度思考")
          : t("chat.reasoning_low_fast", "快速 · 低思考");
      case "medium":
        return t("chat.reasoning_medium", "中度思考");
      case "high":
        return t("chat.reasoning_high", "深度思考");
      case "xhigh":
        return t("chat.reasoning_xhigh", "极深思考");
      default:
        return effort;
    }
  };

  const choices = supported.map((effort) => [effort, labelFor(effort)]);
  const nextSignature = JSON.stringify(choices);
  if (select.dataset.effortSig !== nextSignature) {
    select.innerHTML = "";
    for (const [effort, label] of choices) {
      const opt = document.createElement("option");
      opt.value = effort;
      opt.textContent = label;
      select.appendChild(opt);
    }
    select.dataset.effortSig = nextSignature;
  }

  if (prevValue && supported.includes(prevValue)) {
    select.value = prevValue;
  } else {
    select.value = defaultEffort;
  }
}

export function syncChatModelReadiness() {
  if (isSyncingModelSelect) return;
  syncChatReasoningOptions();
  const selA = $("chat-model-a");
  const notice = $("chat-empty-model-notice");
  if (!selA) return;

  isSyncingModelSelect = true;
  try {
    const hasModels = hasAvailableChatModel(selA);
    const placeholderText = t("chat.no_models_option", "暂无可用对话模型");
    if (!hasModels) {
      const existing = selA.querySelector("option[data-empty-placeholder='1']");
      if (!existing || selA.options.length !== 1) {
        selA.innerHTML = "";
        const opt = document.createElement("option");
        opt.value = "";
        opt.disabled = true;
        opt.selected = true;
        opt.dataset.emptyPlaceholder = "1";
        opt.textContent = placeholderText;
        selA.appendChild(opt);
      } else if (existing.textContent !== placeholderText) {
        existing.textContent = placeholderText;
      }
      selA.value = "";
      selA.dataset.empty = "true";
    } else {
      selA.querySelectorAll("option[data-empty-placeholder='1']").forEach((opt) => opt.remove());
      delete selA.dataset.empty;
    }

    const modelSelected = Boolean(selA.value);
    notice?.classList.toggle("hidden", modelSelected);
    const reasoning = $("chat-reasoning");
    if (reasoning) reasoning.disabled = !modelSelected;
    setStreamingUi(hasActiveStream());
  } finally {
    isSyncingModelSelect = false;
  }

  const feed = $("chat-feed");
  if (feed?.querySelector(".empty-canvas") && !hasActiveStream()) {
    renderEmptyFeed();
  }
}

function openModelCatalogFromChat() {
  pendingComposerFocusOnReturn = true;
  hooks.switchView("models");
  const localTab = document.querySelector('#models-tabs .seg-tab[data-mtab="local"]');
  if (localTab) localTab.click();
}

function makeSessionId() {
  return `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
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
      retryable: typeof val.errorDetail?.retryable === "boolean" ? val.errorDetail.retryable : undefined,
      hint: String(val.errorDetail?.hint || "").slice(0, 500),
    },
  };
}

function compactComparePayload(compare, maxText, maxReasoning) {
  if (!compare || typeof compare !== "object") return null;
  const compactSide = (val) => {
    return {
      content: String(val?.content || "").slice(0, maxText),
      reasoning: val?.reasoning ? String(val.reasoning).slice(0, maxReasoning) : "",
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

function compactDocumentForStorage(doc, maxDocExcerpt) {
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

function compactTurnForStorage(
  turn,
  { maxText, maxReasoning, keepThumb, maxDocExcerpt = MAX_DOC_EXCERPT_CHARS }
) {
  const rawThumb = keepThumb && turn.thumb ? String(turn.thumb) : null;
  const safeThumb = rawThumb && rawThumb.length <= MAX_THUMB_CHARS ? rawThumb : null;
  const safeThumbs =
    keepThumb && Array.isArray(turn.thumbs)
      ? turn.thumbs
          .map((u) => String(u || ""))
          .filter((u) => u && u.length <= MAX_THUMB_CHARS)
      : [];
  const out = {
    role: turn.role,
    ...chatErrorFields(turn),
    text: String(turn.text || "").slice(0, maxText),
    thumb: safeThumb || safeThumbs[0] || null,
    model: turn.model || null,
    metrics: turn.metrics || null,
    reasoning: turn.reasoning ? String(turn.reasoning).slice(0, maxReasoning) : null,
  };
  if (safeThumbs.length > 1) {
    out.thumbs = safeThumbs;
  }
  if (Array.isArray(turn.documents) && turn.documents.length > 0) {
    const compactedDocs = turn.documents
      .map((d) => compactDocumentForStorage(d, maxDocExcerpt))
      .filter(Boolean);
    if (compactedDocs.length > 0) {
      out.documents = compactedDocs;
    }
  }
  if (turn.compare) {
    out.compare = compactComparePayload(turn.compare, maxText, maxReasoning);
  }
  return out;
}

/**
 * Serialize chat sessions under a strict character budget by progressively trimming
 * oldest non-active sessions first, then oldest thumbnails, then oldest turns,
 * while always preserving truncated `reasoning`, `compare`, and document metadata.
 */
export function serializeSessionsWithinBudget(
  sessions,
  {
    maxChars = MAX_STORAGE_CHARS,
    activeSessionId = null,
    maxSessions = MAX_SESSIONS,
    maxTurns = MAX_PERSISTED_MSGS,
    maxText = 60_000,
    maxReasoning = 16_000,
    maxDocExcerpt = MAX_DOC_EXCERPT_CHARS,
    keepThumbs = true,
  } = {}
) {
  const list = (Array.isArray(sessions) ? sessions : []).slice(0, maxSessions).map((s) => ({
    id: s.id,
    title: s.title || "",
    updatedAt: s.updatedAt || 0,
    turns: (s.turns || []).slice(-maxTurns).map((turn) =>
      compactTurnForStorage(turn, {
        maxText,
        maxReasoning,
        keepThumb: keepThumbs,
        maxDocExcerpt,
      })
    ),
  }));

  let json = JSON.stringify(list);
  if (json.length <= maxChars) return json;

  // Stage 1: Drop oldest non-active sessions from the back
  while (json.length > maxChars && list.length > 1) {
    let dropIdx = list.length - 1;
    while (dropIdx >= 0 && activeSessionId && list[dropIdx].id === activeSessionId) {
      dropIdx -= 1;
    }
    if (dropIdx < 0) break;
    list.splice(dropIdx, 1);
    json = JSON.stringify(list);
  }
  if (json.length <= maxChars) return json;

  // Stage 2: Drop thumbnails from oldest turns first (keep newest images when possible)
  for (let sIdx = list.length - 1; sIdx >= 0 && json.length > maxChars; sIdx--) {
    const turns = list[sIdx].turns;
    for (let tIdx = 0; tIdx < turns.length && json.length > maxChars; tIdx++) {
      if (turns[tIdx].thumb || turns[tIdx].thumbs) {
        turns[tIdx].thumb = null;
        delete turns[tIdx].thumbs;
        json = JSON.stringify(list);
      }
    }
  }
  if (json.length <= maxChars) return json;

  // Stage 3: Trim oldest turns from remaining sessions (keep at least last 2 turns)
  for (let sIdx = list.length - 1; sIdx >= 0 && json.length > maxChars; sIdx--) {
    const turns = list[sIdx].turns;
    while (turns.length > 2 && json.length > maxChars) {
      turns.shift();
      json = JSON.stringify(list);
    }
  }
  if (json.length <= maxChars) return json;

  // Stage 4: Progressively cap long text/reasoning/document excerpts while preserving metadata
  const caps = [
    [20_000, 8_000, 2_000],
    [8_000, 4_000, 500],
    [3_000, 1_500, 0],
  ];
  for (const [tCap, rCap, dCap] of caps) {
    for (const s of list) {
      s.turns = s.turns.map((turn) =>
        compactTurnForStorage(turn, {
          maxText: tCap,
          maxReasoning: rCap,
          keepThumb: false,
          maxDocExcerpt: dCap,
        })
      );
    }
    json = JSON.stringify(list);
    if (json.length <= maxChars) return json;
  }

  return json;
}

function loadSessionsFromStorage() {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (Array.isArray(parsed) && parsed.length) {
      state.chatSessions = parsed.slice(0, MAX_SESSIONS);
      state.activeChatSessionId = state.chatSessions[0].id;
      return;
    }
  } catch {
    // ignore corrupted storage
  }
  const initial = { id: makeSessionId(), title: "", updatedAt: Date.now(), turns: [] };
  state.chatSessions = [initial];
  state.activeChatSessionId = initial.id;
}

function saveSessionsToStorage() {
  const activeId = state.activeChatSessionId;
  try {
    const payload = serializeSessionsWithinBudget(state.chatSessions, {
      maxChars: MAX_STORAGE_CHARS,
      activeSessionId: activeId,
    });
    localStorage.setItem(SESSIONS_KEY, payload);
  } catch {
    // Storage quota tighter than 1.8MB — degrade gracefully while preserving truncated reasoning
    try {
      const trimmed = serializeSessionsWithinBudget(state.chatSessions, {
        maxChars: 600_000,
        activeSessionId: activeId,
        maxSessions: 6,
        maxTurns: 16,
        maxText: 20_000,
        maxReasoning: 8_000,
        keepThumbs: false,
      });
      localStorage.setItem(SESSIONS_KEY, trimmed);
    } catch {
      try {
        const activeOnly = state.chatSessions.filter((s) => s.id === activeId);
        const minimal = serializeSessionsWithinBudget(activeOnly.length ? activeOnly : state.chatSessions.slice(0, 1), {
          maxChars: 160_000,
          activeSessionId: activeId,
          maxSessions: 1,
          maxTurns: 6,
          maxText: 12_000,
          maxReasoning: 4_000,
          keepThumbs: false,
        });
        localStorage.setItem(SESSIONS_KEY, minimal);
      } catch {
        // noop
      }
    }
  }
}

function getActiveSession() {
  let s = state.chatSessions.find((x) => x.id === state.activeChatSessionId);
  if (!s) {
    s = { id: makeSessionId(), title: "", updatedAt: Date.now(), turns: [] };
    state.chatSessions.unshift(s);
    state.activeChatSessionId = s.id;
  }
  return s;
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
  // Keep text history clean; cap embedded images to last MAX_HISTORY_IMAGES turns to prevent memory bloat
  const list = Array.isArray(turns) ? turns : [];
  let imgCount = 0;
  const result = [];
  for (let i = list.length - 1; i >= 0; i--) {
    const turn = list[i];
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
      // NEVER mix reasoning into chatHistory, and never include broken/failed turns!
      result.unshift({ role: "assistant", content: turn.text });
    }
  }
  return result.slice(-MAX_CONTEXT_MESSAGES);
}

export function rebuildChatHistoryFromSession(session) {
  state.chatHistory = buildHistoryMessagesFromTurns(session?.turns || []);
  return state.chatHistory;
}

export function renderSessionSelect() {
  const sel = $("chat-session-select");
  if (!sel) return;
  sel.innerHTML = state.chatSessions
    .map((s, idx) => {
      const label = s.title || t("chat.untitled_session", { n: idx + 1 }, `会话 ${idx + 1}`);
      return `<option value="${escapeAttr(s.id)}">${escapeHtml(label)}</option>`;
    })
    .join("");
  if (state.activeChatSessionId) sel.value = state.activeChatSessionId;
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

function renderEmptyFeed() {
  const feed = $("chat-feed");
  if (!feed) return;
  const selA = $("chat-model-a");
  const activeModel = hasAvailableChatModel(selA) ? String(selA?.value || "").trim() : "";
  const shortModel = activeModel ? activeModel.split("/").pop() : "";
  const title = activeModel
    ? t("chat.empty_title_ready", { model: shortModel }, `对话已就绪 · ${shortModel}`)
    : t("chat.empty_title", "本地多模态对话与识图");
  const sub = activeModel
    ? t("chat.empty_sub", "输入问题、粘贴或拖入图片开始对话，也可在右上角选择第二个模型并行测速对比。")
    : "";
  feed.innerHTML = `<div class="empty-canvas">
    <div class="empty-title">${escapeHtml(title)}</div>
    ${sub ? `<div class="empty-sub">${escapeHtml(sub)}</div>` : ""}
  </div>`;
}

export function refreshChatLocale() {
  syncChatReasoningOptions();
  renderSessionSelect();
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
    if (!val?.content) return;
    cmp.picked = side;
    turn.text = val.content || "";
    turn.reasoning = val.reasoning || "";
    turn.model = modelId;
    turn.metrics = val.metrics || "";
    turn.error = Boolean(val.error && !val.content);
    session.updatedAt = Date.now();
    syncPickedUi();
    rebuildChatHistoryFromSession(session);
    saveSessionsToStorage();
    showToast({
      message: t("chat.picked_model", { model: String(modelId || "").split("/").pop() }, `已选用 ${String(modelId || "").split("/").pop()} 继续对话`),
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
  // Strip <think>...</think> blocks and any unclosed trailing <think>... block
  text = text.replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, "");
  text = text.replace(/<think\b[^>]*>[\s\S]*$/gi, "");
  text = text.trim();
  // Unwrap a single outer fenced code block (``` or ~~~)
  const fenceMatch = text.match(/^(?:`{3,}|~{3,})[^\n]*\r?\n([\s\S]*?)\r?\n(?:`{3,}|~{3,})[ \t]*$/);
  if (fenceMatch) {
    text = fenceMatch[1].trim();
  }
  return text.replace(/\n{3,}/g, "\n\n").trim();
}

function createAssistantMessageCard(modelId, { turnIndex = -1, showRegenerate = true, streaming = false } = {}) {
  const box = document.createElement("div");
  box.className = streaming ? "msg is-streaming" : "msg";
  box.dataset.turnIndex = String(turnIndex);
  const shortName = String(modelId || "Model").split("/").pop();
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
  if (!session.turns.length) {
    renderEmptyFeed();
    return;
  }
  feed.innerHTML = "";
  session.turns.forEach((turn, idx) => {
    if (turn.role === "user") {
      const div = document.createElement("div");
      div.className = "msg user";
      const thumbs = getTurnThumbs(turn);
      const docs = Array.isArray(turn.documents) ? turn.documents : [];
      const fallbackTag = docs.length
        ? t("chat.attached_files_tag", { n: docs.length }, `[已附 ${docs.length} 个文档]`)
        : t("chat.attached_image_tag", "[已附图片]");
      div.innerHTML = `${renderUserMessageAttachmentsHtml(thumbs, docs)}<div class="msg-body"></div>`;
      div.querySelector(".msg-body").textContent = turn.text || fallbackTag;
      feed.appendChild(div);
      for (const [model, failure] of turn.failedDraft || []) {
        const card = createAssistantMessageCard(model);
        populateAssistantCard(card, failure);
        feed.appendChild(card.box);
      }
    } else if (turn.compare && turn.compare.modelA && turn.compare.modelB) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(turn.compare.modelA, { turnIndex: idx, showRegenerate: true });
      const cardB = createAssistantMessageCard(turn.compare.modelB, { turnIndex: idx, showRegenerate: true });
      cardA.box.dataset.compareSide = "A";
      cardB.box.dataset.compareSide = "B";
      populateAssistantCard(cardA, turn.compare.valA, { retryAction: "compare", compareSide: "A" });
      populateAssistantCard(cardB, turn.compare.valB, { retryAction: "compare", compareSide: "B" });
      attachComparePickButtons(session, turn, cardA, cardB);
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
    } else {
      const card = createAssistantMessageCard(turn.model || "Assistant", { turnIndex: idx });
      populateAssistantCard(card, turn, { retryAction: "regen" });
      feed.appendChild(card.box);
    }
  });
  scrollFeedToBottom(true);
}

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

function readImageFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read image"));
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
      state.attachedFiles = state.attachedFiles.filter((item) => item.id !== tempId);
      renderAttachedFiles();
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
    const idx = state.attachedFiles.findIndex((item) => item.id === tempId);
    if (idx >= 0) {
      state.attachedFiles[idx] = docItem;
    } else {
      state.attachedFiles.push(docItem);
    }
    renderAttachedFiles();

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
    state.attachedFiles = state.attachedFiles.filter((item) => item.id !== tempId);
    renderAttachedFiles();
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
      try {
        const dataUrl = await readImageFile(file);
        setAttachedImage(dataUrl, file.name || "image.png");
      } catch {
        showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
      }
    } else {
      await extractAndAttachDocument(file);
    }
  }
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
    const chosenEffort = $("chat-reasoning")?.value;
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

  return { content, reasoning, metrics: card.metricsEl.textContent, error: false, errorMessage: "", partial: false };
}

function setStreamingUi(isStreaming) {
  const send = $("btn-chat-send");
  if (send) send.disabled = isStreaming || !$("chat-model-a")?.value;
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

async function runChatTurn(text, attachmentsOrImage, { skipAppendUser = false } = {}) {
  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return false;
  }
  const { modelA, modelB, isCompare } = preflight;

  const session = getActiveSession();
  const feed = $("chat-feed");
  if (feed.querySelector(".empty-canvas")) feed.innerHTML = "";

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
  if (ctrlA.signal.aborted) return false;

  if (!skipAppendUser) {
    const userDiv = document.createElement("div");
    userDiv.className = "msg user";
    const fallbackTag = documents.length
      ? t("chat.attached_files_tag", { n: documents.length }, `[已附 ${documents.length} 个文档]`)
      : t("chat.attached_image_tag", "[已附图片]");
    userDiv.innerHTML = `${renderUserMessageAttachmentsHtml(thumbs, documents)}<div class="msg-body"></div>`;
    userDiv.querySelector(".msg-body").textContent = text || fallbackTag;
    feed.appendChild(userDiv);

    if (!session.title) {
      const titleSeed = text || documents[0]?.filename || fallbackTag;
      session.title = String(titleSeed).slice(0, 28);
      renderSessionSelect();
    }
    session.turns.push({
      role: "user",
      text,
      thumb: primaryThumb,
      ...(thumbs.length > 1 ? { thumbs } : {}),
      fullImage: images[0] || null,
      ...(images.length > 0 ? { fullImages: images } : {}),
      ...(documents.length > 0 ? { documents } : {}),
    });
    session.updatedAt = Date.now();
  }

  const messages = [];
  const sys = $("chat-system")?.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of state.chatHistory.slice(-MAX_CONTEXT_MESSAGES)) messages.push(h);
  messages.push({ role: "user", content: userContent });

  scrollFeedToBottom(true);

  try {
    if (isCompare) {
      // True parallel A/B dual-model compare via Promise.allSettled
      const turnIdx = session.turns.length;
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

      const valA =
        resA.status === "fulfilled"
          ? resA.value
          : { content: "", reasoning: "", metrics: t("status.failed", "失败"), error: true, errorMessage: "Stream error" };
      const valB =
        resB.status === "fulfilled"
          ? resB.value
          : { content: "", reasoning: "", metrics: t("status.failed", "失败"), error: true, errorMessage: "Stream error" };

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
        const assistantTurn = {
          role: "assistant",
          text: primaryVal.content || valA.content || valB.content || "",
          reasoning: primaryVal.reasoning || "",
          model: primaryModel,
          metrics: primaryVal.metrics || "",
          ...(valA.error && valB.error ? { error: true, errorMessage: valA.errorMessage || valB.errorMessage || "" } : {}),
          compare,
        };
        session.turns.push(assistantTurn);
        attachComparePickButtons(session, assistantTurn, cardA, cardB);
      }
    } else {
      const turnIdx = session.turns.length;
      const card = createAssistantMessageCard(modelA, { turnIndex: turnIdx, streaming: true });
      feed.appendChild(card.box);
      scrollFeedToBottom(true);

      const res = await streamCompletion(modelA, messages, card, ctrlA.signal, { retryAction: "regen" });
      if (res.error && !res.content) {
        session.turns.at(-1).failedDraft = [[modelA, res]];
        // Failed before any tokens arrived: do not store broken empty assistant turn
        card.box.dataset.turnIndex = "-1";
      } else {
        session.turns.push({
          role: "assistant",
          text: res.content || "",
          reasoning: res.reasoning || "",
          model: modelA,
          metrics: res.metrics || "",
          ...chatErrorFields(res),
        });
      }
    }

    // Keep newer edits intact if the user started another draft during the request.
    const input = $("chat-input");
    const hasPendingAttachments = Array.isArray(state.attachedFiles) && state.attachedFiles.length > 0;
    if (session.turns.at(-1)?.failedDraft && session.id === state.activeChatSessionId && !input.value && !hasPendingAttachments) {
      input.value = text;
      if (Array.isArray(attachmentsOrImage)) {
        state.attachedFiles = attachmentsOrImage
          .filter((a) => a && !a.loading)
          .map((a) => ({ ...a }));
        renderAttachedFiles();
      } else if (images.length || documents.length) {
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
    }
    session.updatedAt = Date.now();
    rebuildChatHistoryFromSession(session);
    saveSessionsToStorage();
    hooks.markOverviewDirty();
    return true;
  } finally {
    activeControllers = [];
    setStreamingUi(false);
    scrollFeedToBottom(false);
  }
}

async function retryCompareSide(turnIndex, side, cardBox) {
  if (hasActiveStream()) return;
  const session = getActiveSession();
  const turn = session.turns[turnIndex];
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

    const pickBtn = cardBox.querySelector(`button[data-pick-side="${side}"]`);
    if (pickBtn) pickBtn.disabled = !nextVal.content;

    session.updatedAt = Date.now();
    rebuildChatHistoryFromSession(session);
    saveSessionsToStorage();
    hooks.markOverviewDirty();
  } finally {
    activeControllers = [];
    setStreamingUi(false);
    scrollFeedToBottom(false);
  }
}

async function handleChatSubmit(e) {
  e.preventDefault();
  if (hasActiveStream()) return;
  const pendingAttachments = Array.isArray(state.attachedFiles) ? state.attachedFiles : [];
  if (pendingAttachments.some((item) => item.loading)) {
    showToast({
      message: t("toast.doc_extracting_wait", "正在解析附件，请稍候再发送"),
      type: "info",
    });
    return;
  }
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
  input.value = "";
  clearAttachedFiles();
  await runChatTurn(text, attachments);
}

async function regenerateLastTurn() {
  if (hasActiveStream()) return;
  const session = getActiveSession();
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
  // Drop trailing assistant turn(s) only after preflight and user-turn lookup succeed
  session.turns.length = lastUserIdx + 1;
  renderActiveSessionFeed();
  const prevTurns = session.turns.slice(0, -1);
  rebuildChatHistoryFromSession({ turns: prevTurns });
  await runChatTurn(
    lastUser.text,
    {
      images: getTurnImages(lastUser),
      documents: Array.isArray(lastUser.documents) ? lastUser.documents : [],
    },
    { skipAppendUser: true }
  );
}

export function startNewChatSession() {
  if (hasActiveStream()) stopActiveStreams();
  const s = { id: makeSessionId(), title: "", updatedAt: Date.now(), turns: [] };
  state.chatSessions.unshift(s);
  if (state.chatSessions.length > MAX_SESSIONS) state.chatSessions.pop();
  state.activeChatSessionId = s.id;
  saveSessionsToStorage();
  renderSessionSelect();
  renderActiveSessionFeed();
  clearAttachedImage();
  $("chat-input")?.focus();
}

export function bindChatEvents() {
  loadSessionsFromStorage();
  renderSessionSelect();
  syncChatModelReadiness();
  renderActiveSessionFeed();

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", stopActiveStreams);
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });
  $("btn-chat-configure-models")?.addEventListener("click", openModelCatalogFromChat);

  const selA = $("chat-model-a");
  if (selA) {
    selA.addEventListener("change", syncChatModelReadiness);
    if (typeof MutationObserver !== "undefined") {
      const modelObserver = new MutationObserver(() => syncChatModelReadiness());
      modelObserver.observe(selA, { childList: true });
    }
  }

  const chatViewEl = $("view-chat");
  if (chatViewEl && typeof MutationObserver !== "undefined") {
    const viewObserver = new MutationObserver(() => {
      if (!chatViewEl.classList.contains("active")) return;
      syncChatModelReadiness();
      if (pendingComposerFocusOnReturn) {
        pendingComposerFocusOnReturn = false;
        requestAnimationFrame(() => $("chat-input")?.focus());
      }
    });
    viewObserver.observe(chatViewEl, { attributes: true, attributeFilter: ["class"] });
  }

  $("chat-session-select")?.addEventListener("change", (e) => {
    if (hasActiveStream()) stopActiveStreams();
    state.activeChatSessionId = e.target.value;
    renderActiveSessionFeed();
  });

  $("btn-chat-new-session")?.addEventListener("click", startNewChatSession);

  $("btn-chat-clear")?.addEventListener("click", () => {
    if (hasActiveStream()) stopActiveStreams();
    const session = getActiveSession();
    session.turns = [];
    session.title = "";
    session.updatedAt = Date.now();
    state.chatHistory = [];
    saveSessionsToStorage();
    renderSessionSelect();
    renderEmptyFeed();
    clearAttachedImage();
  });

  $("btn-chat-opts")?.addEventListener("click", () => {
    const drawer = $("chat-opts-drawer");
    if (!drawer) return;
    const isNowHidden = drawer.classList.toggle("hidden");
    $("btn-chat-opts")?.setAttribute("aria-expanded", isNowHidden ? "false" : "true");
  });

  $("btn-chat-mobile-controls")?.addEventListener("click", () => {
    const extra = $("chat-secondary-controls");
    const btn = $("btn-chat-mobile-controls");
    if (!extra || !btn) return;
    const open = extra.classList.toggle("is-mobile-open");
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  });

  $("chat-input")?.addEventListener("keydown", (e) => {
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
  $("chat-input")?.addEventListener("paste", async (e) => {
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

  // Real Drag-and-Drop onto Chat view (images + documents)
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

  // Delegated Copy code block, Copy message, Regenerate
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
