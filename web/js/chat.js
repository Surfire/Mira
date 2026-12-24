import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { apiJson, authHeaders, apiError, responseError } from "./api.js";
import { recoveryHint } from "./errors.js";
import { renderMarkdown, createMarkdownStreamRenderer } from "./markdown.js";
import { showToast, confirmDialog } from "./modal.js";

const LEGACY_SESSIONS_KEY = "mira.chatSessions.v2";
const MIGRATED_FLAG_KEY = "mira.chatMigrated.v1";
const ACTIVE_SESSION_KEY = "mira.activeChatSessionId";
const SIDEBAR_COLLAPSED_KEY = "mira.chatSidebarCollapsed";
const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;
const MAX_THUMB_CHARS = 160_000;

let activeControllers = [];
let autoScrollLocked = false;
let isSyncingModelSelect = false;
let pendingComposerFocusOnReturn = false;

let activeSessionData = {
  session: makeDraftSession(),
  messages: [],
};
let isDraftSession = true;
let sidebarSearchQuery = "";
let sidebarSearchTimer = null;
let systemPromptSaveTimer = null;
let renamingSessionId = null;
let exportingSessionId = null;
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

function hasAvailableChatModel(selA = $("chat-model-a")) {
  if (!selA || !selA.options) return false;
  return Array.from(selA.options).some(
    (opt) => Boolean(String(opt.value || "").trim()) && !opt.dataset?.emptyPlaceholder
  );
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
        message: t(
          "chat.compare_same_model",
          "对比模型不能与主模型相同，请选择不同的模型或切回单模型"
        ),
      };
    }
    if (modelB === undefined && selB?.options) {
      const hasOptionB = Array.from(selB.options).some(
        (opt) => String(opt.value || "").trim() === resolvedB
      );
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
  const selA = $("chat-model-a");
  const modelA = activeSessionData.session?.model_a;
  if (selA && modelA) {
    const hasA = Array.from(selA.options).some((o) => o.value === modelA);
    if (hasA) {
      selA.value = modelA;
      syncChatReasoningOptions();
    }
  }
  const selB = $("chat-model-b");
  if (selB) {
    const modelB = activeSessionData.session?.model_b || "";
    const hasB = Array.from(selB.options).some((o) => o.value === modelB);
    if (hasB) selB.value = modelB;
    else if (!modelB) selB.value = "";
  }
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
  const modelA = String($("chat-model-a")?.value || "").trim() || null;
  const modelB = String($("chat-model-b")?.value || "").trim() || null;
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

function formatRelativeDate(isoStr) {
  if (!isoStr) return "";
  const ts = Date.parse(isoStr);
  if (!Number.isFinite(ts)) return "";
  const d = new Date(ts);
  const now = new Date();
  const sameDay =
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate();
  if (sameDay) {
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return d.toLocaleDateString([], { month: "short", day: "numeric" });
}

export function renderChatSidebar() {
  const listEl = $("chat-sidebar-list");
  if (!listEl) return;
  const sessions = Array.isArray(state.chatSessions) ? state.chatSessions : [];
  if (!sessions.length) {
    const emptyText = sidebarSearchQuery.trim()
      ? t("chat.search_empty", "未找到匹配的会话")
      : t("chat.no_sessions", "暂无已保存会话");
    listEl.innerHTML = `<div class="chat-sidebar-empty">${escapeHtml(emptyText)}</div>`;
    return;
  }

  listEl.innerHTML = sessions
    .map((s, idx) => {
      const isActive = !isDraftSession && s.id === state.activeChatSessionId;
      const title = s.title || t("chat.untitled_session", { n: idx + 1 }, `会话 ${idx + 1}`);
      const isRenaming = renamingSessionId === s.id;
      const isExporting = exportingSessionId === s.id;
      const countText = t("chat.msgs_count", { n: s.message_count ?? 0 }, `${s.message_count ?? 0} 条消息`);
      const timeText = formatRelativeDate(s.updated_at);
      return `<div class="chat-session-item${isActive ? " active" : ""}" role="listitem" data-session-id="${escapeAttr(s.id)}">
        <div class="chat-session-row-top">
          ${
            isRenaming
              ? `<input type="text" class="chat-session-rename-input" data-rename-input="${escapeAttr(s.id)}" value="${escapeAttr(s.title || "")}" placeholder="${escapeAttr(t("chat.rename_placeholder", "输入会话标题..."))}" />`
              : `<span class="chat-session-title" title="${escapeAttr(title)}">${escapeHtml(title)}</span>`
          }
          ${s.pinned ? `<span class="chat-session-pin-badge" title="${escapeAttr(t("chat.unpin", "取消置顶"))}">★</span>` : ""}
        </div>
        <div class="chat-session-meta">
          <span>${escapeHtml(countText)}${timeText ? ` · ${escapeHtml(timeText)}` : ""}</span>
        </div>
        <div class="chat-session-actions">
          <button type="button" class="chat-sess-btn${s.pinned ? " is-pinned" : ""}" data-sess-pin="${escapeAttr(s.id)}">${escapeHtml(s.pinned ? t("chat.unpin", "取消置顶") : t("chat.pin", "置顶"))}</button>
          <button type="button" class="chat-sess-btn" data-sess-rename="${escapeAttr(s.id)}">${escapeHtml(t("chat.rename", "重命名"))}</button>
          <button type="button" class="chat-sess-btn" data-sess-export-toggle="${escapeAttr(s.id)}">${escapeHtml(t("chat.export", "导出"))}</button>
          <button type="button" class="chat-sess-btn is-danger" data-sess-delete="${escapeAttr(s.id)}">${escapeHtml(t("chat.delete_session", "删除"))}</button>
        </div>
        ${
          isExporting
            ? `<div class="chat-session-export-row">
                <button type="button" class="chat-sess-btn" data-sess-export="${escapeAttr(s.id)}" data-export-fmt="json">${escapeHtml(t("chat.export_json", "JSON"))}</button>
                <button type="button" class="chat-sess-btn" data-sess-export="${escapeAttr(s.id)}" data-export-fmt="md">${escapeHtml(t("chat.export_md", "Markdown"))}</button>
                <button type="button" class="chat-sess-btn" data-sess-export="${escapeAttr(s.id)}" data-export-fmt="txt">${escapeHtml(t("chat.export_txt", "纯文本"))}</button>
              </div>`
            : ""
        }
      </div>`;
    })
    .join("");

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

function applySidebarCollapsedUi(collapsed) {
  const ws = $("chat-workspace");
  const btn = $("btn-chat-sidebar-toggle");
  if (!ws) return;
  ws.classList.toggle("is-sidebar-collapsed", collapsed);
  btn?.setAttribute("aria-expanded", collapsed ? "false" : "true");
}

function closeMobileChatSidebar() {
  const ws = $("chat-workspace");
  const backdrop = $("chat-sidebar-backdrop");
  ws?.classList.remove("is-mobile-sidebar-open");
  backdrop?.classList.add("hidden");
}

function toggleChatSidebar() {
  const ws = $("chat-workspace");
  const backdrop = $("chat-sidebar-backdrop");
  if (!ws) return;
  const isMobile = window.matchMedia("(max-width: 820px)").matches;
  if (isMobile) {
    const open = ws.classList.toggle("is-mobile-sidebar-open");
    backdrop?.classList.toggle("hidden", !open);
    $("btn-chat-sidebar-toggle")?.setAttribute("aria-expanded", open ? "true" : "false");
    return;
  }
  const nextCollapsed = !ws.classList.contains("is-sidebar-collapsed");
  applySidebarCollapsedUi(nextCollapsed);
  try {
    localStorage.setItem(SIDEBAR_COLLAPSED_KEY, nextCollapsed ? "1" : "0");
  } catch {
    // noop
  }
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
  const modelA = String($("chat-model-a")?.value || "").trim() || null;
  const modelB = String($("chat-model-b")?.value || "").trim() || null;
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

export function bindChatEvents() {
  syncChatModelReadiness();

  // Restore desktop sidebar collapsed preference
  try {
    if (localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1") {
      applySidebarCollapsedUi(true);
    }
  } catch {
    // noop
  }

  initChatSessions();

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", stopActiveStreams);
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });
  $("btn-chat-configure-models")?.addEventListener("click", openModelCatalogFromChat);
  $("btn-chat-sidebar-toggle")?.addEventListener("click", toggleChatSidebar);
  $("chat-sidebar-backdrop")?.addEventListener("click", closeMobileChatSidebar);

  $("btn-chat-export-all")?.addEventListener("click", () => {
    downloadExportUrl("/api/chats/export", "mira-chats-backup.json", "JSON");
  });

  $("chat-sidebar-search")?.addEventListener("input", (e) => {
    sidebarSearchQuery = e.target.value || "";
    if (sidebarSearchTimer) clearTimeout(sidebarSearchTimer);
    sidebarSearchTimer = setTimeout(() => {
      refreshChatSessions(sidebarSearchQuery).catch(() => {});
    }, 220);
  });

  // Sidebar delegated click & rename key handling
  $("chat-sidebar-list")?.addEventListener("click", async (e) => {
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

    const expToggle = e.target.closest("button[data-sess-export-toggle]");
    if (expToggle) {
      e.stopPropagation();
      const sid = expToggle.dataset.sessExportToggle;
      exportingSessionId = exportingSessionId === sid ? null : sid;
      renderChatSidebar();
      return;
    }

    const expBtn = e.target.closest("button[data-sess-export]");
    if (expBtn) {
      e.stopPropagation();
      const sid = expBtn.dataset.sessExport;
      const fmt = expBtn.dataset.exportFmt || "json";
      exportingSessionId = null;
      renderChatSidebar();
      await downloadExportUrl(
        `/api/chats/${encodeURIComponent(sid)}/export?format=${encodeURIComponent(fmt)}`,
        `mira-chat-${sid}.${fmt}`,
        fmt.toUpperCase()
      );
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
      exportingSessionId = null;
      await loadChatSessionById(item.dataset.sessionId);
      closeMobileChatSidebar();
    }
  });

  $("chat-sidebar-list")?.addEventListener("keydown", async (e) => {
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

  $("chat-sidebar-list")?.addEventListener(
    "blur",
    async (e) => {
      const inp = e.target.closest("input[data-rename-input]");
      if (!inp || renamingSessionId !== inp.dataset.renameInput) return;
      await commitSessionRename(inp.dataset.renameInput, inp.value);
    },
    true
  );

  // Per-session System Prompt persistence
  const sysInput = $("chat-system");
  if (sysInput) {
    sysInput.addEventListener("input", () => {
      if (systemPromptSaveTimer) clearTimeout(systemPromptSaveTimer);
      systemPromptSaveTimer = setTimeout(() => {
        persistSystemPromptNow();
      }, 400);
    });
    sysInput.addEventListener("change", () => {
      if (systemPromptSaveTimer) clearTimeout(systemPromptSaveTimer);
      persistSystemPromptNow();
    });
  }

  const selA = $("chat-model-a");
  if (selA) {
    selA.addEventListener("change", () => {
      syncChatModelReadiness();
      persistSelectedModels();
    });
    if (typeof MutationObserver !== "undefined") {
      const modelObserver = new MutationObserver(() => {
        syncChatModelReadiness();
        syncSessionInputsFromActive();
      });
      modelObserver.observe(selA, { childList: true });
    }
  }
  $("chat-model-b")?.addEventListener("change", persistSelectedModels);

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

  $("btn-chat-new-session")?.addEventListener("click", startNewChatSession);

  $("btn-chat-clear")?.addEventListener("click", async () => {
    if (hasActiveStream()) stopActiveStreams();
    if (!isDraftSession && activeSessionData.session?.id) {
      await deleteSessionById(activeSessionData.session.id);
    } else {
      startNewChatSession();
    }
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
