import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t, normalizeStatusKey } from "./i18n.js";
import { recoveryHint } from "./errors.js";
import {
  apiJson,
  authHeaders,
  apiError,
  responseError,
  safeUrl,
  watchJobEvents,
  isActiveJobStatus,
} from "./api.js";
import {
  renderMarkdown,
  createMarkdownStreamRenderer,
  renderMermaidToSvg,
} from "./markdown.js";
import { showToast, confirmDialog } from "./modal.js";

const LEGACY_SESSIONS_KEY = "mira.chatSessions.v2";
const ACTIVE_SESSION_KEY = "mira.activeChatSessionId";
const MODEL_PREF_KEY = "mira.chatModelA";
const RAIL_COLLAPSED_KEY = "mira.chatRailCollapsed";

const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;
const MAX_THUMB_CHARS = 160_000;
const MAX_DOC_UPLOAD_BYTES = 20 * 1024 * 1024;
const MAX_PERSISTED_ATTACHMENT_CHARS = 64_000;
const MAX_CLIENT_SESSION_BYTES = 6 * 1024 * 1024;
const MAX_LLM_ACTIVE_DOC_CHARS = 48_000;
const MAX_LLM_HISTORY_DOC_CHARS = 8_000;
const MAX_LLM_TOTAL_DOC_CHARS = 64_000;

const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp|avif|heic|heif)$/i;
const AUDIO_EXT_RE = /\.(wav|mp3|m4a|ogg|opus|flac|aac)$/i;

let activeControllers = [];
let autoScrollLocked = false;
let pendingComposerFocusOnReturn = false;
let modelPickerTarget = "A"; // "A" | "B"
let searchQuery = "";
let remoteSearchSessions = null;
let sidebarSearchTimer = null;
let sidebarSearchSeq = 0;
let draftSession = null; // Unpersisted empty session until user sends a message
let loadingSessions = false;
let sessionListError = false;
let openingSession = null;
let editingSessionId = null;

// Universal attachments state for the active composer
let attachedImageFilename = "image.png";
let attachedDocs = []; // [{ id, filename, format, text, truncated, char_count, page_or_sheet_count }]
let pendingDocExtracts = []; // [{ id, filename }]

// Sandboxed Artifacts Drawer state
let currentArtifact = null; // { kind: "html"|"svg"|"mermaid", rawCode: string, renderHtml: string, downloadPayload: string, ext: string, mime: string }
let artifactRenderNonce = 0;
let artifactDeliveredNonce = 0;

// Slash command popover state
let slashFiltered = [];
let slashActiveIdx = 0;

// Inline Media job watchers keyed by jobId
const inlineMediaWatchers = new Map();

// Inline Mic Dictation state
let activeDictation = null;

// Single Shared Assistant Read-Aloud TTS player
let activeTts = null;

function getSlashCommands() {
  return [
    {
      cmd: "/summarize",
      kind: "persona",
      desc: t("chat.slash_summarize_desc", "提炼 3 个核心要点与潜在风险"),
      expand: (arg) =>
        `${t("chat.starter_summarize_prompt", "请帮我提炼下面这段内容的 3 个核心要点，并指出潜在风险：\n")}${arg}`,
    },
    {
      cmd: "/review",
      kind: "persona",
      desc: t("chat.slash_review_desc", "审查代码缺陷、边界条件与简化方案"),
      expand: (arg) =>
        `${t("chat.starter_code_prompt", "请审查下面这段代码，指出潜在 bug、边界条件和更简洁的改写方案：\n")}${arg}`,
    },
    {
      cmd: "/translate",
      kind: "persona",
      desc: t("chat.slash_translate_desc", "中英双向自然专业精译"),
      expand: (arg) =>
        `${t("chat.starter_translate_prompt", "请将下面内容翻译成自然地道的英文/中文，保留专业术语准确性：\n")}${arg}`,
    },
    {
      cmd: "/explain",
      kind: "persona",
      desc: t("chat.slash_explain_desc", "第一性原理深入浅出讲解"),
      expand: (arg) =>
        state.locale === "en-US"
          ? `Explain the following topic clearly from first principles with a concrete example:\n${arg}`
          : `请从第一性原理出发，结合具体示例深入浅出地讲解以下内容：\n${arg}`,
    },
    {
      cmd: "/image",
      kind: "media_image",
      desc: t("chat.slash_image_desc", "直接在对话流中生成图片 (/image 描述)"),
    },
    {
      cmd: "/music",
      kind: "media_music",
      desc: t("chat.slash_music_desc", "直接在对话流中生成音乐 (/music 描述)"),
    },
  ];
}

export function hasActiveStream() {
  return activeControllers.length > 0;
}

// The Mac app may discard a hidden WebView when this returns false.
export function hasPendingChatWork() {
  return (
    hasActiveStream() ||
    pendingDocExtracts.length > 0 ||
    inlineMediaWatchers.size > 0 ||
    Boolean(activeDictation) ||
    Boolean(draftSession?._saving) ||
    state.chatSessions.some((session) => session._saving || session._saveError)
  );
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
  const local = state.chatModelEntries.filter(
    (e) => e.group === "local" && !e.id.startsWith("colab/") && e.id !== exclude
  );
  return (
    (local.find((e) => e.isDefault) || local.find((e) => e.state === "ready") || local[0])?.id ||
    ""
  );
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
  docs = null,
  modelA,
  modelB,
} = {}) {
  const docCount = Array.isArray(docs) ? docs.length : attachedDocs.length;
  if (requireInput && !String(text || "").trim() && !imageDataUrl && docCount === 0) {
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
  const labels = {
    none: ["chat.reasoning_none", "快速直出"],
    low: supportsNone
      ? ["chat.reasoning_low", "轻度思考"]
      : ["chat.reasoning_low_fast", "低思考 · 快速"],
    medium: ["chat.reasoning_medium", "中度思考"],
    high: ["chat.reasoning_high", "深度思考"],
    xhigh: ["chat.reasoning_xhigh", "极深思考"],
  };
  return labels[effort] ? t(labels[effort][0], labels[effort][1]) : effort;
}

function reasoningDesc(effort, supportsNone) {
  const descs = {
    none: ["chat.reasoning_desc_none", "不启用思考链，响应最快"],
    low: supportsNone
      ? ["chat.reasoning_desc_low", "简短推理，兼顾速度与质量"]
      : ["chat.reasoning_desc_low_fast", "默认快速档（保留轻度思考）"],
    medium: ["chat.reasoning_desc_medium", "均衡推理，适合日常复杂任务"],
    high: ["chat.reasoning_desc_high", "深度推理，适合编程与数学"],
    xhigh: ["chat.reasoning_desc_xhigh", "极限思考预算，复杂难题专用"],
  };
  return descs[effort] ? t(descs[effort][0], descs[effort][1]) : "";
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
    labelA.textContent =
      entryA?.label ||
      state.chatModelA ||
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
  if (!check.ok && $("chat-empty-model-notice-text")) {
    $("chat-empty-model-notice-text").textContent =
      state.chatModelA || hasAvailableChatModel() ? check.message : t("chat.no_model_notice");
  }
  if ($("btn-chat-reasoning")) $("btn-chat-reasoning").disabled = check.reason === "no_model";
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
        tags.push(
          `<span class="chat-cap-tag is-ready">${escapeHtml(t("chat.model_state_loaded", "已加载"))}</span>`
        );
      } else if (entry.state === "loading") {
        tags.push(
          `<span class="chat-cap-tag">${escapeHtml(t("chat.model_state_loading", "加载中"))}</span>`
        );
      } else {
        tags.push(
          `<span class="chat-cap-tag">${escapeHtml(t("chat.model_state_cold", "按需加载"))}</span>`
        );
      }
      if (entry.quant) tags.push(`<span class="chat-cap-tag">${escapeHtml(entry.quant)}</span>`);
      if (entry.supportsVision) {
        tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.cap_vision", "视觉"))}</span>`);
      }
      if (entry.supportsVideo) {
        tags.push(`<span class="chat-cap-tag">${escapeHtml(t("chat.cap_video", "视频"))}</span>`);
      }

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

/* --- Popover Coordination & Slash Commands --- */

function closeSlashPopover() {
  $("chat-slash-popover")?.classList.add("hidden");
  const btn = $("btn-chat-slash");
  if (btn) {
    btn.classList.remove("is-open");
    btn.setAttribute("aria-expanded", "false");
  }
}

function closeAllChatPopovers({ blurTrigger = false } = {}) {
  closeSlashPopover();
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

function renderSlashPopover(filterPrefix = "") {
  const pop = $("chat-slash-popover");
  if (!pop) return;
  const cmds = getSlashCommands();
  const norm = filterPrefix.toLowerCase();
  slashFiltered = norm ? cmds.filter((c) => c.cmd.startsWith(norm)) : cmds;
  if (!slashFiltered.length) {
    closeSlashPopover();
    return;
  }
  slashActiveIdx = Math.max(0, Math.min(slashActiveIdx, slashFiltered.length - 1));
  pop.innerHTML = slashFiltered
    .map(
      (item, idx) =>
        `<button type="button" class="chat-slash-item${idx === slashActiveIdx ? " is-active" : ""}" role="option" aria-selected="${idx === slashActiveIdx ? "true" : "false"}" data-slash-idx="${idx}">
          <span class="chat-slash-cmd">${escapeHtml(item.cmd)}</span>
          <span class="chat-slash-desc">${escapeHtml(item.desc)}</span>
        </button>`
    )
    .join("");
  pop.classList.remove("hidden");
  const btn = $("btn-chat-slash");
  if (btn) {
    btn.classList.add("is-open");
    btn.setAttribute("aria-expanded", "true");
  }
}

function applySlashCommandSelection(idx) {
  const item = slashFiltered[idx];
  const input = $("chat-input");
  if (!item || !input) return;
  const cur = input.value;
  const leadingSlash = cur.match(/^\/[a-zA-Z_-]*\s?/);
  const rest = leadingSlash ? cur.slice(leadingSlash[0].length) : cur;
  input.value = `${item.cmd} ${rest}`;
  closeSlashPopover();
  autoResizeChatInput();
  syncSendButtonForInput();
  input.focus();
  const pos = item.cmd.length + 1;
  input.setSelectionRange(pos, input.value.length || pos);
}

function syncSlashPopoverFromInput() {
  const val = $("chat-input")?.value || "";
  const m = val.match(/^(\/[a-zA-Z_-]*)$/);
  if (m) {
    renderSlashPopover(m[1]);
  } else {
    closeSlashPopover();
  }
}

function openChatPopover(popId, btnId, onOpen) {
  const pop = $(popId);
  const btn = $(btnId);
  if (!pop || !btn) return;
  const wasOpen = !pop.classList.contains("hidden");
  closeAllChatPopovers();
  if (wasOpen) return;
  onOpen?.();
  pop.classList.remove("hidden");
  btn.classList.add("is-open");
  btn.setAttribute("aria-expanded", "true");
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
  openChatPopover("chat-reasoning-popover", "btn-chat-reasoning", renderReasoningPopover);
}

function toggleOptsPopover() {
  openChatPopover("chat-opts-popover", "btn-chat-opts");
}

function toggleMorePopover() {
  openChatPopover("chat-more-popover", "btn-chat-more-menu", () => {
    const session = getActiveSession();
    const isSaved = Boolean(session && !session._draft);
    const pinBtn = $("btn-chat-menu-pin");
    if (pinBtn) {
      pinBtn.textContent = session?.pinned
        ? t("chat.unpin_session", "取消置顶")
        : t("chat.pin_session", "置顶");
      pinBtn.disabled = !isSaved;
    }
    if ($("btn-chat-menu-delete")) $("btn-chat-menu-delete").disabled = !isSaved;
    if ($("btn-chat-menu-rename")) $("btn-chat-menu-rename").disabled = !isSaved;
    if ($("btn-chat-menu-export")) $("btn-chat-menu-export").disabled = !(session?.turns?.length > 0);
    if ($("btn-chat-clear")) {
      $("btn-chat-clear").disabled = !session?.turns?.length || sessionBusy(session);
    }
  });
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

/* --- Sandboxed Right-Hand Artifacts Drawer --- */

function buildSandboxedSrcdoc(kind, rawCode) {
  const isDark = state.theme === "dark";
  const bg = isDark ? "#1C1C1F" : "#FAF8F5";
  const fg = isDark ? "#F4F4F6" : "#1C1917";

  if (kind === "mermaid") {
    const svg = renderMermaidToSvg(rawCode, { dark: isDark });
    return {
      srcdoc: `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;padding:16px;min-height:100%;box-sizing:border-box;background:${bg};color:${fg};display:grid;place-items:center;font-family:-apple-system,BlinkMacSystemFont,sans-serif}</style></head><body>${svg}</body></html>`,
      downloadPayload: svg,
      ext: "svg",
      mime: "image/svg+xml;charset=utf-8",
    };
  }

  if (kind === "svg") {
    const svgMatch = rawCode.match(/<svg[\s\S]*<\/svg>/i);
    const svgBody = svgMatch ? svgMatch[0] : rawCode;
    return {
      srcdoc: `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;padding:16px;min-height:100%;box-sizing:border-box;background:${bg};color:${fg};display:grid;place-items:center}svg{max-width:100%;height:auto}</style></head><body>${svgBody}</body></html>`,
      downloadPayload: svgBody,
      ext: "svg",
      mime: "image/svg+xml;charset=utf-8",
    };
  }

  const trimmed = rawCode.trim();
  const isFullDoc = /^<!doctype\s+html/i.test(trimmed) || /^<html[\s>]/i.test(trimmed);
  const srcdoc = isFullDoc
    ? rawCode
    : `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{margin:16px;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','PingFang SC',sans-serif;line-height:1.55;color:${fg};background:${bg}}</style></head><body>${rawCode}</body></html>`;

  return {
    srcdoc,
    downloadPayload: srcdoc,
    ext: "html",
    mime: "text/html;charset=utf-8",
  };
}

function deliverArtifactToSandboxFrame(expectedNonce = null) {
  const frame = $("chat-artifact-frame");
  if (!frame?.contentWindow || !currentArtifact) return;
  if (expectedNonce != null && String(expectedNonce) !== String(currentArtifact.nonce)) return;
  if (artifactDeliveredNonce === currentArtifact.nonce) return;
  artifactDeliveredNonce = currentArtifact.nonce;
  frame.contentWindow.postMessage(
    {
      type: "mira-artifact-render",
      nonce: String(currentArtifact.nonce),
      html: currentArtifact.renderHtml,
    },
    "*"
  );
}

function openArtifactPreview(kind, rawCode) {
  const drawer = $("chat-artifact-drawer");
  const frame = $("chat-artifact-frame");
  if (!drawer || !frame) return;

  // Enforce strict opaque origin isolation via dedicated /artifact-sandbox CSP host
  frame.removeAttribute("srcdoc");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.setAttribute("referrerpolicy", "no-referrer");

  const built = buildSandboxedSrcdoc(kind, rawCode);
  const nonce = ++artifactRenderNonce;
  currentArtifact = {
    nonce,
    kind,
    rawCode,
    renderHtml: built.srcdoc,
    downloadPayload: built.downloadPayload,
    ext: built.ext,
    mime: built.mime,
  };

  if ($("chat-artifact-kind")) $("chat-artifact-kind").textContent = kind.toUpperCase();
  drawer.classList.remove("hidden");
  $("chat-workspace")?.classList.add("is-artifact-open");

  frame.onload = () => {
    if (currentArtifact?.nonce === nonce) {
      deliverArtifactToSandboxFrame();
    }
  };
  frame.src = `/artifact-sandbox?r=${nonce}`;
}

function closeArtifactPreview() {
  const drawer = $("chat-artifact-drawer");
  const frame = $("chat-artifact-frame");
  if (drawer) drawer.classList.add("hidden");
  if (frame) {
    frame.onload = null;
    frame.removeAttribute("srcdoc");
    frame.src = "about:blank";
  }
  $("chat-workspace")?.classList.remove("is-artifact-open");
  currentArtifact = null;
}

/* --- SQLite sessions, Attachments, Media Cards & Branching --- */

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

function normalizeCompareSide(val) {
  return {
    content: String(val?.content || ""),
    reasoning: val?.reasoning ? String(val.reasoning) : "",
    metrics: val?.metrics ? String(val.metrics) : "",
    ...chatErrorFields(val),
  };
}

function compactComparePayload(compare) {
  if (!compare || typeof compare !== "object") return null;
  return {
    modelA: compare.modelA || null,
    valA: normalizeCompareSide(compare.valA),
    modelB: compare.modelB || null,
    valB: normalizeCompareSide(compare.valB),
    picked: compare.picked === "A" || compare.picked === "B" ? compare.picked : null,
  };
}

function compactDocAttachment(att, { metaOnly = false } = {}) {
  if (!att || typeof att !== "object") return null;
  const rawContent = String(att.content ?? att.text ?? "");
  if (metaOnly) {
    return {
      filename: String(att.filename || "document.txt").slice(0, 240),
      format: String(att.format || "text").slice(0, 32),
      char_count: Number(att.char_count) || rawContent.length,
      page_or_sheet_count:
        typeof att.page_or_sheet_count === "number" ? att.page_or_sheet_count : null,
      truncated: Boolean(att.truncated || rawContent.length > 0),
    };
  }
  return {
    filename: String(att.filename || "document.txt").slice(0, 240),
    format: String(att.format || "text").slice(0, 32),
    char_count: Number(att.char_count) || rawContent.length,
    page_or_sheet_count:
      typeof att.page_or_sheet_count === "number" ? att.page_or_sheet_count : null,
    truncated: Boolean(att.truncated || rawContent.length > MAX_PERSISTED_ATTACHMENT_CHARS),
    content: rawContent.slice(0, MAX_PERSISTED_ATTACHMENT_CHARS),
  };
}

function compactMediaCard(mc) {
  if (!mc || typeof mc !== "object") return null;
  return {
    jobId: String(mc.jobId || ""),
    modality: mc.modality === "music" ? "music" : "image",
    prompt: String(mc.prompt || "").slice(0, 4000),
    model: mc.model ? String(mc.model) : null,
    status: String(mc.status || "running"),
    progressPct: typeof mc.progressPct === "number" ? mc.progressPct : null,
    stepText: mc.stepText ? String(mc.stepText).slice(0, 240) : "",
    mediaUrl: mc.mediaUrl ? String(mc.mediaUrl) : null,
    thumbUrl:
      mc.thumbUrl && !String(mc.thumbUrl).startsWith("data:") ? String(mc.thumbUrl) : null,
    error: mc.error ? String(mc.error).slice(0, 400) : null,
  };
}

function compactTurnForApi(turn, depth = 0, { inBranchArchive = false } = {}) {
  const rawThumb = !inBranchArchive && turn.thumb ? String(turn.thumb) : null;
  const safeThumb =
    rawThumb?.startsWith("data:image/") && rawThumb.length <= MAX_THUMB_CHARS ? rawThumb : null;
  const out = {
    role: turn.role,
    text: String(turn.text || ""),
    thumb: safeThumb,
    model: turn.model || null,
    metrics: turn.metrics || null,
    reasoning: turn.reasoning ? String(turn.reasoning) : null,
  };
  if (Array.isArray(turn.attachments) && turn.attachments.length > 0) {
    out.attachments = turn.attachments
      .map((a) => compactDocAttachment(a, { metaOnly: inBranchArchive }))
      .filter(Boolean);
  }
  if (turn.mediaCard) {
    out.mediaCard = compactMediaCard(turn.mediaCard);
  }
  if (turn.error) Object.assign(out, chatErrorFields(turn));
  if (turn.compare) out.compare = compactComparePayload(turn.compare);

  if (depth < 3 && Array.isArray(turn.branches) && turn.branches.length > 1) {
    const activeIdx = Math.max(
      0,
      Math.min(Number(turn.activeBranch) || 0, turn.branches.length - 1)
    );
    out.activeBranch = activeIdx;
    out.branches = turn.branches.map((br, idx) => {
      const isInactive = inBranchArchive || idx !== activeIdx;
      const uThumb = !isInactive && br?.user?.thumb ? String(br.user.thumb) : null;
      return {
        user: {
          text: String(br?.user?.text || ""),
          thumb:
            uThumb?.startsWith("data:image/") && uThumb.length <= MAX_THUMB_CHARS ? uThumb : null,
          attachments: Array.isArray(br?.user?.attachments)
            ? br.user.attachments
                .map((a) => compactDocAttachment(a, { metaOnly: true }))
                .filter(Boolean)
            : undefined,
        },
        // Active branch tail is already stored in top-level `turns`; only inactive branches store stripped tails
        tail:
          idx === activeIdx && !inBranchArchive
            ? []
            : Array.isArray(br?.tail)
              ? br.tail
                  .filter((tItem) => !tItem?.failedDraft)
                  .map((tItem) =>
                    compactTurnForApi(tItem, depth + 1, { inBranchArchive: true })
                  )
              : [],
      };
    });
  }
  return out;
}

function utf8ByteLength(str) {
  if (typeof Blob === "function") return new Blob([str]).size;
  if (typeof TextEncoder === "function") return new TextEncoder().encode(str).length;
  return str.length * 3;
}

function enforceSessionPayloadBudget(turns) {
  let encoded = JSON.stringify(turns);
  if (utf8ByteLength(encoded) <= MAX_CLIENT_SESSION_BYTES) return turns;

  // 1. Strip older persisted attachment contents first (keep latest 2 turns intact)
  for (let i = 0; i < Math.max(0, turns.length - 2); i++) {
    if (Array.isArray(turns[i].attachments)) {
      for (const att of turns[i].attachments) {
        delete att.content;
        att.truncated = true;
      }
    }
  }
  encoded = JSON.stringify(turns);
  if (utf8ByteLength(encoded) <= MAX_CLIENT_SESSION_BYTES) return turns;

  // 2. Drop older image thumbnails if session is still huge
  for (let i = 0; i < Math.max(0, turns.length - 2); i++) {
    if (turns[i].thumb) {
      turns[i].thumb = null;
      encoded = JSON.stringify(turns);
      if (utf8ByteLength(encoded) <= MAX_CLIENT_SESSION_BYTES) return turns;
    }
  }

  // 3. Drop inactive branch history archives on oldest turns as last resort
  for (let i = 0; i < turns.length; i++) {
    if (turns[i].branches) {
      delete turns[i].branches;
      delete turns[i].activeBranch;
      encoded = JSON.stringify(turns);
      if (utf8ByteLength(encoded) <= MAX_CLIENT_SESSION_BYTES) return turns;
    }
  }
  return turns;
}

function syncActiveBranchSnapshots(turns) {
  if (!Array.isArray(turns)) return;
  for (let i = turns.length - 1; i >= 0; i--) {
    const turn = turns[i];
    if (turn?.role === "user" && Array.isArray(turn.branches) && turn.branches.length > 1) {
      const idx = Math.max(0, Math.min(Number(turn.activeBranch) || 0, turn.branches.length - 1));
      turn.activeBranch = idx;
      turn.branches[idx] = {
        user: {
          text: turn.text || "",
          thumb: turn.thumb || null,
          attachments: turn.attachments ? turn.attachments.slice() : undefined,
        },
        tail: turns.slice(i + 1).map((tItem) => ({ ...tItem })),
      };
    }
  }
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

function stashComposer() {
  const current = getActiveSession();
  current._text = $("chat-input")?.value || "";
  current._image = state.attachedImageDataUrl;
  current._imageName = attachedImageFilename;
  current._docs = attachedDocs.slice();
  if (
    current._text ||
    current._image ||
    current._docs.length ||
    current._reader ||
    current.turns.length
  ) {
    rememberSession(current);
  }
}

function activateSession(session) {
  stopActiveDictation();
  stopActiveTts();
  openingSession = null;
  draftSession = session._draft ? session : null;
  state.activeChatSessionId = session.id;
  if (session._draft) localStorage.removeItem(ACTIVE_SESSION_KEY);
  else localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
  if ($("chat-input")) $("chat-input").value = session._text || "";
  autoResizeChatInput();
  state.attachedImageDataUrl = session._image || null;
  attachedImageFilename = session._imageName || "image.png";
  attachedDocs = Array.isArray(session._docs) ? session._docs.slice() : [];
  pendingDocExtracts = [];
  renderComposerAttachments();
  closeMobileChatRail();
  renderSessionList();
  renderActiveSessionFeed();
  syncChatModelReadiness();
}

async function saveSession(session, patch = null, replacement = null) {
  if (session._saving || session._deleting || (!patch && !session._loaded)) return;
  const sourceTurns = replacement ?? session.turns;
  if (!patch) syncActiveBranchSnapshots(sourceTurns);
  const payload = patch
    ? { ...patch }
    : {
        title: session.title,
        model_id: session.model_id,
        compare_model_id: session.compare_model_id,
        pinned: session.pinned,
        turns: enforceSessionPayloadBudget(
          sourceTurns.filter((turn) => !turn.failedDraft).map((tItem) => compactTurnForApi(tItem))
        ),
        created_at_ms: session.created_at_ms,
      };
  session._saving = true;
  setStreamingUi(hasActiveStream());
  try {
    const { session: saved } = await apiJson(
      `/api/chat/sessions/${encodeURIComponent(session.id)}`,
      {
        method: patch ? "PATCH" : "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
    if (!Number.isSafeInteger(saved?.updated_at_ms)) throw new Error(t("chat.save_failed"));
    Object.assign(session, patch || {}, saved);
    if (replacement) session.turns = replacement;
    if (!patch) {
      rememberSession(session);
      session._draft = false;
      session._saveError = null;
      if (draftSession === session) draftSession = null;
      if (session.id === state.activeChatSessionId) {
        localStorage.setItem(ACTIVE_SESSION_KEY, session.id);
      }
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
      session._saveError = "chat.save_failed";
    }
    showToast({ message: patch ? err.message : t("chat.save_failed"), type: "error" });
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
  await saveSession(session);
}

async function readSession(id) {
  const { session } = await apiJson(`/api/chat/sessions/${encodeURIComponent(id)}`);
  if (
    session?.id !== id ||
    !Array.isArray(session.turns) ||
    !Number.isSafeInteger(session.updated_at_ms)
  ) {
    throw new Error(t("chat.load_failed"));
  }
  return session;
}

function getPendingLegacySessions() {
  const raw = localStorage.getItem(LEGACY_SESSIONS_KEY);
  if (!raw || raw === "[]") return [];
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return [];
  }
  if (!Array.isArray(parsed)) return [];
  const existingIds = new Set(state.chatSessions.map((s) => s.id));
  const pending = [];
  for (const item of parsed) {
    if (
      !item ||
      typeof item.id !== "string" ||
      !/^[a-zA-Z0-9_-]{1,128}$/.test(item.id) ||
      !Array.isArray(item.turns) ||
      item.turns.length === 0 ||
      existingIds.has(item.id)
    ) {
      continue;
    }
    existingIds.add(item.id);
    const turns = item.turns.map((tItem) => compactTurnForApi(tItem));
    const updated =
      Number.isSafeInteger(item.updatedAt) && item.updatedAt > 0 ? item.updatedAt : Date.now();
    pending.push({
      id: item.id,
      title: String(item.title || ""),
      turns,
      model_id: turns.findLast((turn) => turn.model)?.model || "",
      created_at_ms: updated,
      updated_at_ms: updated,
    });
  }
  return pending;
}

function syncLegacyImportButton() {
  const btn = $("btn-chat-import");
  if (!btn) return;
  const show = !sessionListError && getPendingLegacySessions().length > 0;
  btn.classList.toggle("hidden", !show);
}

async function importLocalSessions() {
  const btn = $("btn-chat-import");
  const pending = getPendingLegacySessions();
  if (!pending.length) {
    syncLegacyImportButton();
    return;
  }
  if (
    !(await confirmDialog(t("chat.import_confirm", { n: pending.length }), {
      title: t("chat.import_local"),
      confirmLabel: t("chat.import_local"),
    }))
  ) {
    return;
  }
  btn.disabled = true;
  try {
    let imported = 0;
    for (let i = 0; i < pending.length; i += 100) {
      const res = await apiJson("/api/chat/sessions/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sessions: pending.slice(i, i + 100) }),
      });
      if (!res?.ok) throw new Error();
      imported += Number(res.imported || 0);
    }
    if (imported > 0) {
      showToast({ message: t("chat.migrated_sessions", { n: imported }), type: "ok" });
    }
    await hydrateSessionsFromServer();
  } catch {
    showToast({ message: t("chat.import_failed"), type: "error" });
  } finally {
    btn.disabled = false;
    syncLegacyImportButton();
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
    if (
      restoreActive &&
      initial === draftSession &&
      !initial?.turns.length &&
      !openingSession &&
      !hasActiveStream() &&
      !$("chat-input")?.value &&
      !state.attachedImageDataUrl &&
      !attachedDocs.length &&
      savedId
    ) {
      await openChatSession(savedId, true);
    }
  } catch {
    sessionListError = true;
  } finally {
    loadingSessions = false;
    renderSessionList();
    syncLegacyImportButton();
  }
}

export async function openOrActivateChatSession(sessionId) {
  if (!sessionId) return;
  let target = state.chatSessions.find((s) => s.id === sessionId);
  if (!target) {
    try {
      const data = await readSession(sessionId);
      target = { ...data, _loaded: true };
      state.chatSessions.push(target);
      sortSessionsInMemory();
    } catch (err) {
      showToast({ message: err?.message || t("chat.load_failed"), type: "error" });
      return;
    }
  }
  await openChatSession(sessionId, false);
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
      if (openingSession !== request || !state.chatSessions.includes(target) || target._deleting) {
        return;
      }
      Object.assign(target, data, { _loaded: true });
    }
    if (
      restoring &&
      ($("chat-input")?.value ||
        state.attachedImageDataUrl ||
        attachedDocs.length ||
        draftSession?._reader ||
        hasActiveStream())
    ) {
      return;
    }
  } catch (err) {
    if (openingSession === request) showToast({ message: err.message, type: "error" });
    return;
  } finally {
    if (openingSession === request) openingSession = null;
    setStreamingUi(hasActiveStream());
  }
  if (hasActiveStream()) stopActiveStreams();
  stashComposer();

  state.chatModelB = target.compare_model_id || "";
  state.chatCompareMode = Boolean(state.chatModelB);
  state.chatModelA = target.model_id || defaultLocalChatModel(state.chatModelB);
  activateSession(target);
}

/* --- Session Sidebar Rendering & Full-Text Search --- */

function scheduleSidebarFullTextSearch(rawQ) {
  if (sidebarSearchTimer) {
    clearTimeout(sidebarSearchTimer);
    sidebarSearchTimer = null;
  }
  const trimmed = rawQ.trim();
  const seq = ++sidebarSearchSeq;
  if (trimmed.length < 2) {
    remoteSearchSessions = null;
    renderSessionList();
    return;
  }
  sidebarSearchTimer = setTimeout(async () => {
    sidebarSearchTimer = null;
    try {
      const { sessions } = await apiJson(
        `/api/chat/sessions?limit=80&q=${encodeURIComponent(trimmed)}`
      );
      if (seq !== sidebarSearchSeq) return;
      remoteSearchSessions = Array.isArray(sessions) ? sessions : null;
      // Register any missing summary stubs into state.chatSessions so clicking them opens seamlessly
      if (remoteSearchSessions) {
        const known = new Set(state.chatSessions.map((s) => s.id));
        for (const row of remoteSearchSessions) {
          if (!known.has(row.id)) {
            state.chatSessions.push({ ...row, turns: [], _loaded: false });
          }
        }
        sortSessionsInMemory();
      }
      renderSessionList();
    } catch {
      // Fall back to in-memory filter silently
    }
  }, 180);
}

function classifySessionGroup(session, startOfTodayMs, sevenDaysAgoMs) {
  if (session.pinned) return "pinned";
  const ts = session.updated_at_ms || session.created_at_ms || 0;
  if (ts >= startOfTodayMs) return "today";
  if (ts >= sevenDaysAgoMs) return "week";
  return "earlier";
}

function renderSessionList() {
  const listEl = $("chat-session-list");
  if (!listEl) return;

  const retry = sessionListError
    ? `<button type="button" class="link-btn" data-chat-reload>${escapeHtml(t("chat.load_failed"))}</button>`
    : "";
  const q = searchQuery.trim().toLowerCase();
  const remoteMap =
    q && Array.isArray(remoteSearchSessions)
      ? new Map(remoteSearchSessions.map((r) => [r.id, r]))
      : null;

  const filtered = q
    ? state.chatSessions.filter((s) => {
        if (remoteMap?.has(s.id)) return true;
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
      const remoteHit = remoteMap?.get(s.id);
      const title =
        s.title || s.preview || s._text?.slice(0, 36) || t("chat.new_session", "新对话");
      const snippet = remoteHit?.match_snippet || "";
      const metaModel = snippet || (s.model_id ? shortModelName(s.model_id) : "");
      const pinTitle = s.pinned
        ? t("chat.unpin_session", "取消置顶")
        : t("chat.pin_session", "置顶");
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

  const isActive = session.id === state.activeChatSessionId;
  const host = isActive
    ? $("btn-chat-title")
    : document.querySelector(
        `.chat-session-item[data-session-id="${CSS.escape(sessionId)}"] .chat-session-title`
      );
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
  return Boolean(
    session._saving ||
      session._deleting ||
      openingSession ||
      (session.id === state.activeChatSessionId && hasActiveStream())
  );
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
      await apiJson(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    }
    state.chatSessions = state.chatSessions.filter((row) => row !== session);
    if (state.activeChatSessionId === sessionId) activateSession(createDraftSession());
    else renderSessionList();
    syncLegacyImportButton();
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
      const attNotes = Array.isArray(turn.attachments)
        ? turn.attachments.map((a) => `> Attached: \`${a.filename}\``).join("\n")
        : "";
      lines.push("## User", "");
      if (attNotes) lines.push(attNotes, "");
      lines.push(turn.text || "[attachment]", "");
    } else if (turn.role === "assistant") {
      lines.push(`## Assistant (${turn.model || "Model"})`, "");
      if (turn.reasoning) {
        lines.push("<details><summary>Reasoning</summary>", "", turn.reasoning, "", "</details>", "");
      }
      if (turn.mediaCard) {
        lines.push(
          `**[${turn.mediaCard.modality}]** ${turn.mediaCard.prompt || ""}`,
          turn.mediaCard.mediaUrl ? `Artifact: ${turn.mediaCard.mediaUrl}` : "",
          ""
        );
      } else {
        lines.push(turn.text || "", "");
      }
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
  if (rail) {
    if (!open && rail.contains(document.activeElement)) toggleBtn?.focus();
    rail.inert = !open;
  }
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

/* --- History Context, Document Injection & Thumbnails --- */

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

function expandPersonaPromptText(rawText) {
  const txt = String(rawText || "");
  const m = txt.match(/^(\/[a-zA-Z_-]+)\s+([\s\S]+)$/);
  if (!m) return txt;
  const cmdName = m[1].toLowerCase();
  const cmd = getSlashCommands().find((c) => c.cmd === cmdName && c.kind === "persona");
  return cmd?.expand ? cmd.expand(m[2]) : txt;
}

function sanitizeAttachmentFramingBody(rawBody, maxChars) {
  let body = String(rawBody ?? "");
  // Escape closing `</attachment>` tags so untrusted doc contents cannot break prompt framing
  body = body.replace(/<\/attachment\s*>/gi, "<\\/attachment>");
  if (maxChars > 0 && body.length > maxChars) {
    body = `${body.slice(0, maxChars)}\n[... attachment excerpt truncated for context budget ...]`;
  }
  return body;
}

function composeTurnTextForLlm(
  rawText,
  attachments,
  { perDocCap = MAX_LLM_ACTIVE_DOC_CHARS, budgetState = null } = {}
) {
  const expanded = expandPersonaPromptText(rawText);
  if (!Array.isArray(attachments) || attachments.length === 0) {
    return expanded;
  }
  const xmlBlocks = [];
  for (const att of attachments) {
    const safeName = String(att.filename || "document.txt")
      .replace(/["<>]/g, "_")
      .slice(0, 200);
    const rawContent = String(att.content ?? att.text ?? "");
    const allowed = budgetState
      ? Math.min(perDocCap, Math.max(0, budgetState.remaining))
      : perDocCap;
    if (!rawContent || allowed === 0) {
      xmlBlocks.push(`<attachment filename="${safeName}" status="omitted_from_older_context" />`);
      continue;
    }
    const safeBody = sanitizeAttachmentFramingBody(rawContent, allowed);
    if (budgetState) {
      budgetState.remaining = Math.max(0, budgetState.remaining - safeBody.length);
    }
    xmlBlocks.push(`<attachment filename="${safeName}">\n${safeBody}\n</attachment>`);
  }
  const question =
    expanded.trim() || t("chat.analyze_attached_doc", "请阅读并分析所附文档的核心内容。");
  return `${xmlBlocks.join("\n\n")}\n\n${question}`;
}

export function buildHistoryMessagesFromTurns(turns) {
  const list = Array.isArray(turns) ? turns : [];
  let imgCount = 0;
  let userTurnSeen = 0;
  const docBudget = { remaining: MAX_LLM_TOTAL_DOC_CHARS };
  const result = [];
  for (let i = list.length - 1; i >= 0; i--) {
    const turn = list[i];
    if (turn.failedDraft || turn.mediaCard) continue;
    if (turn.role === "user") {
      const perDocCap = userTurnSeen === 0 ? MAX_LLM_ACTIVE_DOC_CHARS : MAX_LLM_HISTORY_DOC_CHARS;
      userTurnSeen += 1;
      const imgUrl = turn.fullImage || turn.thumb;
      const fullText = composeTurnTextForLlm(turn.text, turn.attachments, {
        perDocCap,
        budgetState: docBudget,
      });
      if (imgUrl && imgCount < MAX_HISTORY_IMAGES) {
        imgCount += 1;
        result.unshift({
          role: "user",
          content: [
            { type: "text", text: fullText || "Describe this image." },
            { type: "image_url", image_url: { url: imgUrl } },
          ],
        });
      } else {
        result.unshift({ role: "user", content: fullText || "[image]" });
      }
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

let jumpPillRafId = null;
let autoScrollTimerId = null;

function updateJumpPill() {
  if (jumpPillRafId) return;
  jumpPillRafId = requestAnimationFrame(() => {
    jumpPillRafId = null;
    const feed = $("chat-feed");
    const pill = $("btn-chat-jump");
    if (!feed || !pill) return;
    const distFromBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight;
    autoScrollLocked = distFromBottom > 32;
    pill.classList.toggle("hidden", !autoScrollLocked);
  });
}

function scrollFeedToBottom(force = false) {
  const feed = $("chat-feed");
  if (!feed) return;
  if (force || !autoScrollLocked) {
    feed.scrollTop = 1e9;
    if (force) {
      autoScrollLocked = false;
      $("btn-chat-jump")?.classList.add("hidden");
    }
  }
}

function scheduleStreamAutoScroll(isFinal = false) {
  if (autoScrollLocked) return;
  if (isFinal) {
    if (autoScrollTimerId) {
      clearTimeout(autoScrollTimerId);
      autoScrollTimerId = null;
    }
    scrollFeedToBottom(false);
    return;
  }
  if (autoScrollTimerId) return;
  autoScrollTimerId = setTimeout(() => {
    autoScrollTimerId = null;
    if (!autoScrollLocked) scrollFeedToBottom(false);
  }, 80);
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
  renderComposerAttachments();
  if (!hasActiveStream()) {
    renderActiveSessionFeed();
  }
}

/* --- Message Rendering, Branching & Inline Media Cards --- */

function formatDocMetaLine(att) {
  const parts = [];
  const count = att.page_or_sheet_count;
  if (typeof count === "number" && count > 0) {
    if (att.format === "xlsx") {
      parts.push(t("chat.doc_sheets_meta", { n: count }, `${count} 表`));
    } else if (att.format === "pptx") {
      parts.push(t("chat.doc_slides_meta", { n: count }, `${count} 页幻灯`));
    } else {
      parts.push(t("chat.doc_pages_meta", { n: count }, `${count} 页`));
    }
  }
  const chars = Number(att.char_count) || 0;
  const compactChars = chars >= 1000 ? `${(chars / 1000).toFixed(1)}k` : String(chars);
  parts.push(t("chat.doc_chars_meta", { n: compactChars }, `${compactChars} 字`));
  if (att.truncated) parts.push(t("chat.doc_truncated_tag", "已截断"));
  return parts.join(" · ");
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
  } else if (
    retryAction &&
    (errorDetail?.retryable ??
      (!errorStatus || errorStatus >= 500 || errorStatus === 429 || errorStatus === 408))
  ) {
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
      message: t(
        "chat.picked_model",
        { model: shortModelName(modelId) },
        `已选用 ${shortModelName(modelId)} 继续对话`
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
  if (fenceMatch) text = fenceMatch[1].trim();
  return text.replace(/\n{3,}/g, "\n\n").trim();
}

function createUserMessageElement(turn, turnIdx = -1) {
  const div = document.createElement("div");
  div.className = "msg user";
  if (turnIdx >= 0) div.dataset.turnIndex = String(turnIdx);

  const bubble = document.createElement("div");
  bubble.className = "msg-user-bubble";

  if (String(turn.thumb).startsWith("data:image/")) {
    const img = document.createElement("img");
    img.className = "msg-thumb";
    img.src = turn.thumb;
    img.alt = "attached";
    bubble.appendChild(img);
  }

  if (Array.isArray(turn.attachments) && turn.attachments.length > 0) {
    const chipWrap = document.createElement("div");
    chipWrap.className = "msg-doc-chips";
    chipWrap.innerHTML = turn.attachments
      .map(
        (att) => `<div class="attach-chip">
          <span class="attach-chip-icon">${escapeHtml((att.format || "DOC").slice(0, 4))}</span>
          <span class="attach-chip-meta">
            <span class="attach-chip-name">${escapeHtml(att.filename)}</span>
            <span class="attach-chip-sub">${escapeHtml(formatDocMetaLine(att))}</span>
          </span>
        </div>`
      )
      .join("");
    bubble.appendChild(chipWrap);
  }

  const body = document.createElement("div");
  body.className = "msg-body";
  const fallbackTag =
    Array.isArray(turn.attachments) && turn.attachments.length > 0
      ? t("chat.attached_doc_tag", "[已附文档]")
      : t("chat.attached_image_tag", "[已附图片]");
  body.textContent = turn.text || fallbackTag;
  bubble.appendChild(body);
  div.appendChild(bubble);

  if (turnIdx >= 0) {
    const tools = document.createElement("div");
    tools.className = "msg-user-tools";
    const totalBranches = Array.isArray(turn.branches) ? turn.branches.length : 0;
    const activeBr = Math.max(0, Math.min(Number(turn.activeBranch) || 0, totalBranches - 1));
    const branchHtml =
      totalBranches > 1
        ? `<span class="branch-switcher">
            <button type="button" data-user-branch-step="-1" ${activeBr <= 0 ? "disabled" : ""} aria-label="Previous branch">‹</button>
            <span>${activeBr + 1}/${totalBranches}</span>
            <button type="button" data-user-branch-step="1" ${activeBr >= totalBranches - 1 ? "disabled" : ""} aria-label="Next branch">›</button>
          </span>`
        : "";
    tools.innerHTML = `${branchHtml}<button type="button" class="msg-user-edit-btn" data-user-edit-branch>${escapeHtml(t("chat.edit_branch", "编辑并分支"))}</button>`;
    div.appendChild(tools);
  }

  return div;
}

function beginEditAndBranch(turnIdx, msgEl) {
  const session = getActiveSession();
  const turn = session.turns[turnIdx];
  if (!turn || turn.role !== "user" || sessionBusy(session)) return;
  if (msgEl.querySelector(".msg-branch-editor")) return;

  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const bubble = msgEl.querySelector(".msg-user-bubble");
  const tools = msgEl.querySelector(".msg-user-tools");
  if (!bubble) return;
  bubble.classList.add("hidden");
  tools?.classList.add("hidden");

  const editor = document.createElement("div");
  editor.className = "msg-branch-editor";
  editor.innerHTML = `
    <textarea rows="3"></textarea>
    <div class="msg-branch-editor-actions">
      <button type="button" class="btn-soft" data-branch-cancel>${escapeHtml(t("action.cancel", "取消"))}</button>
      <button type="button" class="btn-cta" data-branch-submit>${escapeHtml(t("chat.save_branch", "保存并生成分支"))}</button>
    </div>`;
  const ta = editor.querySelector("textarea");
  ta.value = turn.text || "";
  msgEl.appendChild(editor);
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);

  const cancelEdit = () => {
    editor.remove();
    bubble.classList.remove("hidden");
    tools?.classList.remove("hidden");
  };

  const submitBranch = async () => {
    const nextText = ta.value.trim();
    if (!nextText && !turn.thumb && !(turn.attachments?.length > 0)) return;
    if (sessionBusy(session)) return;

    syncActiveBranchSnapshots(session.turns);
    const curUserSnap = {
      text: turn.text || "",
      thumb: turn.thumb || null,
      attachments: turn.attachments ? turn.attachments.slice() : undefined,
    };
    const curTail = session.turns.slice(turnIdx + 1).map((tItem) => ({ ...tItem }));

    if (!Array.isArray(turn.branches) || turn.branches.length === 0) {
      turn.branches = [{ user: curUserSnap, tail: curTail }];
    } else {
      const idx = Math.max(0, Math.min(Number(turn.activeBranch) || 0, turn.branches.length - 1));
      turn.branches[idx] = { user: curUserSnap, tail: curTail };
    }

    const newUserSnap = {
      text: nextText,
      thumb: turn.thumb || null,
      attachments: turn.attachments ? turn.attachments.slice() : undefined,
    };
    turn.branches.push({ user: newUserSnap, tail: [] });
    turn.activeBranch = turn.branches.length - 1;
    turn.text = nextText;
    delete turn.failedDraft;

    session.turns = session.turns.slice(0, turnIdx + 1);
    renderActiveSessionFeed();
    await runChatTurn(nextText, turn.fullImage || turn.thumb || null, turnIdx);
  };

  editor.querySelector("[data-branch-cancel]")?.addEventListener("click", cancelEdit);
  editor.querySelector("[data-branch-submit]")?.addEventListener("click", submitBranch);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.preventDefault();
      cancelEdit();
    } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      void submitBranch();
    }
  });
}

async function switchUserTurnBranch(turnIdx, stepDelta) {
  const session = getActiveSession();
  const turn = session.turns[turnIdx];
  if (!turn || !Array.isArray(turn.branches) || turn.branches.length <= 1 || sessionBusy(session)) {
    return;
  }
  syncActiveBranchSnapshots(session.turns);
  const curIdx = Math.max(0, Math.min(Number(turn.activeBranch) || 0, turn.branches.length - 1));
  const nextIdx = curIdx + stepDelta;
  if (nextIdx < 0 || nextIdx >= turn.branches.length) return;

  const targetBranch = turn.branches[nextIdx];
  turn.activeBranch = nextIdx;
  turn.text = targetBranch?.user?.text || "";
  turn.thumb = targetBranch?.user?.thumb || null;
  turn.attachments = targetBranch?.user?.attachments
    ? targetBranch.user.attachments.slice()
    : undefined;
  delete turn.fullImage;
  delete turn.failedDraft;

  const nextTail = Array.isArray(targetBranch?.tail)
    ? targetBranch.tail.map((tItem) => ({ ...tItem }))
    : [];
  session.turns = [...session.turns.slice(0, turnIdx), turn, ...nextTail];
  renderActiveSessionFeed();
  await saveSession(session);
}

function readCardElements(box) {
  return {
    box,
    metricsEl: box.querySelector(".msg-metrics"),
    thinkingDetails: box.querySelector(".thinking-block"),
    thinkingBody: box.querySelector(".thinking-body"),
    bodyEl: box.querySelector(".msg-body"),
    actionsEl: box.querySelector(".msg-actions"),
  };
}

function createAssistantMessageCard(
  modelId,
  { turnIndex = -1, showRegenerate = true, streaming = false } = {}
) {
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
      <button type="button" class="msg-action-btn" data-chat-speak>${escapeHtml(t("chat.speak_msg", "朗读"))}</button>
      ${showRegenerate ? `<button type="button" class="msg-action-btn" data-chat-regen>${escapeHtml(t("chat.regenerate", "重新生成"))}</button>` : ""}
      <span class="msg-handoff-group">
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="image">${escapeHtml(t("chat.send_to_image", "生图"))}</button>
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="video">${escapeHtml(t("chat.send_to_video", "视频"))}</button>
        <button type="button" class="msg-action-btn is-handoff" data-chat-to-studio="music">${escapeHtml(t("chat.send_to_music", "音乐"))}</button>
      </span>
    </div>`;
  return readCardElements(box);
}

/* --- Inline Image & Music Generation Cards --- */

function extractPreviewUrlFromEvent(d) {
  const raw =
    d?.data?.preview_data_url ||
    d?.data?.preview_url ||
    d?.data?.preview ||
    d?.data?.image_data_url ||
    d?.data?.image ||
    d?.data?.data_url ||
    d?.data?.url ||
    d?.preview_data_url ||
    d?.preview_url ||
    (typeof d?.message === "string" && d.message.startsWith("data:image/") ? d.message : "");
  if (typeof raw === "string" && raw.startsWith("/9j/")) {
    return `data:image/jpeg;base64,${raw}`;
  }
  return safeUrl(raw);
}

function createInlineMediaTurnElement(session, turn, turnIdx) {
  const mc = turn.mediaCard || {};
  const isMusic = mc.modality === "music";
  const box = document.createElement("div");
  box.className = "msg";
  box.dataset.turnIndex = String(turnIdx);
  box.dataset.mediaJobId = mc.jobId || "";

  const title = isMusic
    ? t("chat.inline_music_title", "对话内配乐")
    : t("chat.inline_image_title", "对话内生图");
  const st = normalizeStatusKey(mc.status || "running");
  const active = isActiveJobStatus(st);
  const pct = Math.max(3, Math.min(100, Number(mc.progressPct) || (st === "succeeded" ? 100 : 4)));
  const mediaSrc = safeUrl(mc.mediaUrl || "");
  const previewSrc = safeUrl(mc.thumbUrl || "");

  let stageHtml = "";
  if (st === "succeeded" && mediaSrc) {
    stageHtml = isMusic
      ? `<audio controls preload="metadata" src="${escapeAttr(mediaSrc)}"></audio>`
      : `<a href="${escapeAttr(mediaSrc)}" target="_blank" rel="noopener"><img src="${escapeAttr(mediaSrc)}" alt="${escapeAttr(mc.prompt || "generated image")}" loading="lazy" /></a>`;
  } else if (!isMusic && previewSrc) {
    stageHtml = `<img src="${escapeAttr(previewSrc)}" alt="preview" />`;
  }

  box.innerHTML = `
    <div class="msg-head">
      <strong>${escapeHtml(title)}${mc.model ? ` · ${escapeHtml(String(mc.model).split("/").pop())}` : ""}</strong>
      <span class="msg-metrics">${escapeHtml(t(`status.${st}`, st))}</span>
    </div>
    <div class="chat-media-card">
      <div class="chat-media-prompt">${escapeHtml(mc.prompt || "")}</div>
      <div class="chat-media-progress${active ? "" : " hidden"}">
        <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
        <div class="chat-media-step-row">
          <span class="chat-media-step">${escapeHtml(mc.stepText || t("studio.job_running", { id: mc.jobId || "" }, "生成中..."))}</span>
          ${mc.jobId ? `<button type="button" class="link-btn" data-cancel-inline-job="${escapeAttr(mc.jobId)}">${escapeHtml(t("action.cancel", "取消"))}</button>` : ""}
        </div>
      </div>
      ${mc.error && st !== "succeeded" ? `<div class="inline-error-copy">${escapeHtml(mc.error)}</div>` : ""}
      <div class="chat-media-stage">${stageHtml}</div>
      <div class="chat-media-foot">
        <span class="mono-input">${escapeHtml(mc.jobId || "")}</span>
        <div class="inline-actions">
          ${st === "succeeded" && mediaSrc ? `<a class="link-btn" href="${escapeAttr(mediaSrc)}" download>${escapeHtml(t("action.download", "下载"))}</a>` : ""}
          <button type="button" class="link-btn" data-open-studio-deep="${escapeAttr(mc.modality || "image")}" data-studio-prompt="${escapeAttr(mc.prompt || "")}">${escapeHtml(t("chat.open_in_studio", "在工坊打开"))} →</button>
        </div>
      </div>
    </div>`;

  if (active && mc.jobId) {
    ensureInlineMediaJobWatcher(session, turn, mc.jobId);
  }
  return box;
}

function updateInlineMediaDom(jobId, mc) {
  const box = $("chat-feed")?.querySelector(`.msg[data-media-job-id="${CSS.escape(jobId)}"]`);
  if (!box) return;
  const st = normalizeStatusKey(mc.status || "running");
  const active = isActiveJobStatus(st);
  const metrics = box.querySelector(".msg-metrics");
  if (metrics) metrics.textContent = t(`status.${st}`, st);
  const progWrap = box.querySelector(".chat-media-progress");
  progWrap?.classList.toggle("hidden", !active);
  const fill = box.querySelector(".progress-fill");
  if (fill && mc.progressPct != null) {
    fill.style.width = `${Math.max(3, Math.min(100, Number(mc.progressPct)))}%`;
  }
  const stepEl = box.querySelector(".chat-media-step");
  if (stepEl && mc.stepText) stepEl.textContent = mc.stepText;

  const stage = box.querySelector(".chat-media-stage");
  const mediaSrc = safeUrl(mc.mediaUrl || "");
  const previewSrc = safeUrl(mc.thumbUrl || "");
  if (stage) {
    if (st === "succeeded" && mediaSrc) {
      stage.innerHTML =
        mc.modality === "music"
          ? `<audio controls preload="metadata" src="${escapeAttr(mediaSrc)}"></audio>`
          : `<a href="${escapeAttr(mediaSrc)}" target="_blank" rel="noopener"><img src="${escapeAttr(mediaSrc)}" alt="${escapeAttr(mc.prompt || "generated image")}" /></a>`;
    } else if (mc.modality !== "music" && previewSrc) {
      const existingImg = stage.querySelector("img");
      if (existingImg) existingImg.src = previewSrc;
      else stage.innerHTML = `<img src="${escapeAttr(previewSrc)}" alt="preview" />`;
    }
  }
}

function ensureInlineMediaJobWatcher(session, turn, jobId) {
  if (!jobId || inlineMediaWatchers.has(jobId)) return;
  const mc = turn.mediaCard;
  if (!mc) return;

  const handleFrame = (d) => {
    const pUrl = extractPreviewUrlFromEvent(d);
    if (pUrl) {
      mc.thumbUrl = pUrl;
      updateInlineMediaDom(jobId, mc);
    }
  };

  const watcher = watchJobEvents(jobId, {
    onPreview: handleFrame,
    onStatus(d) {
      if (d?.message) mc.stepText = d.message;
      if (d?.data?.progress_pct != null) mc.progressPct = Number(d.data.progress_pct);
      handleFrame(d);
      updateInlineMediaDom(jobId, mc);
    },
    async onFinish(d) {
      inlineMediaWatchers.delete(jobId);
      const st = normalizeStatusKey(d?.data?.status || (d?.kind === "done" ? "succeeded" : "failed"));
      mc.status = st;
      mc.progressPct = st === "succeeded" ? 100 : mc.progressPct;
      if (st === "succeeded") {
        try {
          const jobData = d?.data?.job || (await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`));
          const job = jobData?.job || jobData;
          if (job?.model) mc.model = job.model;
          const arts = Array.isArray(job?.artifacts) ? job.artifacts : [];
          const primary =
            arts.find((a) => /\.(png|jpe?g|webp|flac|wav|mp3|m4a)$/i.test(String(a))) || arts[0];
          if (primary) {
            mc.mediaUrl = String(primary).startsWith("/")
              ? primary
              : `/api/artifacts/${encodeURIComponent(jobId)}/${encodeURIComponent(String(primary).split("/").pop())}`;
          }
        } catch {
          // Keep status update even if artifact lookup lags
        }
      } else {
        mc.error = d?.message || t("status.failed", "失败");
      }

      if (session.id === state.activeChatSessionId) {
        renderActiveSessionFeed();
      }
      await saveSession(session);
      hooks.markOverviewDirty();
      hooks.refreshGallery?.(mc.modality);
      hooks.updateGlobalJobsBadge?.();
    },
  });

  inlineMediaWatchers.set(jobId, watcher);
}

async function dispatchInlineMediaInChat(modality, rawPrompt, { recordUserTurn = false } = {}) {
  const prompt = String(rawPrompt || "").trim();
  if (!prompt) {
    showToast({
      message: t("chat.media_prompt_required", "请输入生成描述词，例如 /image 暖阳下的书房"),
      type: "info",
    });
    return false;
  }

  const session = getActiveSession();
  setEmptyLayoutState(false);

  let reqUrl = "/api/images/generate";
  let payload;
  if (modality === "music") {
    reqUrl = "/api/music/generate";
    payload = {
      prompt,
      model: state.musicModel || "mlx-community/MiniMax-Music3-8bit",
      lyrics: "",
      instrumental: false,
      duration_sec: state.musicDur || 30,
      steps: 30,
    };
  } else {
    const [w, h] = String(state.imgSize || "1024x1024")
      .split("x")
      .map(Number);
    payload = {
      prompt,
      width: w || 1024,
      height: h || 1024,
    };
    const nodeVal = $("img-node")?.value?.trim();
    const modelVal = $("img-model")?.value?.trim();
    if (nodeVal) payload.node = nodeVal;
    if (modelVal) payload.model = modelVal;
  }

  try {
    const res = await apiJson(reqUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const jobId = res?.job_id;
    if (!jobId) throw new Error(t("status.failed", "失败"));

    if (recordUserTurn) {
      session.turns.push({ role: "user", text: `/${modality} ${prompt}`, thumb: null });
    }
    if (!session.title) {
      session.title = prompt.replace(/\s+/g, " ").slice(0, 36);
      syncTopbarTitle();
    }

    const mediaTurn = {
      role: "assistant",
      text: `[${modality}] ${prompt}`,
      model: payload.model || modality,
      mediaCard: {
        jobId,
        modality,
        prompt,
        model: payload.model || null,
        status: "running",
        progressPct: 3,
        stepText: t("studio.job_running", { id: jobId }, `任务 ${jobId} 运行中...`),
        mediaUrl: null,
        thumbUrl: null,
        error: null,
      },
    };
    session.turns.push(mediaTurn);
    renderActiveSessionFeed();
    ensureInlineMediaJobWatcher(session, mediaTurn, jobId);
    await saveSession(session);
    hooks.updateGlobalJobsBadge?.();
    return true;
  } catch (err) {
    showToast({ message: err?.message || t("status.failed", "失败"), type: "error" });
    return false;
  }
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
    const showRegenerate =
      idx === session.turns.length - 1 && session.turns[idx - 1]?.role === "user";
    if (turn.role === "user") {
      feed.appendChild(createUserMessageElement(turn, idx));
      for (const [model, failure] of turn.failedDraft || []) {
        const card = createAssistantMessageCard(model, { showRegenerate: false });
        populateAssistantCard(card, failure);
        feed.appendChild(card.box);
      }
    } else if (turn.mediaCard) {
      feed.appendChild(createInlineMediaTurnElement(session, turn, idx));
    } else if (turn.compare && turn.compare.modelA && turn.compare.modelB) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(turn.compare.modelA, {
        turnIndex: idx,
        showRegenerate,
      });
      const cardB = createAssistantMessageCard(turn.compare.modelB, {
        turnIndex: idx,
        showRegenerate,
      });
      cardA.box.dataset.compareSide = "A";
      cardB.box.dataset.compareSide = "B";
      populateAssistantCard(cardA, turn.compare.valA, { retryAction: "compare", compareSide: "A" });
      populateAssistantCard(cardB, turn.compare.valB, { retryAction: "compare", compareSide: "B" });
      attachComparePickButtons(session, turn, cardA, cardB);
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
    } else {
      const card = createAssistantMessageCard(turn.model || "Assistant", {
        turnIndex: idx,
        showRegenerate,
      });
      populateAssistantCard(card, turn, { retryAction: showRegenerate ? "regen" : null });
      feed.appendChild(card.box);
    }
  });
  scrollFeedToBottom(true);
  requestAnimationFrame(() => scrollFeedToBottom(true));
}

/* --- Universal Attachments (Vision Images + Extracted Documents + Audio ASR) --- */

function renderComposerAttachments() {
  const p = $("chat-image-preview");
  if (!p) return;
  const hasImg = Boolean(state.attachedImageDataUrl);
  const hasDocs = attachedDocs.length > 0 || pendingDocExtracts.length > 0;
  if (!hasImg && !hasDocs) {
    p.classList.add("hidden");
    p.innerHTML = "";
    return;
  }
  p.classList.remove("hidden");
  const chips = [];

  if (hasImg) {
    chips.push(`<div class="attach-chip">
      <img src="${escapeAttr(state.attachedImageDataUrl)}" alt="preview" />
      <span class="attach-chip-meta">
        <span class="attach-chip-name">${escapeHtml(attachedImageFilename)}</span>
        <span class="attach-chip-sub">${escapeHtml(t("chat.cap_vision", "视觉"))}</span>
      </span>
      <button type="button" class="attach-chip-rm" data-rm-attached-img aria-label="${escapeAttr(t("action.remove", "移除"))}">×</button>
    </div>`);
  }

  for (const item of pendingDocExtracts) {
    chips.push(`<div class="attach-chip">
      <span class="attach-chip-icon">…</span>
      <span class="attach-chip-meta">
        <span class="attach-chip-name">${escapeHtml(item.filename)}</span>
        <span class="attach-chip-sub">${escapeHtml(t("chat.doc_extracting", "正在解析文档…"))}</span>
      </span>
    </div>`);
  }

  for (const doc of attachedDocs) {
    chips.push(`<div class="attach-chip">
      <span class="attach-chip-icon">${escapeHtml((doc.format || "DOC").slice(0, 4))}</span>
      <span class="attach-chip-meta">
        <span class="attach-chip-name" title="${escapeAttr(doc.filename)}">${escapeHtml(doc.filename)}</span>
        <span class="attach-chip-sub">${escapeHtml(formatDocMetaLine(doc))}</span>
      </span>
      <button type="button" class="attach-chip-rm" data-rm-attached-doc="${escapeAttr(doc.id)}" aria-label="${escapeAttr(t("action.remove", "移除"))}">×</button>
    </div>`);
  }

  p.innerHTML = chips.join("");
}

export function setAttachedImage(dataUrl, filename = "image.png") {
  if (!dataUrl || !String(dataUrl).startsWith("data:image/")) return;
  state.attachedImageDataUrl = dataUrl;
  attachedImageFilename = filename || "image.png";
  renderComposerAttachments();
}

export function clearAttachedImage() {
  state.attachedImageDataUrl = null;
  attachedImageFilename = "image.png";
  const input = $("chat-image-file");
  if (input) input.value = "";
  renderComposerAttachments();
}

function clearAllComposerAttachments() {
  state.attachedImageDataUrl = null;
  attachedImageFilename = "image.png";
  attachedDocs = [];
  const input = $("chat-image-file");
  if (input) input.value = "";
  renderComposerAttachments();
}

function attachImageFile(file) {
  const session = getActiveSession();
  const reader = new FileReader();
  session._reader?.abort();
  session._reader = reader;
  reader.onload = () => {
    const url = String(reader.result || "");
    if (session.id === state.activeChatSessionId) setAttachedImage(url, file.name || "image.png");
    else session._image = url;
  };
  reader.onerror = () =>
    showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
  reader.onloadend = () => {
    session._reader = null;
  };
  reader.readAsDataURL(file);
}

async function transcribeAudioFileToComposer(file) {
  const name = file.name || "audio.wav";
  showToast({
    message: t("chat.audio_transcribing", { name }, `正在转写音频: ${name}…`),
    type: "info",
    durationMs: 2400,
  });
  try {
    const fd = new FormData();
    fd.append("file", file, name);
    fd.append("response_format", "json");
    const resp = await fetch("/v1/audio/transcriptions", {
      method: "POST",
      credentials: "same-origin",
      headers: authHeaders(),
      body: fd,
    });
    if (!resp.ok) throw await responseError(resp);
    const data = await resp.json();
    const text = String(data?.text || "").trim();
    if (!text) return;
    const input = $("chat-input");
    if (input) {
      const prefix = input.value && !/\s$/.test(input.value) ? " " : "";
      input.setRangeText(
        `${prefix}${text}`,
        input.selectionStart ?? input.value.length,
        input.selectionEnd ?? input.value.length,
        "end"
      );
      autoResizeChatInput();
      syncSendButtonForInput();
      input.focus();
    }
    showToast({
      message: t("chat.audio_transcribed", "已将音频转写填入输入框"),
      type: "ok",
      durationMs: 2000,
    });
  } catch (err) {
    showToast({ message: err?.message || t("status.failed", "失败"), type: "error" });
  }
}

async function extractDocumentFile(file) {
  const name = file.name || "document.txt";
  if (file.size > MAX_DOC_UPLOAD_BYTES) {
    showToast({
      message: t("chat.doc_too_large", "文件超过 20 MiB 上限"),
      type: "error",
    });
    return;
  }
  const tempId = `doc_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  const targetSession = getActiveSession();
  pendingDocExtracts.push({ id: tempId, filename: name });
  renderComposerAttachments();

  try {
    const fd = new FormData();
    fd.append("file", file, name);
    const resp = await fetch("/api/chat/extract", {
      method: "POST",
      credentials: "same-origin",
      headers: authHeaders(),
      body: fd,
    });
    if (!resp.ok) throw await responseError(resp);
    const extracted = await resp.json();
    const docEntry = {
      id: tempId,
      filename: extracted.filename || name,
      format: extracted.format || "text",
      content: String(extracted.text ?? ""),
      truncated: Boolean(extracted.truncated),
      char_count: Number(extracted.char_count) || 0,
      page_or_sheet_count:
        typeof extracted.page_or_sheet_count === "number" ? extracted.page_or_sheet_count : null,
    };
    if (targetSession.id === state.activeChatSessionId) {
      attachedDocs.push(docEntry);
    } else {
      targetSession._docs = [...(targetSession._docs || []), docEntry];
    }
  } catch (err) {
    const isScannedPdf = err?.data?.error?.code === "pdf_no_text_layer";
    showToast({
      message: isScannedPdf
        ? t(
            "chat.pdf_scanned_hint",
            "该 PDF 未检测到文本层（疑似扫描件），请截图或导出图片拖入对话使用视觉模型识图"
          )
        : err?.message || t("status.failed", "失败"),
      type: "error",
      durationMs: isScannedPdf ? 4600 : 3000,
    });
  } finally {
    pendingDocExtracts = pendingDocExtracts.filter((p) => p.id !== tempId);
    renderComposerAttachments();
    syncSendButtonForInput();
  }
}

function classifyIncomingFile(file) {
  const mime = String(file.type || "").toLowerCase();
  const name = String(file.name || "");
  if (mime.startsWith("image/") || IMAGE_EXT_RE.test(name)) return "image";
  if (
    mime.startsWith("audio/") ||
    AUDIO_EXT_RE.test(name) ||
    (/\.webm$/i.test(name) && !mime.startsWith("video/"))
  ) {
    return "audio";
  }
  return "document";
}

function handleIncomingChatFiles(fileList) {
  const files = Array.from(fileList || []);
  for (const file of files) {
    const kind = classifyIncomingFile(file);
    if (kind === "image") attachImageFile(file);
    else if (kind === "audio") void transcribeAudioFileToComposer(file);
    else void extractDocumentFile(file);
  }
}

/* --- Inline Mic Dictation (16kHz PCM16 -> WS /v1/audio/transcriptions/stream) --- */

function downsampleTo16kPcm16(float32Input, inputRate) {
  if (!float32Input?.length) return null;
  const targetRate = 16000;
  if (inputRate === targetRate) {
    const out = new Int16Array(float32Input.length);
    for (let i = 0; i < float32Input.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const outLen = Math.floor(float32Input.length / ratio);
  if (outLen <= 0) return null;
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32Input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    let acc = 0;
    for (let j = start; j < end; j++) acc += float32Input[j];
    const avg = Math.max(-1, Math.min(1, acc / (end - start)));
    out[i] = avg < 0 ? avg * 0x8000 : avg * 0x7fff;
  }
  return out;
}

function joinDictationSegments(base, extra) {
  const a = String(base || "");
  const b = String(extra || "").trim();
  if (!b) return a;
  if (!a) return b;
  const needsSpace = /[A-Za-z0-9]$/.test(a) && /^[A-Za-z0-9]/.test(b);
  return `${a}${needsSpace ? " " : ""}${b}`;
}

function syncMicButtonUi(recording) {
  const btn = $("btn-chat-mic");
  if (!btn) return;
  btn.classList.toggle("is-recording", Boolean(recording));
  btn.setAttribute("aria-pressed", recording ? "true" : "false");
  const tip = recording
    ? t("chat.mic_stop_dictate", "停止听写")
    : t("chat.mic_dictate", "语音听写");
  btn.title = tip;
  btn.setAttribute("aria-label", tip);
}

function stopActiveDictation({ gracefulEos = false } = {}) {
  const cur = activeDictation;
  if (!cur) return;
  activeDictation = null;
  syncMicButtonUi(false);

  try {
    cur.processor?.disconnect();
    cur.source?.disconnect();
  } catch {
    // noop
  }
  for (const track of cur.stream?.getTracks() || []) {
    try {
      track.stop();
    } catch {
      // noop
    }
  }
  if (cur.audioCtx && cur.audioCtx.state !== "closed") {
    cur.audioCtx.close().catch(() => {});
  }
  if (cur.ws) {
    const ws = cur.ws;
    if (gracefulEos && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "eos" }));
      } catch {
        // noop
      }
      setTimeout(() => {
        try {
          ws.close();
        } catch {
          // noop
        }
      }, 450);
    } else {
      try {
        ws.close();
      } catch {
        // noop
      }
    }
  }
}

async function toggleChatMicDictation() {
  if (activeDictation) {
    stopActiveDictation({ gracefulEos: true });
    return;
  }
  const micBtn = $("btn-chat-mic");
  if (micBtn?.disabled) return;

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!navigator.mediaDevices?.getUserMedia || !AudioCtx) {
    if (micBtn) {
      micBtn.disabled = true;
      micBtn.classList.add("is-denied");
      micBtn.title = t("chat.mic_denied_tip", "麦克风权限被拒绝或当前环境不支持");
    }
    showToast({
      message: t("chat.mic_denied_tip", "麦克风权限被拒绝或当前环境不支持"),
      type: "error",
    });
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch {
    if (micBtn) {
      micBtn.disabled = true;
      micBtn.classList.add("is-denied");
      micBtn.title = t("chat.mic_denied_tip", "麦克风权限被拒绝或当前环境不支持");
    }
    showToast({
      message: t("chat.mic_denied_tip", "麦克风权限被拒绝或当前环境不支持"),
      type: "error",
    });
    return;
  }

  let audioCtx;
  try {
    audioCtx = new AudioCtx({ sampleRate: 16000 });
  } catch {
    audioCtx = new AudioCtx();
  }
  if (audioCtx.state === "suspended") {
    await audioCtx.resume().catch(() => {});
  }

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const lang = state.locale === "en-US" ? "en" : "zh";
  const wsUrl = `${proto}//${window.location.host}/v1/audio/transcriptions/stream?sample_rate=16000&language=${lang}&auto_eos=true`;
  const ws = new WebSocket(wsUrl);
  ws.binaryType = "arraybuffer";

  const input = $("chat-input");
  const sessionCtx = {
    ws,
    stream,
    audioCtx,
    source: null,
    processor: null,
    committedText: input?.value || "",
  };
  activeDictation = sessionCtx;
  syncMicButtonUi(true);

  const source = audioCtx.createMediaStreamSource(stream);
  const processor = audioCtx.createScriptProcessor(2048, 1, 1);
  sessionCtx.source = source;
  sessionCtx.processor = processor;

  processor.onaudioprocess = (ev) => {
    if (activeDictation !== sessionCtx || ws.readyState !== WebSocket.OPEN) return;
    const chan = ev.inputBuffer.getChannelData(0);
    const pcm16 = downsampleTo16kPcm16(chan, audioCtx.sampleRate);
    if (pcm16 && pcm16.byteLength > 0) {
      ws.send(pcm16.buffer);
    }
  };
  source.connect(processor);
  processor.connect(audioCtx.destination);

  ws.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch {
      return;
    }
    const ta = $("chat-input");
    if (!ta) return;
    if (msg.type === "partial") {
      ta.value = joinDictationSegments(sessionCtx.committedText, msg.text || "");
      autoResizeChatInput();
      syncSendButtonForInput();
    } else if (msg.type === "final") {
      sessionCtx.committedText = joinDictationSegments(sessionCtx.committedText, msg.text || "");
      ta.value = sessionCtx.committedText;
      autoResizeChatInput();
      syncSendButtonForInput();
    } else if (msg.type === "error" && msg.message) {
      showToast({ message: msg.message, type: "error" });
      if (activeDictation === sessionCtx) stopActiveDictation();
    }
  };

  ws.onerror = () => {
    if (activeDictation === sessionCtx) stopActiveDictation();
  };
  ws.onclose = () => {
    if (activeDictation === sessionCtx) stopActiveDictation();
  };
}

/* --- Single Shared Assistant Read-Aloud Player (POST /v1/audio/speech) --- */

function stopActiveTts() {
  const cur = activeTts;
  if (!cur) return;
  activeTts = null;
  cur.abortCtrl?.abort();
  if (cur.audio) {
    try {
      cur.audio.pause();
      cur.audio.removeAttribute("src");
    } catch {
      // noop
    }
  }
  if (cur.objectUrl) {
    URL.revokeObjectURL(cur.objectUrl);
  }
  if (cur.audioCtx && cur.audioCtx.state !== "closed") {
    cur.audioCtx.close().catch(() => {});
  }
  if (cur.btn) {
    cur.btn.classList.remove("is-speaking");
    cur.btn.textContent = t("chat.speak_msg", "朗读");
  }
}

function parseWavHeader(bytes) {
  if (bytes.length < 44) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riff =
    String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) === "RIFF" &&
    String.fromCharCode(bytes[8], bytes[9], bytes[10], bytes[11]) === "WAVE";
  if (!riff) return null;
  let offset = 12;
  let audioFormat = 1;
  let channels = 1;
  let sampleRate = 24000;
  let bitsPerSample = 16;

  while (offset + 8 <= bytes.length) {
    const id = String.fromCharCode(
      bytes[offset],
      bytes[offset + 1],
      bytes[offset + 2],
      bytes[offset + 3]
    );
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt " && offset + 24 <= bytes.length) {
      audioFormat = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      return {
        dataOffset: offset + 8,
        audioFormat,
        channels: Math.max(1, channels),
        sampleRate: Math.max(8000, sampleRate),
        bitsPerSample,
      };
    }
    offset += 8 + size + (size % 2);
  }
  return null;
}

function extractSpeechTextFromTurn(rawText) {
  let clean = String(rawText || "")
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[#>*_`~]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!clean) clean = String(rawText || "").replace(/\s+/g, " ").trim();
  return clean.slice(0, 3600);
}

async function toggleSpeakAssistantTurn(btn) {
  if (activeTts?.btn === btn) {
    stopActiveTts();
    return;
  }
  const card = btn.closest(".msg");
  const raw = card?.dataset.rawText || card?.querySelector(".msg-body")?.textContent || "";
  const speechInput = extractSpeechTextFromTurn(raw);
  if (!speechInput) return;

  stopActiveTts();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  // Create and resume AudioContext synchronously inside user click gesture for Safari/WKWebView
  let prewarmedAudioCtx = null;
  if (AudioCtx) {
    try {
      prewarmedAudioCtx = new AudioCtx();
      if (prewarmedAudioCtx.state === "suspended") {
        void prewarmedAudioCtx.resume().catch(() => {});
      }
    } catch {
      prewarmedAudioCtx = null;
    }
  }

  const abortCtrl = new AbortController();
  const ctxState = {
    btn,
    abortCtrl,
    audio: null,
    objectUrl: null,
    audioCtx: prewarmedAudioCtx,
  };
  activeTts = ctxState;
  btn.classList.add("is-speaking");
  btn.textContent = t("chat.stop_speak", "停止朗读");

  const defaultVoice = state.voices?.[0]?.id || "Vivian";
  const lang = state.locale === "en-US" ? "english" : "chinese";

  try {
    const resp = await fetch("/v1/audio/speech", {
      method: "POST",
      credentials: "same-origin",
      signal: abortCtrl.signal,
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        input: speechInput,
        voice: defaultVoice,
        language: lang,
        response_format: "wav",
        stream: true,
      }),
    });
    if (!resp.ok) throw await responseError(resp);

    if (resp.body && prewarmedAudioCtx) {
      const reader = resp.body.getReader();
      let headerBuf = new Uint8Array(0);
      let wavSpec = null;
      let leftover = new Uint8Array(0);
      let allChunks = [];
      let audioCtx = null;
      let nextPlayTime = 0;
      let lastSource = null;

      const concatBytes = (a, b) => {
        if (!a.length) return b;
        if (!b.length) return a;
        const c = new Uint8Array(a.length + b.length);
        c.set(a, 0);
        c.set(b, a.length);
        return c;
      };

      const schedulePcmSlice = (pcmBytes) => {
        const bytesPerSample = wavSpec.bitsPerSample / 8;
        const frameStride = bytesPerSample * wavSpec.channels;
        const frames = Math.floor(pcmBytes.length / frameStride);
        if (frames <= 0) return pcmBytes;
        const usedLen = frames * frameStride;
        const audioBuffer = audioCtx.createBuffer(wavSpec.channels, frames, wavSpec.sampleRate);
        const dv = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, usedLen);
        for (let ch = 0; ch < wavSpec.channels; ch++) {
          const out = audioBuffer.getChannelData(ch);
          for (let f = 0; f < frames; f++) {
            const off = f * frameStride + ch * bytesPerSample;
            out[f] =
              wavSpec.audioFormat === 3 && wavSpec.bitsPerSample === 32
                ? dv.getFloat32(off, true)
                : dv.getInt16(off, true) / 32768;
          }
        }
        const srcNode = audioCtx.createBufferSource();
        srcNode.buffer = audioBuffer;
        srcNode.connect(audioCtx.destination);
        const startAt = Math.max(audioCtx.currentTime + 0.02, nextPlayTime);
        srcNode.start(startAt);
        nextPlayTime = startAt + audioBuffer.duration;
        lastSource = srcNode;
        return pcmBytes.subarray(usedLen);
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (activeTts !== ctxState) return;

        if (!wavSpec) {
          headerBuf = concatBytes(headerBuf, value);
          allChunks.push(value);
          if (headerBuf.length >= 44) {
            const parsed = parseWavHeader(headerBuf);
            if (
              parsed &&
              ((parsed.audioFormat === 1 && parsed.bitsPerSample === 16) ||
                (parsed.audioFormat === 3 && parsed.bitsPerSample === 32))
            ) {
              wavSpec = parsed;
              allChunks = [];
              audioCtx = prewarmedAudioCtx;
              if (audioCtx.state === "suspended") await audioCtx.resume().catch(() => {});
              nextPlayTime = audioCtx.currentTime + 0.02;
              leftover = schedulePcmSlice(headerBuf.subarray(parsed.dataOffset));
              headerBuf = new Uint8Array(0);
            } else if (headerBuf.length > 512) {
              // Non-PCM audio format: collect chunks and fall back to <audio>
              wavSpec = { fallbackBlob: true };
            }
          }
        } else if (wavSpec.fallbackBlob) {
          allChunks.push(value);
        } else {
          leftover = schedulePcmSlice(concatBytes(leftover, value));
        }
      }

      if (activeTts !== ctxState) return;
      if (wavSpec && !wavSpec.fallbackBlob && audioCtx) {
        const remainingMs = Math.max(0, (nextPlayTime - audioCtx.currentTime) * 1000);
        if (!lastSource || remainingMs <= 15) {
          stopActiveTts();
        } else {
          lastSource.onended = () => {
            if (activeTts === ctxState) stopActiveTts();
          };
          setTimeout(() => {
            if (activeTts === ctxState) stopActiveTts();
          }, remainingMs + 120);
        }
        return;
      }

      const blob = new Blob(allChunks.length ? allChunks : [headerBuf], {
        type: resp.headers.get("content-type") || "audio/wav",
      });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      ctxState.objectUrl = url;
      ctxState.audio = audio;
      audio.onended = () => {
        if (activeTts === ctxState) stopActiveTts();
      };
      audio.onerror = () => {
        if (activeTts === ctxState) stopActiveTts();
      };
      await audio.play();
      return;
    }

    const blob = await resp.blob();
    if (activeTts !== ctxState) return;
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    ctxState.objectUrl = url;
    ctxState.audio = audio;
    audio.onended = () => {
      if (activeTts === ctxState) stopActiveTts();
    };
    await audio.play();
  } catch (err) {
    if (err?.name !== "AbortError") {
      showToast({ message: err?.message || t("status.failed", "失败"), type: "error" });
    }
    if (activeTts === ctxState) stopActiveTts();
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
    if (card.box.isConnected && !autoScrollLocked) {
      scheduleStreamAutoScroll(isFinal === true);
    }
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

  if (aborted && !content) {
    const failure = { error: true, errorMessage: t("chat.stopped") };
    renderCardErrorBanner(card, failure, { retryAction, compareSide });
    return { content, reasoning, metrics: card.metricsEl.textContent, ...failure, partial: false };
  }
  const complete = !aborted && (sawDone || Boolean(finishReason));
  return {
    content,
    reasoning,
    metrics: card.metricsEl.textContent,
    error: false,
    errorMessage: "",
    partial: false,
    complete,
  };
}

function replacementFailure(result, signal) {
  if (signal.aborted) return { error: true, errorMessage: t("chat.stopped") };
  if (result.error) return result;
  if (!result.complete || !result.content?.trim()) {
    return { error: true, errorMessage: t("chat.stream_interrupted") };
  }
  return null;
}

function isMediaSlashInput(rawVal) {
  return /^\/(?:image|music)(?:\s|$)/i.test(String(rawVal || "").trim());
}

function syncSendButtonForInput() {
  if (hasActiveStream()) return;
  const sendBtn = $("btn-chat-send");
  if (!sendBtn) return;
  const busy = sessionBusy(getActiveSession()) || pendingDocExtracts.length > 0;
  const val = $("chat-input")?.value || "";
  const ready = validateChatPreflight().ok || isMediaSlashInput(val);
  sendBtn.disabled = busy || !ready;
}

function setStreamingUi(isStreaming, modelReady = validateChatPreflight().ok) {
  const sendBtn = $("btn-chat-send");
  const stopBtn = $("btn-chat-stop");
  if (sendBtn) {
    sendBtn.classList.toggle("hidden", isStreaming);
    const allowMediaSlash = isMediaSlashInput($("chat-input")?.value || "");
    sendBtn.disabled =
      isStreaming ||
      sessionBusy(getActiveSession()) ||
      pendingDocExtracts.length > 0 ||
      (!modelReady && !allowMediaSlash);
  }
  stopBtn?.classList.toggle("hidden", !isStreaming);
}

export function stopActiveStreams() {
  const session = getActiveSession();
  const pending = session.turns.at(-1);
  if (hasActiveStream() && pending?.role === "user" && !pending.failedDraft) {
    pending.failedDraft = [[session.model_id, { error: true, errorMessage: t("chat.stopped") }]];
    if (!$("chat-input")?.value && !state.attachedImageDataUrl && !attachedDocs.length) {
      if ($("chat-input")) $("chat-input").value = pending.text;
      if (pending.fullImage) setAttachedImage(pending.fullImage);
      if (pending.attachments?.length) {
        attachedDocs = pending.attachments.map((a, idx) => ({ id: `restored_${idx}`, ...a }));
        renderComposerAttachments();
      }
    }
  }
  for (const ctrl of activeControllers) ctrl.abort();
  activeControllers = [];
  setStreamingUi(false);
}

function buildRequestMessages(priorTurns, userText, imageUrl, attachments = null) {
  const messages = [];
  const sys = $("chat-system")?.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of buildHistoryMessagesFromTurns(priorTurns)) messages.push(h);
  const fullText = composeTurnTextForLlm(userText, attachments);
  messages.push({
    role: "user",
    content: imageUrl
      ? [
          { type: "text", text: fullText || "Describe this image." },
          { type: "image_url", image_url: { url: imageUrl } },
        ]
      : fullText,
  });
  return messages;
}

async function runChatTurn(text, imageDataUrl, retryUserIndex = null, explicitDocs = null) {
  const skipAppendUser = retryUserIndex !== null;
  const docsForTurn = skipAppendUser
    ? getActiveSession().turns[retryUserIndex]?.attachments || null
    : explicitDocs ?? (attachedDocs.length > 0 ? attachedDocs.slice() : null);

  const preflight = validateChatPreflight();
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return false;
  }
  const { modelA, modelB, isCompare } = preflight;

  const session = getActiveSession();
  const feed = $("chat-feed");
  setEmptyLayoutState(false);

  const ctrlA = new AbortController();
  activeControllers = [ctrlA];
  setStreamingUi(true);
  const thumb = !skipAppendUser && imageDataUrl ? await createLightThumbnail(imageDataUrl) : null;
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
    if (input && input.value.trim() === text && state.attachedImageDataUrl === imageDataUrl) {
      input.value = "";
      autoResizeChatInput();
      clearAllComposerAttachments();
    }
    feed.querySelectorAll('[data-chat-regen], [data-chat-retry="regen"]').forEach((b) => b.remove());

    const userTurn = {
      role: "user",
      text,
      thumb,
      fullImage: imageDataUrl || null,
      ...(docsForTurn?.length ? { attachments: docsForTurn } : {}),
    };
    const userIdx = session.turns.length;
    session.turns.push(userTurn);
    feed.appendChild(createUserMessageElement(userTurn, userIdx));

    if (!session.title) {
      const fallbackTitle =
        docsForTurn?.[0]?.filename || t("chat.attached_image_tag", "[已附图片]");
      session.title = (text || fallbackTitle).replace(/\s+/g, " ").trim().slice(0, 36);
    }
    session.model_id = modelA;
    session.compare_model_id = isCompare ? modelB : "";
    syncTopbarTitle();
  }

  const turnIdx = skipAppendUser ? retryUserIndex + 1 : session.turns.length;
  const replacing = turnIdx < session.turns.length;
  const messages = buildRequestMessages(
    session.turns.slice(0, turnIdx - 1),
    text,
    imageDataUrl,
    docsForTurn
  );

  scrollFeedToBottom(true);

  let answer;
  try {
    if (isCompare) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(modelA, {
        turnIndex: turnIdx,
        showRegenerate: true,
        streaming: true,
      });
      const cardB = createAssistantMessageCard(modelB, {
        turnIndex: turnIdx,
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

      if (activeControllers[0] !== ctrlA) return false;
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

      if (replacing) {
        const failureA = replacementFailure(valA, ctrlA.signal);
        const failure = failureA || replacementFailure(valB, ctrlB.signal);
        if (failure) {
          wrap.remove();
          const failed = createAssistantMessageCard(failureA ? modelA : modelB, {
            showRegenerate: false,
          });
          populateAssistantCard(failed, failure);
          feed.appendChild(failed.box);
          return false;
        }
      }
      const bothEmptyFailed = Boolean(valA.error && !valA.content && valB.error && !valB.content);
      if (bothEmptyFailed) {
        session.turns.at(-1).failedDraft = [
          [modelA, valA],
          [modelB, valB],
        ];
        cardA.box.dataset.turnIndex = "-1";
        cardB.box.dataset.turnIndex = "-1";
        renderCardErrorBanner(cardA, valA, { retryAction: "regen" });
        renderCardErrorBanner(cardB, valB, { retryAction: "regen" });
      } else {
        const compare = {
          modelA,
          valA: normalizeCompareSide(valA),
          modelB,
          valB: normalizeCompareSide(valB),
          picked: null,
        };
        const primaryVal =
          !valA.error && valA.content ? valA : !valB.error && valB.content ? valB : valA;
        const primaryModel = primaryVal === valB ? modelB : modelA;
        answer = {
          role: "assistant",
          text: primaryVal.content || valA.content || valB.content || "",
          reasoning: primaryVal.reasoning || "",
          model: primaryModel,
          metrics: primaryVal.metrics || "",
          ...(valA.error && valB.error
            ? { error: true, errorMessage: valA.errorMessage || valB.errorMessage || "" }
            : {}),
          compare,
        };
        if (!replacing) attachComparePickButtons(session, answer, cardA, cardB);
      }
    } else {
      const card = createAssistantMessageCard(modelA, { turnIndex: turnIdx, streaming: true });
      feed.appendChild(card.box);
      scrollFeedToBottom(true);

      const res = await streamCompletion(modelA, messages, card, ctrlA.signal, {
        retryAction: "regen",
      });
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

    if (replacing) {
      const saved = await saveSession(session, null, [...session.turns.slice(0, turnIdx), answer]);
      if (activeControllers[0] === ctrlA) renderActiveSessionFeed();
      hooks.markOverviewDirty();
      return saved;
    }
    if (answer) session.turns.push(answer);
    const input = $("chat-input");
    if (session.turns.at(-1)?.failedDraft) {
      if (input && !input.value && !state.attachedImageDataUrl && !attachedDocs.length) {
        input.value = text;
        autoResizeChatInput();
        if (imageDataUrl) setAttachedImage(imageDataUrl);
        if (docsForTurn?.length) {
          attachedDocs = docsForTurn.slice();
          renderComposerAttachments();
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
  const userTurn = session.turns[turnIndex - 1];
  if (!turn?.compare || userTurn?.role !== "user") {
    await regenerateLastTurn();
    return;
  }
  const targetModel = side === "B" ? turn.compare.modelB : turn.compare.modelA;
  const preflight = validateChatPreflight({ modelA: targetModel, modelB: "" });
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const card = readCardElements(cardBox);
  card.box.classList.add("is-streaming");
  clearCardErrorBanner(card);
  card.bodyEl.innerHTML = "";
  card.metricsEl.textContent = "...";
  card.thinkingDetails.classList.add("hidden");
  card.thinkingBody.textContent = "";
  card.box.dataset.rawText = "";

  const messages = buildRequestMessages(
    session.turns.slice(0, turnIndex - 1),
    userTurn.text,
    userTurn.fullImage || userTurn.thumb || null,
    userTurn.attachments || null
  );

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
    const nextVal = normalizeCompareSide(res);
    if (side === "B") turn.compare.valB = nextVal;
    else turn.compare.valA = nextVal;

    const { valA, valB, picked } = turn.compare;
    if (picked === side || (!picked && (!turn.text || turn.error))) {
      const chosen =
        picked === "B"
          ? valB
          : picked === "A"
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
  if (sessionBusy(getActiveSession()) || pendingDocExtracts.length > 0) return;
  stopActiveDictation({ gracefulEos: false });
  closeAllChatPopovers();

  const input = $("chat-input");
  const text = input?.value?.trim() || "";

  // Check inline media slash commands (`/image <prompt>` or `/music <prompt>`) before LLM preflight
  const mediaMatch = text.match(/^\/(image|music)(?:\s+([\s\S]*))?$/i);
  if (mediaMatch) {
    const mod = mediaMatch[1].toLowerCase();
    const mediaPrompt = (mediaMatch[2] || "").trim();
    if (!mediaPrompt) {
      showToast({
        message: t("chat.media_prompt_required", "请输入生成描述词，例如 /image 暖阳下的书房"),
        type: "info",
      });
      return;
    }
    if (input) {
      input.value = "";
      autoResizeChatInput();
    }
    await dispatchInlineMediaInChat(mod, mediaPrompt, { recordUserTurn: true });
    return;
  }

  const imgData = state.attachedImageDataUrl;
  const docsSnapshot = attachedDocs.slice();
  const preflight = validateChatPreflight({
    requireInput: true,
    text,
    imageDataUrl: imgData,
    docs: docsSnapshot,
  });
  if (!preflight.ok) {
    handlePreflightFailure(preflight);
    return;
  }

  const session = getActiveSession();
  if (session.turns.at(-1)?.failedDraft) {
    session.turns.pop();
    renderActiveSessionFeed();
  }
  await runChatTurn(text, imgData, null, docsSnapshot);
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
    if (
      $("chat-input")?.value === lastUser.text &&
      state.attachedImageDataUrl === lastUser.fullImage
    ) {
      if ($("chat-input")) $("chat-input").value = "";
      clearAllComposerAttachments();
    }
  }
  renderActiveSessionFeed();
  await runChatTurn(lastUser.text, lastUser.fullImage || lastUser.thumb || null, lastUserIdx);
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
  hooks.openChatSession = openOrActivateChatSession;
  draftSession = createDraftSession();
  state.activeChatSessionId = draftSession.id;
  applyChatRailState();
  syncChatModelReadiness();
  syncOptsOverrideIndicator();
  renderSessionList();
  renderActiveSessionFeed();

  hydrateSessionsFromServer(true);
  $("btn-chat-import")?.addEventListener("click", importLocalSessions);

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", () => {
    for (const controller of activeControllers) controller.abort();
  });
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });
  $("btn-chat-configure-models")?.addEventListener("click", openModelCatalogFromChat);

  // Attachment chip removals
  $("chat-image-preview")?.addEventListener("click", (e) => {
    if (e.target.closest("[data-rm-attached-img]")) {
      clearAttachedImage();
      syncSendButtonForInput();
      return;
    }
    const rmDoc = e.target.closest("[data-rm-attached-doc]");
    if (rmDoc) {
      const id = rmDoc.dataset.rmAttachedDoc;
      attachedDocs = attachedDocs.filter((d) => d.id !== id);
      renderComposerAttachments();
      syncSendButtonForInput();
    }
  });

  // Inline Mic Dictation & Slash menu button
  $("btn-chat-mic")?.addEventListener("click", () => {
    void toggleChatMicDictation();
  });
  $("btn-chat-slash")?.addEventListener("click", (e) => {
    e.stopPropagation();
    const pop = $("chat-slash-popover");
    const wasOpen = pop && !pop.classList.contains("hidden");
    closeAllChatPopovers();
    if (!wasOpen) {
      slashActiveIdx = 0;
      renderSlashPopover("");
      $("chat-input")?.focus();
    }
  });
  $("chat-slash-popover")?.addEventListener("click", (e) => {
    const item = e.target.closest("button[data-slash-idx]");
    if (!item) return;
    applySlashCommandSelection(Number(item.dataset.slashIdx));
  });

  // Sandboxed Artifacts Drawer controls + postMessage ready handshake
  window.addEventListener("message", (ev) => {
    const frame = $("chat-artifact-frame");
    if (!frame || ev.source !== frame.contentWindow) return;
    if (ev.data?.type === "mira-artifact-ready") {
      deliverArtifactToSandboxFrame(ev.data.nonce ?? null);
    }
  });
  $("btn-artifact-close")?.addEventListener("click", closeArtifactPreview);
  $("btn-artifact-copy")?.addEventListener("click", async () => {
    if (!currentArtifact) return;
    try {
      await navigator.clipboard.writeText(currentArtifact.rawCode);
      showToast({ message: t("chat.copied", "已复制"), type: "ok", durationMs: 1600 });
    } catch {
      showToast({ message: t("toast.copy_failed", "复制失败"), type: "error" });
    }
  });
  $("btn-artifact-download")?.addEventListener("click", () => {
    if (!currentArtifact) return;
    const blob = new Blob([currentArtifact.downloadPayload], { type: currentArtifact.mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mira-artifact-${Date.now().toString(36)}.${currentArtifact.ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast({
      message: t("chat.artifact_downloaded", "已下载预览文件"),
      type: "ok",
      durationMs: 1800,
    });
  });

  // Sidebar & topbar controls
  $("btn-chat-new-session")?.addEventListener("click", startNewChatSession);
  $("btn-chat-rail-toggle")?.addEventListener("click", toggleChatRail);
  $("btn-chat-rail-close")?.addEventListener("click", toggleChatRail);
  $("chat-rail-backdrop")?.addEventListener("click", closeMobileChatRail);
  window.addEventListener("resize", applyChatRailState);

  $("chat-session-search")?.addEventListener("input", (e) => {
    searchQuery = e.target.value || "";
    renderSessionList();
    scheduleSidebarFullTextSearch(searchQuery);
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

  $("chat-reasoning-popover")?.addEventListener("click", (e) => {
    const pick = e.target.closest("button[data-pick-reasoning]");
    if (!pick) return;
    state.chatReasoning = pick.dataset.pickReasoning;
    closeAllChatPopovers();
    syncChatReasoningOptions();
  });

  for (const id of ["chat-temp", "chat-max-tokens", "chat-system"]) {
    $(id)?.addEventListener("input", syncOptsOverrideIndicator);
  }
  $("btn-chat-opts-reset")?.addEventListener("click", () => {
    if ($("chat-temp")) $("chat-temp").value = "0.7";
    if ($("chat-max-tokens")) $("chat-max-tokens").value = "";
    if ($("chat-system")) $("chat-system").value = "";
    syncOptsOverrideIndicator();
  });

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
      title: t("action.clear"),
      confirmLabel: t("action.clear"),
    });
    if (!confirmed || getActiveSession() !== session || sessionBusy(session)) return;
    if (session._draft) {
      session.turns = [];
      session.preview = "";
      session._saveError = null;
    } else if (!(await saveSession(session, null, []))) {
      return;
    }
    if (getActiveSession() === session) renderActiveSessionFeed();
  });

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

  // Welcome starter chips (including quick inline Image & Music generation)
  $("chat-starter-row")?.addEventListener("click", (e) => {
    const chip = e.target.closest("button[data-starter]");
    if (!chip) return;
    const key = chip.dataset.starter;
    const input = $("chat-input");
    if (!input) return;

    if (key === "image" || key === "music") {
      const existing = input.value.trim();
      if (existing && !existing.startsWith("/")) {
        input.value = "";
        autoResizeChatInput();
        void dispatchInlineMediaInChat(key, existing, { recordUserTurn: true });
        return;
      }
      input.value = `/${key} `;
      autoResizeChatInput();
      syncSendButtonForInput();
      input.focus();
      return;
    }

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
    const prompt = promptMap[key] || "";
    input.setRangeText(prompt, input.selectionStart, input.selectionEnd, "end");
    autoResizeChatInput();
    input.focus();
    if (key === "vision") {
      $("chat-image-file")?.click();
    }
  });

  document.addEventListener("click", (e) => {
    if (
      !e.target.closest(
        ".chat-popover, .chat-popover-anchor, .chat-menu-anchor, #btn-chat-slash"
      )
    ) {
      closeAllChatPopovers();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeAllChatPopovers({ blurTrigger: true });
      closeMobileChatRail();
    } else if (
      (e.metaKey || e.ctrlKey) &&
      e.key.toLowerCase() === "b" &&
      state.activeView === "chat"
    ) {
      e.preventDefault();
      toggleChatRail();
    }
  });

  // Return-from-Model-Center focus & lazy refresh; re-theme Mermaid artifact on theme switch
  const chatViewEl = $("view-chat");
  if (chatViewEl && typeof MutationObserver !== "undefined") {
    const viewObserver = new MutationObserver(() => {
      if (!chatViewEl.classList.contains("active")) {
        closeAllChatPopovers();
        stopActiveDictation();
        stopActiveTts();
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

    const themeObserver = new MutationObserver(() => {
      if (currentArtifact?.kind === "mermaid") {
        openArtifactPreview("mermaid", currentArtifact.rawCode);
      }
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
  }

  // Textarea keyboard, `/` slash autocomplete & auto-resize
  const chatInput = $("chat-input");
  chatInput?.addEventListener("input", () => {
    autoResizeChatInput();
    syncSlashPopoverFromInput();
    syncSendButtonForInput();
  });
  chatInput?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    const slashPop = $("chat-slash-popover");
    const slashOpen = slashPop && !slashPop.classList.contains("hidden") && slashFiltered.length > 0;
    if (slashOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        slashActiveIdx = (slashActiveIdx + 1) % slashFiltered.length;
        renderSlashPopover(($("chat-input")?.value || "").trim());
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        slashActiveIdx = (slashActiveIdx - 1 + slashFiltered.length) % slashFiltered.length;
        renderSlashPopover(($("chat-input")?.value || "").trim());
        return;
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        e.preventDefault();
        applySlashCommandSelection(slashActiveIdx);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        closeSlashPopover();
        return;
      }
    }

    if ($("btn-chat-send")?.disabled) return;
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("chat-form")?.requestSubmit();
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form")?.requestSubmit();
    }
  });

  // Clipboard ⌘V universal file/image paste into Chat
  chatInput?.addEventListener("paste", (e) => {
    const files = Array.from(e.clipboardData?.files || []);
    if (files.length > 0) {
      e.preventDefault();
      handleIncomingChatFiles(files);
      return;
    }
    const items = Array.from(e.clipboardData?.items || []);
    const fileItem = items.find((it) => it.kind === "file");
    if (!fileItem) return;
    const file = fileItem.getAsFile();
    if (!file) return;
    e.preventDefault();
    handleIncomingChatFiles([file]);
  });

  // Universal file picker
  $("chat-image-file")?.addEventListener("change", (e) => {
    const files = e.target.files;
    if (!files?.length) return;
    handleIncomingChatFiles(files);
    e.target.value = "";
  });

  // Universal Drag-and-Drop onto Chat view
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
    chatView.addEventListener("drop", (e) => {
      composer?.classList.remove("is-dragover");
      const files = Array.from(e.dataTransfer?.files || []);
      if (!files.length) return;
      e.preventDefault();
      handleIncomingChatFiles(files);
    });
  }

  // Delegated Chat Feed actions: Copy/Preview code, Speak, Edit & Branch, Inline Media, Regenerate
  $("chat-feed")?.addEventListener("click", async (e) => {
    const codePreview = e.target.closest("button[data-preview-artifact]");
    if (codePreview) {
      const kind = codePreview.dataset.previewArtifact;
      const rawCode =
        codePreview.closest(".md-code-block, .md-code-wrap")?.querySelector("code")?.textContent ||
        "";
      openArtifactPreview(kind, rawCode);
      return;
    }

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

    const editBranchBtn = e.target.closest("button[data-user-edit-branch]");
    if (editBranchBtn) {
      const msgEl = editBranchBtn.closest(".msg.user");
      const idx = Number(msgEl?.dataset.turnIndex ?? -1);
      if (idx >= 0) beginEditAndBranch(idx, msgEl);
      return;
    }

    const branchStepBtn = e.target.closest("button[data-user-branch-step]");
    if (branchStepBtn && !branchStepBtn.disabled) {
      const msgEl = branchStepBtn.closest(".msg.user");
      const idx = Number(msgEl?.dataset.turnIndex ?? -1);
      const delta = Number(branchStepBtn.dataset.userBranchStep || 0);
      if (idx >= 0 && delta) await switchUserTurnBranch(idx, delta);
      return;
    }

    const speakBtn = e.target.closest("button[data-chat-speak]");
    if (speakBtn) {
      await toggleSpeakAssistantTurn(speakBtn);
      return;
    }

    const cancelJobBtn = e.target.closest("button[data-cancel-inline-job]");
    if (cancelJobBtn) {
      const jobId = cancelJobBtn.dataset.cancelInlineJob;
      if (jobId) {
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
          showToast({
            message: t("toast.job_cancelling", { id: jobId }, `已发送取消请求: ${jobId}`),
            type: "info",
          });
        } catch (err) {
          showToast({ message: err?.message || t("status.failed", "失败"), type: "error" });
        }
      }
      return;
    }

    const studioDeepBtn = e.target.closest("button[data-open-studio-deep]");
    if (studioDeepBtn) {
      const target = studioDeepBtn.dataset.openStudioDeep || "image";
      const prompt = studioDeepBtn.dataset.studioPrompt || "";
      const promptId =
        target === "image" ? "img-prompt" : target === "video" ? "vid-prompt" : "music-prompt";
      const promptEl = $(promptId);
      if (promptEl && prompt) promptEl.value = prompt;
      hooks.switchView(target);
      requestAnimationFrame(() => promptEl?.focus());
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
        showToast({
          message: t("chat.handoff_empty", "该回复没有可发送的提示词内容"),
          type: "info",
        });
        return;
      }
      // For Image & Music, generate directly inline inside the chat thread without ejecting user!
      if (target === "image" || target === "music") {
        await dispatchInlineMediaInChat(target, cleanPrompt, { recordUserTurn: false });
        return;
      }
      const promptEl = $("vid-prompt");
      if (promptEl) promptEl.value = cleanPrompt;
      hooks.switchView("video");
      requestAnimationFrame(() => promptEl?.focus());
      const targetName = t("nav.video", "生视频");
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
      await regenerateLastTurn();
    }
  });
}
