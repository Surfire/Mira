import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { authHeaders } from "./api.js";
import { renderMarkdown } from "./markdown.js";
import { showToast } from "./modal.js";

const SESSIONS_KEY = "mira.chatSessions.v2";
const MAX_SESSIONS = 16;
const MAX_PERSISTED_MSGS = 60;
const MAX_CONTEXT_MESSAGES = 48;
const MAX_HISTORY_IMAGES = 2;

let activeControllers = [];
let autoScrollLocked = false;

export function hasActiveStream() {
  return activeControllers.length > 0;
}

function makeSessionId() {
  return `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

async function createLightThumbnail(dataUrl, maxDim = 240) {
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
        resolve(canvas.toDataURL("image/jpeg", 0.65));
      } catch {
        resolve(null);
      }
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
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
  try {
    const compact = state.chatSessions.slice(0, MAX_SESSIONS).map((s) => ({
      id: s.id,
      title: s.title,
      updatedAt: s.updatedAt,
      turns: (s.turns || []).slice(-MAX_PERSISTED_MSGS).map((turn) => ({
        role: turn.role,
        text: String(turn.text || "").slice(0, 60000),
        thumb: turn.thumb ? String(turn.thumb).slice(0, 28000) : null,
        model: turn.model || null,
        metrics: turn.metrics || null,
        reasoning: turn.reasoning ? String(turn.reasoning).slice(0, 16000) : null,
      })),
    }));
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(compact));
  } catch {
    // Storage quota full — trim older sessions
    try {
      const trimmed = state.chatSessions.slice(0, 6).map((s) => ({
        id: s.id,
        title: s.title,
        updatedAt: s.updatedAt,
        turns: (s.turns || []).slice(-16).map((turn) => ({
          role: turn.role,
          text: String(turn.text || "").slice(0, 20000),
          thumb: null,
          model: turn.model || null,
          metrics: turn.metrics || null,
        })),
      }));
      localStorage.setItem(SESSIONS_KEY, JSON.stringify(trimmed));
    } catch {
      // noop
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

function rebuildChatHistoryFromSession(session) {
  // Keep text history clean; cap embedded images to last MAX_HISTORY_IMAGES turns to prevent memory bloat
  const turns = session.turns || [];
  let imgCount = 0;
  const result = [];
  for (let i = turns.length - 1; i >= 0; i--) {
    const turn = turns[i];
    if (turn.role === "user") {
      if (turn.fullImage && imgCount < MAX_HISTORY_IMAGES) {
        imgCount += 1;
        result.unshift({
          role: "user",
          content: [
            { type: "text", text: turn.text || "Describe this image." },
            { type: "image_url", image_url: { url: turn.fullImage } },
          ],
        });
      } else {
        result.unshift({ role: "user", content: turn.text || "[image]" });
      }
    } else if (turn.role === "assistant" && turn.text) {
      // NEVER mix reasoning into chatHistory!
      result.unshift({ role: "assistant", content: turn.text });
    }
  }
  state.chatHistory = result.slice(-MAX_CONTEXT_MESSAGES);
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
  feed.innerHTML = `<div class="empty-canvas">
    <div class="empty-title" data-i18n="chat.empty_title">${escapeHtml(t("chat.empty_title", "本地 Splash 200+ tok/s 极速直连"))}</div>
    <div class="empty-sub" data-i18n="chat.empty_sub">${escapeHtml(t("chat.empty_sub", "输入问题、粘贴或拖入图片开始对话，也可在右上角选择第二个模型并行测速对比。"))}</div>
  </div>`;
}

export function refreshChatLocale() {
  renderSessionSelect();
  if (!state.chatHistory.length && !hasActiveStream()) {
    renderEmptyFeed();
  }
}

function createAssistantMessageCard(modelId, { turnIndex = -1, showRegenerate = true } = {}) {
  const box = document.createElement("div");
  box.className = "msg";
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
      const thumbHtml = turn.thumb ? `<img class="msg-thumb" src="${escapeAttr(turn.thumb)}" alt="attached" />` : "";
      div.innerHTML = `${thumbHtml}<div class="msg-body"></div>`;
      div.querySelector(".msg-body").textContent = turn.text || t("chat.attached_image_tag", "[已附图片]");
      feed.appendChild(div);
    } else {
      const card = createAssistantMessageCard(turn.model || "Assistant", { turnIndex: idx });
      card.metricsEl.textContent = turn.metrics || "";
      if (turn.reasoning) {
        card.thinkingDetails.classList.remove("hidden");
        card.thinkingBody.textContent = turn.reasoning;
      }
      card.bodyEl.innerHTML = renderMarkdown(turn.text || "");
      card.box.dataset.rawText = turn.text || "";
      feed.appendChild(card.box);
    }
  });
  scrollFeedToBottom(true);
}

export function setAttachedImage(dataUrl, filename = "image.png") {
  if (!dataUrl || !String(dataUrl).startsWith("data:image/")) return;
  state.attachedImageDataUrl = dataUrl;
  const p = $("chat-image-preview");
  if (!p) return;
  p.classList.remove("hidden");
  p.innerHTML = `<img src="${escapeAttr(dataUrl)}" alt="preview" /><span>${escapeHtml(filename)}</span><button type="button" class="link-btn" id="btn-rm-img">${escapeHtml(t("action.remove", "移除"))}</button>`;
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

async function streamCompletion(model, messages, card, signal) {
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
    const shown = usageTokens || tokens;
    const speed = reportedTps && reportedTps > 0 ? reportedTps : shown / decodeSec;
    const parts = [`TTFT ${ttft ?? "-"} ms`, `${speed.toFixed(1)} tok/s`, `${shown} tok`];
    if (aborted) parts.push(t("chat.stopped", "已停止"));
    else if (finishReason === "length") parts.push(t("chat.truncated_limit", "达上限截断"));
    return parts.join(" · ");
  };

  const flushUi = () => {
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
    card.bodyEl.innerHTML = renderMarkdown(content);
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
    const reqPayload = {
      model,
      messages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("chat-temp").value || "0.7"),
      reasoning_effort: $("chat-reasoning").value,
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
    if (!resp.ok) {
      failed = true;
      const errTxt = await resp.text();
      card.bodyEl.textContent = `Error (${resp.status}): ${errTxt}`;
      return { content: "", reasoning: "", metrics: `HTTP ${resp.status}`, error: true };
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
          const tps = chunk.timings?.predicted_per_second ?? chunk.timings?.tokens_per_second;
          if (typeof tps === "number" && Number.isFinite(tps) && tps > 0) reportedTps = tps;
          const choice = chunk.choices?.[0];
          if (choice?.finish_reason) finishReason = choice.finish_reason;
          const delta = choice?.delta;
          if (!delta) continue;
          const rPiece = delta.reasoning_content || "";
          const cPiece = delta.content || "";
          if (rPiece || cPiece) {
            if (ttft === null) ttft = Math.round(performance.now() - t0);
            if (rPiece) reasoning += rPiece;
            if (cPiece) content += cPiece;
            tokens += 1;
            scheduleFlush();
          }
        } catch {
          // ignore partial JSON line
        }
      }
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      aborted = true;
    } else {
      failed = true;
      card.bodyEl.textContent = err?.message || "Stream error";
      return { content, reasoning, metrics: t("status.failed", "失败"), error: true };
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
      flushUi();
    }
  }

  return { content, reasoning, metrics: card.metricsEl.textContent, error: false };
}

function setStreamingUi(isStreaming) {
  if ($("btn-chat-send")) $("btn-chat-send").disabled = isStreaming;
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

async function runChatTurn(text, imageDataUrl, { skipAppendUser = false } = {}) {
  const modelA = $("chat-model-a")?.value;
  const modelB = $("chat-model-b")?.value;
  if (!modelA) {
    showToast({ message: t("chat.no_model", "请先选择一个对话模型"), type: "error" });
    return;
  }

  const session = getActiveSession();
  const feed = $("chat-feed");
  if (feed.querySelector(".empty-canvas")) feed.innerHTML = "";

  const userContent = imageDataUrl
    ? [
        { type: "text", text: text || "Describe this image." },
        { type: "image_url", image_url: { url: imageDataUrl } },
      ]
    : text;

  const thumb = imageDataUrl ? await createLightThumbnail(imageDataUrl) : null;

  if (!skipAppendUser) {
    const userDiv = document.createElement("div");
    userDiv.className = "msg user";
    if (thumb) {
      const img = document.createElement("img");
      img.className = "msg-thumb";
      img.src = thumb;
      img.alt = "attached";
      userDiv.appendChild(img);
    }
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text || t("chat.attached_image_tag", "[已附图片]");
    userDiv.appendChild(body);
    feed.appendChild(userDiv);

    if (!session.title) {
      session.title = (text || t("chat.attached_image_tag", "[已附图片]")).slice(0, 28);
      renderSessionSelect();
    }
    session.turns.push({ role: "user", text, thumb, fullImage: imageDataUrl || null });
    session.updatedAt = Date.now();
  }

  const messages = [];
  const sys = $("chat-system")?.value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of state.chatHistory.slice(-MAX_CONTEXT_MESSAGES)) messages.push(h);
  messages.push({ role: "user", content: userContent });

  setStreamingUi(true);
  scrollFeedToBottom(true);

  try {
    if (modelB && modelB !== modelA) {
      // True parallel A/B dual-model compare via Promise.allSettled
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      const cardA = createAssistantMessageCard(modelA, { showRegenerate: false });
      const cardB = createAssistantMessageCard(modelB, { showRegenerate: false });
      wrap.appendChild(cardA.box);
      wrap.appendChild(cardB.box);
      feed.appendChild(wrap);
      scrollFeedToBottom(true);

      const ctrlA = new AbortController();
      const ctrlB = new AbortController();
      activeControllers = [ctrlA, ctrlB];

      const [resA, resB] = await Promise.allSettled([
        streamCompletion(modelA, messages, cardA, ctrlA.signal),
        streamCompletion(modelB, messages, cardB, ctrlB.signal),
      ]);

      const valA = resA.status === "fulfilled" ? resA.value : { content: "", reasoning: "", metrics: "" };
      const valB = resB.status === "fulfilled" ? resB.value : { content: "", reasoning: "", metrics: "" };

      // Add "Use Model A" / "Use Model B" continuation buttons
      const assistantTurnIdx = session.turns.length;
      session.turns.push({
        role: "assistant",
        text: valA.content || valB.content || "",
        reasoning: valA.reasoning || "",
        model: modelA,
        metrics: valA.metrics || "",
      });

      const addPickBtn = (card, labelKey, fallbackLbl, modelId, val) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "msg-action-btn is-pick";
        btn.textContent = t(labelKey, fallbackLbl);
        btn.addEventListener("click", () => {
          session.turns[assistantTurnIdx] = {
            role: "assistant",
            text: val.content || "",
            reasoning: val.reasoning || "",
            model: modelId,
            metrics: val.metrics || "",
          };
          rebuildChatHistoryFromSession(session);
          saveSessionsToStorage();
          showToast({
            message: t("chat.picked_model", { model: modelId.split("/").pop() }, `已选用 ${modelId.split("/").pop()} 继续对话`),
            type: "ok",
            durationMs: 2200,
          });
        });
        card.actionsEl.prepend(btn);
      };

      addPickBtn(cardA, "chat.use_model_a", "采用模型 A", modelA, valA);
      addPickBtn(cardB, "chat.use_model_b", "采用模型 B", modelB, valB);
    } else {
      const turnIdx = session.turns.length;
      const card = createAssistantMessageCard(modelA, { turnIndex: turnIdx });
      feed.appendChild(card.box);
      scrollFeedToBottom(true);

      const ctrl = new AbortController();
      activeControllers = [ctrl];
      const res = await streamCompletion(modelA, messages, card, ctrl.signal);
      session.turns.push({
        role: "assistant",
        text: res.content || "",
        reasoning: res.reasoning || "",
        model: modelA,
        metrics: res.metrics || "",
      });
    }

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
  const input = $("chat-input");
  const text = input.value.trim();
  const imgData = state.attachedImageDataUrl;
  if (!text && !imgData) return;

  input.value = "";
  clearAttachedImage();
  await runChatTurn(text, imgData);
}

async function regenerateLastTurn() {
  if (hasActiveStream()) return;
  const session = getActiveSession();
  if (!session.turns.length) return;
  // Drop trailing assistant turn(s) and re-run last user message
  while (session.turns.length && session.turns[session.turns.length - 1].role === "assistant") {
    session.turns.pop();
  }
  const lastUser = session.turns[session.turns.length - 1];
  if (!lastUser || lastUser.role !== "user") return;
  // Render session with lastUser visible, then build history excluding lastUser (runChatTurn appends it)
  renderActiveSessionFeed();
  const prevTurns = session.turns.slice(0, -1);
  rebuildChatHistoryFromSession({ turns: prevTurns });
  await runChatTurn(lastUser.text, lastUser.fullImage || lastUser.thumb || null, { skipAppendUser: true });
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
  renderActiveSessionFeed();

  $("chat-form")?.addEventListener("submit", handleChatSubmit);
  $("btn-chat-stop")?.addEventListener("click", stopActiveStreams);
  $("btn-chat-jump")?.addEventListener("click", () => scrollFeedToBottom(true));
  $("chat-feed")?.addEventListener("scroll", updateJumpPill, { passive: true });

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

  $("btn-chat-opts")?.addEventListener("click", () => $("chat-opts-drawer")?.classList.toggle("hidden"));

  $("chat-input")?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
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

  // Real Drag-and-Drop onto Chat view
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

  // Delegated Copy code block, Copy message, Regenerate
  $("chat-feed")?.addEventListener("click", async (e) => {
    const codeCopy = e.target.closest("button[data-copy-code]");
    if (codeCopy) {
      const raw = codeCopy.getAttribute("data-copy-code") || "";
      const txt = new DOMParser().parseFromString(raw, "text/html").documentElement.textContent || raw;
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

    const regenBtn = e.target.closest("button[data-chat-regen]");
    if (regenBtn) {
      await regenerateLastTurn();
    }
  });
}
