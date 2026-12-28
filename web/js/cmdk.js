import { state, $, escapeHtml, hooks } from "./state.js";
import { t, loadLocale, normalizeStatusKey, modalityLabel } from "./i18n.js";
import { apiJson } from "./api.js";
import { openModal, closeModal, isModalOpen, showToast } from "./modal.js";
import { attachHoldToConfirm } from "./motion.js";
import { openOrActivateChatSession, startNewChatSession } from "./chat.js";

let activeIndex = 0;
let filteredItems = [];
let remoteChatHits = [];
let remoteGalleryHits = [];
let searchTimerId = null;
let searchSeq = 0;
const cmdkHoldHandles = new Map();

function clearCmdkHoldHandles() {
  for (const h of cmdkHoldHandles.values()) h.destroy();
  cmdkHoldHandles.clear();
}

function buildStaticCommandList() {
  const navGroup = t("cmdk.group_views", "切换视图");
  const modelGroup = t("cmdk.group_models", "本地模型");
  const computeGroup = t("cmdk.group_compute", "算力控制");
  const sysGroup = t("cmdk.group_system", "偏好与工具");

  const cmds = [
    { group: navGroup, label: t("nav.overview", "总览"), sub: "⌘1", keywords: "overview home dashboard", run: () => hooks.switchView("overview") },
    { group: navGroup, label: t("nav.chat", "对话"), sub: "⌘2", keywords: "chat vision vlm splash", run: () => hooks.switchView("chat") },
    {
      group: navGroup,
      label: t("chat.new_session", "新对话"),
      sub: "Chat",
      keywords: "new chat conversation session",
      run: () => {
        hooks.switchView("chat");
        startNewChatSession();
      },
    },
    { group: navGroup, label: t("nav.image", "生图"), sub: "⌘3", keywords: "image studio flux z-image", run: () => hooks.switchView("image") },
    { group: navGroup, label: t("nav.video", "生视频"), sub: "⌘4", keywords: "video wan minimax", run: () => hooks.switchView("video") },
    { group: navGroup, label: t("nav.music", "音乐"), sub: "⌘5", keywords: "music audio song", run: () => hooks.switchView("music") },
    { group: navGroup, label: t("nav.voice", "语音"), sub: "⌘6", keywords: "voice tts asr clone", run: () => hooks.switchView("voice") },
    { group: navGroup, label: t("nav.models", "算力与工作流"), sub: "⌘7", keywords: "models nodes workflows cache", run: () => hooks.switchView("models") },
  ];

  // Dynamic local Splash models (Load / Release)
  for (const m of state.models || []) {
    const id = m.model_id;
    if (!id) continue;
    const shortName = id.split("/").pop();
    const st = normalizeStatusKey(m.state);
    if (st === "loaded" || st === "running") {
      cmds.push({
        group: modelGroup,
        label: `${t("action.release", "释放")} · ${shortName}`,
        sub: id,
        keywords: `release unload model ${id} ${shortName}`,
        run: async () => {
          await apiJson(`/api/models/${encodeURIComponent(id)}/release`, { method: "POST", body: "{}" });
          showToast({ message: `${t("action.release", "释放")}: ${shortName}`, type: "ok" });
          await Promise.all([hooks.refreshModels(), hooks.refreshCatalog(false)]);
        },
      });
    } else {
      cmds.push({
        group: modelGroup,
        label: `${t("action.load", "加载")} · ${shortName}`,
        sub: id,
        keywords: `load warm model ${id} ${shortName}`,
        run: async () => {
          await apiJson(`/api/models/${encodeURIComponent(id)}/load`, { method: "POST", body: "{}" });
          showToast({ message: `${t("action.load", "加载")}: ${shortName}`, type: "ok" });
          await Promise.all([hooks.refreshModels(), hooks.refreshCatalog(false)]);
        },
      });
    }
  }

  // Compute actions
  cmds.push(
    {
      group: computeGroup,
      label: t("cmdk.wsl_unload", "释放 WSL 显存"),
      sub: "WSL CUDA",
      keywords: "wsl cuda vram unload release gpu",
      run: async () => {
        await apiJson("/api/wsl/unload", { method: "POST" });
        showToast({ message: t("toast.wsl_released", "已释放 WSL 显存"), type: "ok" });
        hooks.markOverviewDirty();
      },
    },
    {
      group: computeGroup,
      label: t("cmdk.colab_wake", "唤醒 Colab 云端节点"),
      sub: "Colab Gate",
      keywords: "colab wake cloud gpu",
      holdConfirm: true,
      run: async () => {
        await apiJson("/api/colab/wake", { method: "POST", body: "{}" });
        showToast({ message: t("toast.colab_waking", "正在唤醒 Colab 节点"), type: "ok" });
        hooks.markOverviewDirty();
      },
    },
    {
      group: computeGroup,
      label: t("cmdk.colab_sleep", "休眠 Colab 云端节点"),
      sub: "Colab Gate",
      keywords: "colab sleep stop cloud gpu",
      run: async () => {
        await apiJson("/api/colab/stop", { method: "POST", body: "{}" });
        showToast({ message: t("toast.colab_sleeping", "已发送 Colab 休眠指令"), type: "ok" });
        hooks.markOverviewDirty();
      },
    },
    {
      group: computeGroup,
      label: t("action.unload_voice", "释放语音内存"),
      sub: "Voice Studio",
      keywords: "voice tts asr unload memory",
      run: async () => {
        await apiJson("/api/voice/unload", { method: "POST" });
        showToast({ message: t("voice.unloaded", "语音模型已释放"), type: "ok" });
      },
    },
    {
      group: computeGroup,
      label: t("catalog.add_model", "+ 添加新模型"),
      sub: t("tab.local_models", "模型中心"),
      keywords: "add pull download model repo",
      run: () => {
        hooks.switchView("models");
        hooks.openAddModelModal();
      },
    },
    {
      group: computeGroup,
      label: t("nodes.add", "+ 添加算力节点"),
      sub: t("tab.compute_nodes", "算力节点"),
      keywords: "add node ssh colab",
      run: () => {
        hooks.switchView("models");
        hooks.openNodeModal(null);
      },
    }
  );

  // Preferences & system
  cmds.push(
    {
      group: sysGroup,
      label: t("cmdk.toggle_theme", "切换浅色 / 深色主题"),
      sub: state.theme === "dark" ? "Light" : "Dark",
      keywords: "theme dark light appearance",
      run: () => hooks.setTheme(state.theme === "dark" ? "light" : "dark"),
    },
    {
      group: sysGroup,
      label: t("cmdk.toggle_locale", "切换界面语言 (中文 / English)"),
      sub: state.locale === "zh-CN" ? "English" : "中文",
      keywords: "language locale chinese english i18n",
      run: () => loadLocale(state.locale === "zh-CN" ? "en-US" : "zh-CN"),
    },
    {
      group: sysGroup,
      label: t("about.title", "关于 Mira"),
      sub: state.versionInfo?.version || "",
      keywords: "about version update",
      run: () => hooks.openAboutModal(),
    }
  );

  return cmds;
}

function buildDynamicChatItems(q) {
  const chatGroup = t("cmdk.group_chats", "历史对话");
  const seen = new Set();
  const rows = [];

  const source = q ? remoteChatHits : (remoteChatHits.length ? remoteChatHits : (state.chatSessions || []).filter((s) => !s._draft).slice(0, 5));
  for (const s of source) {
    if (!s?.id || seen.has(s.id)) continue;
    if (!q && s._draft) continue;
    seen.add(s.id);
    const title = s.title || s.preview || t("chat.new_session", "新对话");
    const snippet = s.match_snippet || (s.preview && s.preview !== title ? s.preview : "");
    const modelShort = s.model_id ? String(s.model_id).split("/").pop() : "";
    rows.push({
      group: chatGroup,
      label: title,
      detail: snippet ? snippet.slice(0, 96) : "",
      sub: modelShort || t("nav.chat", "对话"),
      run: async () => {
        hooks.switchView("chat");
        await openOrActivateChatSession(s.id);
      },
    });
    if (rows.length >= (q ? 10 : 4)) break;
  }
  return rows;
}

function buildDynamicGalleryItems(q) {
  const galleryGroup = t("cmdk.group_gallery", "画廊与作品");
  const seen = new Set();
  const candidates = [...remoteGalleryHits, ...Object.values(state.galleryById || {})];
  const rows = [];

  for (const it of candidates) {
    const jobId = it?.job_id;
    if (!jobId || seen.has(jobId)) continue;
    seen.add(jobId);
    const hay = `${it.prompt || ""} ${it.model || ""} ${it.modality || ""} ${jobId}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    const mod = modalityLabel(it.modality || "image");
    const promptTxt = String(it.prompt || jobId).replace(/\s+/g, " ").trim();
    const shortPrompt = promptTxt.length > 56 ? `${promptTxt.slice(0, 55)}…` : promptTxt;
    const shortModel = String(it.model || "").split("/").pop();
    rows.push({
      group: galleryGroup,
      label: shortPrompt,
      detail: shortModel ? `${mod} · ${shortModel}` : mod,
      sub: mod,
      run: async () => {
        if (it.job_id && !state.galleryById[it.job_id] && it.media_url) {
          state.galleryById[it.job_id] = it;
        }
        await hooks.openJobById(jobId);
      },
    });
    if (rows.length >= (q ? 8 : 3)) break;
  }
  return rows;
}

function renderCmdkList(query = "") {
  const listEl = $("cmdk-list");
  if (!listEl) return;
  const q = query.trim().toLowerCase();
  const staticCmds = buildStaticCommandList();
  const matchedCmds = q
    ? staticCmds.filter((c) =>
        `${c.label} ${c.sub || ""} ${c.keywords || ""} ${c.group}`.toLowerCase().includes(q)
      )
    : staticCmds;

  const chatItems = buildDynamicChatItems(q);
  const galleryItems = q ? buildDynamicGalleryItems(q) : buildDynamicGalleryItems("");

  filteredItems = q
    ? [...chatItems, ...galleryItems, ...matchedCmds]
    : [...matchedCmds.slice(0, 8), ...chatItems, ...galleryItems, ...matchedCmds.slice(8)];

  clearCmdkHoldHandles();

  if (!filteredItems.length) {
    activeIndex = 0;
    listEl.innerHTML = `<div class="empty-row">${escapeHtml(t("cmdk.empty", "没有匹配的命令或记录"))}</div>`;
    return;
  }

  activeIndex = Math.max(0, Math.min(activeIndex, filteredItems.length - 1));

  let html = "";
  let lastGroup = "";
  const holdShort = t("motion.hold_hint_short", "按住 0.8s");
  filteredItems.forEach((item, idx) => {
    if (item.group !== lastGroup) {
      lastGroup = item.group;
      html += `<div class="cmdk-group-label">${escapeHtml(lastGroup)}</div>`;
    }
    html += `<button type="button" class="cmdk-item${idx === activeIndex ? " is-active" : ""}" role="option" aria-selected="${
      idx === activeIndex ? "true" : "false"
    }" data-cmdk-idx="${idx}"${item.holdConfirm ? ' data-cmdk-hold="true"' : ""}>
      <span class="cmdk-item-copy">
        <span class="cmdk-item-title">${escapeHtml(item.label)}${
          item.holdConfirm ? `<span class="cmdk-hold-tag">${escapeHtml(holdShort)}</span>` : ""
        }</span>
        ${item.detail ? `<span class="cmdk-item-snippet">${escapeHtml(item.detail)}</span>` : ""}
      </span>
      <span class="cmdk-item-sub mono-input">${escapeHtml(item.sub || "")}</span>
    </button>`;
  });
  listEl.innerHTML = html;

  for (const btn of listEl.querySelectorAll('button[data-cmdk-hold="true"]')) {
    const idx = Number(btn.dataset.cmdkIdx);
    const handle = attachHoldToConfirm(btn, {
      durationMs: 800,
      tone: "amber",
      getHoldHint: () => t("motion.hold_colab_wake", "按住 0.8 秒唤醒 Colab"),
      getCancelMessage: () => t("motion.hold_cancelled", "已松开，未触发高风险操作，请按住 0.8 秒确认"),
      getConfirmedMessage: () => t("motion.hold_confirmed", "已确认执行"),
      onConfirm: () => {
        void executeCmdkAt(idx);
      },
    });
    cmdkHoldHandles.set(idx, handle);
  }

  const activeEl = listEl.querySelector(".cmdk-item.is-active");
  activeEl?.scrollIntoView({ block: "nearest" });
}

function scheduleCmdkRemoteSearch(rawQuery) {
  if (searchTimerId) {
    clearTimeout(searchTimerId);
    searchTimerId = null;
  }
  const q = String(rawQuery ?? "").trim();
  const reqId = ++searchSeq;

  const runFetch = async () => {
    const chatUrl = q
      ? `/api/chat/sessions?limit=12&q=${encodeURIComponent(q)}`
      : "/api/chat/sessions?limit=6";
    const galleryUrl = q
      ? `/api/gallery?compact=true&limit=12&q=${encodeURIComponent(q)}`
      : "/api/gallery?compact=true&limit=6";

    const [chatRes, galRes] = await Promise.allSettled([apiJson(chatUrl), apiJson(galleryUrl)]);
    if (reqId !== searchSeq || !isModalOpen("cmdk-modal")) return;

    if (chatRes.status === "fulfilled" && Array.isArray(chatRes.value?.sessions)) {
      remoteChatHits = chatRes.value.sessions;
    }
    if (galRes.status === "fulfilled") {
      const list = Array.isArray(galRes.value?.items)
        ? galRes.value.items
        : Array.isArray(galRes.value)
          ? galRes.value
          : [];
      remoteGalleryHits = list;
    }
    renderCmdkList($("cmdk-input")?.value || "");
  };

  if (!q) {
    void runFetch();
  } else {
    searchTimerId = setTimeout(() => {
      searchTimerId = null;
      void runFetch();
    }, 130);
  }
}

async function executeCmdkAt(idx) {
  const item = filteredItems[idx];
  if (!item) return;
  closeModal("cmdk-modal");
  try {
    await item.run();
  } catch (err) {
    showToast({ message: err?.message || "Command failed", type: "error" });
  }
}

export function openCmdk() {
  const input = $("cmdk-input");
  if (input) input.value = "";
  activeIndex = 0;
  remoteChatHits = [];
  renderCmdkList("");
  openModal("cmdk-modal", {
    focusEl: input,
    onClose: () => {
      clearCmdkHoldHandles();
    },
  });
  scheduleCmdkRemoteSearch("");
}

export function toggleCmdk() {
  if (isModalOpen("cmdk-modal")) closeModal("cmdk-modal");
  else openCmdk();
}

export function bindCmdkEvents() {
  $("btn-cmdk")?.addEventListener("click", openCmdk);
  $("cmdk-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "cmdk-modal") closeModal("cmdk-modal");
  });

  $("cmdk-input")?.addEventListener("input", (e) => {
    activeIndex = 0;
    const val = e.target.value;
    // Instant local match before remote debounce completes
    remoteChatHits = (state.chatSessions || []).filter((s) => {
      if (s._draft) return false;
      const q = val.trim().toLowerCase();
      if (!q) return true;
      return `${s.title || ""} ${s.preview || ""} ${s.model_id || ""}`.toLowerCase().includes(q);
    });
    renderCmdkList(val);
    scheduleCmdkRemoteSearch(val);
  });

  $("cmdk-input")?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      cmdkHoldHandles.get(activeIndex)?.cancelExternalHold();
      if (filteredItems.length) {
        activeIndex = (activeIndex + 1) % filteredItems.length;
        renderCmdkList($("cmdk-input").value);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      cmdkHoldHandles.get(activeIndex)?.cancelExternalHold();
      if (filteredItems.length) {
        activeIndex = (activeIndex - 1 + filteredItems.length) % filteredItems.length;
        renderCmdkList($("cmdk-input").value);
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      const item = filteredItems[activeIndex];
      if (item?.holdConfirm) {
        if (!e.repeat) cmdkHoldHandles.get(activeIndex)?.startExternalHold();
      } else if (!e.repeat) {
        executeCmdkAt(activeIndex);
      }
    }
  });

  $("cmdk-input")?.addEventListener("keyup", (e) => {
    if (e.key === "Enter") {
      const h = cmdkHoldHandles.get(activeIndex);
      if (h?.isHolding()) h.cancelExternalHold();
    }
  });

  $("cmdk-list")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-cmdk-idx]");
    if (!btn || btn.dataset.cmdkHold === "true") return;
    executeCmdkAt(Number(btn.dataset.cmdkIdx));
  });
}
