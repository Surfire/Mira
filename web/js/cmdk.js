import { state, $, escapeHtml, hooks } from "./state.js";
import { t, loadLocale, normalizeStatusKey } from "./i18n.js";
import { apiJson } from "./api.js";
import { openModal, closeModal, isModalOpen, showToast } from "./modal.js";

let activeIndex = 0;
let filteredItems = [];

function buildCommandList() {
  const navGroup = t("cmdk.group_views", "切换视图");
  const modelGroup = t("cmdk.group_models", "本地模型");
  const computeGroup = t("cmdk.group_compute", "算力控制");
  const sysGroup = t("cmdk.group_system", "偏好与工具");

  const cmds = [
    { group: navGroup, label: t("nav.overview", "总览"), sub: "⌘1", keywords: "overview home dashboard", run: () => hooks.switchView("overview") },
    { group: navGroup, label: t("nav.chat", "对话"), sub: "⌘2", keywords: "chat vision vlm splash", run: () => hooks.switchView("chat") },
    { group: navGroup, label: t("nav.image", "生图"), sub: "⌘3", keywords: "image studio flux z-image", run: () => hooks.switchView("image") },
    { group: navGroup, label: t("nav.video", "生视频"), sub: "⌘4", keywords: "video wan minimax", run: () => hooks.switchView("video") },
    { group: navGroup, label: t("nav.music", "音乐"), sub: "⌘5", keywords: "music audio song", run: () => hooks.switchView("music") },
    { group: navGroup, label: t("nav.voice", "语音"), sub: "⌘6", keywords: "voice tts asr clone speak transcribe", run: () => hooks.switchView("voice") },
    { group: navGroup, label: t("nav.models", "算力与模型"), sub: "⌘7", keywords: "models nodes compute cache", run: () => hooks.switchView("models") },
    {
      group: navGroup,
      label: t("cmdk.voice_characters", "管理声音角色"),
      sub: t("nav.voice", "语音"),
      keywords: "voice characters profiles clone studio record style",
      run: () => {
        hooks.switchView("voice");
        hooks.openVoiceProfilesDrawer();
      },
    },
    {
      group: navGroup,
      label: t("cmdk.script_runner", "Python 脚本运行器"),
      sub: "WSL Python",
      keywords: "python script runner workflows wsl sandbox",
      run: () => hooks.switchView("scripts"),
    },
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
      label: t("cmdk.mac_energy", "Mac 能耗模式"),
      sub: "100% / 75% / 50%",
      keywords: "mac energy mode gpu share fan quiet balanced full power",
      run: () => hooks.openSettingsPopover({ focusEnergy: true }),
    },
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

function renderCmdkList(query = "") {
  const listEl = $("cmdk-list");
  if (!listEl) return;
  const q = query.trim().toLowerCase();
  const all = buildCommandList();
  filteredItems = q
    ? all.filter((c) => `${c.label} ${c.sub || ""} ${c.keywords || ""} ${c.group}`.toLowerCase().includes(q))
    : all;

  if (!filteredItems.length) {
    activeIndex = 0;
    listEl.innerHTML = `<div class="empty-row">${escapeHtml(t("cmdk.empty", "没有匹配的命令"))}</div>`;
    return;
  }

  activeIndex = Math.max(0, Math.min(activeIndex, filteredItems.length - 1));

  let html = "";
  let lastGroup = "";
  filteredItems.forEach((item, idx) => {
    if (item.group !== lastGroup) {
      lastGroup = item.group;
      html += `<div class="cmdk-group-label">${escapeHtml(lastGroup)}</div>`;
    }
    html += `<button type="button" class="cmdk-item${idx === activeIndex ? " is-active" : ""}" role="option" aria-selected="${
      idx === activeIndex ? "true" : "false"
    }" data-cmdk-idx="${idx}">
      <span>${escapeHtml(item.label)}</span>
      <span class="cmdk-item-sub mono-input">${escapeHtml(item.sub || "")}</span>
    </button>`;
  });
  listEl.innerHTML = html;

  const activeEl = listEl.querySelector(".cmdk-item.is-active");
  activeEl?.scrollIntoView({ block: "nearest" });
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
  renderCmdkList("");
  openModal("cmdk-modal", { focusEl: input });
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
    renderCmdkList(e.target.value);
  });

  $("cmdk-input")?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (filteredItems.length) {
        activeIndex = (activeIndex + 1) % filteredItems.length;
        renderCmdkList($("cmdk-input").value);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (filteredItems.length) {
        activeIndex = (activeIndex - 1 + filteredItems.length) % filteredItems.length;
        renderCmdkList($("cmdk-input").value);
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      executeCmdkAt(activeIndex);
    }
  });

  $("cmdk-list")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-cmdk-idx]");
    if (!btn) return;
    executeCmdkAt(Number(btn.dataset.cmdkIdx));
  });
}
