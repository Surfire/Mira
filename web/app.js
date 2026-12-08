import { state, $, VIEWS, escapeHtml, escapeAttr, formatVersionTag, hooks } from "./js/state.js";
import { t, loadLocale, onLocaleChange } from "./js/i18n.js";
import { apiJson, safeUrl, buildAudioDownloadUrl } from "./js/api.js";
import { initModalManager, openModal, closeModal, isModalOpen } from "./js/modal.js";
import { renderOverviewCharts } from "./js/charts.js";
import {
  refreshOverview,
  markOverviewDirty,
  applyLedgerCollapseState,
  softDeleteJobAsset,
  connectTelemetrySse,
  bindOverviewEvents,
} from "./js/overview.js";
import { bindChatEvents, hasActiveStream, setAttachedImage, renderSessionSelect } from "./js/chat.js";
import {
  refreshGallery,
  openMetaModal,
  openImageLightbox,
  openVideoLightbox,
  stepImageLightbox,
  useJobImageAsRef,
  continueFromVideoLastFrame,
  reuseJobParams,
  openJobById,
  addStudioRefDataUrl,
  bindStudioMediaEvents,
} from "./js/studio_media.js";
import { bindMusicEvents } from "./js/music.js";
import { refreshVoices, bindVoiceEvents } from "./js/voice.js";
import {
  populateModelSelects,
  renderModelsTable,
  renderCustomStudioChips,
  renderComputeNodes,
  renderAddModelExamples,
  refreshModels,
  refreshCatalog,
  refreshV1Models,
  refreshNodes,
  refreshWorkflows,
  openAddModelModal,
  openNodeModal,
  bindModelsNodesEvents,
} from "./js/models_nodes.js";
import { toggleCmdk, bindCmdkEvents } from "./js/cmdk.js";

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("mira.theme", theme);
}

function switchView(name) {
  if (!VIEWS.includes(name)) return;
  state.activeView = name;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));

  if (name === "overview") {
    if (state.overviewDirty) refreshOverview(true);
  } else if (name === "models") {
    refreshNodes();
    refreshModels();
    refreshCatalog(false);
    refreshWorkflows();
  } else if (name === "voice" && state.voices.length === 0) {
    refreshVoices();
  } else if (name === "image" || name === "video" || name === "music") {
    refreshGallery(name);
  }
}

/* --- About Mira & Update Check --- */
function renderAboutModal() {
  const info = state.versionInfo || {};
  const tag = formatVersionTag(info.version);
  if ($("sidebar-version-text")) $("sidebar-version-text").textContent = tag;
  if ($("about-version-badge")) $("about-version-badge").textContent = tag;
  if ($("about-slogan")) {
    $("about-slogan").textContent =
      state.locale === "zh-CN"
        ? info.slogan_zh || t("about.slogan", "用爱与 Gemini 打造")
        : info.slogan_en || t("about.slogan", "Crafted with ♥ and Gemini");
  }
  if ($("about-license-badge")) {
    $("about-license-badge").textContent = info.license
      ? state.locale === "zh-CN"
        ? `${info.license} 开源协议`
        : `${info.license} License`
      : t("about.license", "MIT 开源协议");
  }
  if ($("about-repo-link") && info.repo) {
    $("about-repo-link").href = safeUrl(info.repo, { allowExternal: true });
  }
}

async function loadVersionInfo() {
  try {
    const data = await apiJson("/api/version");
    if (data && typeof data === "object") {
      state.versionInfo = { ...state.versionInfo, ...data };
    }
  } catch {
    // Keep built-in fallback version metadata
  }
  renderAboutModal();
}

function renderUpdateStatus(info, errMsg = null) {
  const statusEl = $("about-update-status");
  const notesEl = $("about-release-notes");
  const dotEl = $("sidebar-update-dot");
  if (!statusEl || !notesEl) return;

  statusEl.className = "about-update-msg";
  notesEl.classList.add("hidden");
  notesEl.textContent = "";

  if (errMsg) {
    statusEl.classList.add("is-err");
    statusEl.textContent = errMsg;
    return;
  }
  if (!info) {
    statusEl.textContent = "";
    return;
  }

  if (dotEl) dotEl.classList.toggle("hidden", !info.update_available);

  if (info.update_available) {
    statusEl.classList.add("is-update");
    const latestTag = formatVersionTag(info.latest);
    const safeRelease = safeUrl(info.release_url, { allowExternal: true });
    const linkHtml = safeRelease
      ? ` <a class="link-btn" href="${escapeAttr(safeRelease)}" target="_blank" rel="noopener">${escapeHtml(
          t("about.open_release", "查看 Release ↗")
        )}</a>`
      : "";
    statusEl.innerHTML = `${escapeHtml(t("about.update_available", "发现新版本"))}: <strong class="mono-input">${escapeHtml(
      latestTag
    )}</strong>${linkHtml}`;
    if (info.release_notes) {
      notesEl.textContent = String(info.release_notes).trim().slice(0, 600);
      notesEl.classList.remove("hidden");
    }
  } else if (info.status === "no_releases") {
    statusEl.classList.add("is-ok");
    statusEl.textContent = `✓ ${t("about.no_releases", "当前为最新开发版（尚未发布正式 Release）")}`;
  } else {
    statusEl.classList.add("is-ok");
    const curTag = formatVersionTag(info.current || state.versionInfo?.version);
    statusEl.textContent = `✓ ${t("about.up_to_date", "当前已是最新版本")} (${curTag})`;
  }
}

async function checkForUpdates(force = true) {
  const btn = $("btn-check-update");
  const statusEl = $("about-update-status");
  if (btn) {
    btn.disabled = true;
    btn.textContent = t("about.checking", "正在检查更新...");
  }
  if (statusEl) {
    statusEl.className = "about-update-msg";
    statusEl.textContent = t("about.checking", "正在检查更新...");
  }
  try {
    const res = await apiJson(`/api/update/check${force ? "?force=true" : ""}`);
    state.updateInfo = res;
    renderUpdateStatus(res);
  } catch (err) {
    renderUpdateStatus(null, err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = t("about.check_update", "检查更新");
    }
  }
}

function openAboutModal() {
  renderAboutModal();
  renderUpdateStatus(state.updateInfo || null);
  openModal("about-modal", { focusEl: $("btn-about-close") });
}

/* --- Wire Cross-Module Hooks --- */
Object.assign(hooks, {
  switchView,
  setTheme,
  refreshOverview,
  markOverviewDirty,
  refreshGallery,
  refreshModels,
  refreshCatalog,
  refreshV1Models,
  refreshNodes,
  refreshWorkflows,
  refreshVoices,
  populateModelSelects,
  renderModelsTable,
  openMetaModal,
  openAboutModal,
  openAddModelModal,
  openNodeModal,
  renderOverviewCharts,
  renderAboutModal,
  renderUpdateStatus,
  renderCustomStudioChips,
  renderComputeNodes,
  renderAddModelExamples,
  applyLedgerCollapseState,
});

/* --- Expose Mira.app WKWebView Bridge Globals --- */
window.__miraHasActiveStream = () => hasActiveStream();
window.__miraSwitchView = (tab) => switchView(tab);
window.__miraOpenJob = (jobId) => openJobById(jobId);
window.__miraReceiveDrop = (kind, dataUrl, filename = "dropped.png") => {
  const target = kind || state.activeView;
  if (target === "image" || target === "video") {
    switchView(target);
    addStudioRefDataUrl(target, dataUrl, filename);
  } else {
    switchView("chat");
    setAttachedImage(dataUrl, filename);
  }
};

function bindShellEvents() {
  $("main-nav")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchView(btn.dataset.view);
  });

  window.addEventListener("keydown", (e) => {
    // ⌘K / Ctrl+K Command Palette
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      toggleCmdk();
      return;
    }

    if (isModalOpen("image-lightbox")) {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepImageLightbox(-1);
        return;
      }
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stepImageLightbox(1);
        return;
      }
    }

    if ((e.metaKey || e.altKey) && e.key >= "1" && e.key <= "7") {
      e.preventDefault();
      switchView(VIEWS[Number(e.key) - 1]);
    }
  });

  $("btn-theme")?.addEventListener("click", () => setTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-locale")?.addEventListener("click", () => loadLocale(state.locale === "zh-CN" ? "en-US" : "zh-CN"));
  $("btn-settings")?.addEventListener("click", (e) => {
    e.stopPropagation();
    $("settings-popover")?.classList.toggle("hidden");
  });
  $("btn-about-mira")?.addEventListener("click", openAboutModal);
  $("btn-about-close")?.addEventListener("click", () => closeModal("about-modal"));
  $("about-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "about-modal") closeModal("about-modal");
  });
  $("btn-check-update")?.addEventListener("click", () => checkForUpdates(true));

  // Global delegated gallery/ledger actions (Lightbox, Quick Ref, Remix, Meta, Soft-Delete + 5s Undo)
  document.addEventListener("click", async (e) => {
    const imgLbBtn = e.target.closest("[data-image-lightbox]");
    if (imgLbBtn) {
      openImageLightbox(imgLbBtn.dataset.imageLightbox);
      return;
    }
    const quickRefBtn = e.target.closest("button[data-quick-ref]");
    if (quickRefBtn) {
      await useJobImageAsRef(quickRefBtn.dataset.quickRef, "image");
      return;
    }
    const quickRemixBtn = e.target.closest("button[data-quick-remix]");
    if (quickRemixBtn) {
      await reuseJobParams(quickRemixBtn.dataset.quickRemix);
      return;
    }
    const contBtn = e.target.closest("button[data-continue-video]");
    if (contBtn) {
      await continueFromVideoLastFrame(contBtn.dataset.continueVideo);
      return;
    }
    const lbBtn = e.target.closest("button[data-video-lightbox]");
    if (lbBtn) {
      openVideoLightbox(lbBtn.dataset.videoLightbox);
      return;
    }
    const metaBtn = e.target.closest("button[data-meta-job]");
    if (metaBtn) {
      openMetaModal(metaBtn.dataset.metaJob);
      return;
    }
    const delBtn = e.target.closest("button[data-del-job]");
    if (delBtn) {
      softDeleteJobAsset(delBtn.dataset.delJob, delBtn.dataset.delMod || null);
    }
  });

  document.addEventListener("change", (e) => {
    const fmtSel = e.target.closest("select[data-music-fmt-select]");
    if (fmtSel) {
      const group = fmtSel.closest("[data-music-dl-group]");
      const link = group?.querySelector("a[data-music-dl-link]");
      if (link) link.href = buildAudioDownloadUrl(fmtSel.dataset.baseUrl, fmtSel.value);
    }
  });
}

onLocaleChange(() => {
  populateModelSelects();
  applyLedgerCollapseState();
  renderOverviewCharts(state.overviewCharts, state.lastOverviewSummary);
  renderAboutModal();
  renderSessionSelect();
  if (state.updateInfo) renderUpdateStatus(state.updateInfo);
  if (state.models.length || state.catalog.length) renderModelsTable();
  if (state.catalog.length) renderCustomStudioChips();
  if (state.nodes.length) renderComputeNodes();
  renderAddModelExamples();
  if (["image", "video", "music"].includes(state.activeView)) {
    refreshGallery(state.activeView);
  }
});

(async function init() {
  setTheme(state.theme);
  const apiInput = $("api-key-input");
  if (apiInput) {
    apiInput.value = localStorage.getItem("mira.apiKey") || "";
    apiInput.addEventListener("input", () => {
      const v = apiInput.value.trim();
      if (v) localStorage.setItem("mira.apiKey", v);
      else localStorage.removeItem("mira.apiKey");
    });
  }

  initModalManager();
  bindShellEvents();
  bindOverviewEvents();
  bindChatEvents();
  bindStudioMediaEvents();
  bindMusicEvents();
  bindVoiceEvents();
  bindModelsNodesEvents();
  bindCmdkEvents();
  applyLedgerCollapseState();

  await loadLocale(state.locale);
  await Promise.all([
    refreshOverview(true),
    refreshVoices(),
    refreshNodes(),
    refreshV1Models(),
    refreshCatalog(false),
    loadVersionInfo(),
  ]);
  connectTelemetrySse();
})();
