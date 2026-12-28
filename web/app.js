import { state, $, VIEWS, escapeHtml, escapeAttr, formatVersionTag, hooks, getLoadState } from "./js/state.js";
import { t, loadLocale, onLocaleChange } from "./js/i18n.js";
import { apiJson, safeUrl, buildAudioDownloadUrl } from "./js/api.js";
import { initModalManager, openModal, closeModal, isModalOpen } from "./js/modal.js";
import { renderOverviewCharts } from "./js/charts.js";
import {
  refreshOverview,
  refreshOverviewCharts,
  refreshOverviewData,
  renderOverviewLocaleRefresh,
  markOverviewDirty,
  applyLedgerCollapseState,
  softDeleteJobAsset,
  connectTelemetrySse,
  bindOverviewEvents,
  updateGlobalJobsBadge,
  openTaskDrawer,
  refreshTaskDrawer,
  syncOverviewOnboarding,
} from "./js/overview.js";
import {
  bindChatEvents,
  hasPendingChatWork,
  setAttachedImage,
  refreshChatLocale,
  retryChatSessionList,
  syncChatModels,
  selectChatModel,
} from "./js/chat.js";
import {
  refreshGallery,
  renderGalleryLocaleRefresh,
  openMetaModal,
  openJobDetailModal,
  retryFetchJob,
  openImageLightbox,
  openVideoLightbox,
  stepImageLightbox,
  useJobImageAsRef,
  sendJobImageToChat,
  continueFromVideoLastFrame,
  reuseJobParams,
  openJobById,
  addStudioRefDataUrl,
  syncStudioCapabilities,
  handleGalleryComparePick,
  openMediaCompareModal,
  bindStudioMediaEvents,
} from "./js/studio_media.js";
import { bindMusicEvents } from "./js/music.js";
import { refreshVoices, receiveDroppedAudio, bindVoiceEvents } from "./js/voice.js";
import {
  populateModelSelects,
  renderModelsTable,
  renderWorkflowsTable,
  renderCustomStudioChips,
  renderComputeNodes,
  syncStudioNodeSelects,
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

function syncMobileTopbarTitle() {
  const titleEl = $("mobile-view-title");
  if (!titleEl) return;
  titleEl.textContent = t(`nav.${state.activeView}`, state.activeView);
}

function openMobileNav() {
  const sidebar = $("app-sidebar");
  const backdrop = $("sidebar-backdrop");
  const toggleBtn = $("btn-mobile-nav");
  if (!sidebar) return;
  sidebar.classList.add("is-mobile-open");
  backdrop?.classList.remove("hidden");
  toggleBtn?.setAttribute("aria-expanded", "true");
  document.body.classList.add("mobile-nav-open");
}

function closeMobileNav() {
  const sidebar = $("app-sidebar");
  const backdrop = $("sidebar-backdrop");
  const toggleBtn = $("btn-mobile-nav");
  if (!sidebar || !sidebar.classList.contains("is-mobile-open")) return;
  sidebar.classList.remove("is-mobile-open");
  backdrop?.classList.add("hidden");
  toggleBtn?.setAttribute("aria-expanded", "false");
  document.body.classList.remove("mobile-nav-open");
}

function toggleMobileNav() {
  const sidebar = $("app-sidebar");
  if (sidebar?.classList.contains("is-mobile-open")) closeMobileNav();
  else openMobileNav();
}

const VIEW_SWR_TTL_MS = 15000;
let modelsFetchedAt = 0;
let modelsDirty = true;
const galleryFetchedAt = { image: 0, video: 0, music: 0 };
const galleryDirty = { image: true, video: true, music: true };

function invalidateViewCaches(modality = null) {
  modelsDirty = true;
  if (modality && Object.prototype.hasOwnProperty.call(galleryDirty, modality)) {
    galleryDirty[modality] = true;
  } else {
    galleryDirty.image = true;
    galleryDirty.video = true;
    galleryDirty.music = true;
  }
}

function refreshModelsViewInBackground() {
  modelsFetchedAt = Date.now();
  modelsDirty = false;
  void Promise.allSettled([
    refreshNodes(),
    refreshModels(),
    refreshCatalog(false),
    refreshWorkflows(),
  ]);
}

function refreshGalleryWithCache(modality) {
  if (Object.prototype.hasOwnProperty.call(galleryFetchedAt, modality)) {
    galleryFetchedAt[modality] = Date.now();
    galleryDirty[modality] = false;
  }
  return refreshGallery(modality);
}

function markOverviewDirtyWithInvalidation() {
  invalidateViewCaches();
  return markOverviewDirty();
}

function switchView(name) {
  if (!VIEWS.includes(name)) return;
  state.activeView = name;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  document.querySelector(".canvas")?.classList.toggle("is-chat-view", name === "chat");
  syncMobileTopbarTitle();
  closeMobileNav();

  const now = Date.now();
  if (name === "overview") {
    if (state.overviewDirty) refreshOverview(true);
  } else if (name === "models") {
    if (modelsDirty || now - modelsFetchedAt >= VIEW_SWR_TTL_MS) {
      refreshModelsViewInBackground();
    }
  } else if (name === "voice" && state.voices.length === 0) {
    refreshVoices();
  } else if (name === "image" || name === "video" || name === "music") {
    if (!state.nodes.length) refreshNodes();
    if (!state.catalogLoaded) refreshCatalog(false);
    if (galleryDirty[name] || now - (galleryFetchedAt[name] || 0) >= VIEW_SWR_TTL_MS) {
      void refreshGalleryWithCache(name);
    }
    if (name === "image" || name === "video") syncStudioCapabilities();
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
  const fpEl = $("about-build-fingerprint");
  if (fpEl) {
    const cleanVal = (v) => {
      const s = String(v || "").trim();
      return s && s.toLowerCase() !== "unknown" ? s : "";
    };
    const commit = cleanVal(info.git_commit);
    const webHash = cleanVal(info.web_hash);
    const buildTime = cleanVal(info.build_time);
    const parts = [];
    if (commit) parts.push(`commit ${commit.slice(0, 8)}`);
    if (info.git_dirty === true) parts.push(t("about.git_dirty", "源码有本地修改"));
    if (webHash) parts.push(`web ${webHash.slice(0, 8)}`);
    fpEl.textContent = parts.join(" · ");
    fpEl.title = buildTime ? `${t("about.build_time", "构建时间")}: ${buildTime}` : "";
    fpEl.classList.toggle("hidden", parts.length === 0);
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
  if (!state.versionInfo?.web_hash) {
    loadVersionInfo();
  }
}

function openSettingsPopover() {
  if (window.innerWidth <= 780) openMobileNav();
  const pop = $("settings-popover");
  if (!pop) return;
  pop.classList.remove("hidden");
  $("btn-settings")?.setAttribute("aria-expanded", "true");
  const apiInput = $("api-key-input");
  if (apiInput) {
    apiInput.focus();
    apiInput.select?.();
  }
}

async function retryResource(resource) {
  switch (resource) {
    case "overview":
      await refreshOverview(true);
      break;
    case "ledger":
      await refreshOverviewData();
      break;
    case "charts":
      await refreshOverviewCharts();
      break;
    case "nodes":
      await refreshNodes();
      break;
    case "models":
      await Promise.all([refreshModels(), refreshCatalog(false)]);
      break;
    case "workflows":
      await refreshWorkflows();
      break;
    case "gallery:image":
      await refreshGallery("image");
      break;
    case "gallery:video":
      await refreshGallery("video");
      break;
    case "gallery:music":
      await refreshGallery("music");
      break;
    case "voices":
      await refreshVoices();
      break;
    default:
      break;
  }
}

/* --- Wire Cross-Module Hooks --- */
Object.assign(hooks, {
  switchView,
  setTheme,
  refreshOverview,
  markOverviewDirty: markOverviewDirtyWithInvalidation,
  refreshGallery: refreshGalleryWithCache,
  refreshModels: (...args) => {
    modelsFetchedAt = Date.now();
    modelsDirty = false;
    return refreshModels(...args);
  },
  refreshCatalog: (...args) => {
    modelsFetchedAt = Date.now();
    return refreshCatalog(...args);
  },
  refreshV1Models,
  refreshNodes,
  refreshWorkflows,
  refreshVoices,
  populateModelSelects,
  renderModelsTable,
  openMetaModal,
  openJobDetailModal,
  openJobById,
  retryFetchJob,
  openAboutModal,
  openAddModelModal,
  openNodeModal,
  renderOverviewCharts,
  renderAboutModal,
  renderUpdateStatus,
  renderCustomStudioChips,
  renderComputeNodes,
  syncStudioNodeSelects,
  syncStudioCapabilities,
  renderAddModelExamples,
  applyLedgerCollapseState,
  setAttachedImage,
  retryChatSessionList,
  syncChatModels,
  selectChatModel,
  updateGlobalJobsBadge,
  openTaskDrawer,
  refreshTaskDrawer,
  syncMobileTopbarTitle,
  closeMobileNav,
  syncOverviewOnboarding,
});

/* --- Expose Mira.app WKWebView Bridge Globals --- */
window.__miraHasActiveStream = hasPendingChatWork;
window.__miraSwitchView = (tab) => switchView(tab);
window.__miraOpenJob = (jobId) => openJobById(jobId);
function normalizeDroppedItems(dataUrlOrList, defaultFilename) {
  if (Array.isArray(dataUrlOrList)) {
    return dataUrlOrList
      .map((item, idx) => {
        if (typeof item === "string") {
          return { dataUrl: item, filename: defaultFilename || `dropped-${idx + 1}.png` };
        }
        if (item && typeof item === "object") {
          const url = item.dataUrl || item.dataURL || item.url || "";
          const name = item.filename || item.name || defaultFilename || `dropped-${idx + 1}.png`;
          return { dataUrl: url, filename: name };
        }
        return null;
      })
      .filter((x) => x && x.dataUrl);
  }
  if (dataUrlOrList && typeof dataUrlOrList === "object") {
    const url = dataUrlOrList.dataUrl || dataUrlOrList.dataURL || dataUrlOrList.url || "";
    const name = dataUrlOrList.filename || dataUrlOrList.name || defaultFilename;
    return url ? [{ dataUrl: url, filename: name }] : [];
  }
  if (typeof dataUrlOrList === "string" && dataUrlOrList) {
    return [{ dataUrl: dataUrlOrList, filename: defaultFilename }];
  }
  return [];
}

window.__miraReceiveDrop = (kind, dataUrlOrList, filename = "dropped.png") => {
  const normKind = String(kind || "").toLowerCase();
  const items = normalizeDroppedItems(dataUrlOrList, filename);
  if (!items.length) return false;

  const first = items[0];
  const looksLikeAudio =
    normKind === "audio" ||
    (!normKind && (first.dataUrl.startsWith("data:audio/") || first.dataUrl.startsWith("data:video/")));

  if (looksLikeAudio) {
    switchView("voice");
    return receiveDroppedAudio(first.dataUrl, first.filename || "dropped.wav");
  }

  let target;
  if (normKind === "image") {
    target = ["chat", "image", "video"].includes(state.activeView) ? state.activeView : "image";
  } else if (normKind === "video" || normKind === "chat") {
    target = normKind;
  } else {
    target = ["chat", "image", "video"].includes(state.activeView) ? state.activeView : "image";
  }

  if (state.activeView !== target) switchView(target);

  if (target === "image" || target === "video") {
    for (const item of items) {
      addStudioRefDataUrl(target, item.dataUrl, item.filename || "dropped.png");
    }
    return true;
  }

  setAttachedImage(first.dataUrl, first.filename || "dropped.png");
  return true;
};

function bindShellEvents() {
  $("main-nav")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchView(btn.dataset.view);
  });

  $("btn-mobile-nav")?.addEventListener("click", toggleMobileNav);
  $("btn-mobile-nav-close")?.addEventListener("click", closeMobileNav);
  $("sidebar-backdrop")?.addEventListener("click", closeMobileNav);
  window.addEventListener("resize", () => {
    if (window.innerWidth > 780) closeMobileNav();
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
    const pop = $("settings-popover");
    if (!pop) return;
    const isHidden = pop.classList.toggle("hidden");
    $("btn-settings")?.setAttribute("aria-expanded", isHidden ? "false" : "true");
  });
  $("btn-about-mira")?.addEventListener("click", () => {
    closeMobileNav();
    openAboutModal();
  });
  $("btn-about-close")?.addEventListener("click", () => closeModal("about-modal"));
  $("about-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "about-modal") closeModal("about-modal");
  });
  $("btn-check-update")?.addEventListener("click", () => checkForUpdates(true));

  // Global delegated gallery/ledger actions (Lightbox, Quick Ref, Cross-Modal Chain, Remix, Meta, Fetch Retry, Soft-Delete + 5s Undo, Inline Error Retry/Settings)
  document.addEventListener("click", async (e) => {
    const retryResBtn = e.target.closest("button[data-retry-resource]");
    if (retryResBtn) {
      const resource = retryResBtn.dataset.retryResource;
      retryResBtn.disabled = true;
      try {
        await retryResource(resource);
      } finally {
        if (retryResBtn.isConnected) retryResBtn.disabled = false;
      }
      return;
    }
    const openSettingsBtn = e.target.closest("button[data-open-settings]");
    if (openSettingsBtn) {
      e.stopPropagation();
      openSettingsPopover();
      return;
    }
    const openJobBtn = e.target.closest("button[data-open-job]");
    if (openJobBtn) {
      await openJobById(openJobBtn.dataset.openJob);
      return;
    }
    const retryFetchBtn = e.target.closest("button[data-retry-fetch]");
    if (retryFetchBtn) {
      retryFetchBtn.disabled = true;
      try {
        await retryFetchJob(retryFetchBtn.dataset.retryFetch);
      } finally {
        if (retryFetchBtn.isConnected) retryFetchBtn.disabled = false;
      }
      return;
    }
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
    const quickVidRefBtn = e.target.closest("button[data-quick-vid-ref]");
    if (quickVidRefBtn) {
      await useJobImageAsRef(quickVidRefBtn.dataset.quickVidRef, "video");
      return;
    }
    const sendChatImgBtn = e.target.closest("button[data-send-chat-img]");
    if (sendChatImgBtn) {
      await sendJobImageToChat(sendChatImgBtn.dataset.sendChatImg);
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
    const lbBtn = e.target.closest("[data-video-lightbox]");
    if (lbBtn) {
      openVideoLightbox(lbBtn.dataset.videoLightbox);
      return;
    }
    const metaBtn = e.target.closest("button[data-meta-job]");
    if (metaBtn) {
      openMetaModal(metaBtn.dataset.metaJob);
      return;
    }
    const comparePairBtn = e.target.closest("button[data-compare-pair]");
    if (comparePairBtn) {
      const [idA, idB] = String(comparePairBtn.dataset.comparePair || "").split("|");
      if (idA && idB) openMediaCompareModal(idA, idB);
      return;
    }
    const comparePickBtn = e.target.closest("button[data-compare-pick]");
    if (comparePickBtn) {
      const [mod, jid] = String(comparePickBtn.dataset.comparePick || "").split("|");
      if (mod && jid) handleGalleryComparePick(mod, jid);
      return;
    }
    const delBtn = e.target.closest("button[data-del-job]");
    if (delBtn) {
      invalidateViewCaches(delBtn.dataset.delMod || null);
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
  syncMobileTopbarTitle();
  populateModelSelects();
  renderOverviewLocaleRefresh();
  renderAboutModal();
  refreshChatLocale();
  if (state.updateInfo) renderUpdateStatus(state.updateInfo);
  renderModelsTable();
  if (state.workflows.length || getLoadState("workflows").error) {
    renderWorkflowsTable();
  }
  if (state.catalog.length) renderCustomStudioChips();
  if (getLoadState("nodes").error || getLoadState("nodes").hasValue) renderComputeNodes();
  if (state.nodes.length) {
    syncStudioNodeSelects();
  } else {
    syncStudioCapabilities();
  }
  renderAddModelExamples();
  if (["image", "video", "music"].includes(state.activeView)) {
    renderGalleryLocaleRefresh(state.activeView);
  }
});

(async function boot() {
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

  // Task J-web: Non-blocking boot — load locale, immediately render initial view + SSE,
  // and fire overview & v1 models without stalling first-paint interactivity on secondary APIs.
  await loadLocale(state.locale);
  syncMobileTopbarTitle();
  updateGlobalJobsBadge();
  syncStudioCapabilities();
  connectTelemetrySse();

  refreshOverview(true);
  refreshV1Models();

  // Defer low-priority background metadata after initial paint (voices & catalog load lazily on view switch)
  setTimeout(() => {
    refreshNodes();
    loadVersionInfo();
  }, 80);
})();
