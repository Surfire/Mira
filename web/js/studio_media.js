import { state, $, escapeHtml, escapeAttr, canonicalNodeKind, hooks, getLoadState, beginLoad } from "./state.js";
import { t, modalityLabel, pill, normalizeStatusKey } from "./i18n.js";
import { apiJson, isActiveJobStatus, authHeaders, safeUrl, buildAudioDownloadUrl, watchJobEvents } from "./api.js";
import { renderLoadNotice, submissionError } from "./errors.js";
import { openModal, closeModal, isModalOpen, showToast } from "./modal.js";
import { createRailController, transitionEnter, transitionLeave, announceMotion } from "./motion.js";
import {
  applyLorasToPayload,
  getActiveStudioLoras,
  setStudioLorasFromGalleryItem,
  syncLoraUiForModality,
  bindLoraStudioEvents,
  findComparePartner,
  getPickedCompareJobId,
  toggleComparePick,
  openMediaCompareModal,
  bindCompareModalEvents,
} from "./lora_studio.js";
import { renderMusicStage } from "./music.js";
import { findNodeRecord, getNodeReadiness, watchCatalogJob } from "./models_nodes.js";

const MAX_REF_IMAGES = 9;
const MIN_RECOMMENDED_REF_SHORT_EDGE = 768;
const GALLERY_PAGE_SIZE = 24;
const activeWatchers = { image: null, video: null };
const activeRails = { image: null, video: null };
const pendingArrivalJobId = { image: null, video: null };
const galleryPaging = {
  image: { scope: "image", q: "", total: 0, hasMore: false, nextOffset: 0, loadingMore: false, debounceTimer: null },
  video: { scope: "video", q: "", total: 0, hasMore: false, nextOffset: 0, loadingMore: false, debounceTimer: null },
  music: { scope: "music", q: "", total: 0, hasMore: false, nextOffset: 0, loadingMore: false, debounceTimer: null },
};

function bi(zh, en) {
  return String(state.locale || "").toLowerCase().startsWith("en") ? en : zh;
}

function getGalleryPaging(modality) {
  if (!galleryPaging[modality]) {
    galleryPaging[modality] = {
      scope: modality,
      q: "",
      total: 0,
      hasMore: false,
      nextOffset: 0,
      loadingMore: false,
      debounceTimer: null,
    };
  }
  return galleryPaging[modality];
}

function buildGalleryUrl(modality, offset = 0) {
  const pg = getGalleryPaging(modality);
  const effectiveModality = modality === "music" ? "music" : pg.scope || modality;
  const params = new URLSearchParams({
    modality: effectiveModality,
    limit: String(GALLERY_PAGE_SIZE),
    offset: String(Math.max(0, offset)),
    compact: "true",
  });
  const q = String(pg.q || "").trim();
  if (q) params.set("q", q);
  return `/api/gallery?${params.toString()}`;
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("toast.image_read_failed", "读取图片失败")));
    reader.readAsDataURL(file);
  });
}

function probeDataUrlDimensions(dataUrl) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve({ width: img.naturalWidth || 0, height: img.naturalHeight || 0 });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = dataUrl;
  });
}

function extractArtifactFilename(rawUrl) {
  const s = String(rawUrl || "").trim();
  if (!s) return null;
  const noQuery = s.split("?")[0];
  const m = noQuery.match(/^\/api\/artifacts\/[^/]+\/([^/]+)$/);
  if (!m) return null;
  const fname = decodeURIComponent(m[1]);
  if (!fname || fname.startsWith(".") || fname.includes("..") || fname.includes("/") || fname.includes("\\")) {
    return null;
  }
  return fname;
}

function shortJobTag(jobId) {
  const s = String(jobId || "");
  return s.length > 14 ? `${s.slice(0, 12)}…` : s;
}

function recommendedDistilledImageSteps(modelId) {
  const low = String(modelId || "").toLowerCase();
  if (low.includes("minimax-h3-image") || low.includes("h3-image")) return 6;
  if (low.includes("z-image-turbo")) return 8;
  return null;
}

function updateImageStepsHint() {
  const hint = $("img-steps-hint");
  if (!hint) return;
  const model = $("img-model")?.value || "";
  const steps = parseInt($("img-steps")?.value || "0", 10);
  const rec = recommendedDistilledImageSteps(model);
  if (rec && Number.isFinite(steps) && steps > 12) {
    hint.textContent = t(
      "studio.distilled_steps_warn",
      { rec },
      `蒸馏模型推荐 ${rec} 步；高步数易变糊，请保持默认步数并放大画布`
    );
    hint.classList.remove("hidden");
  } else {
    hint.textContent = "";
    hint.classList.add("hidden");
  }
}

export function resolveMediaCapabilities(modality, nodeId, modelId = "") {
  const rec = findNodeRecord(nodeId);
  const kind = canonicalNodeKind(rec?.kind || nodeId);
  const mc = rec?.media_capabilities || null;
  const lowModel = String(modelId || "").toLowerCase();

  let raw = null;
  if (modality === "image") {
    raw = mc?.image || null;
    if (!raw) {
      if (kind === "local_mac") {
        raw = { max_reference_images: 0, supports_lora: false, supports_negative_prompt: false, supports_encoder: false };
      } else if (kind === "colab_gate") {
        raw = { max_reference_images: 1, supports_lora: false, supports_negative_prompt: false, supports_encoder: false };
      } else {
        raw = { max_reference_images: 9, supports_lora: true, supports_negative_prompt: true, supports_encoder: true };
      }
    }
    const isQwenImage21 =
      lowModel.includes("noctq") ||
      lowModel.includes("noct-q") ||
      lowModel.includes("qwen-image-2.1") ||
      lowModel.includes("qwen_image_2.1");
    return {
      kind,
      max_reference_images: Number(raw.max_reference_images ?? 0),
      supports_lora: Boolean(raw.supports_lora),
      supports_negative_prompt: Boolean(raw.supports_negative_prompt),
      supports_encoder: isQwenImage21 ? false : Boolean(raw.supports_encoder ?? raw.supports_explicit_encoder),
    };
  }

  // Video capabilities
  if (kind === "remote_ssh") {
    const isRef2v = lowModel.includes("ref2v");
    const isH3 = lowModel.includes("minimax-h3") || lowModel.includes("sulphur");
    if (isRef2v && mc?.video_h3_ref2v) raw = mc.video_h3_ref2v;
    else if (isH3 && mc?.video_h3) raw = mc.video_h3;
    else if (mc?.video) raw = mc.video;
    else if (isRef2v) {
      raw = {
        max_reference_images: 9,
        supports_input_audio: true,
        supports_lora: true,
        supports_negative_prompt: false,
        supports_encoder: true,
        supports_custom_fps: true,
        supports_custom_guidance: false,
      };
    } else if (isH3) {
      raw = {
        max_reference_images: 1,
        supports_input_audio: false,
        supports_lora: true,
        supports_negative_prompt: false,
        supports_encoder: true,
        supports_custom_fps: true,
        supports_custom_guidance: false,
      };
    } else {
      raw = {
        max_reference_images: 1,
        supports_input_audio: false,
        supports_lora: true,
        supports_negative_prompt: true,
        supports_encoder: false,
        supports_custom_fps: true,
        supports_custom_guidance: true,
      };
    }
  } else if (mc?.video) {
    raw = mc.video;
  } else if (kind === "local_mac") {
    raw = {
      max_reference_images: 0,
      supports_input_audio: false,
      supports_lora: false,
      supports_negative_prompt: false,
      supports_encoder: false,
      supports_custom_fps: false,
      supports_custom_guidance: false,
    };
  } else {
    raw = {
      max_reference_images: 1,
      supports_input_audio: false,
      supports_lora: true,
      supports_negative_prompt: false,
      supports_encoder: false,
      supports_custom_fps: true,
      supports_custom_guidance: false,
    };
  }

  return {
    kind,
    max_reference_images: Number(raw.max_reference_images ?? 0),
    supports_input_audio: Boolean(raw.supports_input_audio),
    supports_lora: Boolean(raw.supports_lora),
    supports_negative_prompt: Boolean(raw.supports_negative_prompt),
    supports_encoder: Boolean(raw.supports_encoder ?? raw.supports_explicit_encoder),
    supports_custom_fps: Boolean(raw.supports_custom_fps),
    supports_custom_guidance: Boolean(raw.supports_custom_guidance),
  };
}

function setFieldSupported(inputIds, supported) {
  for (const id of inputIds) {
    const el = $(id);
    if (!el) continue;
    el.disabled = !supported;
    el.closest(".mini-field")?.classList.toggle("is-unsupported", !supported);
  }
}

function renderCapSummary(modality, elId, nodeId, modelId, caps) {
  const el = $(elId);
  if (!el) return;
  const r = getNodeReadiness(nodeId);
  const pillCls = r.state === "ready" ? "pill-green" : r.state === "prepare" ? "pill-amber" : "";
  const refBadge =
    caps.max_reference_images > 0
      ? t("studio.cap_refs", { max: caps.max_reference_images }, `参考图 ≤${caps.max_reference_images}`)
      : t("studio.cap_text_only", "仅文生（不支持参考图）");

  const features = [refBadge];
  if (caps.supports_lora) features.push("LoRA");
  if (caps.supports_negative_prompt) features.push(t("studio.cap_neg", "负向词"));
  if (modality === "video") {
    if (caps.supports_custom_fps) features.push(t("studio.cap_fps", "自定义 FPS"));
    if (caps.supports_custom_guidance) features.push("CFG");
    if (caps.supports_input_audio) features.push(t("studio.cap_audio", "参考音频"));
  } else if (caps.supports_encoder) {
    features.push(t("studio.cap_encoder", "编码器可选"));
  }

  const nodeLabel = r.node?.label || nodeId;
  el.innerHTML = `<span class="pill ${pillCls}">${escapeHtml(r.label)}</span>
    <span class="cap-summary-node">${escapeHtml(nodeLabel)}</span>
    <span class="cap-summary-sep">·</span>
    <span class="cap-summary-feats">${escapeHtml(features.join(" · "))}</span>`;
}

function syncColabAndRefNotices(kind, caps) {
  const refs = getRefArray(kind);
  const noticeEl = $(kind === "image" ? "img-colab-ref-notice" : "vid-colab-ref-notice");
  if (!noticeEl) return;

  if (!refs.length) {
    noticeEl.classList.add("hidden");
    noticeEl.textContent = "";
    noticeEl.classList.remove("is-warn");
    return;
  }

  if (caps.max_reference_images === 0) {
    noticeEl.textContent = t(
      "studio.ref_unsupported_notice",
      "当前所选节点不支持参考图输入，请切换至远端 GPU / Colab 节点或移除参考图。"
    );
    noticeEl.classList.remove("hidden");
    noticeEl.classList.add("is-warn");
    return;
  }
  if (refs.length > caps.max_reference_images) {
    noticeEl.textContent = t(
      "studio.ref_limit_notice",
      { max: caps.max_reference_images, count: refs.length },
      `当前节点最多支持 ${caps.max_reference_images} 张参考图（当前已附加 ${refs.length} 张），请减少参考图或切换 Ref2V 模型。`
    );
    noticeEl.classList.remove("hidden");
    noticeEl.classList.add("is-warn");
    return;
  }
  if (caps.kind === "colab_gate") {
    noticeEl.textContent = t("studio.colab_upload_notice", "将上传本地参考素材至云端 Colab 节点执行");
    noticeEl.classList.remove("hidden", "is-warn");
    return;
  }

  noticeEl.classList.add("hidden");
  noticeEl.textContent = "";
  noticeEl.classList.remove("is-warn");
}

export function syncStudioCapabilities() {
  const imgNode = $("img-node")?.value || "wsl_cuda";
  const imgModel = $("img-model")?.value || "";
  const imgCaps = resolveMediaCapabilities("image", imgNode, imgModel);
  renderCapSummary("image", "img-cap-summary", imgNode, imgModel, imgCaps);
  syncLoraUiForModality("image", imgCaps.supports_lora);
  setFieldSupported(["img-neg"], imgCaps.supports_negative_prompt);
  setFieldSupported(["img-encoder"], imgCaps.supports_encoder);
  setFieldSupported(["img-strength"], imgCaps.max_reference_images > 0);
  const imgRefBtn = $("img-ref-upload-btn");
  if (imgRefBtn) {
    imgRefBtn.classList.toggle("is-unsupported", imgCaps.max_reference_images === 0);
    if ($("img-ref-file")) $("img-ref-file").disabled = imgCaps.max_reference_images === 0;
  }
  syncColabAndRefNotices("image", imgCaps);

  const vidNode = $("vid-node")?.value || "mac_local";
  const vidModel = $("vid-model")?.value || "";
  const vidCaps = resolveMediaCapabilities("video", vidNode, vidModel);
  renderCapSummary("video", "vid-cap-summary", vidNode, vidModel, vidCaps);
  syncLoraUiForModality("video", vidCaps.supports_lora);
  setFieldSupported(["vid-neg"], vidCaps.supports_negative_prompt);
  setFieldSupported(["vid-encoder"], vidCaps.supports_encoder);
  setFieldSupported(["vid-fps"], vidCaps.supports_custom_fps);
  setFieldSupported(["vid-guidance"], vidCaps.supports_custom_guidance);
  const vidRefBtn = $("vid-ref-upload-btn");
  if (vidRefBtn) {
    vidRefBtn.classList.toggle("is-unsupported", vidCaps.max_reference_images === 0);
    if ($("vid-ref-file")) $("vid-ref-file").disabled = vidCaps.max_reference_images === 0;
  }
  syncColabAndRefNotices("video", vidCaps);
}

function selectVideoChipForCapabilities(predicate) {
  const row = $("vid-presets");
  if (!row) return false;
  const chips = Array.from(row.querySelectorAll(".chip:not(.is-disabled)"));
  const found = chips.find((chip) => {
    const caps = resolveMediaCapabilities("video", chip.dataset.node || "", chip.dataset.model || "");
    return predicate(caps, chip);
  });
  if (!found) return false;
  row.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
  found.classList.add("active");
  if (found.dataset.node && Array.from($("vid-node").options).some((o) => !o.disabled && o.value === found.dataset.node)) {
    $("vid-node").value = found.dataset.node;
  }
  if (found.dataset.model) $("vid-model").value = found.dataset.model;
  if (found.dataset.steps != null && found.dataset.steps !== "") $("vid-steps").value = found.dataset.steps;
  if (found.dataset.guidance != null && found.dataset.guidance !== "") $("vid-guidance").value = found.dataset.guidance;
  if (found.dataset.frames) $("vid-frames").value = found.dataset.frames;
  if (found.dataset.fps) $("vid-fps").value = found.dataset.fps;
  if (found.dataset.size) {
    state.vidSize = found.dataset.size;
    $("vid-ratio-group")?.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.size === state.vidSize));
  }
  found.scrollIntoView?.({ inline: "nearest", block: "nearest" });
  return true;
}

export function setVideoIntent(intent, { autoSwitchPreset = true } = {}) {
  const norm = ["t2v", "i2v", "ref2v"].includes(intent) ? intent : "t2v";
  state.vidIntent = norm;
  $("vid-intent-tabs")?.querySelectorAll("button[data-vid-intent]").forEach((btn) => {
    const active = btn.dataset.vidIntent === norm;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  if (autoSwitchPreset) {
    const curCaps = resolveMediaCapabilities("video", $("vid-node")?.value || "", $("vid-model")?.value || "");
    if (norm === "ref2v" && curCaps.max_reference_images <= 1) {
      selectVideoChipForCapabilities((c) => c.max_reference_images > 1);
    } else if (norm === "i2v" && curCaps.max_reference_images < 1) {
      selectVideoChipForCapabilities((c) => c.max_reference_images >= 1);
    }
  }
  syncStudioCapabilities();
}

function getRefArray(kind) {
  return kind === "image" ? state.imgRefs : state.vidRefs;
}

export function renderStudioRefs(kind) {
  const refs = getRefArray(kind);
  const p = $(kind === "image" ? "img-ref-preview" : "vid-ref-preview");
  if (!p) return;
  if (!refs.length) {
    p.classList.add("hidden");
    p.innerHTML = "";
    syncStudioCapabilities();
    return;
  }
  p.classList.remove("hidden");
  const isSingleVid = kind === "video" && refs.length === 1;
  const countBadge = `<span class="pill">${refs.length} / ${MAX_REF_IMAGES}</span>`;
  const itemsHtml = refs
    .map((r, i) => {
      const isLastFrame = r.artifactRef?.role === "last_frame";
      const isLocalArtifact = Boolean(r.artifactRef);
      const tag = isLastFrame
        ? escapeHtml(
            r.sourceLabel ||
              t("studio.inherited_last_frame", { id: shortJobTag(r.artifactRef.job_id) }, `继承尾帧 · ${shortJobTag(r.artifactRef.job_id)}`)
          )
        : isSingleVid
        ? escapeHtml(t("studio.first_frame_ref", "首帧 / 参考图"))
        : `&lt;Picture ${i + 1}&gt;`;
      const hasDims = r.width > 0 && r.height > 0;
      const isLowRes = kind === "image" && hasDims && Math.min(r.width, r.height) < MIN_RECOMMENDED_REF_SHORT_EDGE;
      const dimBadge = hasDims
        ? `<span class="ref-dim${isLowRes ? " is-lowres" : ""}" title="${escapeAttr(
            isLowRes
              ? t("studio.ref_low_res_tip", "短边低于 768px，全身景别可能掉脸；建议先生成 1024² 高清头脸锚")
              : `${r.width}×${r.height}`
          )}">${r.width}×${r.height}${isLowRes ? ` · ${escapeHtml(t("studio.ref_low_res_badge", "低清"))}` : ""}</span>`
        : "";
      const thumbSrc = safeUrl(r.previewUrl || r.dataUrl || "");
      const thumbHtml = thumbSrc
        ? `<img src="${escapeAttr(thumbSrc)}" alt="${escapeAttr(r.name)}" onerror="this.classList.add('hidden')" />`
        : `<span class="ref-icon-badge" aria-hidden="true">${isLastFrame ? "⏭" : "▣"}</span>`;
      const localChip =
        isLocalArtifact && !isLastFrame
          ? `<span class="pill">${escapeHtml(t("studio.ref_local_badge", "本地归档"))}</span>`
          : "";
      return `<div class="ref-item${isLastFrame ? " is-last-frame" : ""}" data-ref-idx="${i}">
        ${thumbHtml}
        <span class="pill pill-amber">${tag}</span>
        ${localChip}
        <span class="ref-item-name" title="${escapeAttr(r.name)}">${escapeHtml(r.name)}</span>
        ${dimBadge}
        ${refs.length > 1 ? `<button type="button" class="ref-move-btn" data-ref-move="${kind}:${i}:-1" ${i === 0 ? "disabled" : ""} aria-label="Move left">‹</button>` : ""}
        ${refs.length > 1 ? `<button type="button" class="ref-move-btn" data-ref-move="${kind}:${i}:1" ${i === refs.length - 1 ? "disabled" : ""} aria-label="Move right">›</button>` : ""}
        <button type="button" class="link-btn" data-ref-rm="${kind}:${i}" aria-label="${escapeAttr(t("action.remove", "移除"))}">×</button>
      </div>`;
    })
    .join("");
  const clearAllBtn =
    refs.length > 1
      ? `<button type="button" class="link-btn" data-ref-clear="${kind}">${escapeHtml(t("action.clear", "清空"))}</button>`
      : "";
  p.innerHTML = countBadge + itemsHtml + clearAllBtn;
  syncStudioCapabilities();
}

export function clearStudioRef(kind) {
  if (kind === "image") {
    state.imgRefs = [];
    if ($("img-ref-file")) $("img-ref-file").value = "";
  } else {
    state.vidRefs = [];
    if ($("vid-ref-file")) $("vid-ref-file").value = "";
  }
  renderStudioRefs(kind);
}

export function addStudioRefDataUrl(kind, dataUrl, filename = "ref.png") {
  if (!dataUrl || !String(dataUrl).startsWith("data:image/")) return;
  const refs = getRefArray(kind);
  if (refs.length >= MAX_REF_IMAGES) {
    showToast({
      message: t("studio.max_refs_reached", { max: MAX_REF_IMAGES }, `最多支持 ${MAX_REF_IMAGES} 张参考图`),
      type: "info",
    });
    return;
  }
  const item = { name: filename || `ref-${refs.length + 1}.png`, dataUrl, previewUrl: dataUrl, width: 0, height: 0 };
  refs.push(item);
  if (kind === "video") {
    setVideoIntent(refs.length > 1 ? "ref2v" : "i2v", { autoSwitchPreset: true });
  }
  renderStudioRefs(kind);
  probeDataUrlDimensions(dataUrl).then(({ width, height }) => {
    if (width && height) {
      item.width = width;
      item.height = height;
      renderStudioRefs(kind);
    }
  });
}

async function addStudioRefFiles(kind, fileList) {
  const refs = getRefArray(kind);
  const remaining = Math.max(0, MAX_REF_IMAGES - refs.length);
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (!files.length) return;
  if (remaining <= 0) {
    showToast({
      message: t("studio.max_refs_reached", { max: MAX_REF_IMAGES }, `最多支持 ${MAX_REF_IMAGES} 张参考图`),
      type: "info",
    });
    return;
  }
  for (const f of files.slice(0, remaining)) {
    try {
      const dataUrl = await readFileAsDataUrl(f);
      const dims = await probeDataUrlDimensions(dataUrl);
      refs.push({
        name: f.name || "pasted.png",
        dataUrl,
        previewUrl: dataUrl,
        width: dims.width,
        height: dims.height,
      });
    } catch {
      showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
    }
  }
  if (kind === "video" && refs.length) {
    setVideoIntent(refs.length > 1 ? "ref2v" : "i2v", { autoSwitchPreset: true });
  }
  renderStudioRefs(kind);
}

export function setVideoRefFrame(dataUrl, label) {
  state.vidRefs = [{ name: label, dataUrl, previewUrl: dataUrl }];
  setVideoIntent("i2v", { autoSwitchPreset: true });
  renderStudioRefs("video");
}

function galleryStageId(modality) {
  return modality === "image" ? "img-preview" : modality === "video" ? "vid-preview" : "music-preview";
}

function renderGalleryError(modality) {
  const resource = `gallery:${modality}`;
  const load = getLoadState(resource);
  const title = modality === "image"
    ? t("error.gallery_image_title", "无法加载作品画廊")
    : modality === "video"
    ? t("error.gallery_video_title", "无法加载视频放映台")
    : t("error.gallery_music_title", "无法加载音乐作品");
  renderLoadNotice($(`${modality}-gallery-error`), load.error, { resource, title, cached: load.hasValue });
}

export function renderGalleryLocaleRefresh(modality) {
  renderGalleryError(modality);
  const items = state.galleryItems[modality];
  if (items && !state.activeJobs[modality]) {
    renderGalleryItems(modality, items.filter((it) => !state.pendingDeletedJobIds.has(it.job_id)));
  }
}

export async function refreshGallery(modality) {
  const resource = `gallery:${modality}`;
  const finish = beginLoad(resource);
  const pg = getGalleryPaging(modality);
  let data;
  let items;
  try {
    data = await apiJson(buildGalleryUrl(modality, 0));
    if (!Array.isArray(data?.items)) throw new Error("Invalid gallery items");
    items = data.items.filter((it) => !state.pendingDeletedJobIds.has(it.job_id));
  } catch (error) {
    if (finish(error)) renderGalleryError(modality);
    return;
  }
  if (!finish()) return;
  pg.total = Number.isFinite(Number(data.total)) ? Number(data.total) : items.length;
  pg.hasMore = Boolean(data.has_more);
  pg.nextOffset = Number.isFinite(Number(data.next_offset)) ? Number(data.next_offset) : items.length;
  pg.loadingMore = false;
  state.galleryItems[modality] = items;
  for (const item of items) state.galleryById[item.job_id] = item;
  renderGalleryError(modality);
  renderGalleryItems(modality, items);
}

async function loadMoreGallery(modality) {
  const pg = getGalleryPaging(modality);
  if (!pg.hasMore || pg.loadingMore) return;
  pg.loadingMore = true;
  const stage = $(galleryStageId(modality));
  const btn = stage?.querySelector(`[data-gallery-load-more="${modality}"]`);
  if (btn) {
    btn.disabled = true;
    btn.textContent = bi("加载中...", "Loading...");
  }
  try {
    const data = await apiJson(buildGalleryUrl(modality, pg.nextOffset));
    if (!Array.isArray(data?.items)) throw new Error("Invalid gallery items");
    const existing = Array.isArray(state.galleryItems[modality]) ? state.galleryItems[modality] : [];
    const seen = new Set(existing.map((it) => it.job_id));
    const appended = [];
    for (const it of data.items) {
      if (!it?.job_id || state.pendingDeletedJobIds.has(it.job_id) || seen.has(it.job_id)) continue;
      seen.add(it.job_id);
      state.galleryById[it.job_id] = it;
      appended.push(it);
    }
    const merged = existing.concat(appended);
    pg.total = Number.isFinite(Number(data.total)) ? Number(data.total) : merged.length;
    pg.hasMore = Boolean(data.has_more);
    pg.nextOffset = Number.isFinite(Number(data.next_offset))
      ? Number(data.next_offset)
      : pg.nextOffset + data.items.length;
    state.galleryItems[modality] = merged;
    renderGalleryItems(modality, merged);
  } catch (err) {
    showToast({ message: submissionError(err), type: "error" });
    if (btn && btn.isConnected) {
      btn.disabled = false;
      btn.textContent = bi("加载更多", "Load More");
    }
  } finally {
    pg.loadingMore = false;
  }
}

function ensureGalleryShell(modality, stage) {
  let toolbar = stage.querySelector(`[data-gallery-toolbar="${modality}"]`);
  let body = stage.querySelector(`[data-gallery-body="${modality}"]`);
  if (toolbar && body) {
    syncGalleryToolbar(modality, toolbar);
    return body;
  }

  stage.innerHTML = "";
  toolbar = document.createElement("div");
  toolbar.className = "gallery-toolbar";
  toolbar.dataset.galleryToolbar = modality;
  toolbar.style.cssText =
    "display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:12px;";
  toolbar.innerHTML = `<div class="inline-actions" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <div class="seg-mini" data-gallery-scope-group="${escapeAttr(modality)}">
        <button type="button" class="seg-btn active" data-gallery-scope="${escapeAttr(modality)}"></button>
        <button type="button" class="seg-btn" data-gallery-scope="all"></button>
      </div>
      <span class="pill" data-gallery-count style="display:none;"></span>
    </div>
    <div class="inline-actions" style="display:flex;align-items:center;gap:6px;">
      <input type="search" data-gallery-search="${escapeAttr(modality)}" autocomplete="off" spellcheck="false"
        style="padding:5px 10px;border-radius:8px;border:1px solid var(--line,rgba(128,128,128,0.28));background:var(--surface-2,transparent);color:inherit;font-size:12px;min-width:190px;max-width:260px;" />
      <button type="button" class="link-btn hidden" data-gallery-search-clear="${escapeAttr(modality)}">×</button>
    </div>`;

  body = document.createElement("div");
  body.className = "gallery-body";
  body.dataset.galleryBody = modality;

  stage.appendChild(toolbar);
  stage.appendChild(body);

  const pg = getGalleryPaging(modality);
  const scopeGroup = toolbar.querySelector(`[data-gallery-scope-group="${modality}"]`);
  scopeGroup?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-gallery-scope]");
    if (!btn) return;
    const nextScope = btn.dataset.galleryScope || modality;
    if (pg.scope === nextScope) return;
    pg.scope = nextScope;
    syncGalleryToolbar(modality, toolbar);
    refreshGallery(modality);
  });

  const searchInput = toolbar.querySelector(`input[data-gallery-search="${modality}"]`);
  const clearBtn = toolbar.querySelector(`button[data-gallery-search-clear="${modality}"]`);
  searchInput?.addEventListener("input", () => {
    pg.q = searchInput.value;
    clearBtn?.classList.toggle("hidden", !pg.q.trim());
    if (pg.debounceTimer) clearTimeout(pg.debounceTimer);
    pg.debounceTimer = setTimeout(() => {
      pg.debounceTimer = null;
      refreshGallery(modality);
    }, 220);
  });
  clearBtn?.addEventListener("click", () => {
    if (pg.debounceTimer) {
      clearTimeout(pg.debounceTimer);
      pg.debounceTimer = null;
    }
    pg.q = "";
    if (searchInput) searchInput.value = "";
    clearBtn.classList.add("hidden");
    refreshGallery(modality);
  });

  body.addEventListener("click", (e) => {
    const loadBtn = e.target.closest(`[data-gallery-load-more="${modality}"]`);
    if (loadBtn) {
      loadMoreGallery(modality);
      return;
    }
    const resetBtn = e.target.closest(`[data-gallery-reset-search="${modality}"]`);
    if (resetBtn) {
      pg.q = "";
      if (searchInput) searchInput.value = "";
      clearBtn?.classList.add("hidden");
      refreshGallery(modality);
    }
  });

  syncGalleryToolbar(modality, toolbar);
  return body;
}

function syncGalleryToolbar(modality, toolbar) {
  const pg = getGalleryPaging(modality);
  const ownBtn = toolbar.querySelector(`button[data-gallery-scope="${modality}"]`);
  const allBtn = toolbar.querySelector('button[data-gallery-scope="all"]');
  if (ownBtn) {
    ownBtn.textContent =
      modality === "image"
        ? bi("图片", "Images")
        : modality === "video"
        ? bi("视频", "Videos")
        : modalityLabel(modality);
    ownBtn.classList.toggle("active", pg.scope === modality);
  }
  if (allBtn) {
    allBtn.textContent = bi("全部", "All");
    allBtn.classList.toggle("active", pg.scope === "all");
  }
  const searchInput = toolbar.querySelector(`input[data-gallery-search="${modality}"]`);
  if (searchInput) {
    searchInput.placeholder = bi("搜索提示词、模型或任务 ID...", "Search prompts, models, job IDs...");
    if (document.activeElement !== searchInput && searchInput.value !== pg.q) {
      searchInput.value = pg.q;
    }
  }
  const clearBtn = toolbar.querySelector(`button[data-gallery-search-clear="${modality}"]`);
  clearBtn?.classList.toggle("hidden", !String(pg.q || "").trim());

  const countEl = toolbar.querySelector("[data-gallery-count]");
  if (countEl) {
    const shown = (state.galleryItems[modality] || []).length;
    if (pg.total > 0) {
      countEl.textContent = pg.total > shown ? `${shown} / ${pg.total}` : `${pg.total}`;
      countEl.style.display = "";
    } else {
      countEl.style.display = "none";
    }
  }
}

function renderGalleryCard(stageModality, it) {
  const itemMod = String(it.modality || stageModality).toLowerCase();
  const isVideo = itemMod === "video";
  const isAudio = itemMod === "music" || itemMod === "tts" || itemMod === "voice";
  const mediaUrl = safeUrl(it.media_url);
  const thumbUrl = it.thumb_url ? safeUrl(it.thumb_url) : "";
  const isPortrait = isVideo && it.width && it.height && Number(it.height) > Number(it.width);
  const mediaClass = isVideo
    ? `asset-media is-video ${isPortrait ? "is-portrait" : "is-landscape"}`
    : "asset-media";

  let media;
  if (isAudio) {
    media = `<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:18px 12px;width:100%;height:100%;min-height:140px;">
      <div style="font-size:26px;opacity:0.75;" aria-hidden="true">♪</div>
      <audio controls preload="none" src="${escapeAttr(mediaUrl)}" style="width:100%;max-width:260px;"></audio>
    </div>`;
  } else if (!isVideo) {
    media = `<button type="button" class="img-preview-trigger" data-image-lightbox="${escapeAttr(it.job_id)}" aria-label="${escapeAttr(t("lightbox.image_title", "图片预览"))}"><img src="${escapeAttr(thumbUrl || mediaUrl)}" loading="lazy" decoding="async" onerror="if(this.dataset.fallback){this.src=this.dataset.fallback;this.dataset.fallback='';}" data-fallback="${escapeAttr(mediaUrl)}" alt="asset" /></button>
      <div class="asset-vignette">
        <button type="button" class="vignette-btn" data-quick-ref="${escapeAttr(it.job_id)}">${escapeHtml(t("action.use_as_ref", "设为参考图"))}</button>
        <button type="button" class="vignette-btn" data-quick-vid-ref="${escapeAttr(it.job_id)}">${escapeHtml(t("action.use_as_video_frame", "用作视频首帧"))}</button>
        <button type="button" class="vignette-btn" data-send-chat-img="${escapeAttr(it.job_id)}">${escapeHtml(t("action.send_to_chat", "发往对话识图"))}</button>
      </div>`;
  } else {
    media = `<button type="button" class="video-poster-trigger" data-video-lightbox="${escapeAttr(it.job_id)}" aria-label="${escapeAttr(t("action.theater_play", "放大播放"))}">
        ${thumbUrl ? `<img src="${escapeAttr(thumbUrl)}" loading="lazy" decoding="async" onerror="this.classList.add('hidden')" alt="video poster" />` : ""}
        <span class="video-poster-play" aria-hidden="true">▶</span>
      </button>`;
  }

  const shortModel = (it.model || "").split("/").pop();
  const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
  const stepsTxt = it.steps ? t("meta.steps_short", { steps: it.steps }, `${it.steps}步`) : "";
  const perf = [dim, stepsTxt, it.gen_sec ? `${it.gen_sec}s` : ""].filter(Boolean).join(" · ");
  const refTag = it.has_input_image ? `<span class="pill pill-amber">${isVideo ? "I2V" : "I2I"}</span>` : "";
  const loraList = Array.isArray(it.loras) && it.loras.length ? it.loras : null;
  let loraTag = "";
  if (loraList) {
    const lbl =
      loraList.length === 1
        ? String(loraList[0].name || "").split("/").pop().replace(/\.safetensors$/i, "")
        : `${loraList.length} LoRA`;
    loraTag = `<span class="pill pill-amber" title="${escapeAttr(it.lora || lbl)}">LoRA: ${escapeHtml(
      lbl.length > 18 ? `${lbl.slice(0, 16)}…` : lbl
    )}</span>`;
  } else if (it.lora) {
    const lbl = String(it.lora).split("/").pop().replace(/\.safetensors$/i, "");
    loraTag = `<span class="pill pill-amber" title="${escapeAttr(it.lora)}">LoRA: ${escapeHtml(
      lbl.length > 18 ? `${lbl.slice(0, 16)}…` : lbl
    )}</span>`;
  }
  const stageList = state.galleryItems[stageModality] || [];
  const comparePartner = !isAudio ? findComparePartner(it, stageList) : null;
  const pickedId = !isAudio ? getPickedCompareJobId(stageModality) : null;
  const isPicked = pickedId === it.job_id;
  const compareActionHtml = isAudio
    ? ""
    : comparePartner
    ? `<button type="button" class="link-btn link-btn-accent" data-compare-pair="${escapeAttr(it.job_id)}|${escapeAttr(comparePartner.job_id)}">${escapeHtml(t("compare.action_ab", "A/B 对比"))}</button>`
    : `<button type="button" class="link-btn ${isPicked ? "link-btn-accent" : ""}" data-compare-pick="${escapeAttr(stageModality)}|${escapeAttr(it.job_id)}">${escapeHtml(
        isPicked ? t("compare.action_picked", "已选 A") : t("compare.action_pick", "对比")
      )}</button>`;
  const pg = getGalleryPaging(stageModality);
  const modBadge =
    pg.scope === "all" ? `<span class="pill">${escapeHtml(modalityLabel(itemMod))}</span>` : "";
  const quickChainActions = isAudio
    ? ""
    : isVideo
    ? `<button type="button" class="link-btn" data-continue-video="${escapeAttr(it.job_id)}">${escapeHtml(t("action.continue_last_frame", "尾帧续拍"))}</button><button type="button" class="link-btn" data-video-lightbox="${escapeAttr(it.job_id)}">${escapeHtml(t("action.theater_play", "放大播放"))}</button>`
    : `<button type="button" class="link-btn" data-quick-vid-ref="${escapeAttr(it.job_id)}">${escapeHtml(t("action.use_as_video_frame", "用作视频首帧"))}</button><button type="button" class="link-btn" data-send-chat-img="${escapeAttr(it.job_id)}">${escapeHtml(t("action.send_to_chat_short", "识图"))}</button>`;

  return `<article class="asset-card ${isPicked ? "is-compare-picked" : ""}" data-asset-card="${escapeAttr(it.job_id)}" data-compare-partner="${escapeAttr(comparePartner?.job_id || "")}" data-compare-picked="${isPicked ? "1" : "0"}">
    <div class="${mediaClass}">${media}</div>
    <div class="asset-body">
      <div class="asset-tags">${modBadge}<span class="pill">${escapeHtml(shortModel)}</span>${refTag}${loraTag}</div>
      <div class="asset-prompt" title="${escapeAttr(it.prompt)}">${escapeHtml(it.prompt || it.job_id)}</div>
      <div class="asset-foot">
        <span>${escapeHtml(perf || it.job_id)}</span>
        <div class="inline-actions">
          ${compareActionHtml}
          ${quickChainActions}
          ${["image", "video", "music"].includes(itemMod) ? `<button type="button" class="link-btn" data-quick-remix="${escapeAttr(it.job_id)}">${escapeHtml(t("action.remix", "复用"))}</button>` : ""}
          <button type="button" class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${escapeHtml(t("action.details", "详情"))}</button>
          <a class="link-btn" href="${escapeAttr(mediaUrl)}" download>${escapeHtml(t("action.download", "下载"))}</a>
          <button type="button" class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="${escapeAttr(stageModality)}">${escapeHtml(t("action.delete", "删除"))}</button>
        </div>
      </div>
    </div>
  </article>`;
}

function renderGalleryItems(modality, items) {
  const stage = $(galleryStageId(modality));
  if (!stage) return;
  if (modality === "music") {
    renderMusicStage(items);
    return;
  }

  const imageIds = items
    .filter((it) => String(it.modality || modality).toLowerCase() === "image")
    .map((it) => it.job_id);
  if (modality === "image" || imageIds.length) {
    state.imageGalleryIds = imageIds;
  }

  const pg = getGalleryPaging(modality);
  const body = ensureGalleryShell(modality, stage);

  if (!items.length) {
    if (String(pg.q || "").trim()) {
      body.innerHTML = `<div class="empty-canvas">
        <div class="empty-title">${escapeHtml(bi("未找到匹配的作品", "No matching assets"))}</div>
        <div class="empty-sub">${escapeHtml(bi(`没有与「${pg.q.trim()}」匹配的历史作品。`, `No gallery assets matched "${pg.q.trim()}".`))}</div>
        <div style="margin-top:10px;"><button type="button" class="btn-soft" data-gallery-reset-search="${escapeAttr(modality)}">${escapeHtml(bi("清空搜索", "Clear search"))}</button></div>
      </div>`;
      return;
    }
    const titleKey = modality === "image" ? "image.gallery_title" : "video.gallery_title";
    const fallbackTitle = modality === "image" ? "作品画廊" : "视频放映台";
    body.innerHTML = `<div class="empty-canvas"><div class="empty-title">${escapeHtml(t(titleKey, fallbackTitle))}</div><div class="empty-sub">${escapeHtml(t("gallery.empty_sub", "暂无本地归档资产。"))}</div></div>`;
    return;
  }

  const loadMoreHtml = pg.hasMore
    ? `<div class="gallery-load-more" style="display:flex;justify-content:center;padding:16px 0 4px;">
        <button type="button" class="btn-soft" data-gallery-load-more="${escapeAttr(modality)}">${escapeHtml(
          bi(`加载更多 (${items.length} / ${pg.total})`, `Load More (${items.length} / ${pg.total})`)
        )}</button>
      </div>`
    : "";

  const arriveId = pendingArrivalJobId[modality];
  const existingGrid = body.querySelector(":scope > .gallery-grid");

  // Patch existing gallery grid in place so existing cards never blink on new arrival
  if (existingGrid) {
    const existingMap = new Map();
    for (const card of existingGrid.querySelectorAll(":scope > article.asset-card[data-asset-card]")) {
      existingMap.set(card.dataset.assetCard, card);
    }
    const nextIds = new Set(items.map((it) => String(it.job_id)));
    for (const [id, node] of existingMap.entries()) {
      if (!nextIds.has(id)) {
        node.remove();
        existingMap.delete(id);
      }
    }

    const tpl = document.createElement("template");
    let cursorNode = existingGrid.firstElementChild;
    for (const it of items) {
      const id = String(it.job_id);
      let card = existingMap.get(id);
      const partnerId = findComparePartner(it, items)?.job_id || "";
      const pickedStr = getPickedCompareJobId(modality) === id ? "1" : "0";
      const needsRefresh =
        !card ||
        card.dataset.comparePartner !== partnerId ||
        card.dataset.comparePicked !== pickedStr;
      if (needsRefresh) {
        tpl.innerHTML = renderGalleryCard(modality, it).trim();
        const fresh = tpl.content.firstElementChild;
        if (card && fresh) {
          card.replaceWith(fresh);
          if (cursorNode === card) cursorNode = fresh;
        }
        card = fresh;
      }
      if (!card) continue;
      if (card !== cursorNode) {
        existingGrid.insertBefore(card, cursorNode || null);
      } else {
        cursorNode = cursorNode.nextElementSibling;
      }
      if (arriveId && id === String(arriveId)) {
        pendingArrivalJobId[modality] = null;
        card.classList.remove("asset-card-entering");
        void card.offsetWidth;
        card.classList.add("asset-card-entering");
        const clearArrive = () => card.classList.remove("asset-card-entering");
        card.addEventListener("animationend", clearArrive, { once: true });
        window.setTimeout(clearArrive, 420);
      }
    }

    const existingMore = body.querySelector(":scope > .gallery-load-more");
    if (loadMoreHtml) {
      if (existingMore) {
        existingMore.outerHTML = loadMoreHtml;
      } else {
        body.insertAdjacentHTML("beforeend", loadMoreHtml);
      }
    } else if (existingMore) {
      existingMore.remove();
    }
    return;
  }

  const cardsHtml = items.map((it) => renderGalleryCard(modality, it)).join("");
  body.innerHTML = `<div class="gallery-grid">${cardsHtml}</div>${loadMoreHtml}`;
  if (arriveId) {
    pendingArrivalJobId[modality] = null;
    const arrivedCard = body.querySelector(`article.asset-card[data-asset-card="${CSS.escape(String(arriveId))}"]`);
    if (arrivedCard) {
      arrivedCard.classList.add("asset-card-entering");
      const clearArrive = () => arrivedCard.classList.remove("asset-card-entering");
      arrivedCard.addEventListener("animationend", clearArrive, { once: true });
      window.setTimeout(clearArrive, 420);
    }
  }
}

export function openVideoLightbox(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  state.currentVideoLightboxJobId = jobId;
  const video = $("lightbox-video");
  const shortModel = (it.model || "").split("/").pop();
  const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
  $("lightbox-meta-pill").textContent = [shortModel, dim].filter(Boolean).join(" · ");
  $("lightbox-caption").textContent = it.prompt || "";
  $("btn-lightbox-download").href = safeUrl(it.media_url);
  video.src = safeUrl(it.media_url);
  openModal("video-lightbox", {
    focusEl: $("btn-lightbox-close"),
    onClose: () => {
      state.currentVideoLightboxJobId = null;
      video.pause();
      video.removeAttribute("src");
      video.load();
    },
  });
  video.play().catch(() => {});
}

export function closeVideoLightbox() {
  closeModal("video-lightbox");
}

function renderImageLightboxAt(idx) {
  const ids = state.imageGalleryIds;
  if (!ids.length) return;
  const normalized = ((idx % ids.length) + ids.length) % ids.length;
  const jobId = ids[normalized];
  const it = state.galleryById[jobId];
  if (!it) return;
  state.imageLightboxIndex = normalized;

  const shortModel = (it.model || "").split("/").pop();
  const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
  const steps = it.steps ? t("meta.steps_short", { steps: it.steps }, `${it.steps}步`) : "";
  $("img-lightbox-counter").textContent = `${normalized + 1} / ${ids.length}`;
  $("img-lightbox-meta-pill").textContent = [shortModel, dim, steps].filter(Boolean).join(" · ");
  $("img-lightbox-caption").textContent = it.prompt || it.job_id;
  $("btn-img-lightbox-download").href = safeUrl(it.media_url);
  $("lightbox-image").src = safeUrl(it.media_url);
  $("btn-img-lightbox-prev").disabled = ids.length <= 1;
  $("btn-img-lightbox-next").disabled = ids.length <= 1;
}

export function openImageLightbox(jobId) {
  let idx = state.imageGalleryIds.indexOf(jobId);
  if (idx < 0) {
    state.imageGalleryIds = [jobId];
    idx = 0;
  }
  renderImageLightboxAt(idx);
  openModal("image-lightbox", {
    focusEl: $("btn-img-lightbox-close"),
    onClose: () => {
      $("lightbox-image")?.removeAttribute("src");
    },
  });
}

export function stepImageLightbox(delta) {
  if (!isModalOpen("image-lightbox") || state.imageGalleryIds.length <= 1) return;
  renderImageLightboxAt(state.imageLightboxIndex + delta);
}

export function closeImageLightbox() {
  closeModal("image-lightbox");
}

async function fetchUrlAsDataUrl(url) {
  const resp = await fetch(url, { credentials: "same-origin", headers: authHeaders() });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const blob = await resp.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("toast.image_read_failed", "读取图片失败")));
    reader.readAsDataURL(blob);
  });
}

export async function useJobImageAsRef(jobId, targetModality = "image") {
  let it = state.galleryById[jobId];
  if (!it) {
    try {
      const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      const mediaUrl = (Array.isArray(job.artifacts) && job.artifacts[0]) || job.artifact_path || "";
      it = { job_id: jobId, media_url: mediaUrl, thumb_url: mediaUrl ? `${mediaUrl}?thumb=1` : "" };
    } catch {
      it = null;
    }
  }
  if (!it?.media_url) {
    showToast({ message: t("toast.ref_failed", "设为参考图失败"), type: "error" });
    return;
  }
  const refs = getRefArray(targetModality);
  if (refs.length >= MAX_REF_IMAGES) {
    showToast({
      message: t("studio.max_refs_reached", { max: MAX_REF_IMAGES }, `最多支持 ${MAX_REF_IMAGES} 张参考图`),
      type: "info",
    });
    return;
  }
  const filename = extractArtifactFilename(it.media_url);
  const previewUrl = safeUrl(it.thumb_url || it.media_url);
  const artifactRef = { job_id: jobId, role: "image", ...(filename ? { filename } : {}) };
  refs.push({
    name: filename || `${jobId}.png`,
    previewUrl,
    artifactRef,
    width: Number(it.width) || 0,
    height: Number(it.height) || 0,
  });
  closeImageLightbox();
  hooks.switchView(targetModality);
  if (targetModality === "video") {
    setVideoIntent(refs.length > 1 ? "ref2v" : "i2v", { autoSwitchPreset: true });
  }
  renderStudioRefs(targetModality);
  $(targetModality === "image" ? "img-prompt" : "vid-prompt")?.focus();
  showToast({
    message:
      targetModality === "video"
        ? t("toast.video_frame_added", "已设为视频首帧参考（零上传引用）")
        : t("toast.ref_added", "已添加到参考图"),
    type: "ok",
    durationMs: 2200,
  });
}

export async function sendJobImageToChat(jobId) {
  const it = state.galleryById[jobId];
  if (!it?.media_url) return;
  try {
    const dataUrl = await fetchUrlAsDataUrl(safeUrl(it.media_url));
    closeImageLightbox();
    hooks.switchView("chat");
    hooks.setAttachedImage(dataUrl, `${jobId}.png`);
    requestAnimationFrame(() => $("chat-input")?.focus());
    showToast({ message: t("toast.sent_to_chat", "已将图片附加到对话"), type: "ok", durationMs: 2200 });
  } catch (err) {
    showToast({ message: err.message || t("toast.image_read_failed", "读取图片失败"), type: "error" });
  }
}

export async function continueFromVideoLastFrame(jobId) {
  let it = state.galleryById[jobId];
  if (!it) {
    try {
      const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      const mediaUrl = (Array.isArray(job.artifacts) && job.artifacts[0]) || job.artifact_path || "";
      it = { job_id: jobId, media_url: mediaUrl, thumb_url: mediaUrl ? `${mediaUrl}?thumb=1` : "" };
    } catch {
      it = null;
    }
  }
  if (!it?.media_url) {
    showToast({ message: t("toast.video_load_failed", "无法加载视频以提取尾帧"), type: "error" });
    return;
  }
  const filename = extractArtifactFilename(it.media_url);
  const shortId = shortJobTag(jobId);
  state.vidRefs = [
    {
      name: `${shortId}-last-frame.png`,
      previewUrl: it.thumb_url ? safeUrl(it.thumb_url) : "",
      artifactRef: {
        job_id: jobId,
        role: "last_frame",
        ...(filename ? { filename } : {}),
      },
      width: Number(it.width) || 0,
      height: Number(it.height) || 0,
      sourceLabel: t("studio.inherited_last_frame", { id: shortId }, `继承尾帧 · ${shortId}`),
    },
  ];
  closeVideoLightbox();
  hooks.switchView("video");
  setVideoIntent("i2v", { autoSwitchPreset: true });
  renderStudioRefs("video");
  $("vid-prompt")?.focus();
  showToast({
    message: t("toast.last_frame_chained", "已关联尾帧续镜，提交时由服务端自动提取尾帧"),
    type: "ok",
    durationMs: 2400,
  });
}

export function openMetaModal(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  state.currentMetaJobId = jobId;
  const m = it.metadata || {};
  const dim = it.width && it.height ? `${it.width} × ${it.height}` : "-";
  const pairs = [
    [t("meta.field_model", "模型"), it.model],
    [t("meta.field_node", "执行节点"), it.node],
    [t("meta.field_job_id", "任务编号"), it.job_id],
    [t("meta.field_created", "创建时间"), (it.created_at || "").replace("T", " ").slice(0, 19)],
    [t("meta.field_resolution", "分辨率"), dim],
    [
      t("meta.field_steps_cfg", "步数 / CFG"),
      [it.steps != null ? `${it.steps}` : null, it.guidance != null ? `CFG ${it.guidance}` : null].filter(Boolean).join(" · ") || "-",
    ],
    [t("meta.field_seed", "随机种子"), it.seed != null ? String(it.seed) : "-"],
    [
      t("meta.field_duration", "耗时"),
      [
        it.load_sec != null ? `${t("meta.load_sec", "加载")} ${it.load_sec}s` : null,
        it.gen_sec != null ? `${t("meta.gen_sec", "生成")} ${it.gen_sec}s` : null,
        it.warm_hit ? t("meta.warm_hit", "热命中") : null,
      ]
        .filter(Boolean)
        .join(" · ") || (it.duration_ms ? `${(it.duration_ms / 1000).toFixed(1)}s` : "-"),
    ],
    [
      t("meta.field_vram", "显存 / 功耗"),
      [it.peak_vram_mb ? `${Math.round(it.peak_vram_mb)} MiB` : null, it.avg_power_w ? `${it.avg_power_w.toFixed(0)} W` : null]
        .filter(Boolean)
        .join(" · ") || "-",
    ],
    [
      t("meta.field_lora", "LoRA / 量化"),
      [
        Array.isArray(it.loras) && it.loras.length
          ? it.loras.map((l) => `${l.name} (${l.scale})`).join(" + ")
          : it.lora
          ? it.lora_scale != null
            ? `${it.lora} (${it.lora_scale})`
            : it.lora
          : t("meta.none", "无"),
        m.quant ? `Quant: ${m.quant}` : null,
      ]
        .filter(Boolean)
        .join(" · "),
    ],
  ];
  if (it.modality === "video") {
    pairs.push([t("meta.field_frames_fps", "帧数 / 帧率"), `${it.num_frames || "-"} · ${it.fps || "-"} fps`]);
  }
  if (it.has_input_image) {
    const strFmt = it.strength != null ? Number(it.strength).toFixed(2) : "0.65";
    pairs.push([
      t("meta.field_ref_mode", "参考图模式"),
      it.modality === "image" ? `I2I (${strFmt})` : "I2V",
    ]);
  }

  const gridHtml = `<div class="meta-grid">${pairs
    .map(([k, v]) => `<div class="meta-kv"><span class="meta-k">${escapeHtml(k)}</span><span class="meta-v">${escapeHtml(v)}</span></div>`)
    .join("")}</div>`;
  const safeRefUrl = it.ref_image_url ? safeUrl(it.ref_image_url) : "";
  const refHtml = safeRefUrl
    ? `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("meta.ref_image", "参考原图"))}</div><img class="meta-ref-thumb" src="${escapeAttr(safeRefUrl)}" alt="ref" /></div>`
    : "";
  const promptHtml = `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("meta.prompt", "提示词"))}</div><div class="meta-text-block">${escapeHtml(it.prompt || "-")}</div></div>`;
  const lyricsHtml = m.lyrics
    ? `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("music.lyrics_label", "结构化歌词"))}</div><div class="meta-text-block">${escapeHtml(m.lyrics)}</div></div>`
    : "";
  const negHtml = it.negative_prompt
    ? `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("studio.neg_prompt", "负向提示词"))}</div><div class="meta-text-block">${escapeHtml(it.negative_prompt)}</div></div>`
    : "";

  $("meta-body").innerHTML = gridHtml + refHtml + promptHtml + lyricsHtml + negHtml;
  const isMusic = it.modality === "music";
  $("meta-music-format-wrap").classList.toggle("hidden", !isMusic);
  $("btn-meta-download").classList.toggle("hidden", isMusic);
  if (isMusic) {
    const sel = $("meta-music-format");
    sel.value = "flac";
    sel.dataset.baseUrl = safeUrl(it.media_url);
    $("btn-meta-music-download").href = buildAudioDownloadUrl(safeUrl(it.media_url), "flac");
  } else {
    $("btn-meta-download").href = safeUrl(it.media_url);
  }
  $("btn-meta-reuse").classList.toggle("hidden", !["image", "video", "music"].includes(it.modality));
  openModal("meta-modal", { focusEl: $("btn-meta-close") });
}

/* --- Job Detail Modal & Fetch Retry (Task G-web) --- */
export async function retryFetchJob(jobId) {
  if (!jobId) return { ok: false };
  try {
    const updated = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/fetch`, { method: "POST", body: "{}" });
    showToast({ message: t("toast.fetch_retry_ok", "已成功重新取回成品"), type: "ok", durationMs: 2800 });
    const mod = String(updated?.modality || "").toLowerCase();
    if (["image", "video", "music"].includes(mod)) {
      await refreshGallery(mod);
    } else if (mod === "workflow" && state.activeView === "models") {
      await hooks.refreshWorkflows();
    }
    hooks.markOverviewDirty();
    if (isModalOpen("job-detail-modal") && state.currentJobDetailId === jobId) {
      openJobDetailModal(updated);
    }
    return { ok: true, job: updated };
  } catch (err) {
    if (err?.status === 410) {
      showToast({ message: t("toast.fetch_expired", "远端成品已过期，无法重新取回"), type: "error", durationMs: 4200 });
      if (isModalOpen("job-detail-modal") && state.currentJobDetailId === jobId) {
        try {
          const fresh = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
          openJobDetailModal(fresh);
        } catch {
          // noop
        }
      }
    } else if (err?.status === 409) {
      showToast({ message: t("toast.fetch_in_progress", "该任务正在取回或已完成"), type: "info", durationMs: 3200 });
    } else {
      showToast({ message: err.message || t("toast.fetch_retry_failed", "重新取回失败"), type: "error", durationMs: 4200 });
    }
    return { ok: false, error: err };
  }
}

export function openJobDetailModal(job) {
  if (!job || typeof job !== "object") return;
  const jid = job.id || job.job_id || "";
  state.currentJobDetailId = jid;

  const statusNorm = normalizeStatusKey(job.status || "failed");
  const delivery = job.delivery_state ? normalizeStatusKey(job.delivery_state) : "";
  const isRetryable = Boolean(job.fetch_retryable || delivery === "fetch_failed");
  const isActive = isActiveJobStatus(statusNorm);
  const artifacts = Array.isArray(job.artifacts)
    ? job.artifacts
    : job.artifact_path
    ? [job.artifact_path]
    : [];

  const pairs = [
    [t("meta.field_job_id", "任务编号"), jid],
    [t("col.modality", "类型"), modalityLabel(job.modality || "")],
    [t("meta.field_node", "执行节点"), job.node || "-"],
    [t("meta.field_model", "模型"), job.model || "-"],
    [t("col.status", "状态"), t(`status.${statusNorm}`, statusNorm)],
    [t("meta.field_created", "创建时间"), (job.created_at || "-").replace("T", " ").slice(0, 19)],
  ];
  if (job.finished_at) {
    pairs.push([t("job.field_finished", "结束时间"), String(job.finished_at).replace("T", " ").slice(0, 19)]);
  }
  if (delivery) {
    pairs.push([t("job.field_delivery", "传输状态"), t(`status.${delivery}`, delivery)]);
  }
  if (job.cleanup_state) {
    pairs.push([t("job.field_cleanup", "显存清理"), String(job.cleanup_state)]);
  }
  if (job.step_info) {
    pairs.push([t("job.field_step", "当前阶段"), String(job.step_info)]);
  }

  const gridHtml = `<div class="meta-grid">${pairs
    .map(([k, v]) => `<div class="meta-kv"><span class="meta-k">${escapeHtml(k)}</span><span class="meta-v">${escapeHtml(v)}</span></div>`)
    .join("")}</div>`;

  const statusBanner =
    delivery === "fetch_failed"
      ? `<div class="probe-banner fail"><div class="probe-banner-head"><span>${escapeHtml(
          t("job.fetch_failed_title", "远端成品回传中断")
        )}</span>${pill("fetch_failed")}</div><div>${escapeHtml(
          t("job.fetch_failed_hint", "远端推理已完成或已缓存成品，可点击「重新取回」直接补拉，无需重跑 GPU。")
        )}</div></div>`
      : job.artifact_missing
      ? `<div class="probe-banner fail"><div>${escapeHtml(t("job.artifact_missing", "本地输出文件已不存在或已被清理。"))}</div></div>`
      : "";

  const errHtml = job.error
    ? `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("job.field_error", "错误信息"))}</div><div class="meta-text-block is-error-block">${escapeHtml(job.error)}</div></div>`
    : "";

  const logsArr = Array.isArray(job.logs) ? job.logs.filter(Boolean) : [];
  const logsHtml = logsArr.length
    ? `<details class="log-toggle"><summary>${escapeHtml(t("studio.runtime_logs", "运行日志"))} (${logsArr.length})</summary><pre class="log-box">${escapeHtml(logsArr.slice(-80).join("\n"))}</pre></details>`
    : "";

  const validArts = !job.artifact_missing ? artifacts.map((u) => safeUrl(u)).filter(Boolean) : [];
  const artHtml = validArts.length
    ? `<div><div class="meta-k" style="margin-bottom:4px">${escapeHtml(t("job.field_artifacts", "输出文件"))}</div><div class="inline-actions">${validArts
        .map(
          (u) =>
            `<a class="btn-soft" href="${escapeAttr(u)}" download>${escapeHtml(extractArtifactFilename(u) || t("action.download", "下载"))}</a>`
        )
        .join("")}</div></div>`
    : "";

  const body = $("job-detail-body");
  if (body) {
    body.innerHTML = statusBanner + gridHtml + errHtml + artHtml + logsHtml;
  }

  const retryBtn = $("btn-job-detail-retry-fetch");
  if (retryBtn) {
    retryBtn.classList.toggle("hidden", !isRetryable);
    retryBtn.disabled = false;
  }
  const cancelBtn = $("btn-job-detail-cancel");
  if (cancelBtn) {
    cancelBtn.classList.toggle("hidden", !isActive);
    cancelBtn.disabled = false;
  }

  openModal("job-detail-modal", { focusEl: isRetryable ? retryBtn : $("btn-job-detail-close") });
}

export async function reuseJobParams(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  const refUrl = it.ref_image_url ? safeUrl(it.ref_image_url) : "";

  if (it.modality === "image") {
    hooks.switchView("image");
    $("img-prompt").value = it.prompt || "";
    $("img-model").value = it.model || "Tongyi-MAI/Z-Image-Turbo";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("img-node").options).some((o) => !o.disabled && o.value === normNode)) $("img-node").value = normNode;
    if (it.steps) $("img-steps").value = it.steps;
    if (it.guidance != null) $("img-guidance").value = it.guidance;
    updateImageStepsHint();
    if (it.seed != null) $("img-seed").value = it.seed;
    if (it.strength != null) $("img-strength").value = Number(it.strength).toFixed(2);
    setStudioLorasFromGalleryItem("image", it);
    $("img-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.imgSize = `${it.width}x${it.height}`;
      $("img-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.imgSize));
    }
    if (refUrl) {
      try {
        const dataUrl = await fetchUrlAsDataUrl(refUrl);
        const dims = await probeDataUrlDimensions(dataUrl);
        state.imgRefs = [{ name: `${jobId}-ref.png`, dataUrl, previewUrl: dataUrl, width: dims.width, height: dims.height }];
        renderStudioRefs("image");
      } catch {
        // non-fatal
      }
    }
    syncStudioCapabilities();
  } else if (it.modality === "video") {
    hooks.switchView("video");
    $("vid-prompt").value = it.prompt || "";
    $("vid-model").value = it.model || "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("vid-node").options).some((o) => !o.disabled && o.value === normNode)) $("vid-node").value = normNode;
    if (it.steps) $("vid-steps").value = it.steps;
    if (it.guidance != null) $("vid-guidance").value = it.guidance;
    if (it.seed != null) $("vid-seed").value = it.seed;
    if (it.num_frames) $("vid-frames").value = it.num_frames;
    if (it.fps) $("vid-fps").value = it.fps;
    setStudioLorasFromGalleryItem("video", it);
    $("vid-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.vidSize = `${it.width}x${it.height}`;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.vidSize));
    }
    if (refUrl) {
      try {
        const dataUrl = await fetchUrlAsDataUrl(refUrl);
        state.vidRefs = [{ name: `${jobId}-ref.png`, dataUrl, previewUrl: dataUrl }];
        setVideoIntent("i2v", { autoSwitchPreset: false });
        renderStudioRefs("video");
      } catch {
        // non-fatal
      }
    }
    syncStudioCapabilities();
  } else if (it.modality === "music") {
    hooks.switchView("music");
    $("music-prompt").value = it.prompt || "";
    if (it.metadata?.lyrics != null) $("music-lyrics").value = it.metadata.lyrics;
    if (typeof it.metadata?.instrumental === "boolean") $("music-instrumental").checked = it.metadata.instrumental;
    if (it.model) {
      state.musicModel = it.model;
      $("music-presets")?.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.model === it.model));
    }
  }
  closeModal("meta-modal");
  showToast({ message: t("toast.params_reused", "已载入全部参数与种子"), type: "ok", durationMs: 2200 });
}

export async function openJobById(jobId) {
  if (!jobId) return;
  const cached = state.galleryById[jobId];
  if (cached) {
    const mod = String(cached.modality || "").toLowerCase();
    if (mod === "image") {
      hooks.switchView("image");
      openImageLightbox(jobId);
      return;
    }
    if (mod === "video") {
      hooks.switchView("video");
      openVideoLightbox(jobId);
      return;
    }
    if (mod === "music") {
      state.selectedMusicJobId = jobId;
      hooks.switchView("music");
      await refreshGallery("music");
      return;
    }
  }

  let job = null;
  try {
    const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    job = data?.job || data;
  } catch (err) {
    hooks.switchView("overview");
    if (state.ledgerCollapsed) {
      state.ledgerCollapsed = false;
      hooks.applyLedgerCollapseState();
    }
    showToast({ message: err?.message || t("job.not_found", "未找到该任务详情"), type: "error" });
    return;
  }

  const mod = String(job?.modality || "").toLowerCase();
  const st = normalizeStatusKey(job?.status || "");
  const delivery = normalizeStatusKey(job?.delivery_state || "");

  if (mod === "download" && isActiveJobStatus(st)) {
    hooks.switchView("models");
    document.querySelector('#models-tabs .seg-tab[data-mtab="local"]')?.click();
    watchCatalogJob(jobId, { isDownload: true });
    $("catalog-job-monitor")?.scrollIntoView({ block: "nearest" });
    return;
  }

  if (
    delivery === "fetch_failed" ||
    st === "failed" ||
    st === "cancelled" ||
    isActiveJobStatus(st) ||
    job?.artifact_missing
  ) {
    openJobDetailModal(job);
    return;
  }

  if (["image", "video", "music"].includes(mod) && st === "succeeded") {
    hooks.switchView(mod);
    await refreshGallery(mod);
    if (state.galleryById[jobId]) {
      if (mod === "image") openImageLightbox(jobId);
      else if (mod === "video") openVideoLightbox(jobId);
      else if (mod === "music") {
        state.selectedMusicJobId = jobId;
        await refreshGallery("music");
      }
      return;
    }
    openJobDetailModal(job);
    return;
  }

  if (["tts", "asr", "voice"].includes(mod)) {
    hooks.switchView("voice");
    const targetTab = mod === "asr" ? "asr" : "tts";
    document.querySelector(`#voice-tabs .seg-tab[data-vtab="${targetTab}"]`)?.click();
    return;
  }

  if (mod === "workflow") {
    hooks.switchView("models");
    document.querySelector('#models-tabs .seg-tab[data-mtab="flows"]')?.click();
    return;
  }

  if (mod === "chat" || mod === "vision") {
    hooks.switchView("chat");
    return;
  }

  openJobDetailModal(job);
}

async function enhancePrompt(modality) {
  const prefix = modality === "image" ? "img" : "vid";
  const promptEl = $(`${prefix}-prompt`);
  const negEl = $(`${prefix}-neg`);
  const modelEl = $(`${prefix}-model`);
  const chatSel = $(`${prefix}-enhance-model`);
  const btn = $(`btn-${prefix}-enhance`);
  const undoBtn = $(`btn-${prefix}-undo-enhance`);
  const metaEl = $(`${prefix}-enhance-meta`);

  const rawPrompt = promptEl.value.trim();
  if (!rawPrompt) {
    metaEl.textContent = t("enhance.need_prompt", "请先输入基础提示词再优化");
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
    promptEl.focus();
    return;
  }

  btn.disabled = true;
  btn.textContent = t("enhance.working", "优化中...");
  metaEl.classList.add("hidden");
  metaEl.classList.remove("is-error");

  try {
    const refs = getRefArray(modality);
    const res = await apiJson("/api/prompts/enhance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: rawPrompt,
        modality,
        target_model: modelEl.value.trim(),
        chat_model: chatSel.value || null,
        has_reference_image: refs.length > 0,
        language: state.locale,
      }),
    });

    const prevNeg = negEl.value;
    const negWasEmpty = !prevNeg.trim();
    state.enhanceUndo[modality] = {
      prompt: promptEl.value,
      neg: prevNeg,
      negFilled: Boolean(negWasEmpty && res.negative_prompt),
    };

    if (res.enhanced_prompt) promptEl.value = res.enhanced_prompt;
    if (negWasEmpty && res.negative_prompt && !negEl.disabled) negEl.value = res.negative_prompt;

    undoBtn.classList.remove("hidden");
    const shortChat = (res.chat_model || "").split("/").pop();
    const sec = res.duration_ms != null ? `${(res.duration_ms / 1000).toFixed(1)}s` : "";
    metaEl.textContent = [shortChat, sec].filter(Boolean).join(" · ");
    metaEl.classList.toggle("hidden", !metaEl.textContent);
  } catch (err) {
    metaEl.textContent = submissionError(err);
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
  } finally {
    btn.disabled = false;
    btn.textContent = t("enhance.btn", "✨ 优化提示词");
  }
}

function undoEnhancePrompt(modality) {
  const prefix = modality === "image" ? "img" : "vid";
  const saved = state.enhanceUndo[modality];
  if (!saved) return;
  $(`${prefix}-prompt`).value = saved.prompt;
  if (saved.negFilled) $(`${prefix}-neg`).value = saved.neg;
  state.enhanceUndo[modality] = null;
  $(`btn-${prefix}-undo-enhance`).classList.add("hidden");
  const metaEl = $(`${prefix}-enhance-meta`);
  metaEl.textContent = "";
  metaEl.classList.add("hidden");
}

function ensureLivePreviewElements(kind, monitorEl) {
  const wrapId = `${kind}-live-preview`;
  let wrap = $(wrapId);
  if (!wrap && monitorEl) {
    wrap = document.createElement("div");
    wrap.id = wrapId;
    wrap.className = "live-preview-stage hidden";
    wrap.innerHTML = `<img id="${escapeAttr(kind)}-live-preview-img" alt="live latent preview"
        style="width:128px;max-height:128px;border-radius:8px;object-fit:cover;display:block;background:rgba(0,0,0,0.08);transition:opacity 120ms ease;" />
      <div style="display:flex;flex-direction:column;gap:4px;min-width:0;">
        <span class="pill pill-amber" id="${escapeAttr(kind)}-live-preview-badge" style="align-self:flex-start;"></span>
        <span style="font-size:12px;opacity:0.75;" id="${escapeAttr(kind)}-live-preview-hint"></span>
      </div>`;
    const logToggle = monitorEl.querySelector(".log-toggle");
    if (logToggle) monitorEl.insertBefore(wrap, logToggle);
    else monitorEl.appendChild(wrap);
  }
  return {
    wrap,
    img: $(`${kind}-live-preview-img`),
    badge: $(`${kind}-live-preview-badge`),
    hint: $(`${kind}-live-preview-hint`),
  };
}

function attachJobMonitor(kind, jobId, els, onDone) {
  if (activeWatchers[kind]) {
    activeWatchers[kind].close();
    activeWatchers[kind] = null;
  }
  if (activeRails[kind]) {
    activeRails[kind].destroy();
    activeRails[kind] = null;
  }
  const rail = createRailController(els.bar, { monitorEl: els.monitor });
  activeRails[kind] = rail;

  els.logs.textContent = "";
  els.step.textContent = t("studio.job_running", { id: jobId }, `任务 ${jobId} 运行中...`);
  els.cancelBtn?.classList.remove("hidden");
  rail.appear(3);
  hooks.updateGlobalJobsBadge?.();

  const previewEls = ensureLivePreviewElements(kind, els.monitor);
  if (previewEls.wrap) previewEls.wrap.classList.add("hidden");
  if (previewEls.img) previewEls.img.removeAttribute("src");

  let previewEs = null;
  const closePreviewEs = () => {
    if (!previewEs) return;
    try {
      previewEs.close();
    } catch {
      // noop
    }
    previewEs = null;
  };
  try {
    previewEs = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
    previewEs.addEventListener("preview", (ev) => {
      try {
        const d = JSON.parse(ev.data || "{}");
        const src = safeUrl(d?.data?.data_url || "");
        if (!/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/]+={0,2}$/.test(src) || !previewEls.wrap || !previewEls.img) return;
        previewEls.img.src = src;
        const step = d?.data?.step;
        const total = d?.data?.total;
        if (previewEls.badge) {
          previewEls.badge.textContent =
            step && total
              ? `${bi("实时预览", "Live Preview")} · ${step}/${total}`
              : bi("实时预览", "Live Preview");
        }
        if (previewEls.hint) {
          previewEls.hint.textContent = bi("采样潜空间预览，成片完成后自动替换", "Latent preview — final render replaces automatically");
        }
        if (previewEls.wrap.classList.contains("hidden")) {
          transitionEnter(previewEls.wrap, { durationMs: 220 });
        }
      } catch {
        // ignore malformed preview frame
      }
    });
    previewEs.addEventListener("done", closePreviewEs);
    previewEs.addEventListener("error", (ev) => {
      if (ev.data) closePreviewEs();
    });
  } catch {
    previewEs = null;
  }

  const baseWatcher = watchJobEvents(jobId, {
    onLog(d) {
      els.logs.textContent += (d.message || "") + "\n";
      els.logs.scrollTop = els.logs.scrollHeight;
    },
    onStatus(d) {
      if (d.message) els.step.textContent = d.message;
      if (d.data?.progress_pct != null) rail.setProgress(d.data.progress_pct);
    },
    onTelemetry(d) {
      if (d.data && els.gpu) {
        els.gpu.textContent = `VRAM ${Math.round(d.data.vram_used_mb)}/${Math.round(d.data.vram_total_mb)} MiB · ${Math.round(d.data.temp_c)}°C · ${Number(d.data.power_w || 0).toFixed(0)}W`;
      }
    },
    onFinish(d) {
      closePreviewEs();
      activeWatchers[kind] = null;
      state.activeJobs[kind] = null;
      els.cancelBtn?.classList.add("hidden");
      const st = normalizeStatusKey(d.data?.status || d.kind || "done");
      els.step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
      hooks.markOverviewDirty();
      hooks.updateGlobalJobsBadge?.();
      if (d.data?.fetch_retryable || d.data?.delivery_state === "fetch_failed") {
        showToast({
          message: t("job.fetch_failed_toast", "远端回传中断，可在任务抽屉点击「重新取回」"),
          type: "error",
          durationMs: 5000,
        });
      }
      if (d.kind === "done") {
        announceMotion(t("motion.rail_done", "任务已完成"));
        rail.complete({
          collapse: true,
          livePreviewEl: previewEls.wrap,
          onCollapseStart: () => {
            pendingArrivalJobId[kind] = jobId;
            onDone(d);
          },
          onSettled: () => {
            if (previewEls.img) previewEls.img.removeAttribute("src");
          },
        });
      } else {
        if (previewEls.wrap && !previewEls.wrap.classList.contains("hidden")) {
          transitionLeave(previewEls.wrap, {
            durationMs: 170,
            onDone: () => {
              if (previewEls.img) previewEls.img.removeAttribute("src");
            },
          });
        } else if (previewEls.img) {
          previewEls.img.removeAttribute("src");
        }
        const cancelled = st === "cancelled";
        announceMotion(
          cancelled
            ? t("motion.rail_cancelled", "任务已取消，当前输入已保留")
            : t("motion.rail_failed", "任务执行失败，当前输入已保留")
        );
        rail.fail({ cancelled });
        onDone(d);
      }
    },
  });

  activeWatchers[kind] = {
    close() {
      closePreviewEs();
      baseWatcher.close();
      if (activeRails[kind] === rail) {
        rail.destroy();
        activeRails[kind] = null;
      }
    },
  };
}

function partitionRefsForPayload(refs) {
  const input_images_base64 = [];
  const ref_artifacts = [];
  for (const r of refs) {
    if (r.artifactRef && r.artifactRef.job_id) {
      ref_artifacts.push({
        job_id: r.artifactRef.job_id,
        ...(r.artifactRef.filename ? { filename: r.artifactRef.filename } : {}),
        role: r.artifactRef.role || "image",
      });
    } else if (r.dataUrl) {
      input_images_base64.push(r.dataUrl);
    }
  }
  return { input_images_base64, ref_artifacts };
}

function buildImagePayload({ includeLora = true, seedOverride = null, compareGroup = "" } = {}) {
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return null;
  const node = $("img-node").value;
  const model = $("img-model").value.trim();
  const caps = resolveMediaCapabilities("image", node, model);
  if (state.imgRefs.length > caps.max_reference_images) {
    showToast({
      message:
        caps.max_reference_images === 0
          ? t("studio.ref_unsupported_notice", "当前所选节点不支持参考图输入，请切换至远端 GPU / Colab 节点或移除参考图。")
          : t(
              "studio.ref_limit_notice",
              { max: caps.max_reference_images, count: state.imgRefs.length },
              `当前节点最多支持 ${caps.max_reference_images} 张参考图`
            ),
      type: "error",
    });
    return null;
  }
  const [w, h] = state.imgSize.split("x").map(Number);
  const seed = seedOverride != null ? seedOverride : parseInt($("img-seed").value, 10);
  const payload = {
    prompt,
    node,
    model,
    width: w,
    height: h,
    explicit_size: true,
    steps: parseInt($("img-steps").value, 10),
    guidance: parseFloat($("img-guidance").value),
    seed,
  };
  if (compareGroup) payload.compare_group = compareGroup;
  if (includeLora && caps.supports_lora) {
    applyLorasToPayload("image", payload);
  }
  if (caps.supports_negative_prompt) {
    const negVal = $("img-neg").value.trim();
    if (negVal) payload.negative_prompt = negVal;
  }
  if (caps.supports_encoder) {
    const enc = $("img-encoder")?.value || "auto";
    if (enc && enc !== "auto") payload.encoder = enc;
  }
  if (caps.max_reference_images > 0 && state.imgRefs.length > 0) {
    const { input_images_base64, ref_artifacts } = partitionRefsForPayload(state.imgRefs);
    if (input_images_base64.length) payload.input_images_base64 = input_images_base64;
    if (ref_artifacts.length) payload.ref_artifacts = ref_artifacts;
    payload.strength = parseFloat($("img-strength").value || "0.65");
  }
  return payload;
}

function buildVideoPayload({ includeLora = true, seedOverride = null, compareGroup = "" } = {}) {
  const prompt = $("vid-prompt").value.trim();
  if (!prompt) return null;
  const node = $("vid-node").value;
  const model = $("vid-model").value.trim();
  const caps = resolveMediaCapabilities("video", node, model);
  if (state.vidRefs.length > caps.max_reference_images) {
    showToast({
      message:
        caps.max_reference_images === 0
          ? t("studio.ref_unsupported_notice", "当前所选节点不支持参考图输入，请切换至远端 GPU / Colab 节点或移除参考图。")
          : t(
              "studio.ref_limit_notice",
              { max: caps.max_reference_images, count: state.vidRefs.length },
              `当前节点最多支持 ${caps.max_reference_images} 张参考图`
            ),
      type: "error",
    });
    return null;
  }
  const [w, h] = state.vidSize.split("x").map(Number);
  const seed = seedOverride != null ? seedOverride : parseInt($("vid-seed").value, 10);
  const payload = {
    prompt,
    node,
    model,
    width: w,
    height: h,
    num_frames: parseInt($("vid-frames").value, 10),
    steps: parseInt($("vid-steps").value, 10),
    seed,
  };
  if (compareGroup) payload.compare_group = compareGroup;
  if (caps.supports_custom_fps) {
    payload.fps = parseInt($("vid-fps").value, 10);
  }
  if (caps.supports_custom_guidance) {
    payload.guidance = parseFloat($("vid-guidance").value);
  }
  if (includeLora && caps.supports_lora) {
    applyLorasToPayload("video", payload);
  }
  if (caps.supports_negative_prompt) {
    const negVal = $("vid-neg").value.trim();
    if (negVal) payload.negative_prompt = negVal;
  }
  if (caps.supports_encoder) {
    const enc = $("vid-encoder")?.value || "auto";
    if (enc && enc !== "auto") payload.encoder = enc;
  }
  if (caps.max_reference_images > 0 && state.vidRefs.length > 0) {
    const { input_images_base64, ref_artifacts } = partitionRefsForPayload(state.vidRefs);
    if (input_images_base64.length) payload.input_images_base64 = input_images_base64;
    if (ref_artifacts.length) payload.ref_artifacts = ref_artifacts;
  }
  return payload;
}

function monitorElsFor(modality) {
  const p = modality === "video" ? "vid" : "img";
  return {
    monitor: $(`${p}-monitor`),
    step: $(`${p}-step-text`),
    gpu: $(`${p}-gpu-live`),
    bar: $(`${p}-progress-bar`),
    logs: $(`${p}-logs`),
    cancelBtn: $(`btn-${p}-cancel`),
  };
}

async function runImageGen() {
  const payload = buildImagePayload({ includeLora: true });
  if (!payload) return;

  $("btn-img-gen").disabled = true;
  if ($("btn-img-ab")) $("btn-img-ab").disabled = true;
  try {
    const res = await apiJson("/api/images/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeJobs.image = res.job_id;
    if (Array.isArray(res.warnings) && res.warnings.length) {
      showToast({ message: res.warnings[0], type: "info", durationMs: 4500 });
    }
    attachJobMonitor("image", res.job_id, monitorElsFor("image"), () => {
      $("btn-img-gen").disabled = false;
      if ($("btn-img-ab")) $("btn-img-ab").disabled = false;
      refreshGallery("image");
    });
  } catch (err) {
    $("btn-img-gen").disabled = false;
    if ($("btn-img-ab")) $("btn-img-ab").disabled = false;
    showToast({ message: submissionError(err), type: "error" });
  }
}

async function runVideoGen() {
  const payload = buildVideoPayload({ includeLora: true });
  if (!payload) return;

  $("btn-vid-gen").disabled = true;
  if ($("btn-vid-ab")) $("btn-vid-ab").disabled = true;
  try {
    const res = await apiJson("/api/videos/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeJobs.video = res.job_id;
    if (Array.isArray(res.warnings) && res.warnings.length) {
      showToast({ message: res.warnings[0], type: "info", durationMs: 4500 });
    }
    attachJobMonitor("video", res.job_id, monitorElsFor("video"), () => {
      $("btn-vid-gen").disabled = false;
      if ($("btn-vid-ab")) $("btn-vid-ab").disabled = false;
      refreshGallery("video");
    });
  } catch (err) {
    $("btn-vid-gen").disabled = false;
    if ($("btn-vid-ab")) $("btn-vid-ab").disabled = false;
    showToast({ message: submissionError(err), type: "error" });
  }
}

async function runAbCompare(modality) {
  const active = getActiveStudioLoras(modality);
  if (!active.length) {
    showToast({ message: bi("请先启用并选择至少一个 LoRA", "Enable and pick at least one LoRA first"), type: "info" });
    return;
  }
  const p = modality === "video" ? "vid" : "img";
  const seedEl = $(`${p}-seed`);
  let fixedSeed = parseInt(seedEl?.value || "-1", 10);
  if (!Number.isFinite(fixedSeed) || fixedSeed < 0) {
    fixedSeed = Math.floor(Math.random() * 2147483646) + 1;
    if (seedEl) seedEl.value = String(fixedSeed);
  }
  const compareGroup = `ab-${Date.now().toString(36)}`;
  const buildFn = modality === "video" ? buildVideoPayload : buildImagePayload;
  const endpoint = modality === "video" ? "/api/videos/generate" : "/api/images/generate";

  const basePayload = buildFn({ includeLora: false, seedOverride: fixedSeed, compareGroup });
  const loraPayload = buildFn({ includeLora: true, seedOverride: fixedSeed, compareGroup });
  if (!basePayload || !loraPayload) return;

  const genBtn = $(`btn-${p}-gen`);
  const abBtn = $(`btn-${p}-ab`);
  if (genBtn) genBtn.disabled = true;
  if (abBtn) abBtn.disabled = true;

  try {
    const baseRes = await apiJson(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(basePayload),
    });
    const loraRes = await apiJson(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(loraPayload),
    });
    showToast({
      message: bi(
        `已提交同 Seed (${fixedSeed}) 对比：先生成无 LoRA 基线，再生成 LoRA 版`,
        `Queued same-seed (${fixedSeed}) A/B run: baseline first, then LoRA`
      ),
      type: "info",
      durationMs: 4200,
    });
    state.activeJobs[modality] = baseRes.job_id;
    attachJobMonitor(modality, baseRes.job_id, monitorElsFor(modality), async () => {
      await refreshGallery(modality);
      state.activeJobs[modality] = loraRes.job_id;
      attachJobMonitor(modality, loraRes.job_id, monitorElsFor(modality), async () => {
        if (genBtn) genBtn.disabled = false;
        if (abBtn) abBtn.disabled = false;
        await refreshGallery(modality);
        if (state.galleryById[baseRes.job_id] && state.galleryById[loraRes.job_id]) {
          showToast({
            message: bi(`同 Seed (${fixedSeed}) 对比已完成`, `Same-seed (${fixedSeed}) A/B run finished`),
            type: "ok",
            durationMs: 6500,
            actionLabel: t("compare.action_ab", "A/B 对比"),
            onAction: () => openMediaCompareModal(baseRes.job_id, loraRes.job_id),
          });
        }
      });
    });
  } catch (err) {
    if (genBtn) genBtn.disabled = false;
    if (abBtn) abBtn.disabled = false;
    showToast({ message: submissionError(err), type: "error" });
  }
}

export function handleGalleryComparePick(modality, jobId) {
  toggleComparePick(modality, jobId, () => {
    renderGalleryItems(modality, state.galleryItems[modality] || []);
  });
}

export { openMediaCompareModal };

function bindDropAndPasteForStudio(kind, dropzoneId, textareaId) {
  const zone = $(dropzoneId);
  const ta = $(textareaId);
  if (zone) {
    zone.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
        zone.classList.add("is-dragover");
      }
    });
    zone.addEventListener("dragleave", (e) => {
      if (!zone.contains(e.relatedTarget)) zone.classList.remove("is-dragover");
    });
    zone.addEventListener("drop", async (e) => {
      zone.classList.remove("is-dragover");
      const files = Array.from(e.dataTransfer?.files || []).filter((f) => f.type.startsWith("image/"));
      if (!files.length) return;
      e.preventDefault();
      await addStudioRefFiles(kind, files);
    });
  }
  if (ta) {
    ta.addEventListener("paste", async (e) => {
      const files = Array.from(e.clipboardData?.items || [])
        .filter((it) => it.type.startsWith("image/"))
        .map((it) => it.getAsFile())
        .filter(Boolean);
      if (!files.length) return;
      e.preventDefault();
      await addStudioRefFiles(kind, files);
    });
  }
}

export function bindStudioMediaEvents() {
  $("btn-img-opts")?.addEventListener("click", () => {
    const hidden = $("img-opts-drawer")?.classList.toggle("hidden");
    $("btn-img-opts")?.setAttribute("aria-expanded", hidden ? "false" : "true");
  });
  $("btn-vid-opts")?.addEventListener("click", () => {
    const hidden = $("vid-opts-drawer")?.classList.toggle("hidden");
    $("btn-vid-opts")?.setAttribute("aria-expanded", hidden ? "false" : "true");
  });

  $("vid-intent-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-vid-intent]");
    if (!btn) return;
    setVideoIntent(btn.dataset.vidIntent, { autoSwitchPreset: true });
  });

  $("img-presets")?.addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    if (c.classList.contains("is-disabled")) {
      showToast({ message: t("studio.node_disabled_toast", "该节点未启用，请先在「算力节点」中启用"), type: "info" });
      return;
    }
    $("img-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("img-node").options).some((o) => !o.disabled && o.value === c.dataset.node)) {
      $("img-node").value = c.dataset.node;
    }
    if (c.dataset.model) $("img-model").value = c.dataset.model;
    if (c.dataset.steps != null && c.dataset.steps !== "") $("img-steps").value = c.dataset.steps;
    if (c.dataset.guidance != null && c.dataset.guidance !== "") $("img-guidance").value = c.dataset.guidance;
    updateImageStepsHint();
    syncStudioCapabilities();
  });

  $("img-steps")?.addEventListener("input", updateImageStepsHint);
  $("img-model")?.addEventListener("input", () => {
    updateImageStepsHint();
    syncStudioCapabilities();
  });
  $("img-node")?.addEventListener("change", syncStudioCapabilities);
  updateImageStepsHint();

  $("img-ratio-group")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("img-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.imgSize = b.dataset.size;
  });

  $("vid-presets")?.addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    if (c.classList.contains("is-disabled")) {
      showToast({ message: t("studio.node_disabled_toast", "该节点未启用，请先在「算力节点」中启用"), type: "info" });
      return;
    }
    $("vid-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("vid-node").options).some((o) => !o.disabled && o.value === c.dataset.node)) {
      $("vid-node").value = c.dataset.node;
    }
    if (c.dataset.model) $("vid-model").value = c.dataset.model;
    if (c.dataset.steps != null && c.dataset.steps !== "") $("vid-steps").value = c.dataset.steps;
    if (c.dataset.guidance != null && c.dataset.guidance !== "") $("vid-guidance").value = c.dataset.guidance;
    if (c.dataset.frames) $("vid-frames").value = c.dataset.frames;
    if (c.dataset.fps) $("vid-fps").value = c.dataset.fps;
    if (c.dataset.size) {
      state.vidSize = c.dataset.size;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.size === state.vidSize));
    }
    syncStudioCapabilities();
  });

  $("vid-model")?.addEventListener("input", syncStudioCapabilities);
  $("vid-node")?.addEventListener("change", syncStudioCapabilities);

  $("vid-ratio-group")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.vidSize = b.dataset.size;
  });

  $("img-ref-file")?.addEventListener("change", async (e) => {
    await addStudioRefFiles("image", e.target.files);
    e.target.value = "";
  });
  $("vid-ref-file")?.addEventListener("change", async (e) => {
    await addStudioRefFiles("video", e.target.files);
    e.target.value = "";
  });

  bindDropAndPasteForStudio("image", "img-dropzone", "img-prompt");
  bindDropAndPasteForStudio("video", "vid-dropzone", "vid-prompt");

  // Delegated Ref tray reorder / remove / clear
  for (const trayId of ["img-ref-preview", "vid-ref-preview"]) {
    $(trayId)?.addEventListener("click", (e) => {
      const mv = e.target.closest("[data-ref-move]");
      if (mv) {
        const [kind, idxStr, dirStr] = mv.dataset.refMove.split(":");
        const refs = getRefArray(kind);
        const idx = Number(idxStr);
        const target = idx + Number(dirStr);
        if (target >= 0 && target < refs.length) {
          [refs[idx], refs[target]] = [refs[target], refs[idx]];
          renderStudioRefs(kind);
        }
        return;
      }
      const rm = e.target.closest("[data-ref-rm]");
      if (rm) {
        const [kind, idxStr] = rm.dataset.refRm.split(":");
        const refs = getRefArray(kind);
        refs.splice(Number(idxStr), 1);
        renderStudioRefs(kind);
        return;
      }
      const clr = e.target.closest("[data-ref-clear]");
      if (clr) {
        clearStudioRef(clr.dataset.refClear);
      }
    });
  }

  $("btn-img-enhance")?.addEventListener("click", () => enhancePrompt("image"));
  $("btn-img-undo-enhance")?.addEventListener("click", () => undoEnhancePrompt("image"));
  $("btn-vid-enhance")?.addEventListener("click", () => enhancePrompt("video"));
  $("btn-vid-undo-enhance")?.addEventListener("click", () => undoEnhancePrompt("video"));
  $("btn-img-gen")?.addEventListener("click", runImageGen);
  $("btn-img-cancel")?.addEventListener("click", () => state.activeJobs.image && apiJson(`/api/jobs/${encodeURIComponent(state.activeJobs.image)}/cancel`, { method: "POST" }));
  $("btn-vid-gen")?.addEventListener("click", runVideoGen);
  $("btn-vid-cancel")?.addEventListener("click", () => state.activeJobs.video && apiJson(`/api/jobs/${encodeURIComponent(state.activeJobs.video)}/cancel`, { method: "POST" }));

  // Meta modal, Job Detail modal & Lightbox controls
  $("meta-music-format")?.addEventListener("change", (e) => {
    const sel = e.target;
    $("btn-meta-music-download").href = buildAudioDownloadUrl(sel.dataset.baseUrl, sel.value);
  });
  $("btn-meta-close")?.addEventListener("click", () => closeModal("meta-modal"));
  $("btn-meta-reuse")?.addEventListener("click", () => state.currentMetaJobId && reuseJobParams(state.currentMetaJobId));
  $("meta-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "meta-modal") closeModal("meta-modal");
  });

  $("btn-job-detail-close")?.addEventListener("click", () => closeModal("job-detail-modal"));
  $("job-detail-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "job-detail-modal") closeModal("job-detail-modal");
  });
  $("btn-job-detail-retry-fetch")?.addEventListener("click", async () => {
    const jid = state.currentJobDetailId;
    const btn = $("btn-job-detail-retry-fetch");
    if (!jid || !btn) return;
    btn.disabled = true;
    try {
      await retryFetchJob(jid);
    } finally {
      if (btn.isConnected) btn.disabled = false;
    }
  });
  $("btn-job-detail-cancel")?.addEventListener("click", async () => {
    const jid = state.currentJobDetailId;
    const btn = $("btn-job-detail-cancel");
    if (!jid || !btn) return;
    btn.disabled = true;
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(jid)}/cancel`, { method: "POST" });
      showToast({ message: t("toast.job_cancelling", { id: jid }, `已发送取消请求: ${jid}`), type: "ok" });
      const fresh = await apiJson(`/api/jobs/${encodeURIComponent(jid)}`).catch(() => null);
      if (fresh) openJobDetailModal(fresh);
      hooks.markOverviewDirty();
    } catch (err) {
      showToast({ message: err.message, type: "error" });
    } finally {
      if (btn.isConnected) btn.disabled = false;
    }
  });

  $("btn-lightbox-close")?.addEventListener("click", closeVideoLightbox);
  $("btn-lightbox-continue")?.addEventListener("click", () => {
    if (state.currentVideoLightboxJobId) continueFromVideoLastFrame(state.currentVideoLightboxJobId);
  });
  $("video-lightbox")?.addEventListener("click", (e) => {
    if (e.target.id === "video-lightbox") closeVideoLightbox();
  });

  $("btn-img-lightbox-close")?.addEventListener("click", closeImageLightbox);
  $("btn-img-lightbox-prev")?.addEventListener("click", () => stepImageLightbox(-1));
  $("btn-img-lightbox-next")?.addEventListener("click", () => stepImageLightbox(1));
  $("btn-img-lightbox-ref")?.addEventListener("click", () => {
    const jid = state.imageGalleryIds[state.imageLightboxIndex];
    if (jid) useJobImageAsRef(jid, "image");
  });
  $("btn-img-lightbox-vid-ref")?.addEventListener("click", () => {
    const jid = state.imageGalleryIds[state.imageLightboxIndex];
    if (jid) useJobImageAsRef(jid, "video");
  });
  $("btn-img-lightbox-chat")?.addEventListener("click", () => {
    const jid = state.imageGalleryIds[state.imageLightboxIndex];
    if (jid) sendJobImageToChat(jid);
  });
  $("btn-img-lightbox-meta")?.addEventListener("click", () => {
    const jid = state.imageGalleryIds[state.imageLightboxIndex];
    if (jid) {
      closeImageLightbox();
      openMetaModal(jid);
    }
  });
  $("image-lightbox")?.addEventListener("click", (e) => {
    if (e.target.id === "image-lightbox") closeImageLightbox();
  });

  bindLoraStudioEvents({
    getSupportsLora: (modality) => {
      const p = modality === "video" ? "vid" : "img";
      return resolveMediaCapabilities(modality, $(`${p}-node`)?.value || "mac_local", $(`${p}-model`)?.value || "")
        .supports_lora;
    },
    onRunAbCompare: (modality) => runAbCompare(modality),
  });
  bindCompareModalEvents();

  syncStudioCapabilities();
}
