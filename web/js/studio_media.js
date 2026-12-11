import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t, normalizeStatusKey } from "./i18n.js";
import { apiJson, authHeaders, safeUrl, buildAudioDownloadUrl, watchJobEvents } from "./api.js";
import { openModal, closeModal, isModalOpen, showToast } from "./modal.js";
import { renderMusicStage } from "./music.js";

const MAX_REF_IMAGES = 9;
const MIN_RECOMMENDED_REF_SHORT_EDGE = 768;
const activeWatchers = { image: null, video: null };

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
    return;
  }
  p.classList.remove("hidden");
  const isSingleVid = kind === "video" && refs.length === 1;
  const countBadge = `<span class="pill">${refs.length} / ${MAX_REF_IMAGES}</span>`;
  const itemsHtml = refs
    .map((r, i) => {
      const tag = isSingleVid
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
      return `<div class="ref-item" data-ref-idx="${i}">
        <img src="${escapeAttr(safeUrl(r.dataUrl))}" alt="${escapeAttr(r.name)}" />
        <span class="pill pill-amber">${tag}</span>
        <span class="ref-item-name" title="${escapeAttr(r.name)}">${escapeHtml(r.name)}</span>
        ${dimBadge}
        ${refs.length > 1 ? `<button type="button" class="ref-move-btn" data-ref-move="${kind}:${i}:-1" ${i === 0 ? "disabled" : ""} aria-label="Move left">‹</button>` : ""}
        ${refs.length > 1 ? `<button type="button" class="ref-move-btn" data-ref-move="${kind}:${i}:1" ${i === refs.length - 1 ? "disabled" : ""} aria-label="Move right">›</button>` : ""}
        <button type="button" class="link-btn" data-ref-rm="${kind}:${i}" aria-label="Remove">×</button>
      </div>`;
    })
    .join("");
  const clearAllBtn =
    refs.length > 1
      ? `<button type="button" class="link-btn" data-ref-clear="${kind}">${escapeHtml(t("action.clear", "清空"))}</button>`
      : "";
  p.innerHTML = countBadge + itemsHtml + clearAllBtn;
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
  const item = { name: filename || `ref-${refs.length + 1}.png`, dataUrl, width: 0, height: 0 };
  refs.push(item);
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
      refs.push({ name: f.name || "pasted.png", dataUrl, width: dims.width, height: dims.height });
    } catch {
      showToast({ message: t("toast.image_read_failed", "读取图片失败"), type: "error" });
    }
  }
  renderStudioRefs(kind);
}

export function setVideoRefFrame(dataUrl, label) {
  state.vidRefs = [{ name: label, dataUrl }];
  renderStudioRefs("video");
}

export async function refreshGallery(modality) {
  const stageId = modality === "image" ? "img-preview" : modality === "video" ? "vid-preview" : "music-preview";
  const stage = $(stageId);
  if (!stage) return;
  try {
    const data = await apiJson(`/api/gallery?modality=${encodeURIComponent(modality)}&limit=24`);
    const items = (data.items || []).filter((it) => !state.pendingDeletedJobIds.has(it.job_id));
    for (const it of items) state.galleryById[it.job_id] = it;

    if (modality === "image") {
      state.imageGalleryIds = items.map((it) => it.job_id);
    }
    if (modality === "music") {
      renderMusicStage(items);
      return;
    }

    if (!items.length) {
      const titleKey = modality === "image" ? "image.gallery_title" : "video.gallery_title";
      const fallbackTitle = modality === "image" ? "作品画廊" : "视频放映台";
      stage.innerHTML = `<div class="empty-canvas"><div class="empty-title">${escapeHtml(t(titleKey, fallbackTitle))}</div><div class="empty-sub">${escapeHtml(t("gallery.empty_sub", "暂无本地归档资产。"))}</div></div>`;
      return;
    }

    stage.innerHTML = `<div class="gallery-grid">${items
      .map((it) => {
        const isVideo = modality === "video";
        const mediaUrl = safeUrl(it.media_url);
        const isPortrait = isVideo && it.width && it.height && Number(it.height) > Number(it.width);
        const mediaClass = isVideo ? `asset-media is-video ${isPortrait ? "is-portrait" : "is-landscape"}` : "asset-media";
        const media = !isVideo
          ? `<button type="button" class="img-preview-trigger" data-image-lightbox="${escapeAttr(it.job_id)}" aria-label="${escapeAttr(t("lightbox.image_title", "图片预览"))}"><img src="${escapeAttr(mediaUrl)}" loading="lazy" alt="asset" /></button>
             <div class="asset-vignette">
               <button type="button" class="vignette-btn" data-quick-ref="${escapeAttr(it.job_id)}">${escapeHtml(t("action.use_as_ref", "设为参考图"))}</button>
               <button type="button" class="vignette-btn" data-quick-remix="${escapeAttr(it.job_id)}">${escapeHtml(t("action.remix", "复用参数"))}</button>
             </div>`
          : `<video src="${escapeAttr(mediaUrl)}" controls preload="metadata" playsinline></video>`;
        const shortModel = (it.model || "").split("/").pop();
        const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
        const stepsTxt = it.steps ? t("meta.steps_short", { steps: it.steps }, `${it.steps}步`) : "";
        const perf = [dim, stepsTxt, it.gen_sec ? `${it.gen_sec}s` : ""].filter(Boolean).join(" · ");
        const refTag = it.has_input_image ? `<span class="pill pill-amber">${isVideo ? "I2V" : "I2I"}</span>` : "";
        const videoQuick = isVideo
          ? `<button type="button" class="link-btn" data-continue-video="${escapeAttr(it.job_id)}">${escapeHtml(t("action.continue_last_frame", "尾帧续拍"))}</button><button type="button" class="link-btn" data-video-lightbox="${escapeAttr(it.job_id)}">${escapeHtml(t("action.theater_play", "放大播放"))}</button>`
          : "";
        return `<article class="asset-card" data-asset-card="${escapeAttr(it.job_id)}">
          <div class="${mediaClass}">${media}</div>
          <div class="asset-body">
            <div class="asset-tags"><span class="pill">${escapeHtml(shortModel)}</span>${refTag}</div>
            <div class="asset-prompt" title="${escapeAttr(it.prompt)}">${escapeHtml(it.prompt || it.job_id)}</div>
            <div class="asset-foot">
              <span>${escapeHtml(perf || it.job_id)}</span>
              <div class="inline-actions">
                ${videoQuick}
                <button type="button" class="link-btn" data-quick-remix="${escapeAttr(it.job_id)}">${escapeHtml(t("action.remix", "复用"))}</button>
                <button type="button" class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${escapeHtml(t("action.details", "详情"))}</button>
                <a class="link-btn" href="${escapeAttr(mediaUrl)}" download>${escapeHtml(t("action.download", "下载"))}</a>
                <button type="button" class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="${escapeAttr(modality)}">${escapeHtml(t("action.delete", "删除"))}</button>
              </div>
            </div>
          </div>
        </article>`;
      })
      .join("")}</div>`;

    if (modality === "video") {
      stage.querySelectorAll(".asset-media.is-video video").forEach((vid) => {
        vid.addEventListener("loadedmetadata", () => {
          if (vid.videoWidth && vid.videoHeight) {
            const box = vid.closest(".asset-media");
            if (!box) return;
            const portrait = vid.videoHeight > vid.videoWidth;
            box.classList.toggle("is-portrait", portrait);
            box.classList.toggle("is-landscape", !portrait);
          }
        });
      });
    }
  } catch (e) {
    console.error("gallery load failed", e);
  }
}

export function openVideoLightbox(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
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
  const it = state.galleryById[jobId];
  if (!it?.media_url) return;
  try {
    const dataUrl = await fetchUrlAsDataUrl(safeUrl(it.media_url));
    addStudioRefDataUrl(targetModality, dataUrl, `${jobId}.png`);
    closeImageLightbox();
    hooks.switchView(targetModality);
    $(targetModality === "image" ? "img-prompt" : "vid-prompt")?.focus();
    showToast({ message: t("toast.ref_added", "已添加到参考图"), type: "ok", durationMs: 2000 });
  } catch (err) {
    showToast({ message: err.message || t("toast.ref_failed", "设为参考图失败"), type: "error" });
  }
}

export async function continueFromVideoLastFrame(jobId) {
  const it = state.galleryById[jobId];
  if (!it?.media_url) return;
  try {
    const vid = document.createElement("video");
    vid.crossOrigin = "anonymous";
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = "auto";
    vid.src = safeUrl(it.media_url);
    await new Promise((resolve, reject) => {
      vid.onloadedmetadata = resolve;
      vid.onerror = () => reject(new Error(t("toast.video_load_failed", "无法加载视频以提取尾帧")));
    });
    const targetTime = Math.max(0, (vid.duration || 0.2) - 0.08);
    await new Promise((resolve, reject) => {
      vid.onseeked = resolve;
      vid.onerror = () => reject(new Error(t("toast.video_seek_failed", "视频定位尾帧失败")));
      vid.currentTime = targetTime;
    });
    const canvas = document.createElement("canvas");
    canvas.width = vid.videoWidth || 832;
    canvas.height = vid.videoHeight || 480;
    canvas.getContext("2d").drawImage(vid, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/png");
    hooks.switchView("video");
    setVideoRefFrame(dataUrl, `${t("action.continue_last_frame", "尾帧续拍")} · ${jobId}`);
    $("vid-prompt")?.focus();
    showToast({ message: t("toast.last_frame_extracted", "已提取尾帧作为首帧参考"), type: "ok", durationMs: 2200 });
  } catch (err) {
    showToast({ message: err.message || t("toast.video_seek_failed", "提取尾帧失败"), type: "error" });
  }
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
    [t("meta.field_lora", "LoRA / 量化"), [it.lora || t("meta.none", "无"), m.quant ? `Quant: ${m.quant}` : null].filter(Boolean).join(" · ")],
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

export async function reuseJobParams(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  const refUrl = it.ref_image_url ? safeUrl(it.ref_image_url) : "";

  if (it.modality === "image") {
    hooks.switchView("image");
    $("img-prompt").value = it.prompt || "";
    $("img-model").value = it.model || "Tongyi-MAI/Z-Image-Turbo";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("img-node").options).some((o) => o.value === normNode)) $("img-node").value = normNode;
    if (it.steps) $("img-steps").value = it.steps;
    if (it.guidance != null) $("img-guidance").value = it.guidance;
    updateImageStepsHint();
    if (it.seed != null) $("img-seed").value = it.seed;
    if (it.strength != null) $("img-strength").value = Number(it.strength).toFixed(2);
    $("img-lora").value = it.lora || "";
    $("img-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.imgSize = `${it.width}x${it.height}`;
      $("img-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.imgSize));
    }
    if (refUrl) {
      try {
        const dataUrl = await fetchUrlAsDataUrl(refUrl);
        const dims = await probeDataUrlDimensions(dataUrl);
        state.imgRefs = [{ name: `${jobId}-ref.png`, dataUrl, width: dims.width, height: dims.height }];
        renderStudioRefs("image");
      } catch {
        // non-fatal
      }
    }
  } else if (it.modality === "video") {
    hooks.switchView("video");
    $("vid-prompt").value = it.prompt || "";
    $("vid-model").value = it.model || "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    const normNode = it.node === "colab_gate" ? "colab" : it.node;
    if (normNode && Array.from($("vid-node").options).some((o) => o.value === normNode)) $("vid-node").value = normNode;
    if (it.steps) $("vid-steps").value = it.steps;
    if (it.guidance != null) $("vid-guidance").value = it.guidance;
    if (it.seed != null) $("vid-seed").value = it.seed;
    if (it.num_frames) $("vid-frames").value = it.num_frames;
    if (it.fps) $("vid-fps").value = it.fps;
    $("vid-lora").value = it.lora || "";
    $("vid-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.vidSize = `${it.width}x${it.height}`;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.vidSize));
    }
    if (refUrl) {
      try {
        const dataUrl = await fetchUrlAsDataUrl(refUrl);
        state.vidRefs = [{ name: `${jobId}-ref.png`, dataUrl }];
        renderStudioRefs("video");
      } catch {
        // non-fatal
      }
    }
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
  let it = state.galleryById[jobId];
  if (!it) {
    // Load galleries to find the job
    for (const mod of ["image", "video", "music"]) {
      await refreshGallery(mod);
      if (state.galleryById[jobId]) {
        it = state.galleryById[jobId];
        break;
      }
    }
  }
  if (it) {
    if (["image", "video", "music"].includes(it.modality)) {
      hooks.switchView(it.modality);
    }
    openMetaModal(jobId);
  } else {
    hooks.switchView("overview");
    if (state.ledgerCollapsed) {
      state.ledgerCollapsed = false;
      hooks.applyLedgerCollapseState();
    }
  }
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
    if (negWasEmpty && res.negative_prompt) negEl.value = res.negative_prompt;

    undoBtn.classList.remove("hidden");
    const shortChat = (res.chat_model || "").split("/").pop();
    const sec = res.duration_ms != null ? `${(res.duration_ms / 1000).toFixed(1)}s` : "";
    metaEl.textContent = [shortChat, sec].filter(Boolean).join(" · ");
    metaEl.classList.toggle("hidden", !metaEl.textContent);
  } catch (err) {
    metaEl.textContent = err.message;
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

function attachJobMonitor(kind, jobId, els, onDone) {
  if (activeWatchers[kind]) {
    activeWatchers[kind].close();
    activeWatchers[kind] = null;
  }
  els.monitor.classList.remove("hidden");
  els.logs.textContent = "";
  els.bar.style.width = "3%";
  els.step.textContent = t("studio.job_running", { id: jobId }, `任务 ${jobId} 运行中...`);
  els.cancelBtn?.classList.remove("hidden");

  activeWatchers[kind] = watchJobEvents(jobId, {
    onLog(d) {
      els.logs.textContent += (d.message || "") + "\n";
      els.logs.scrollTop = els.logs.scrollHeight;
    },
    onStatus(d) {
      if (d.message) els.step.textContent = d.message;
      if (d.data?.progress_pct != null) els.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
    },
    onTelemetry(d) {
      if (d.data && els.gpu) {
        els.gpu.textContent = `VRAM ${Math.round(d.data.vram_used_mb)}/${Math.round(d.data.vram_total_mb)} MiB · ${Math.round(d.data.temp_c)}°C · ${Number(d.data.power_w || 0).toFixed(0)}W`;
      }
    },
    onFinish(d) {
      activeWatchers[kind] = null;
      state.activeJobs[kind] = null;
      els.cancelBtn?.classList.add("hidden");
      const st = normalizeStatusKey(d.data?.status || d.kind || "done");
      els.step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
      if (d.kind === "done") els.bar.style.width = "100%";
      hooks.markOverviewDirty();
      onDone(d);
    },
  });
}

async function runImageGen() {
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const [w, h] = state.imgSize.split("x").map(Number);
  $("btn-img-gen").disabled = true;
  try {
    const res = await apiJson("/api/images/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        node: $("img-node").value,
        model: $("img-model").value.trim(),
        width: w,
        height: h,
        explicit_size: true,
        steps: parseInt($("img-steps").value, 10),
        guidance: parseFloat($("img-guidance").value),
        seed: parseInt($("img-seed").value, 10),
        lora: $("img-lora").value.trim() || null,
        lora_scale: parseFloat($("img-lora-scale").value),
        negative_prompt: $("img-neg").value.trim() || null,
        input_images_base64: state.imgRefs.map((r) => r.dataUrl),
        strength: parseFloat($("img-strength").value || "0.65"),
        encoder: $("img-encoder")?.value || "auto",
      }),
    });
    state.activeJobs.image = res.job_id;
    if (Array.isArray(res.warnings) && res.warnings.length) {
      showToast({ message: res.warnings[0], type: "info", durationMs: 4500 });
    }
    attachJobMonitor(
      "image",
      res.job_id,
      {
        monitor: $("img-monitor"),
        step: $("img-step-text"),
        gpu: $("img-gpu-live"),
        bar: $("img-progress-bar"),
        logs: $("img-logs"),
        cancelBtn: $("btn-img-cancel"),
      },
      () => {
        $("btn-img-gen").disabled = false;
        refreshGallery("image");
      }
    );
  } catch (err) {
    $("btn-img-gen").disabled = false;
    showToast({ message: err.message, type: "error" });
  }
}

async function runVideoGen() {
  const prompt = $("vid-prompt").value.trim();
  if (!prompt) return;
  const [w, h] = state.vidSize.split("x").map(Number);
  $("btn-vid-gen").disabled = true;
  try {
    const res = await apiJson("/api/videos/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        node: $("vid-node").value,
        model: $("vid-model").value.trim(),
        width: w,
        height: h,
        num_frames: parseInt($("vid-frames").value, 10),
        fps: parseInt($("vid-fps").value, 10),
        steps: parseInt($("vid-steps").value, 10),
        guidance: parseFloat($("vid-guidance").value),
        seed: parseInt($("vid-seed").value, 10),
        lora: $("vid-lora").value.trim() || null,
        negative_prompt: $("vid-neg").value.trim() || null,
        input_images_base64: state.vidRefs.map((r) => r.dataUrl),
        encoder: $("vid-encoder")?.value || "auto",
      }),
    });
    state.activeJobs.video = res.job_id;
    attachJobMonitor(
      "video",
      res.job_id,
      {
        monitor: $("vid-monitor"),
        step: $("vid-step-text"),
        gpu: $("vid-gpu-live"),
        bar: $("vid-progress-bar"),
        logs: $("vid-logs"),
        cancelBtn: $("btn-vid-cancel"),
      },
      () => {
        $("btn-vid-gen").disabled = false;
        refreshGallery("video");
      }
    );
  } catch (err) {
    $("btn-vid-gen").disabled = false;
    showToast({ message: err.message, type: "error" });
  }
}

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
  $("btn-img-opts")?.addEventListener("click", () => $("img-opts-drawer")?.classList.toggle("hidden"));
  $("btn-vid-opts")?.addEventListener("click", () => $("vid-opts-drawer")?.classList.toggle("hidden"));

  $("img-presets")?.addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("img-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("img-node").options).some((o) => o.value === c.dataset.node)) {
      $("img-node").value = c.dataset.node;
    }
    if (c.dataset.model) $("img-model").value = c.dataset.model;
    if (c.dataset.steps != null && c.dataset.steps !== "") $("img-steps").value = c.dataset.steps;
    if (c.dataset.guidance != null && c.dataset.guidance !== "") $("img-guidance").value = c.dataset.guidance;
    updateImageStepsHint();
  });
  $("img-steps")?.addEventListener("input", updateImageStepsHint);
  $("img-model")?.addEventListener("input", updateImageStepsHint);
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
    $("vid-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    if (c.dataset.node && Array.from($("vid-node").options).some((o) => o.value === c.dataset.node)) {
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
  });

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

  // Meta modal & Lightbox controls
  $("meta-music-format")?.addEventListener("change", (e) => {
    const sel = e.target;
    $("btn-meta-music-download").href = buildAudioDownloadUrl(sel.dataset.baseUrl, sel.value);
  });
  $("btn-meta-close")?.addEventListener("click", () => closeModal("meta-modal"));
  $("btn-meta-reuse")?.addEventListener("click", () => state.currentMetaJobId && reuseJobParams(state.currentMetaJobId));
  $("meta-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "meta-modal") closeModal("meta-modal");
  });

  $("btn-lightbox-close")?.addEventListener("click", closeVideoLightbox);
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
}
