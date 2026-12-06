const state = {
  locale: localStorage.getItem("mira.locale") || "zh-CN",
  theme: localStorage.getItem("mira.theme") || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  dict: {},
  models: [],
  voices: [],
  chatHistory: [],
  attachedImageDataUrl: null,
  imgRefDataUrl: null,
  vidRefDataUrl: null,
  galleryById: {},
  currentMetaJobId: null,
  lastSrt: "",
  imgSize: "1024x1024",
  vidSize: "1280x704",
  musicModel: "mlx-community/MiniMax-Music3-8bit",
  musicDur: 30,
  activeJobs: { image: null, video: null, music: null },
};

const $ = (id) => document.getElementById(id);
const views = ["overview", "chat", "image", "video", "music", "voice", "models"];

function authHeaders(extra = {}) {
  const h = { ...extra };
  const k = $("api-key-input")?.value.trim();
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, { ...opts, headers: authHeaders(opts.headers || {}) });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
  return data;
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("mira.theme", theme);
}

function modalityLabel(m) {
  if (state.locale !== "zh-CN") return m;
  const map = { chat: "对话", vision: "识图", image: "生图", video: "生视频", music: "音乐", tts: "配音", asr: "转写", workflow: "工作流" };
  return map[m] || m;
}

async function loadLocale(loc) {
  state.locale = loc;
  localStorage.setItem("mira.locale", loc);
  document.documentElement.lang = loc;
  $("btn-locale").textContent = loc === "zh-CN" ? "EN" : "中";
  try {
    state.dict = await fetch(`/api/i18n/${loc}`).then((r) => r.json());
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (state.dict[k]) el.textContent = state.dict[k];
    });
  } catch (e) {
    console.warn("i18n load failed", e);
  }
}

function t(key, fallback) {
  return state.dict[key] || fallback || key;
}

function switchView(name) {
  if (!views.includes(name)) return;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "models") {
    refreshModels();
    refreshWorkflows();
  } else if (name === "voice" && state.voices.length === 0) {
    refreshVoices();
  } else if (name === "image" || name === "video" || name === "music") {
    refreshGallery(name);
  }
}

function pill(st) {
  const label = t(`status.${st}`, st);
  if (["loaded", "succeeded", "online", "ready"].includes(st)) return `<span class="pill pill-green">${escapeHtml(label)}</span>`;
  if (["released", "running", "waking", "sleeping", "asleep"].includes(st)) return `<span class="pill pill-amber">${escapeHtml(label)}</span>`;
  if (["failed", "offline"].includes(st)) return `<span class="pill pill-red">${escapeHtml(label)}</span>`;
  return `<span class="pill">${escapeHtml(label)}</span>`;
}

function renderTelemetry(snap) {
  if (!snap) return;
  const mac = snap.mac || {};
  const used = mac.used_gb ?? 0;
  const total = mac.total_gb ?? 0;
  const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  $("mac-mem-main").textContent = `${used.toFixed(1)} / ${total.toFixed(0)} GB`;
  $("mac-mem-bar").style.width = `${pct.toFixed(1)}%`;
  $("mac-mem-sub").textContent = state.locale === "zh-CN"
    ? `联动内存 ${(mac.wired_gb ?? 0).toFixed(1)} GB · 压缩 ${(mac.compressed_gb ?? 0).toFixed(1)} GB`
    : `Wired ${(mac.wired_gb ?? 0).toFixed(1)} GB · Compressed ${(mac.compressed_gb ?? 0).toFixed(1)} GB`;
  $("mac-thermal").textContent = mac.thermal_state === "nominal" ? (state.locale === "zh-CN" ? "正常" : "Nominal") : (mac.thermal_state || "normal");

  const wsl = snap.wsl || {};
  const wBadge = $("wsl-badge");
  if (!wsl.enabled) {
    wBadge.className = "pill";
    wBadge.textContent = t("status.disabled", "未启用");
    $("wsl-vram-stat").textContent = "--";
  } else if (wsl.reachable) {
    wBadge.className = wsl.active_job_id ? "pill pill-amber" : "pill pill-green";
    wBadge.textContent = wsl.active_job_id ? t("status.running", "运行中") : t("status.online", "在线");
    $("wsl-gpu-main").textContent = (wsl.gpu_name || "WSL CUDA").replace("NVIDIA GeForce ", "");
    $("wsl-vram-stat").textContent = `${Math.round(wsl.vram_used_mb)} / ${Math.round(wsl.vram_total_mb)} MiB`;
    const vPct = wsl.vram_total_mb > 0 ? Math.min(100, (wsl.vram_used_mb / wsl.vram_total_mb) * 100) : 0;
    $("wsl-vram-bar").style.width = `${vPct.toFixed(1)}%`;
    $("wsl-gpu-sub").textContent = `${Math.round(wsl.gpu_util_pct)}% · ${Math.round(wsl.temp_c)}°C · ${wsl.power_w.toFixed(1)} W`;
  } else {
    wBadge.className = "pill pill-red";
    wBadge.textContent = t("status.offline", "离线");
    $("wsl-vram-stat").textContent = "--";
  }

  const colab = snap.colab || {};
  const cBadge = $("colab-badge");
  cBadge.className = colab.state === "ready" ? "pill pill-green" : colab.enabled ? "pill pill-amber" : "pill";
  cBadge.textContent = t(`status.${colab.state || "disabled"}`, colab.state || "disabled");
  $("colab-cu-main").textContent = colab.cu_balance != null ? `${colab.cu_balance.toFixed(1)} CU` : (colab.enabled ? "已接入" : "未启用");
  const todayTxt = colab.cu_today != null ? `今日 ${colab.cu_today.toFixed(2)} CU` : "";
  $("colab-sub").textContent = [colab.gpu_model || colab.profile, todayTxt].filter(Boolean).join(" · ") || (colab.enabled ? "18788 Gate 已就绪" : "可在 mira.toml 启用 Colab 节点");
  const isSleeping = !colab.enabled || colab.state === "sleeping" || colab.state === "asleep" || colab.state === "offline";
  $("btn-colab-stop").disabled = isSleeping;
  $("btn-colab-wake").disabled = !colab.enabled || colab.state === "ready" || colab.state === "waking";

  if (Array.isArray(snap.models)) {
    state.models = snap.models;
    populateModelSelects();
    renderModelsTable();
  }
}

function populateModelSelects() {
  const selA = $("chat-model-a");
  const selB = $("chat-model-b");
  const curA = selA.value;
  const curB = selB.value;
  selA.innerHTML = "";
  selB.innerHTML = `<option value="">${state.locale === "zh-CN" ? "单模型" : "Single"}</option>`;
  for (const m of state.models) {
    const shortName = m.model_id.split("/").pop();
    const optA = document.createElement("option");
    optA.value = m.model_id;
    optA.textContent = shortName;
    selA.appendChild(optA);
    const optB = document.createElement("option");
    optB.value = m.model_id;
    optB.textContent = `+ 对比 ${shortName}`;
    selB.appendChild(optB);
  }
  if (curA && state.models.some((m) => m.model_id === curA)) selA.value = curA;
  if (curB && state.models.some((m) => m.model_id === curB)) selB.value = curB;
}

function renderModelsTable() {
  $("models-tbody").innerHTML = state.models
    .map(
      (m) => `<tr>
        <td><strong>${escapeHtml(m.model_id)}</strong>${m.pinned ? ' <span class="pill pill-amber">PIN</span>' : ""}</td>
        <td>${escapeHtml(m.family)}</td>
        <td>${m.port}</td>
        <td>${pill(m.state)}</td>
        <td>${m.inflight}</td>
        <td><div class="inline-actions">
          <button class="btn-soft" data-mact="pin" data-mid="${escapeAttr(m.model_id)}" data-pinned="${!m.pinned}">${m.pinned ? t("action.unpin", "取消常驻") : t("action.pin", "常驻")}</button>
          <button class="btn-soft" data-mact="load" data-mid="${escapeAttr(m.model_id)}">${t("action.load", "加载")}</button>
          <button class="btn-soft" data-mact="release" data-mid="${escapeAttr(m.model_id)}">${t("action.release", "释放")}</button>
        </div></td>
      </tr>`
    )
    .join("");
}

async function refreshOverview() {
  try {
    const data = await apiJson("/api/overview");
    renderTelemetry(data.telemetry);
    if (data.summary) {
      const s = data.summary;
      const byMod = {};
      for (const row of s.by_modality || []) byMod[row.modality] = row;
      const chatCnt = (byMod.chat?.total_jobs || 0) + (byMod.vision?.total_jobs || 0);
      const imgCnt = byMod.image?.succeeded_jobs || 0;
      const vidCnt = byMod.video?.succeeded_jobs || 0;
      const musCnt = byMod.music?.succeeded_jobs || 0;
      const voiceCnt = (byMod.tts?.total_jobs || 0) + (byMod.asr?.total_jobs || 0);
      const mediaTotal = imgCnt + vidCnt + musCnt;

      $("kpi-total-jobs").textContent = s.total_jobs ?? 0;
      $("kpi-24h-sub").textContent = state.locale === "zh-CN" ? `近 24 小时 ${s.last_24h_jobs ?? 0} 次` : `Last 24h: ${s.last_24h_jobs ?? 0}`;
      $("kpi-tokens").textContent = (s.total_completion_tokens ?? 0).toLocaleString();
      $("kpi-speed-sub").textContent = s.avg_tok_per_sec
        ? (state.locale === "zh-CN" ? `均速 ${s.avg_tok_per_sec.toFixed(1)} tok/s` : `Avg ${s.avg_tok_per_sec.toFixed(1)} tok/s`)
        : (state.locale === "zh-CN" ? "暂无速率样本" : "No speed samples");
      $("kpi-ttft").textContent = s.avg_ttft_ms ? `${Math.round(s.avg_ttft_ms)} ms` : "--";
      $("kpi-text-jobs-sub").textContent = state.locale === "zh-CN" ? `对话与识图 ${chatCnt} 次` : `Chat & Vision: ${chatCnt}`;
      $("kpi-gpu-sec").textContent = `${(s.total_gpu_seconds ?? 0).toFixed(1)}s`;
      $("kpi-media-sub").textContent = state.locale === "zh-CN" ? `媒体产出 ${mediaTotal} 件` : `Media outputs: ${mediaTotal}`;

      $("mod-chat-cnt").textContent = chatCnt;
      $("mod-image-cnt").textContent = imgCnt;
      $("mod-video-cnt").textContent = vidCnt;
      $("mod-music-cnt").textContent = musCnt;
      $("mod-voice-cnt").textContent = voiceCnt;
    }
    const jobs = data.recent_jobs || [];
    $("ledger-tbody").innerHTML = jobs.length
      ? jobs
          .map((j) => {
            const speed = j.tok_per_sec
              ? `${j.tok_per_sec.toFixed(1)} tok/s${j.ttft_ms ? ` · ${j.ttft_ms}ms` : ""}`
              : j.rtf
              ? `RTF ${j.rtf.toFixed(2)}`
              : j.duration_ms
              ? `${(j.duration_ms / 1000).toFixed(1)}s`
              : "-";
            const vram = j.peak_vram_mb ? `${Math.round(j.peak_vram_mb)} MiB${j.avg_power_w ? ` · ${j.avg_power_w.toFixed(0)}W` : ""}` : "-";
            return `<tr>
              <td class="mono-input">${escapeHtml(j.id)}</td>
              <td><span class="pill">${escapeHtml(modalityLabel(j.modality))}</span></td>
              <td>${escapeHtml(j.node)}</td>
              <td>${escapeHtml(j.model)}</td>
              <td>${pill(j.status)}</td>
              <td>${escapeHtml(speed)}</td>
              <td>${escapeHtml(vram)}</td>
              <td>${j.status !== "running" ? `<button class="danger-link" data-del-job="${escapeAttr(j.id)}">删除</button>` : ""}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="8" class="empty-sub" style="text-align:center;padding:24px">${t("ledger.empty", "暂无任务记录")}</td></tr>`;
  } catch (e) {
    console.error("overview refresh failed", e);
  }
}

async function refreshGallery(modality) {
  const stageId = modality === "image" ? "img-preview" : modality === "video" ? "vid-preview" : "music-preview";
  const stage = $(stageId);
  if (!stage) return;
  try {
    const data = await apiJson(`/api/gallery?modality=${modality}&limit=24`);
    const items = data.items || [];
    for (const it of items) state.galleryById[it.job_id] = it;
    if (!items.length) {
      stage.innerHTML = `<div class="empty-canvas"><div class="empty-title">${modality === "image" ? "作品画廊" : modality === "video" ? "视频放映台" : "音乐曲库"}</div><div class="empty-sub">暂无本地归档资产。</div></div>`;
      return;
    }
    if (modality === "music") {
      stage.innerHTML = `<div class="music-list">${items
        .map(
          (it) => `<div class="music-item">
            <div class="asset-foot"><strong>${escapeHtml(it.model.split("/").pop())}</strong><span>${it.gen_sec ? `${it.gen_sec}s` : ""}</span></div>
            <div class="asset-prompt">${escapeHtml(it.prompt || it.job_id)}</div>
            <audio src="${it.media_url}" controls style="width:100%"></audio>
            <div class="asset-foot">
              <span class="mono-input">${escapeHtml(it.job_id)}</span>
              <div class="inline-actions">
                <button class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${t("action.details", "详情")}</button>
                <a class="link-btn" href="${it.media_url}" download>${t("action.download", "下载")}</a>
                <button class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="music">${t("action.delete", "删除")}</button>
              </div>
            </div>
          </div>`
        )
        .join("")}</div>`;
      return;
    }
    stage.innerHTML = `<div class="gallery-grid">${items
      .map((it) => {
        const media =
          modality === "image"
            ? `<a href="${it.media_url}" target="_blank" rel="noopener"><img src="${it.media_url}" loading="lazy" alt="asset" /></a>`
            : `<video src="${it.media_url}" controls preload="metadata"></video>`;
        const shortModel = (it.model || "").split("/").pop();
        const dim = it.width && it.height ? `${it.width}×${it.height}` : "";
        const perf = [dim, it.steps ? `${it.steps}步` : "", it.gen_sec ? `${it.gen_sec}s` : ""].filter(Boolean).join(" · ");
        const refTag = it.has_input_image ? `<span class="pill pill-amber">${modality === "image" ? "I2I" : "I2V"}</span>` : "";
        return `<article class="asset-card">
          <div class="asset-media">${media}</div>
          <div class="asset-body">
            <div class="asset-tags"><span class="pill">${escapeHtml(shortModel)}</span>${refTag}</div>
            <div class="asset-prompt" title="${escapeAttr(it.prompt)}">${escapeHtml(it.prompt || it.job_id)}</div>
            <div class="asset-foot">
              <span>${escapeHtml(perf || it.job_id)}</span>
              <div class="inline-actions">
                <button class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${t("action.details", "详情")}</button>
                <a class="link-btn" href="${it.media_url}" download>${t("action.download", "下载")}</a>
                <button class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="${modality}">${t("action.delete", "删除")}</button>
              </div>
            </div>
          </div>
        </article>`;
      })
      .join("")}</div>`;
  } catch (e) {
    console.error("gallery load failed", e);
  }
}

function openMetaModal(jobId) {
  const it = state.galleryById[jobId];
  if (!it) return;
  state.currentMetaJobId = jobId;
  const m = it.metadata || {};
  const dim = it.width && it.height ? `${it.width} × ${it.height}` : "-";
  const pairs = [
    ["模型", it.model],
    ["执行节点", it.node],
    ["任务编号", it.job_id],
    ["创建时间", (it.created_at || "").replace("T", " ").slice(0, 19)],
    ["分辨率", dim],
    ["步数 / CFG", [it.steps != null ? `${it.steps} 步` : null, it.guidance != null ? `CFG ${it.guidance}` : null].filter(Boolean).join(" · ") || "-"],
    ["随机种子", it.seed != null ? String(it.seed) : "-"],
    ["耗时", [it.load_sec != null ? `加载 ${it.load_sec}s` : null, it.gen_sec != null ? `生成 ${it.gen_sec}s` : null, it.warm_hit ? "热命中" : null].filter(Boolean).join(" · ") || (it.duration_ms ? `${(it.duration_ms / 1000).toFixed(1)}s` : "-")],
    ["显存 / 功耗", [it.peak_vram_mb ? `${Math.round(it.peak_vram_mb)} MiB` : null, it.avg_power_w ? `${it.avg_power_w.toFixed(0)} W` : null].filter(Boolean).join(" · ") || "-"],
    ["LoRA / 量化", [it.lora || "无", m.quant ? `Quant: ${m.quant}` : null].filter(Boolean).join(" · ")],
  ];
  if (it.modality === "video") {
    pairs.push(["帧数 / 帧率", `${it.num_frames || "-"} 帧 · ${it.fps || "-"} fps`]);
  }
  if (it.has_input_image) {
    const strFmt = it.strength != null ? Number(it.strength).toFixed(2) : "0.65";
    pairs.push(["参考图模式", it.modality === "image" ? `I2I (强度 ${strFmt})` : "I2V 首帧驱动"]);
  }
  const gridHtml = `<div class="meta-grid">${pairs
    .map(([k, v]) => `<div class="meta-kv"><span class="meta-k">${escapeHtml(k)}</span><span class="meta-v">${escapeHtml(v)}</span></div>`)
    .join("")}</div>`;
  const refHtml = it.ref_image_url
    ? `<div><div class="meta-k" style="margin-bottom:4px">参考原图</div><img class="meta-ref-thumb" src="${it.ref_image_url}" alt="ref" /></div>`
    : "";
  const promptHtml = `<div><div class="meta-k" style="margin-bottom:4px">提示词</div><div class="meta-text-block">${escapeHtml(it.prompt || "(空)")}</div></div>`;
  const negHtml = it.negative_prompt
    ? `<div><div class="meta-k" style="margin-bottom:4px">负向提示词</div><div class="meta-text-block">${escapeHtml(it.negative_prompt)}</div></div>`
    : "";
  $("meta-body").innerHTML = gridHtml + refHtml + promptHtml + negHtml;
  $("btn-meta-download").href = it.media_url;
  $("btn-meta-reuse").classList.toggle("hidden", !["image", "video", "music"].includes(it.modality));
  $("meta-modal").classList.remove("hidden");
}

function reuseMetaParams() {
  const it = state.galleryById[state.currentMetaJobId];
  if (!it) return;
  if (it.modality === "image") {
    switchView("image");
    $("img-prompt").value = it.prompt || "";
    $("img-model").value = it.model || "Tongyi-MAI/Z-Image-Turbo";
    if (it.node === "mac_local" || it.node === "wsl_cuda") $("img-node").value = it.node;
    if (it.steps) $("img-steps").value = it.steps;
    if (it.guidance != null) $("img-guidance").value = it.guidance;
    if (it.seed != null) $("img-seed").value = it.seed;
    if (it.strength != null) $("img-strength").value = Number(it.strength).toFixed(2);
    $("img-lora").value = it.lora || "";
    $("img-neg").value = it.negative_prompt || "";
    if (it.width && it.height) {
      state.imgSize = `${it.width}x${it.height}`;
      $("img-ratio-group").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.size === state.imgSize));
    }
  } else if (it.modality === "video") {
    switchView("video");
    $("vid-prompt").value = it.prompt || "";
    $("vid-model").value = it.model || "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    if (it.node === "mac_local" || it.node === "wsl_cuda") $("vid-node").value = it.node;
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
  } else if (it.modality === "music") {
    switchView("music");
    $("music-prompt").value = it.prompt || "";
    if (it.metadata?.lyrics != null) $("music-lyrics").value = it.metadata.lyrics;
  }
  $("meta-modal").classList.add("hidden");
}

async function deleteJobAsset(jobId, modality) {
  await apiJson(`/api/jobs/${jobId}`, { method: "DELETE" });
  refreshOverview();
  if (modality) refreshGallery(modality);
}

async function refreshModels() {
  try {
    const data = await apiJson("/api/models");
    state.models = data.models || [];
    populateModelSelects();
    renderModelsTable();
  } catch (e) {
    console.error(e);
  }
}

async function refreshVoices() {
  try {
    const data = await apiJson("/api/voices");
    state.voices = data.voices || [];
    $("tts-voice").innerHTML = state.voices
      .map((v) => {
        const hasTag = v.name.toLowerCase().includes(`(${v.mode.toLowerCase()})`) || (v.mode === "custom" && v.name.toLowerCase().includes("customvoice"));
        const label = hasTag ? v.name : `${v.name} (${v.mode})`;
        return `<option value="${escapeAttr(v.id)}">${escapeHtml(label)}</option>`;
      })
      .join("");
  } catch (e) {
    console.error(e);
  }
}

async function refreshWorkflows() {
  try {
    const data = await apiJson("/api/workflows");
    const list = data.workflows || [];
    $("workflows-tbody").innerHTML = list.length
      ? list
          .map(
            (w) => `<tr>
            <td class="mono-input">${escapeHtml(w.job_id)}</td>
            <td>${escapeHtml(w.name)}</td>
            <td>${pill(w.status)}</td>
            <td>${w.duration_ms ? `${(w.duration_ms / 1000).toFixed(1)}s` : "-"}</td>
            <td><button class="link-btn" data-wf-load="${escapeAttr(w.id)}">载入</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="empty-sub" style="text-align:center;padding:20px">暂无历史工作流</td></tr>`;
    window.__miraWorkflows = list;
  } catch (e) {
    console.error(e);
  }
}

async function streamCompletion(model, messages, targetEl, metricsEl) {
  const t0 = performance.now();
  let ttft = null;
  let content = "";
  let tokens = 0;
  let usageTokens = null;

  const resp = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      model,
      messages,
      stream: true,
      temperature: parseFloat($("chat-temp").value || "0.7"),
      max_tokens: parseInt($("chat-max-tokens").value || "1024", 10),
      reasoning_effort: $("chat-reasoning").value,
    }),
  });
  if (!resp.ok) {
    targetEl.textContent = `Error (${resp.status}): ${await resp.text()}`;
    return "";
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
        const delta = chunk.choices?.[0]?.delta;
        const piece = delta?.content || delta?.reasoning_content || "";
        if (piece) {
          if (ttft === null) ttft = Math.round(performance.now() - t0);
          content += piece;
          tokens += 1;
          targetEl.textContent = content;
        }
      } catch {}
    }
    const elapsedSec = Math.max(0.05, (performance.now() - t0) / 1000);
    const decodeSec = Math.max(0.05, elapsedSec - (ttft || 0) / 1000);
    const shown = usageTokens || tokens;
    metricsEl.textContent = `TTFT ${ttft ?? "-"} ms · ${(shown / decodeSec).toFixed(1)} tok/s · ${shown} tok`;
  }
  refreshOverview();
  return content;
}

async function handleChatSubmit(e) {
  e.preventDefault();
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text && !state.attachedImageDataUrl) return;
  const modelA = $("chat-model-a").value;
  const modelB = $("chat-model-b").value;
  if (!modelA) return;

  const feed = $("chat-feed");
  if (feed.querySelector(".empty-canvas")) feed.innerHTML = "";

  const userContent = state.attachedImageDataUrl
    ? [{ type: "text", text: text || "Describe this image." }, { type: "image_url", image_url: { url: state.attachedImageDataUrl } }]
    : text;

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.innerHTML = `<div class="msg-body"></div>`;
  userDiv.querySelector(".msg-body").textContent = text || "[已附图片]";
  feed.appendChild(userDiv);

  const messages = [];
  const sys = $("chat-system").value.trim();
  if (sys) messages.push({ role: "system", content: sys });
  for (const h of state.chatHistory.slice(-10)) messages.push(h);
  messages.push({ role: "user", content: userContent });

  input.value = "";
  clearAttachedImage();
  $("btn-chat-send").disabled = true;

  try {
    if (modelB && modelB !== modelA) {
      const wrap = document.createElement("div");
      wrap.className = "compare-grid";
      wrap.innerHTML = `
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelA.split("/").pop())}</strong><span class="m-a">...</span></div><div class="msg-body b-a"></div></div>
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelB.split("/").pop())}</strong><span class="m-b">...</span></div><div class="msg-body b-b"></div></div>`;
      feed.appendChild(wrap);
      feed.scrollTop = feed.scrollHeight;
      const ansA = await streamCompletion(modelA, messages, wrap.querySelector(".b-a"), wrap.querySelector(".m-a"));
      await streamCompletion(modelB, messages, wrap.querySelector(".b-b"), wrap.querySelector(".m-b"));
      state.chatHistory.push({ role: "user", content: userContent }, { role: "assistant", content: ansA });
    } else {
      const box = document.createElement("div");
      box.className = "msg";
      box.innerHTML = `<div class="msg-head"><strong>${escapeHtml(modelA.split("/").pop())}</strong><span class="m-a">...</span></div><div class="msg-body"></div>`;
      feed.appendChild(box);
      feed.scrollTop = feed.scrollHeight;
      const ans = await streamCompletion(modelA, messages, box.querySelector(".msg-body"), box.querySelector(".m-a"));
      state.chatHistory.push({ role: "user", content: userContent }, { role: "assistant", content: ans });
    }
  } finally {
    $("btn-chat-send").disabled = false;
    feed.scrollTop = feed.scrollHeight;
  }
}

function clearAttachedImage() {
  state.attachedImageDataUrl = null;
  $("chat-image-file").value = "";
  $("chat-image-preview").classList.add("hidden");
  $("chat-image-preview").innerHTML = "";
}

function clearStudioRef(kind) {
  if (kind === "image") {
    state.imgRefDataUrl = null;
    $("img-ref-file").value = "";
    $("img-ref-preview").classList.add("hidden");
    $("img-ref-preview").innerHTML = "";
  } else {
    state.vidRefDataUrl = null;
    $("vid-ref-file").value = "";
    $("vid-ref-preview").classList.add("hidden");
    $("vid-ref-preview").innerHTML = "";
  }
}

function watchJob(jobId, els, onDone) {
  els.monitor.classList.remove("hidden");
  els.logs.textContent = "";
  els.bar.style.width = "3%";
  els.step.textContent = `任务 ${jobId} 运行中...`;
  els.cancelBtn?.classList.remove("hidden");

  const es = new EventSource(`/api/jobs/${jobId}/events`);
  es.addEventListener("log", (ev) => {
    const d = JSON.parse(ev.data);
    els.logs.textContent += d.message + "\n";
    els.logs.scrollTop = els.logs.scrollHeight;
  });
  es.addEventListener("status", (ev) => {
    const d = JSON.parse(ev.data);
    els.step.textContent = d.message;
    if (d.data?.progress_pct != null) els.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
  });
  es.addEventListener("telemetry", (ev) => {
    const d = JSON.parse(ev.data);
    if (d.data && els.gpu) {
      els.gpu.textContent = `VRAM ${Math.round(d.data.vram_used_mb)}/${Math.round(d.data.vram_total_mb)} MiB · ${Math.round(d.data.temp_c)}°C · ${d.data.power_w.toFixed(0)}W`;
    }
  });
  const finish = (ev) => {
    es.close();
    els.cancelBtn?.classList.add("hidden");
    const d = JSON.parse(ev.data);
    els.step.textContent = `${t(`status.${d.data?.status || d.kind}`, d.data?.status || d.kind)} · ${d.message}`;
    if (d.kind === "done") els.bar.style.width = "100%";
    refreshOverview();
    onDone(d);
  };
  es.addEventListener("done", finish);
  es.addEventListener("error", (ev) => { if (ev.data) finish(ev); });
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
        steps: parseInt($("img-steps").value, 10),
        guidance: parseFloat($("img-guidance").value),
        seed: parseInt($("img-seed").value, 10),
        lora: $("img-lora").value.trim() || null,
        lora_scale: parseFloat($("img-lora-scale").value),
        negative_prompt: $("img-neg").value.trim() || null,
        input_image_base64: state.imgRefDataUrl || null,
        strength: parseFloat($("img-strength").value || "0.65"),
      }),
    });
    state.activeJobs.image = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("img-monitor"), step: $("img-step-text"), gpu: $("img-gpu-live"), bar: $("img-progress-bar"), logs: $("img-logs"), cancelBtn: $("btn-img-cancel") },
      (d) => {
        $("btn-img-gen").disabled = false;
        refreshGallery("image");
        void d;
      }
    );
  } catch (err) {
    $("btn-img-gen").disabled = false;
    alert(err.message);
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
        input_image_base64: state.vidRefDataUrl || null,
      }),
    });
    state.activeJobs.video = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("vid-monitor"), step: $("vid-step-text"), gpu: $("vid-gpu-live"), bar: $("vid-progress-bar"), logs: $("vid-logs"), cancelBtn: $("btn-vid-cancel") },
      (d) => {
        $("btn-vid-gen").disabled = false;
        refreshGallery("video");
        void d;
      }
    );
  } catch (err) {
    $("btn-vid-gen").disabled = false;
    alert(err.message);
  }
}

async function runMusicGen() {
  const prompt = $("music-prompt").value.trim();
  if (!prompt) return;
  $("btn-music-gen").disabled = true;
  try {
    const res = await apiJson("/api/music/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        model: state.musicModel,
        lyrics: $("music-lyrics").value,
        instrumental: $("music-instrumental").checked,
        duration_sec: state.musicDur,
        steps: 30,
      }),
    });
    state.activeJobs.music = res.job_id;
    watchJob(
      res.job_id,
      { monitor: $("music-monitor"), step: $("music-step-text"), gpu: null, bar: $("music-progress-bar"), logs: $("music-logs"), cancelBtn: $("btn-music-cancel") },
      (d) => {
        $("btn-music-gen").disabled = false;
        refreshGallery("music");
        void d;
      }
    );
  } catch (err) {
    $("btn-music-gen").disabled = false;
    alert(err.message);
  }
}

async function runTts() {
  const input = $("tts-text").value.trim();
  if (!input) return;
  $("btn-tts-run").disabled = true;
  $("tts-status").textContent = "合成中...";
  try {
    const res = await apiJson("/api/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input,
        voice: $("tts-voice").value,
        language: $("tts-lang").value,
        temperature: parseFloat($("tts-temp").value),
        seed: parseInt($("tts-seed").value, 10),
        loudnorm: $("tts-loudnorm").checked,
        verify_asr: $("tts-verify-asr").checked,
        max_retries: parseInt($("tts-retries").value, 10),
      }),
    });
    $("tts-result").classList.remove("hidden");
    $("tts-audio").src = res.artifact_url;
    $("tts-meta").innerHTML = `<span>${res.duration_sec}s · RTF ${res.rtf}</span><a class="link-btn" href="${res.artifact_url}" download>下载 WAV</a>`;
    const diffBox = $("tts-diff-box");
    if (res.verification) {
      diffBox.classList.remove("hidden");
      const v = res.verification;
      const badge = `<span class="pill ${v.passed ? "pill-green" : "pill-amber"}">复听 ${(v.similarity * 100).toFixed(1)}% (${v.attempts}x)</span>`;
      const spans = (v.diff || []).map((s) => `<span class="diff-${s.op}">${escapeHtml(s.text)}</span>`).join("");
      diffBox.innerHTML = `<div class="node-foot-row"><span>ASR 核字对比</span>${badge}</div><div style="margin-top:6px">${spans}</div>`;
    } else {
      diffBox.classList.add("hidden");
    }
    $("tts-status").textContent = "";
    refreshOverview();
  } catch (err) {
    $("tts-status").textContent = err.message;
  } finally {
    $("btn-tts-run").disabled = false;
  }
}

async function runAsr() {
  const file = $("asr-file").files?.[0];
  if (!file) return;
  $("btn-asr-run").disabled = true;
  $("asr-status").textContent = "转写中...";
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("language", $("asr-lang").value);
    const res = await apiJson("/api/voice/transcribe", { method: "POST", body: fd });
    $("asr-output").value = res.text || "";
    state.lastSrt = res.srt || "";
    $("asr-status").textContent = `${res.duration_sec}s · RTF ${res.rtf}`;
    refreshOverview();
  } catch (err) {
    $("asr-status").textContent = err.message;
  } finally {
    $("btn-asr-run").disabled = false;
  }
}

async function refreshWslCache(prune = false) {
  $("wsl-cache-summary").textContent = prune ? "正在清理 WSL 缓存..." : "正在读取 WSL 缓存...";
  try {
    const res = await apiJson(prune ? "/api/wsl/cache" : "/api/wsl/cache?prune=false", { method: prune ? "POST" : "GET" });
    const pct = res.max_gb > 0 ? Math.min(100, (res.total_gb / res.max_gb) * 100) : 0;
    $("wsl-cache-track").classList.remove("hidden");
    $("wsl-cache-bar").style.width = `${pct.toFixed(1)}%`;
    $("wsl-cache-summary").textContent = `已用 ${res.total_gb} / ${res.max_gb} GB（共 ${res.entries.length} 个模型）`;
    $("wsl-cache-list").innerHTML = res.entries.length
      ? res.entries.map((e) => `<div class="cache-row"><span>${escapeHtml(e.name.replace("models--", "").replace(/--/g, "/"))}</span><strong>${(e.size_mb / 1024).toFixed(2)} GB</strong></div>`).join("")
      : `<div class="empty-sub">缓存为空</div>`;
  } catch (err) {
    $("wsl-cache-summary").textContent = err.message;
  }
}

async function runCustomWorkflow() {
  const script = $("wf-script").value;
  const name = $("wf-name").value.trim() || "workflow.py";
  if (!script.trim()) return;
  $("btn-wf-run").disabled = true;
  $("wf-status").textContent = "提交中...";
  const logEl = $("wf-logs");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  try {
    const res = await apiJson("/api/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, script, modality: "workflow" }),
    });
    $("wf-status").textContent = `运行中 ${res.job_id}`;
    const es = new EventSource(`/api/jobs/${res.job_id}/events`);
    es.addEventListener("log", (ev) => {
      const d = JSON.parse(ev.data);
      logEl.textContent += d.message + "\n";
      logEl.scrollTop = logEl.scrollHeight;
    });
    const done = (ev) => {
      es.close();
      $("btn-wf-run").disabled = false;
      const d = JSON.parse(ev.data);
      $("wf-status").textContent = t(`status.${d.data?.status || d.kind}`, d.kind);
      refreshWorkflows();
      refreshOverview();
    };
    es.addEventListener("done", done);
    es.addEventListener("error", (ev) => { if (ev.data) done(ev); });
  } catch (err) {
    $("btn-wf-run").disabled = false;
    $("wf-status").textContent = err.message;
  }
}

function connectTelemetrySse() {
  const es = new EventSource("/api/telemetry/stream");
  es.addEventListener("telemetry", (ev) => {
    $("sse-text").textContent = t("status.live", "实时连接");
    try { renderTelemetry(JSON.parse(ev.data)); } catch {}
  });
  es.onerror = () => { $("sse-text").textContent = t("status.reconnecting", "重连中..."); };
}

function escapeHtml(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function escapeAttr(s) { return escapeHtml(s).replace(/'/g, "&#39;"); }

function bindEvents() {
  $("main-nav").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchView(btn.dataset.view);
  });
  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.altKey) && e.key >= "1" && e.key <= "7") {
      e.preventDefault();
      switchView(views[Number(e.key) - 1]);
    }
  });

  $("btn-theme").addEventListener("click", () => setTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-locale").addEventListener("click", () => loadLocale(state.locale === "zh-CN" ? "en-US" : "zh-CN"));
  $("btn-settings").addEventListener("click", () => $("settings-popover").classList.toggle("hidden"));

  $("btn-refresh-overview").addEventListener("click", refreshOverview);
  $("btn-probe-wsl").addEventListener("click", async () => { await apiJson("/api/wsl/probe"); refreshOverview(); });
  $("btn-wsl-unload").addEventListener("click", async () => { await apiJson("/api/wsl/unload", { method: "POST" }); refreshOverview(); });
  $("btn-colab-probe").addEventListener("click", async () => { await apiJson("/api/colab/status"); refreshOverview(); });
  $("btn-colab-wake").addEventListener("click", async () => {
    try { await apiJson("/api/colab/wake", { method: "POST", body: "{}" }); refreshOverview(); } catch (e) { alert(e.message); }
  });
  $("btn-colab-stop").addEventListener("click", async () => {
    try { await apiJson("/api/colab/stop", { method: "POST", body: "{}" }); refreshOverview(); } catch (e) { alert(e.message); }
  });

  // Global delegated one-click delete & metadata inspector
  document.addEventListener("click", async (e) => {
    const metaBtn = e.target.closest("button[data-meta-job]");
    if (metaBtn) {
      openMetaModal(metaBtn.dataset.metaJob);
      return;
    }
    const btn = e.target.closest("button[data-del-job]");
    if (!btn) return;
    const jid = btn.dataset.delJob;
    const mod = btn.dataset.delMod || null;
    btn.disabled = true;
    try {
      await deleteJobAsset(jid, mod);
    } catch (err) {
      alert(err.message);
      btn.disabled = false;
    }
  });
  $("btn-meta-close").addEventListener("click", () => $("meta-modal").classList.add("hidden"));
  $("btn-meta-reuse").addEventListener("click", reuseMetaParams);
  $("meta-modal").addEventListener("click", (e) => {
    if (e.target.id === "meta-modal") $("meta-modal").classList.add("hidden");
  });

  // Drawers
  $("btn-chat-opts").addEventListener("click", () => $("chat-opts-drawer").classList.toggle("hidden"));
  $("btn-img-opts").addEventListener("click", () => $("img-opts-drawer").classList.toggle("hidden"));
  $("btn-vid-opts").addEventListener("click", () => $("vid-opts-drawer").classList.toggle("hidden"));
  $("btn-tts-opts").addEventListener("click", () => $("tts-opts-drawer").classList.toggle("hidden"));

  // Presets & segmented controls
  $("img-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("img-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    $("img-node").value = c.dataset.node;
    $("img-model").value = c.dataset.model;
    $("img-steps").value = c.dataset.steps;
    $("img-guidance").value = c.dataset.guidance;
  });
  $("img-ratio-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("img-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.imgSize = b.dataset.size;
  });

  $("vid-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("vid-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    $("vid-node").value = c.dataset.node;
    $("vid-model").value = c.dataset.model;
    $("vid-steps").value = c.dataset.steps;
    if (c.dataset.frames) $("vid-frames").value = c.dataset.frames;
    if (c.dataset.fps) $("vid-fps").value = c.dataset.fps;
    if (c.dataset.size) {
      state.vidSize = c.dataset.size;
      $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.size === state.vidSize));
    }
  });
  $("vid-ratio-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("vid-ratio-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.vidSize = b.dataset.size;
  });

  $("music-presets").addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("music-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.musicModel = c.dataset.model;
  });
  $("music-dur-group").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("music-dur-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.musicDur = parseInt(b.dataset.dur, 10);
  });
  $("music-tags").addEventListener("click", (e) => {
    const b = e.target.closest(".tag-chip");
    if (!b) return;
    const ta = $("music-lyrics");
    ta.value = `${ta.value.trimEnd()}\n${b.textContent}\n`;
    ta.focus();
  });

  // Voice & Models tabs
  $("voice-tabs").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    $("voice-tabs").querySelectorAll(".seg-tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    document.querySelectorAll(".voice-pane").forEach((p) => p.classList.toggle("active", p.id === `vtab-${b.dataset.vtab}`));
  });
  $("models-tabs").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    $("models-tabs").querySelectorAll(".seg-tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    document.querySelectorAll(".models-pane").forEach((p) => p.classList.toggle("active", p.id === `mtab-${b.dataset.mtab}`));
    if (b.dataset.mtab === "cache") refreshWslCache(false);
  });

  // Chat
  $("chat-form").addEventListener("submit", handleChatSubmit);
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("chat-form").requestSubmit();
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("btn-chat-clear").addEventListener("click", () => {
    state.chatHistory = [];
    $("chat-feed").innerHTML = `<div class="empty-canvas"><div class="empty-title">已清空会话</div></div>`;
    clearAttachedImage();
  });
  $("chat-image-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.attachedImageDataUrl = reader.result;
      const p = $("chat-image-preview");
      p.classList.remove("hidden");
      p.innerHTML = `<img src="${reader.result}" /><span>${escapeHtml(f.name)}</span><button class="link-btn" id="btn-rm-img">移除</button>`;
      $("btn-rm-img").onclick = clearAttachedImage;
    };
    reader.readAsDataURL(f);
  });
  $("img-ref-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.imgRefDataUrl = reader.result;
      const p = $("img-ref-preview");
      p.classList.remove("hidden");
      p.innerHTML = `<img src="${reader.result}" /><span>参考图 · ${escapeHtml(f.name)}</span><button type="button" class="link-btn" id="btn-rm-img-ref">移除</button>`;
      $("btn-rm-img-ref").onclick = () => clearStudioRef("image");
    };
    reader.readAsDataURL(f);
  });
  $("vid-ref-file").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.vidRefDataUrl = reader.result;
      const p = $("vid-ref-preview");
      p.classList.remove("hidden");
      p.innerHTML = `<img src="${reader.result}" /><span>首帧图 (I2V) · ${escapeHtml(f.name)}</span><button type="button" class="link-btn" id="btn-rm-vid-ref">移除</button>`;
      $("btn-rm-vid-ref").onclick = () => clearStudioRef("video");
    };
    reader.readAsDataURL(f);
  });

  // Studio actions
  $("btn-img-gen").addEventListener("click", runImageGen);
  $("btn-img-cancel").addEventListener("click", () => state.activeJobs.image && apiJson(`/api/jobs/${state.activeJobs.image}/cancel`, { method: "POST" }));
  $("btn-vid-gen").addEventListener("click", runVideoGen);
  $("btn-vid-cancel").addEventListener("click", () => state.activeJobs.video && apiJson(`/api/jobs/${state.activeJobs.video}/cancel`, { method: "POST" }));
  $("btn-music-gen").addEventListener("click", runMusicGen);
  $("btn-music-cancel").addEventListener("click", () => state.activeJobs.music && apiJson(`/api/jobs/${state.activeJobs.music}/cancel`, { method: "POST" }));

  $("btn-tts-run").addEventListener("click", runTts);
  $("btn-asr-run").addEventListener("click", runAsr);
  $("btn-voice-unload").addEventListener("click", async () => { await apiJson("/api/voice/unload", { method: "POST" }); $("tts-status").textContent = "语音模型已释放"; });
  $("btn-asr-copy").addEventListener("click", () => navigator.clipboard.writeText($("asr-output").value));
  $("btn-asr-srt").addEventListener("click", () => {
    if (!state.lastSrt) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([state.lastSrt], { type: "text/plain;charset=utf-8" }));
    a.download = "transcript.srt";
    a.click();
  });

  $("btn-refresh-models").addEventListener("click", refreshModels);
  $("models-tbody").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-mact]");
    if (!btn) return;
    btn.disabled = true;
    try {
      await apiJson(`/api/models/${btn.dataset.mid}/${btn.dataset.mact}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: btn.dataset.mact === "pin" ? JSON.stringify({ pinned: btn.dataset.pinned === "true" }) : "{}",
      });
      await refreshModels();
    } catch (err) { alert(err.message); } finally { btn.disabled = false; }
  });

  $("btn-cache-refresh").addEventListener("click", () => refreshWslCache(false));
  $("btn-cache-prune").addEventListener("click", () => refreshWslCache(true));
  $("btn-wf-run").addEventListener("click", runCustomWorkflow);
  $("workflows-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-wf-load]");
    if (!btn) return;
    const wf = (window.__miraWorkflows || []).find((x) => x.id === btn.dataset.wfLoad);
    if (wf) { $("wf-name").value = wf.name; $("wf-script").value = wf.script_source; }
  });
}

(async function init() {
  setTheme(state.theme);
  bindEvents();
  await loadLocale(state.locale);
  await Promise.all([refreshOverview(), refreshVoices()]);
  connectTelemetrySse();
})();
