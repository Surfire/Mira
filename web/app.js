const state = {
  locale: localStorage.getItem("mira.locale") || "zh-CN",
  theme: localStorage.getItem("mira.theme") || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  dict: {},
  models: [],
  voices: [],
  chatHistory: [],
  attachedImageDataUrl: null,
  lastSrt: "",
  activeImageJob: null,
  activeVideoJob: null,
};

const $ = (id) => document.getElementById(id);
const views = ["overview", "chat", "image", "video", "voice", "models"];

function apiKey() {
  return $("api-key-input").value.trim();
}

function authHeaders(extra = {}) {
  const h = { ...extra };
  const k = apiKey();
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    ...opts,
    headers: authHeaders(opts.headers || {}),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data?.error?.message || `HTTP ${resp.status}`);
  }
  return data;
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("mira.theme", theme);
}

async function loadLocale(loc) {
  state.locale = loc;
  localStorage.setItem("mira.locale", loc);
  document.documentElement.lang = loc;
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
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === name);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${name}`);
  });
  if (name === "models") {
    refreshModels();
    refreshWorkflows();
  } else if (name === "voice" && state.voices.length === 0) {
    refreshVoices();
  }
}

function stateBadge(st) {
  if (st === "loaded" || st === "succeeded" || st === "online") {
    return `<span class="badge badge-green">${t(`status.${st}`, st)}</span>`;
  }
  if (st === "released" || st === "running" || st === "waking") {
    return `<span class="badge badge-amber">${t(`status.${st}`, st)}</span>`;
  }
  if (st === "failed" || st === "offline") {
    return `<span class="badge badge-red">${t(`status.${st}`, st)}</span>`;
  }
  return `<span class="badge">${t(`status.${st}`, st)}</span>`;
}

function renderTelemetry(snap) {
  if (!snap) return;
  const mac = snap.mac || {};
  const used = mac.used_gb ?? 0;
  const total = mac.total_gb ?? 0;
  const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  $("mac-mem-main").textContent = `${used.toFixed(1)} / ${total.toFixed(0)} GB`;
  $("mac-mem-bar").style.width = `${pct.toFixed(1)}%`;
  $("mac-mem-sub").textContent = `Wired ${(mac.wired_gb ?? 0).toFixed(1)} GB · Compressed ${(mac.compressed_gb ?? 0).toFixed(1)} GB · Pressure ${mac.memory_pressure || "normal"}`;
  $("mac-thermal").textContent = mac.thermal_state || "nominal";

  const wsl = snap.wsl || {};
  const wBadge = $("wsl-badge");
  if (!wsl.enabled) {
    wBadge.className = "badge";
    wBadge.textContent = t("status.disabled", "disabled");
    $("wsl-gpu-main").textContent = "Disabled";
  } else if (wsl.reachable) {
    wBadge.className = wsl.active_job_id ? "badge badge-amber" : "badge badge-green";
    wBadge.textContent = wsl.active_job_id ? `Busy (${wsl.active_job_id})` : t("status.online", "Online");
    $("wsl-gpu-main").textContent = (wsl.gpu_name || "CUDA GPU").replace("NVIDIA GeForce ", "");
    const vPct = wsl.vram_total_mb > 0 ? Math.min(100, (wsl.vram_used_mb / wsl.vram_total_mb) * 100) : 0;
    $("wsl-vram-bar").style.width = `${vPct.toFixed(1)}%`;
    $("wsl-gpu-sub").textContent = `VRAM ${Math.round(wsl.vram_used_mb)} / ${Math.round(wsl.vram_total_mb)} MiB · ${Math.round(wsl.gpu_util_pct)}% · ${Math.round(wsl.temp_c)}°C · ${wsl.power_w.toFixed(1)} W`;
  } else {
    wBadge.className = "badge badge-red";
    wBadge.textContent = t("status.offline", "Offline");
    $("wsl-gpu-main").textContent = "Unreachable";
  }

  const colab = snap.colab || {};
  $("colab-badge").textContent = colab.state || "disabled";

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
  selB.innerHTML = `<option value="">Single Model</option>`;
  for (const m of state.models) {
    const optA = document.createElement("option");
    optA.value = m.model_id;
    optA.textContent = `${m.model_id} [${m.state}]`;
    selA.appendChild(optA);
    const optB = document.createElement("option");
    optB.value = m.model_id;
    optB.textContent = m.model_id;
    selB.appendChild(optB);
  }
  if (curA && state.models.some((m) => m.model_id === curA)) selA.value = curA;
  if (curB && state.models.some((m) => m.model_id === curB)) selB.value = curB;
}

function renderModelsTable() {
  const tbody = $("models-tbody");
  tbody.innerHTML = state.models
    .map(
      (m) => `
      <tr>
        <td><strong>${escapeHtml(m.model_id)}</strong>${m.pinned ? ' <span class="badge badge-amber">PIN</span>' : ""}</td>
        <td>${escapeHtml(m.family)}</td>
        <td>${m.port}</td>
        <td>${stateBadge(m.state)}</td>
        <td>${m.inflight}</td>
        <td class="btn-group">
          <button class="btn-secondary btn-sm" data-mact="pin" data-mid="${escapeAttr(m.model_id)}" data-pinned="${!m.pinned}">${m.pinned ? t("action.unpin", "Unpin") : t("action.pin", "Pin")}</button>
          <button class="btn-secondary btn-sm" data-mact="load" data-mid="${escapeAttr(m.model_id)}">${t("action.load", "Load")}</button>
          <button class="btn-secondary btn-sm" data-mact="release" data-mid="${escapeAttr(m.model_id)}">${t("action.release", "Release")}</button>
        </td>
      </tr>`
    )
    .join("");
}

async function refreshOverview() {
  try {
    const data = await apiJson("/api/overview");
    renderTelemetry(data.telemetry);
    if (data.summary) {
      $("kpi-total-jobs").textContent = data.summary.total_jobs ?? 0;
      $("kpi-24h-jobs").textContent = data.summary.last_24h_jobs ?? 0;
      $("kpi-tokens").textContent = (data.summary.total_completion_tokens ?? 0).toLocaleString();
      $("kpi-gpu-sec").textContent = `${(data.summary.total_gpu_seconds ?? 0).toFixed(1)}s`;
    }
    const jobs = data.recent_jobs || [];
    $("ledger-tbody").innerHTML = jobs.length
      ? jobs
          .map((j) => {
            const speed = j.tok_per_sec
              ? `${j.tok_per_sec.toFixed(1)} tok/s${j.ttft_ms ? ` · TTFT ${j.ttft_ms}ms` : ""}`
              : j.rtf
              ? `RTF ${j.rtf.toFixed(2)}`
              : j.duration_ms
              ? `${(j.duration_ms / 1000).toFixed(2)}s`
              : "-";
            const vram = j.peak_vram_mb
              ? `${Math.round(j.peak_vram_mb)} MiB${j.avg_power_w ? ` · ${j.avg_power_w.toFixed(0)}W` : ""}`
              : "-";
            return `<tr>
              <td class="mono-input">${escapeHtml(j.id)}</td>
              <td><span class="badge">${escapeHtml(j.modality)}</span></td>
              <td>${escapeHtml(j.node)}</td>
              <td>${escapeHtml(j.model)}</td>
              <td>${stateBadge(j.status)}</td>
              <td>${escapeHtml(speed)}</td>
              <td>${escapeHtml(vram)}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="7" class="empty-hint">No jobs recorded yet.</td></tr>`;
  } catch (e) {
    console.error("overview refresh failed", e);
  }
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
    const sel = $("tts-voice");
    sel.innerHTML = state.voices
      .map((v) => {
        const hasTag = v.name.toLowerCase().includes(`(${v.mode.toLowerCase()})`) ||
          (v.mode === "custom" && v.name.toLowerCase().includes("customvoice"));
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
            <td>${escapeHtml(w.node)}</td>
            <td>${stateBadge(w.status)}</td>
            <td>${w.duration_ms ? `${(w.duration_ms / 1000).toFixed(1)}s` : "-"}</td>
            <td><button class="btn-secondary btn-sm" data-wf-load="${escapeAttr(w.id)}">Load</button></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="empty-hint">No workflows run yet.</td></tr>`;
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

  const body = {
    model,
    messages,
    stream: true,
    temperature: parseFloat($("chat-temp").value || "0.7"),
    max_tokens: parseInt($("chat-max-tokens").value || "1024", 10),
    reasoning_effort: $("chat-reasoning").value,
  };

  const resp = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const err = await resp.text();
    targetEl.textContent = `Error (${resp.status}): ${err}`;
    return "";
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let usageTokens = null;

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
        if (chunk.usage?.completion_tokens) {
          usageTokens = chunk.usage.completion_tokens;
        }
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
    const shownTokens = usageTokens || tokens;
    const tps = (shownTokens / decodeSec).toFixed(1);
    metricsEl.textContent = `TTFT ${ttft ?? "-"} ms · ${tps} tok/s · ${shownTokens} tok`;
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
  if (feed.querySelector(".empty-hint")) feed.innerHTML = "";

  const userContent = state.attachedImageDataUrl
    ? [
        { type: "text", text: text || "Describe this image." },
        { type: "image_url", image_url: { url: state.attachedImageDataUrl } },
      ]
    : text;

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.innerHTML = `<div class="msg-head"><span>You</span><span>${state.attachedImageDataUrl ? "Vision" : "Text"}</span></div><div class="msg-body"></div>`;
  userDiv.querySelector(".msg-body").textContent = text || "[Image attached]";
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
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelA)}</strong><span class="m-a">...</span></div><div class="msg-body b-a"></div></div>
        <div class="msg"><div class="msg-head"><strong>${escapeHtml(modelB)}</strong><span class="m-b">...</span></div><div class="msg-body b-b"></div></div>`;
      feed.appendChild(wrap);
      feed.scrollTop = feed.scrollHeight;
      const ansA = await streamCompletion(modelA, messages, wrap.querySelector(".b-a"), wrap.querySelector(".m-a"));
      await streamCompletion(modelB, messages, wrap.querySelector(".b-b"), wrap.querySelector(".m-b"));
      state.chatHistory.push({ role: "user", content: userContent }, { role: "assistant", content: ansA });
    } else {
      const box = document.createElement("div");
      box.className = "msg";
      box.innerHTML = `<div class="msg-head"><strong>${escapeHtml(modelA)}</strong><span class="m-a">...</span></div><div class="msg-body"></div>`;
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

function watchJob(jobId, els, onDone) {
  els.monitor.classList.remove("hidden");
  els.logs.textContent = "";
  els.bar.style.width = "2%";
  els.step.textContent = `Job ${jobId} running...`;
  els.cancelBtn?.classList.remove("hidden");

  const es = new EventSource(`/api/jobs/${jobId}/events`);
  const appendLog = (line) => {
    els.logs.textContent += line + "\n";
    els.logs.scrollTop = els.logs.scrollHeight;
  };
  es.addEventListener("log", (ev) => {
    const d = JSON.parse(ev.data);
    appendLog(d.message);
  });
  es.addEventListener("status", (ev) => {
    const d = JSON.parse(ev.data);
    els.step.textContent = d.message;
    if (d.data?.progress_pct != null) {
      els.bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
    }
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
    els.step.textContent = `${d.data?.status || d.kind}: ${d.message}`;
    if (d.kind === "done") els.bar.style.width = "100%";
    refreshOverview();
    onDone(d);
  };
  es.addEventListener("done", finish);
  es.addEventListener("error", (ev) => {
    if (ev.data) finish(ev);
  });
}

async function runImageGen() {
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const [w, h] = $("img-size").value.split("x").map(Number);
  $("btn-img-gen").disabled = true;
  try {
    const res = await apiJson("/api/images/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        model: $("img-model").value.trim(),
        width: w,
        height: h,
        steps: parseInt($("img-steps").value, 10),
        guidance: parseFloat($("img-guidance").value),
        seed: parseInt($("img-seed").value, 10),
        lora: $("img-lora").value.trim() || null,
        lora_scale: parseFloat($("img-lora-scale").value),
        negative_prompt: $("img-neg").value.trim() || null,
      }),
    });
    state.activeImageJob = res.job_id;
    watchJob(
      res.job_id,
      {
        monitor: $("img-monitor"),
        step: $("img-step-text"),
        gpu: $("img-gpu-live"),
        bar: $("img-progress-bar"),
        logs: $("img-logs"),
        cancelBtn: $("btn-img-cancel"),
      },
      (d) => {
        $("btn-img-gen").disabled = false;
        const imgUrl = (d.data?.artifacts || []).find((a) => a.endsWith(".png") || a.endsWith(".jpg") || a.endsWith(".webp"));
        if (imgUrl) {
          $("img-preview").innerHTML = `<img src="${imgUrl}" alt="Generated" /><a class="btn-secondary btn-sm" href="${imgUrl}" download>Download PNG</a>`;
        }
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
  const [w, h] = $("vid-size").value.split("x").map(Number);
  $("btn-vid-gen").disabled = true;
  try {
    const res = await apiJson("/api/videos/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        model: $("vid-model").value.trim(),
        width: w,
        height: h,
        num_frames: parseInt($("vid-frames").value, 10),
        fps: parseInt($("vid-fps").value, 10),
        steps: parseInt($("vid-steps").value, 10),
        guidance: parseFloat($("vid-guidance").value),
        lora: $("vid-lora").value.trim() || null,
      }),
    });
    state.activeVideoJob = res.job_id;
    watchJob(
      res.job_id,
      {
        monitor: $("vid-monitor"),
        step: $("vid-step-text"),
        gpu: $("vid-gpu-live"),
        bar: $("vid-progress-bar"),
        logs: $("vid-logs"),
        cancelBtn: $("btn-vid-cancel"),
      },
      (d) => {
        $("btn-vid-gen").disabled = false;
        const vidUrl = (d.data?.artifacts || []).find((a) => a.endsWith(".mp4") || a.endsWith(".webm"));
        if (vidUrl) {
          $("vid-preview").innerHTML = `<video src="${vidUrl}" controls autoplay loop></video><a class="btn-secondary btn-sm" href="${vidUrl}" download>Download MP4</a>`;
        }
      }
    );
  } catch (err) {
    $("btn-vid-gen").disabled = false;
    alert(err.message);
  }
}

async function runTts() {
  const input = $("tts-text").value.trim();
  if (!input) return;
  $("btn-tts-run").disabled = true;
  $("tts-status").textContent = "Synthesizing...";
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
    $("tts-meta").innerHTML = `<span>${res.duration_sec}s audio · ${res.elapsed_sec}s elapsed · RTF ${res.rtf}</span><a href="${res.artifact_url}" download>Download WAV</a>`;
    const diffBox = $("tts-diff-box");
    if (res.verification) {
      diffBox.classList.remove("hidden");
      const v = res.verification;
      const badge = v.passed ? `<span class="badge badge-green">ASR ${(v.similarity * 100).toFixed(1)}% (${v.attempts}x)</span>` : `<span class="badge badge-amber">ASR ${(v.similarity * 100).toFixed(1)}% (${v.attempts}x)</span>`;
      const htmlSpans = (v.diff || [])
        .map((s) => `<span class="diff-${s.op}">${escapeHtml(s.text)}</span>`)
        .join("");
      diffBox.innerHTML = `<div class="meta-row"><span>ASR Verification Diff</span>${badge}</div><div style="margin-top:6px">${htmlSpans}</div>`;
    } else {
      diffBox.classList.add("hidden");
    }
    $("tts-status").textContent = "Done";
    refreshOverview();
  } catch (err) {
    $("tts-status").textContent = `Error: ${err.message}`;
  } finally {
    $("btn-tts-run").disabled = false;
  }
}

async function runAsr() {
  const file = $("asr-file").files?.[0];
  if (!file) return;
  $("btn-asr-run").disabled = true;
  $("asr-status").textContent = "Transcribing...";
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("language", $("asr-lang").value);
    const res = await apiJson("/api/voice/transcribe", { method: "POST", body: fd });
    $("asr-output").value = res.text || "";
    state.lastSrt = res.srt || "";
    $("asr-status").textContent = `Done · ${res.duration_sec}s · RTF ${res.rtf}`;
    refreshOverview();
  } catch (err) {
    $("asr-status").textContent = `Error: ${err.message}`;
  } finally {
    $("btn-asr-run").disabled = false;
  }
}

async function refreshWslCache(prune = false) {
  $("wsl-cache-summary").textContent = prune ? "Pruning LRU cache on WSL..." : "Inspecting WSL cache...";
  try {
    const res = await apiJson(prune ? "/api/wsl/cache" : "/api/wsl/cache?prune=false", {
      method: prune ? "POST" : "GET",
    });
    const pct = res.max_gb > 0 ? Math.min(100, (res.total_gb / res.max_gb) * 100) : 0;
    $("wsl-cache-track")?.classList.remove("hidden");
    $("wsl-cache-summary").textContent = `${res.total_gb} / ${res.max_gb} GB (${res.entries.length} models)${res.pruned?.length ? ` · Pruned: ${res.pruned.join(", ")}` : ""}`;
    $("wsl-cache-bar").style.width = `${pct.toFixed(1)}%`;
    $("wsl-cache-list").innerHTML = res.entries.length
      ? res.entries
          .map((e) => `<div class="cache-row"><span>${escapeHtml(e.name.replace("models--", "").replace(/--/g, "/"))}</span><strong>${(e.size_mb / 1024).toFixed(2)} GB</strong></div>`)
          .join("")
      : `<div class="empty-hint">Cache is empty.</div>`;
  } catch (err) {
    $("wsl-cache-summary").textContent = `Error: ${err.message}`;
  }
}

async function runCustomWorkflow() {
  const script = $("wf-script").value;
  const name = $("wf-name").value.trim() || "workflow.py";
  if (!script.trim()) return;
  $("btn-wf-run").disabled = true;
  $("wf-status").textContent = "Submitting...";
  const logEl = $("wf-logs");
  logEl.classList.remove("hidden");
  logEl.textContent = "";
  try {
    const res = await apiJson("/api/workflows", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, script, modality: "workflow" }),
    });
    $("wf-status").textContent = `Running ${res.job_id}...`;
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
      $("wf-status").textContent = `${d.data?.status || d.kind}`;
      refreshWorkflows();
      refreshOverview();
    };
    es.addEventListener("done", done);
    es.addEventListener("error", (ev) => { if (ev.data) done(ev); });
  } catch (err) {
    $("btn-wf-run").disabled = false;
    $("wf-status").textContent = `Error: ${err.message}`;
  }
}

function connectTelemetrySse() {
  const es = new EventSource("/api/telemetry/stream");
  es.addEventListener("telemetry", (ev) => {
    $("sse-text").textContent = "Live SSE";
    try {
      renderTelemetry(JSON.parse(ev.data));
    } catch {}
  });
  es.onerror = () => {
    $("sse-text").textContent = "Reconnecting...";
  };
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/'/g, "&#39;");
}

function bindEvents() {
  $("main-nav").addEventListener("click", (e) => {
    const btn = e.target.closest(".nav-item");
    if (btn) switchView(btn.dataset.view);
  });

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.altKey) && e.key >= "1" && e.key <= "6") {
      e.preventDefault();
      switchView(views[Number(e.key) - 1]);
    }
  });

  $("btn-theme").addEventListener("click", () => setTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-locale").addEventListener("click", () => loadLocale(state.locale === "zh-CN" ? "en-US" : "zh-CN"));
  $("btn-refresh-overview").addEventListener("click", refreshOverview);
  $("btn-refresh-models").addEventListener("click", refreshModels);
  $("btn-probe-wsl").addEventListener("click", async () => {
    const snap = await apiJson("/api/wsl/probe");
    const cur = { mac: null, wsl: snap };
    if (snap) refreshOverview();
    void cur;
  });

  $("chat-form").addEventListener("submit", handleChatSubmit);
  $("chat-input").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("btn-chat-clear").addEventListener("click", () => {
    state.chatHistory = [];
    $("chat-feed").innerHTML = `<div class="empty-hint">Cleared.</div>`;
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
      p.innerHTML = `<img src="${reader.result}" /><span>${escapeHtml(f.name)}</span><button class="btn-ghost btn-sm" id="btn-rm-img">×</button>`;
      $("btn-rm-img").onclick = clearAttachedImage;
    };
    reader.readAsDataURL(f);
  });

  $("btn-img-gen").addEventListener("click", runImageGen);
  $("btn-img-cancel").addEventListener("click", () => {
    if (state.activeImageJob) apiJson(`/api/jobs/${state.activeImageJob}/cancel`, { method: "POST" });
  });
  $("btn-vid-gen").addEventListener("click", runVideoGen);
  $("btn-vid-cancel").addEventListener("click", () => {
    if (state.activeVideoJob) apiJson(`/api/jobs/${state.activeVideoJob}/cancel`, { method: "POST" });
  });

  $("btn-tts-run").addEventListener("click", runTts);
  $("btn-asr-run").addEventListener("click", runAsr);
  $("btn-voice-unload").addEventListener("click", async () => {
    await apiJson("/api/voice/unload", { method: "POST" });
    $("tts-status").textContent = "Voice models unloaded";
  });
  $("btn-asr-copy").addEventListener("click", () => navigator.clipboard.writeText($("asr-output").value));
  $("btn-asr-srt").addEventListener("click", () => {
    if (!state.lastSrt) return;
    const blob = new Blob([state.lastSrt], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "transcript.srt";
    a.click();
  });

  $("models-tbody").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-mact]");
    if (!btn) return;
    const mid = btn.dataset.mid;
    const act = btn.dataset.mact;
    btn.disabled = true;
    try {
      await apiJson(`/api/models/${mid}/${act}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: act === "pin" ? JSON.stringify({ pinned: btn.dataset.pinned === "true" }) : "{}",
      });
      await refreshModels();
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-cache-refresh").addEventListener("click", () => refreshWslCache(false));
  $("btn-cache-prune").addEventListener("click", () => refreshWslCache(true));
  $("btn-wf-run").addEventListener("click", runCustomWorkflow);
  $("workflows-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-wf-load]");
    if (!btn) return;
    const wf = (window.__miraWorkflows || []).find((x) => x.id === btn.dataset.wfLoad);
    if (wf) {
      $("wf-name").value = wf.name;
      $("wf-script").value = wf.script_source;
    }
  });
}

(async function init() {
  setTheme(state.theme);
  bindEvents();
  await loadLocale(state.locale);
  await Promise.all([refreshOverview(), refreshVoices()]);
  connectTelemetrySse();
})();
