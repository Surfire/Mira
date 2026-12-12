import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t } from "./i18n.js";
import { apiJson, safeUrl } from "./api.js";
import { showToast } from "./modal.js";

let droppedAsrFile = null;

function activateVoiceTab(tabName) {
  $("voice-tabs")?.querySelectorAll(".seg-tab").forEach((x) => {
    x.classList.toggle("active", x.dataset.vtab === tabName);
  });
  document.querySelectorAll(".voice-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `vtab-${tabName}`);
  });
}

function dataUrlToFile(dataUrl, filename = "audio.wav") {
  const src = String(dataUrl || "");
  const commaIdx = src.indexOf(",");
  if (!src.startsWith("data:") || commaIdx < 0) return null;
  const header = src.slice(5, commaIdx);
  const body = src.slice(commaIdx + 1);
  const parts = header.split(";").map((s) => s.trim()).filter(Boolean);
  const isBase64 = parts.includes("base64");
  const mime = parts.find((p) => p !== "base64") || "application/octet-stream";

  let bytes;
  if (isBase64) {
    const bin = atob(body);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else {
    bytes = new TextEncoder().encode(decodeURIComponent(body));
  }
  const safeName = String(filename || "audio.wav").trim() || "audio.wav";
  return new File([bytes], safeName, { type: mime });
}

function setAsrFile(file) {
  if (!file) return false;
  activateVoiceTab("asr");
  droppedAsrFile = file;
  const input = $("asr-file");
  if (input && typeof DataTransfer === "function") {
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
    } catch {
      // Fallback to droppedAsrFile if WebKit disallows programmatic FileList assignment
    }
  }
  const msg = t("voice.asr_file_loaded", { name: file.name }, `已载入 ${file.name}，点击“开始转写”`);
  if ($("asr-status")) $("asr-status").textContent = msg;
  showToast({ message: msg, type: "ok", durationMs: 2600 });
  return true;
}

export function receiveDroppedAudio(dataUrl, filename = "audio.wav") {
  try {
    const file = dataUrlToFile(dataUrl, filename);
    if (!file) {
      showToast({ message: t("voice.asr_file_invalid", "无法读取该音视频文件"), type: "error" });
      return false;
    }
    return setAsrFile(file);
  } catch {
    showToast({ message: t("voice.asr_file_invalid", "无法读取该音视频文件"), type: "error" });
    return false;
  }
}

export async function refreshVoices() {
  try {
    const data = await apiJson("/api/voices");
    state.voices = data.voices || [];
    const sel = $("tts-voice");
    if (!sel) return;
    sel.innerHTML = state.voices
      .map((v) => {
        const hasTag =
          v.name.toLowerCase().includes(`(${v.mode.toLowerCase()})`) ||
          (v.mode === "custom" && v.name.toLowerCase().includes("customvoice"));
        const label = hasTag ? v.name : `${v.name} (${v.mode})`;
        return `<option value="${escapeAttr(v.id)}">${escapeHtml(label)}</option>`;
      })
      .join("");
  } catch (e) {
    console.error("voices load failed", e);
  }
}

async function runTts() {
  const input = $("tts-text").value.trim();
  if (!input) return;
  $("btn-tts-run").disabled = true;
  $("tts-status").textContent = t("voice.synthesizing", "合成中...");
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
    const safeAudio = safeUrl(res.artifact_url);
    $("tts-audio").src = safeAudio;
    $("tts-meta").innerHTML = `<span>${escapeHtml(res.duration_sec)}s · RTF ${escapeHtml(res.rtf)}</span><a class="link-btn" href="${escapeAttr(safeAudio)}" download>${escapeHtml(t("voice.download_wav", "下载 WAV"))}</a>`;
    const diffBox = $("tts-diff-box");
    if (res.verification) {
      diffBox.classList.remove("hidden");
      const v = res.verification;
      if (v.verified === false || v.status === "unverified") {
        const badgeText = t("voice.asr_unverified", "未核验");
        const reason = v.error
          ? escapeHtml(v.error)
          : escapeHtml(t("voice.asr_unverified_hint", "ASR 复听失败，已返回原始合成音频"));
        diffBox.innerHTML = `<div class="node-foot-row"><span>${escapeHtml(t("voice.asr_diff_title", "ASR 核字对比"))}</span><span class="pill pill-amber">${escapeHtml(badgeText)}</span></div><div style="margin-top:6px;color:var(--text-secondary)">${reason}</div>`;
      } else {
        const simPct = (Number(v.similarity || 0) * 100).toFixed(1);
        const badgeText = t("voice.asr_badge", { pct: simPct, attempts: v.attempts }, `复听 ${simPct}% (${v.attempts}x)`);
        const badge = `<span class="pill ${v.passed ? "pill-green" : "pill-amber"}">${escapeHtml(badgeText)}</span>`;
        const allowedOps = new Set(["equal", "delete", "insert", "replace", "missing", "extra"]);
        const spans = (v.diff || [])
          .map((s) => `<span class="diff-${allowedOps.has(s.op) ? s.op : "equal"}">${escapeHtml(s.text)}</span>`)
          .join("");
        diffBox.innerHTML = `<div class="node-foot-row"><span>${escapeHtml(t("voice.asr_diff_title", "ASR 核字对比"))}</span>${badge}</div><div style="margin-top:6px">${spans}</div>`;
      }
    } else {
      diffBox.classList.add("hidden");
    }
    $("tts-status").textContent = "";
    hooks.markOverviewDirty();
  } catch (err) {
    $("tts-status").textContent = err.message;
    showToast({ message: err.message, type: "error" });
  } finally {
    $("btn-tts-run").disabled = false;
  }
}

async function runAsr() {
  const file = $("asr-file")?.files?.[0] || droppedAsrFile;
  if (!file) return;
  $("btn-asr-run").disabled = true;
  $("asr-status").textContent = t("voice.transcribing", "转写中...");
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("language", $("asr-lang").value);
    const res = await apiJson("/api/voice/transcribe", { method: "POST", body: fd });
    $("asr-output").value = res.text || "";
    state.lastSrt = res.srt || "";
    $("asr-status").textContent = `${res.duration_sec}s · RTF ${res.rtf}`;
    hooks.markOverviewDirty();
  } catch (err) {
    $("asr-status").textContent = err.message;
    showToast({ message: err.message, type: "error" });
  } finally {
    $("btn-asr-run").disabled = false;
  }
}

export function bindVoiceEvents() {
  $("voice-tabs")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    activateVoiceTab(b.dataset.vtab);
  });

  $("asr-file")?.addEventListener("change", () => {
    const picked = $("asr-file")?.files?.[0] || null;
    droppedAsrFile = picked;
    if (picked && $("asr-status")) {
      $("asr-status").textContent = t("voice.asr_file_loaded", { name: picked.name }, `已载入 ${picked.name}，点击“开始转写”`);
    }
  });

  // Native drag-and-drop of audio/video files onto Voice view -> ASR tab
  const voiceView = $("view-voice");
  if (voiceView) {
    voiceView.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
      }
    });
    voiceView.addEventListener("drop", (e) => {
      const file = Array.from(e.dataTransfer?.files || []).find(
        (f) =>
          f.type.startsWith("audio/") ||
          f.type.startsWith("video/") ||
          /\.(wav|mp3|m4a|flac|ogg|aac|aiff?|opus|webm|mp4|mov)$/i.test(f.name || "")
      );
      if (!file) return;
      e.preventDefault();
      setAsrFile(file);
    });
  }

  $("btn-tts-opts")?.addEventListener("click", () => $("tts-opts-drawer")?.classList.toggle("hidden"));
  $("btn-tts-run")?.addEventListener("click", runTts);
  $("btn-asr-run")?.addEventListener("click", runAsr);

  $("btn-voice-unload")?.addEventListener("click", async () => {
    try {
      await apiJson("/api/voice/unload", { method: "POST" });
      $("tts-status").textContent = t("voice.unloaded", "语音模型已释放");
      showToast({ message: t("voice.unloaded", "语音模型已释放"), type: "ok" });
    } catch (err) {
      showToast({ message: err.message, type: "error" });
    }
  });

  $("btn-asr-copy")?.addEventListener("click", async () => {
    const txt = $("asr-output").value;
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      showToast({ message: t("chat.copied", "已复制"), type: "ok", durationMs: 1800 });
    } catch {
      showToast({ message: t("toast.copy_failed", "复制失败"), type: "error" });
    }
  });

  // Always revoke ObjectURL after download to prevent memory leaks!
  $("btn-asr-srt")?.addEventListener("click", () => {
    if (!state.lastSrt) return;
    const blobUrl = URL.createObjectURL(new Blob([state.lastSrt], { type: "text/plain;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = blobUrl;
    a.download = "transcript.srt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  });
}
