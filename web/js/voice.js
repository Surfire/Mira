import { state, $, escapeHtml, escapeAttr, hooks, getLoadState, beginLoad } from "./state.js";
import { t, onLocaleChange } from "./i18n.js";
import { apiJson, safeUrl } from "./api.js";
import { classifyApiError, renderInlineErrorHtml, submissionError } from "./errors.js";
import { showToast, confirmDialog } from "./modal.js";

const EXPRESSIVENESS_PRESETS = {
  steady: { temp: 0.65, top_p: 0.9 },
  natural: { temp: 0.78, top_p: 0.95 },
  expressive: { temp: 0.88, top_p: 0.98 },
};

const INSTRUCT_CHIPS = {
  podcast: {
    zh: "用轻松热情的播客主持人语气，语速自然，略带笑意与互动感",
    en: "Speak like an enthusiastic, warm podcast host with natural pacing and a friendly smile.",
  },
  gentle: {
    zh: "用温柔舒缓、娓娓道来的语气，声音柔和，节奏从容温暖",
    en: "Speak in a warm, gentle, soothing tone with calm and comforting pacing.",
  },
  news: {
    zh: "用沉稳专业的新闻主播语气，咬字清晰，节奏稳健克制",
    en: "Speak like a composed, authoritative news anchor with crisp articulation and steady cadence.",
  },
  playful: {
    zh: "用活泼俏皮、富有表现力的语气，语调轻快上扬，充满活力",
    en: "Speak in a lively, playful, expressive tone with upbeat intonation and bright energy.",
  },
};

const FALLBACK_PROMPT_CARDS = [
  {
    mood: "neutral",
    label_zh: "自然旁白",
    label_en: "Natural Narration",
    cue_zh: "像跟朋友聊天一样自然放松，语速适中，咬字清晰",
    cue_en: "Relaxed and conversational, natural pace, clear articulation.",
    text_zh: "今天清晨的风很舒服，阳光洒在窗台上，我泡了一杯热咖啡，准备开启高效而从容的一天。",
    text_en: "The morning breeze feels crisp and bright as sunlight hits the desk. I poured a warm cup of coffee, ready for a focused and steady day.",
    recommended_temp: 0.78,
    recommended_top_p: 0.95,
  },
  {
    mood: "warm",
    label_zh: "温柔舒缓",
    label_en: "Warm & Gentle",
    cue_zh: "放慢半拍，声音轻柔有包裹感，句尾自然落轻",
    cue_en: "Slightly slower, soft resonance, gentle cadence at sentence endings.",
    text_zh: "夜色慢慢安静下来，远处街灯映着雨后的微光。别着急，把今天所有的疲惫都轻轻放下，好好休息吧。",
    text_en: "As the evening settles into quiet, streetlights shimmer softly on the damp pavement. Take a slow breath, let today's rush fade away, and rest easy.",
    recommended_temp: 0.75,
    recommended_top_p: 0.92,
  },
  {
    mood: "energetic",
    label_zh: "热情播客",
    label_en: "Energetic Host",
    cue_zh: "嘴角微扬，语调有起伏和惊喜感，像开场打招呼",
    cue_en: "Bright smile in your voice, lively pitch contrast, welcoming energy.",
    text_zh: "哈喽大家好！欢迎回到我们的节目！今天要分享的这个小技巧真的太实用了，我第一次试完直接被惊艳到！",
    text_en: "Hey everyone, welcome back to the show! Today's workflow trick is genuinely awesome—the very first time I tried it, it blew my mind!",
    recommended_temp: 0.88,
    recommended_top_p: 0.98,
  },
  {
    mood: "calm",
    label_zh: "沉稳解说",
    label_en: "Calm Documentary",
    cue_zh: "气息平稳沉着，重音克制，呈现专业解说质感",
    cue_en: "Grounded breath support, measured emphasis, documentary authority.",
    text_zh: "在过去十年里，本地算力与开源模型的演进正在重塑个人创作的边界，让每一台桌面设备都拥有独立的智能引擎。",
    text_en: "Over the past decade, advances in local compute and open-weight models have reshaped personal creation, turning every desktop into an independent studio.",
    recommended_temp: 0.65,
    recommended_top_p: 0.9,
  },
  {
    mood: "story",
    label_zh: "故事演绎",
    label_en: "Expressive Story",
    cue_zh: "带一点画面感与停顿张力，轻重音对比鲜明",
    cue_en: "Vivid imagery, expressive pauses, clear contrast between soft and strong phrases.",
    text_zh: "推开那扇尘封已久的木门，屋里并没有想象中的寂静——墙上的旧挂钟，竟然还在滴答、滴答地走着。",
    text_en: "When I pushed open the dusty wooden door, the room wasn't silent at all—on the far wall, the old brass clock was still ticking, steady as ever.",
    recommended_temp: 0.86,
    recommended_top_p: 0.97,
  },
  {
    mood: "cheerful",
    label_zh: "轻快活泼",
    label_en: "Cheerful & Bright",
    cue_zh: "语气轻盈明快，节奏略快，充满好奇与愉悦",
    cue_en: "Light, buoyant phrasing with upbeat tempo and playful curiosity.",
    text_zh: "猜猜我刚才在路口发现了一家什么宝藏小店？刚出炉的可颂香得不行，下次一定带你一起来打卡！",
    text_en: "Guess what tiny bakery I just stumbled upon down the street? Their fresh croissants smell incredible—we definitely have to go together next time!",
    recommended_temp: 0.85,
    recommended_top_p: 0.96,
  },
];

const WARNING_KEY_MAP = {
  too_short: "voice.warn_too_short",
  short_duration: "voice.warn_too_short",
  too_long: "voice.warn_too_long",
  long_duration: "voice.warn_too_long",
  clipping: "voice.warn_clipping",
  clipped: "voice.warn_clipping",
  peak_clipping: "voice.warn_clipping",
  low_volume: "voice.warn_low_volume",
  too_quiet: "voice.warn_low_volume",
  low_peak: "voice.warn_low_volume",
  low_dynamic_range: "voice.warn_low_dynamic_range",
  flat_dynamics: "voice.warn_low_dynamic_range",
  flat_prosody: "voice.warn_low_dynamic_range",
  monotone: "voice.warn_low_dynamic_range",
  low_voiced_ratio: "voice.warn_low_voiced_ratio",
  excessive_silence: "voice.warn_low_voiced_ratio",
  noisy: "voice.warn_noisy",
  high_noise: "voice.warn_noisy",
  high_noise_floor: "voice.warn_noisy",
  asr_empty: "voice.warn_asr_empty",
  asr_transcribe_failed: "voice.warn_asr_transcribe_failed",
};

const MOOD_KEY_MAP = {
  neutral: "voice.mood_neutral",
  narrative: "voice.mood_narrative",
  warm: "voice.mood_warm",
  energetic: "voice.mood_energetic",
  calm: "voice.mood_calm",
  story: "voice.mood_story",
  cheerful: "voice.mood_cheerful",
  serious: "voice.mood_serious",
  custom: "voice.mood_custom",
};

const AUDITION_SAMPLES = {
  chinese: "你好，这是当前风格音色的快速试听片段，语气自然清晰，适合用于日常配音与旁白创作。",
  english: "Hello, this is a quick audition sample for this voice style, sounding natural, clear, and ready for narration.",
};

let droppedAsrFile = null;
let voicePromptCards = FALLBACK_PROMPT_CARDS.slice();
let ttsDefaultTemp = 0.78;
let ttsTempTouched = false;
let ttsModelTouched = false;
let ttsMossEnabled = false;
let selectedTtsStyleId = null;
let selectedProfileId = null;
let captureMode = "record";
let activePromptIdx = 0;
let refTextManual = false;
let styleLabelManual = false;
let lastQualityReport = null;
let lastAuditionInfo = null;

// Live recording resources
let recStream = null;
let recRecorder = null;
let recChunks = [];
let recAudioCtx = null;
let recAnalyser = null;
let recRafId = null;
let recTimerId = null;
let recStartedAt = 0;
let recDurationSec = 0;
let recBlob = null;
let recObjectUrl = null;
let isRecording = false;

// Upload & trim resources
let uploadFile = null;
let uploadObjectUrl = null;
let uploadDurationSec = 0;
let uploadPeaks = null;
let trimStart = 0;
let trimEnd = 10;
let trimPlaying = false;
let trimPreviewTimer = null;

function isZh() {
  return state.locale === "zh-CN";
}

function parseFloatOr(raw, fallback) {
  const n = Number.parseFloat(raw);
  return Number.isFinite(n) ? n : fallback;
}

function parseIntOr(raw, fallback) {
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function formatTimer(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

function formatSec(sec) {
  const n = Number(sec);
  return Number.isFinite(n) ? `${n.toFixed(1)}s` : "—";
}

function formatDb(val) {
  const n = Number(val);
  return Number.isFinite(n) ? `${n.toFixed(1)} dB` : "—";
}

function formatPct(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  const pct = n <= 1 ? n * 100 : n;
  return `${pct.toFixed(0)}%`;
}

function getPromptCards() {
  return voicePromptCards.length ? voicePromptCards : FALLBACK_PROMPT_CARDS;
}

function getActivePromptCard() {
  const cards = getPromptCards();
  const idx = clamp(activePromptIdx, 0, Math.max(0, cards.length - 1));
  return cards[idx] || cards[0];
}

function cardLabel(card) {
  if (!card) return "";
  return isZh() ? card.label_zh || card.label_en || card.mood : card.label_en || card.label_zh || card.mood;
}

function cardCue(card) {
  if (!card) return "";
  return isZh() ? card.cue_zh || card.cue_en || "" : card.cue_en || card.cue_zh || "";
}

function cardText(card) {
  if (!card) return "";
  return isZh() ? card.text_zh || card.text_en || "" : card.text_en || card.text_zh || "";
}

function moodDisplayLabel(mood) {
  const key = String(mood || "neutral").toLowerCase();
  const matchedCard = getPromptCards().find((c) => String(c.mood || "").toLowerCase() === key);
  if (matchedCard) return cardLabel(matchedCard);
  const i18nKey = MOOD_KEY_MAP[key];
  if (i18nKey) return t(i18nKey, key);
  return mood || t("voice.mood_neutral", "自然旁白");
}

function qualityGradeInfo(grade) {
  const g = String(grade || "").toLowerCase();
  if (g === "great" || g === "good") {
    return { cls: "pill-green", dot: "is-great", card: "is-great", label: t("voice.quality_great", "音质极佳") };
  }
  if (g === "warn" || g === "poor" || g === "bad") {
    return { cls: "pill-red", dot: "is-warn", card: "is-warn", label: t("voice.quality_warn", "建议优化") };
  }
  return { cls: "pill-amber", dot: "is-fair", card: "is-fair", label: t("voice.quality_fair", "音质良好") };
}

function formatWarningText(raw) {
  const s = String(raw || "").trim();
  if (!s) return "";
  const norm = s.toLowerCase().replace(/[\s-]+/g, "_");
  const key = WARNING_KEY_MAP[norm];
  return key ? t(key, s) : s;
}

function isCloneReady(voice) {
  if (!voice || voice.mode !== "clone") return true;
  if (Array.isArray(voice.styles) && voice.styles.length > 0) return true;
  if (voice.ready === true) return true;
  if (voice.ref_audio) return true;
  return false;
}

function overallCharacterGrade(voice) {
  const styles = Array.isArray(voice?.styles) ? voice.styles : [];
  if (!styles.length) return null;
  const def = styles.find((s) => s.id === voice.default_style);
  if (def?.quality_grade) return def.quality_grade;
  if (styles.some((s) => s.quality_grade === "great")) return "great";
  if (styles.some((s) => s.quality_grade === "fair")) return "fair";
  return styles[0]?.quality_grade || "fair";
}

function getCssColor(varName, fallback) {
  try {
    const val = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
    return val || fallback;
  } catch {
    return fallback;
  }
}

function activateVoiceTab(tabName) {
  $("voice-tabs")?.querySelectorAll(".seg-tab").forEach((x) => {
    x.classList.toggle("active", x.dataset.vtab === tabName);
  });
  document.querySelectorAll(".voice-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `vtab-${tabName}`);
  });
  if (tabName === "profiles") {
    renderProfilesView();
  }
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

/* --- Expressiveness & TTS Voice Controls --- */

function syncExpressivenessHighlight() {
  const tempVal = parseFloatOr($("tts-temp")?.value, ttsDefaultTemp);
  const topPVal = parseFloatOr($("tts-top-p")?.value, 0.95);
  $("tts-expressiveness")?.querySelectorAll("[data-expr]").forEach((btn) => {
    const preset = EXPRESSIVENESS_PRESETS[btn.dataset.expr];
    const match =
      preset &&
      Math.abs(tempVal - preset.temp) < 0.006 &&
      Math.abs(topPVal - preset.top_p) < 0.006;
    btn.classList.toggle("active", Boolean(match));
    btn.setAttribute("aria-pressed", match ? "true" : "false");
  });
}

function applyExpressivenessPreset(presetKey) {
  const preset = EXPRESSIVENESS_PRESETS[presetKey];
  if (!preset) return;
  if ($("tts-temp")) $("tts-temp").value = preset.temp.toFixed(2);
  if ($("tts-top-p")) $("tts-top-p").value = preset.top_p.toFixed(2);
  ttsTempTouched = true;
  syncExpressivenessHighlight();
}

function applyStyleParamsToTts(style) {
  if (!style) return;
  if (Number.isFinite(Number(style.temperature)) && $("tts-temp")) {
    $("tts-temp").value = Number(style.temperature).toFixed(2);
  }
  if (Number.isFinite(Number(style.top_p)) && $("tts-top-p")) {
    $("tts-top-p").value = Number(style.top_p).toFixed(2);
  }
  if (Number.isFinite(Number(style.top_k)) && $("tts-top-k")) {
    $("tts-top-k").value = String(Math.round(Number(style.top_k)));
  }
  if (Number.isFinite(Number(style.repetition_penalty)) && $("tts-rep-penalty")) {
    $("tts-rep-penalty").value = Number(style.repetition_penalty).toFixed(2);
  }
  syncExpressivenessHighlight();
}

function getSelectedTtsVoice() {
  const id = $("tts-voice")?.value;
  return (state.voices || []).find((v) => v.id === id) || null;
}

function renderTtsVoiceOptions(preserveId = null) {
  const sel = $("tts-voice");
  if (!sel) return;
  const voices = state.voices || [];
  const prevId = preserveId || sel.value;

  const cloned = voices.filter((v) => v.mode === "clone");
  const custom = voices.filter((v) => v.mode !== "clone");

  const renderOpt = (v) => {
    const ready = isCloneReady(v);
    const stylesCount = Array.isArray(v.styles) ? v.styles.length : 0;
    let label = v.name || v.id;
    if (v.mode === "clone") {
      if (!ready) {
        label = `${label} (${t("voice.no_sample_tag", "未录制样本")})`;
      } else if (stylesCount > 0) {
        label = `${label} · ${t("voice.styles_count", { count: stylesCount }, `${stylesCount} 种风格`)}`;
      }
    } else if (!label.toLowerCase().includes("customvoice")) {
      label = `${label} (CustomVoice)`;
    }
    return `<option value="${escapeAttr(v.id)}">${escapeHtml(label)}</option>`;
  };

  let html = "";
  if (cloned.length && custom.length) {
    html =
      `<optgroup label="${escapeAttr(t("voice.group_cloned", "个人克隆音色"))}">${cloned.map(renderOpt).join("")}</optgroup>` +
      `<optgroup label="${escapeAttr(t("voice.group_custom", "内置预置音色 (CustomVoice)"))}">${custom.map(renderOpt).join("")}</optgroup>`;
  } else {
    html = [...cloned, ...custom].map(renderOpt).join("");
  }
  sel.innerHTML = html;

  if (prevId && voices.some((v) => v.id === prevId)) {
    sel.value = prevId;
  } else {
    const firstReadyClone = cloned.find((v) => isCloneReady(v));
    const fallback = firstReadyClone || cloned[0] || custom[0];
    if (fallback) sel.value = fallback.id;
  }
}

function syncTtsVoiceControls({ applyParams = false, syncLanguage = false } = {}) {
  const voice = getSelectedTtsVoice();
  const styleBar = $("tts-style-bar");
  const instructRow = $("tts-instruct-row");
  if (!styleBar || !instructRow) return;

  if (!voice) {
    styleBar.classList.add("hidden");
    instructRow.classList.add("hidden");
    return;
  }

  if (syncLanguage && voice.language && $("tts-lang")) {
    const normLang = String(voice.language).toLowerCase();
    if (normLang === "chinese" || normLang === "zh" || normLang === "zh-cn") {
      $("tts-lang").value = "chinese";
    } else if (normLang === "english" || normLang === "en" || normLang === "en-us") {
      $("tts-lang").value = "english";
    }
  }

  if (voice.mode === "custom") {
    styleBar.classList.add("hidden");
    const isMoss = ttsMossEnabled && String($("tts-model")?.value || "").toLowerCase().startsWith("moss");
    instructRow.classList.toggle("hidden", isMoss);
    selectedTtsStyleId = null;
    syncInstructChipHighlight();
    return;
  }

  // Cloned character mode
  instructRow.classList.add("hidden");
  styleBar.classList.remove("hidden");

  const styles = Array.isArray(voice.styles) ? voice.styles : [];
  if (styles.length > 0) {
    const stillValid = styles.some((s) => s.id === selectedTtsStyleId);
    if (!stillValid) {
      const def = styles.find((s) => s.id === voice.default_style) || styles[0];
      selectedTtsStyleId = def ? def.id : null;
      if (applyParams && def) applyStyleParamsToTts(def);
    } else if (applyParams) {
      const cur = styles.find((s) => s.id === selectedTtsStyleId);
      if (cur) applyStyleParamsToTts(cur);
    }

    const pillsHtml = styles
      .map((st) => {
        const active = st.id === selectedTtsStyleId;
        const q = qualityGradeInfo(st.quality_grade);
        const dur = Number.isFinite(Number(st.duration_sec)) ? `${Number(st.duration_sec).toFixed(1)}s` : "";
        const label = st.label || moodDisplayLabel(st.mood);
        return (
          `<button type="button" class="voice-style-pill${active ? " active" : ""}" data-tts-style="${escapeAttr(st.id)}" aria-pressed="${active ? "true" : "false"}">` +
          `<span class="voice-q-dot ${q.dot}"></span>` +
          `<span>${escapeHtml(label)}</span>` +
          (dur ? `<span class="voice-style-dur">${escapeHtml(dur)}</span>` : "") +
          `</button>`
        );
      })
      .join("");

    styleBar.innerHTML =
      `<div class="voice-style-bar-head">` +
      `<span class="voice-sublabel">${escapeHtml(t("voice.style_label", "情感风格"))}</span>` +
      `</div>` +
      `<div class="voice-style-pills">` +
      pillsHtml +
      `<button type="button" class="voice-style-pill is-add" data-jump-profile="${escapeAttr(voice.id)}">${escapeHtml(t("voice.add_style_short", "+ 添加风格"))}</button>` +
      `</div>`;
  } else if (!isCloneReady(voice)) {
    selectedTtsStyleId = null;
    styleBar.innerHTML =
      `<div class="voice-unready-banner">` +
      `<span>${escapeHtml(t("voice.unready_hint", "该声音角色尚未录制或上传风格样本，请先添加一段 6–12 秒参考音频。"))}</span>` +
      `<button type="button" class="btn-cta voice-btn-sm" data-jump-profile="${escapeAttr(voice.id)}">${escapeHtml(t("voice.go_record_sample", "前往录制样本"))}</button>` +
      `</div>`;
  } else {
    // Legacy ready clone without multi-style array
    selectedTtsStyleId = null;
    styleBar.innerHTML =
      `<div class="voice-style-pills">` +
      `<button type="button" class="voice-style-pill is-add" data-jump-profile="${escapeAttr(voice.id)}">${escapeHtml(t("voice.add_style_short", "+ 添加风格"))}</button>` +
      `</div>`;
  }
}

function syncInstructChipHighlight() {
  const val = ($("tts-instruct")?.value || "").trim();
  $("tts-instruct-chips")?.querySelectorAll("[data-instruct-chip]").forEach((btn) => {
    const chip = INSTRUCT_CHIPS[btn.dataset.instructChip];
    const active = Boolean(chip && (val === chip.zh || val === chip.en));
    btn.classList.toggle("active", active);
  });
}

function renderVoiceErrorState() {
  const vState = getLoadState("voices");
  const ttsErrEl = $("voice-tts-error");
  const profErrEl = $("voice-profiles-error");
  const hasCached = Array.isArray(state.voices) && state.voices.length > 0;

  if (vState.status === "error") {
    if (ttsErrEl) {
      ttsErrEl.innerHTML = renderInlineErrorHtml(vState.error, {
        resource: "voices",
        variant: "notice",
        titleKey: "error.voices_title",
        titleFallback: "无法加载音色列表",
        cached: hasCached,
      });
      ttsErrEl.classList.remove("hidden");
    }
    if (!hasCached) {
      const sel = $("tts-voice");
      if (sel) {
        sel.innerHTML = `<option value="" disabled selected>${escapeHtml(
          t("error.voices_unavailable_option", "音色加载失败，请重试")
        )}</option>`;
      }
    }
    if (profErrEl) {
      if (hasCached) {
        profErrEl.innerHTML = renderInlineErrorHtml(vState.error, {
          resource: "voices",
          variant: "notice",
          titleKey: "error.voices_title",
          titleFallback: "无法加载音色列表",
          cached: true,
        });
        profErrEl.classList.remove("hidden");
      } else {
        profErrEl.classList.add("hidden");
        profErrEl.innerHTML = "";
      }
    }
  } else {
    if (ttsErrEl) {
      ttsErrEl.classList.add("hidden");
      ttsErrEl.innerHTML = "";
    }
    if (profErrEl) {
      profErrEl.classList.add("hidden");
      profErrEl.innerHTML = "";
    }
  }
}

export async function refreshVoices({ selectVoiceId = null, selectProfile = null } = {}) {
  const finish = beginLoad("voices");
  try {
    const data = await apiJson("/api/voices");
    if (!Array.isArray(data?.voices)) throw new Error("Invalid voice list");
    if (!finish()) return;
    state.voices = data.voices;
    if (Array.isArray(data.prompt_cards) && data.prompt_cards.length > 0) {
      voicePromptCards = data.prompt_cards;
    }
    if (Number.isFinite(Number(data.default_temperature))) {
      ttsDefaultTemp = Number(data.default_temperature);
      if (!ttsTempTouched && $("tts-temp")) {
        $("tts-temp").value = ttsDefaultTemp.toFixed(2);
        syncExpressivenessHighlight();
      }
    }
    ttsMossEnabled = Boolean(data.moss_enabled);
    const modelWrap = $("tts-model-wrap");
    const modelSel = $("tts-model");
    if (modelWrap && modelSel) {
      modelWrap.classList.toggle("hidden", !ttsMossEnabled);
      if (ttsMossEnabled && !ttsModelTouched && data.default_model) {
        const defModel = String(data.default_model).toLowerCase().startsWith("moss")
          ? "moss-tts-nano"
          : "qwen3-tts";
        modelSel.value = defModel;
      }
    }
    if (selectProfile) selectedProfileId = selectProfile;

    renderVoiceErrorState();
    renderTtsVoiceOptions(selectVoiceId);
    syncTtsVoiceControls({ applyParams: Boolean(selectVoiceId), syncLanguage: Boolean(selectVoiceId) });
    renderProfilesView();
  } catch (e) {
    if (!finish(classifyApiError(e))) return;
    console.error("voices load failed", e);
    renderVoiceErrorState();
    renderProfilesView();
  }
}

function showVoiceError(status, err, upload = false) {
  const message = upload && err.status === 413 ? t("error.audio_limit") : submissionError(err);
  status.textContent = message;
  showToast({ message, type: "error" });
}

async function runTts() {
  const input = $("tts-text").value.trim();
  if (!input) return;

  const voice = getSelectedTtsVoice();
  if (voice?.mode === "clone" && !isCloneReady(voice)) {
    const msg = t("voice.unready_hint", "该声音角色尚未录制或上传风格样本，请先添加一段 6–12 秒参考音频。");
    $("tts-status").textContent = msg;
    showToast({ message: msg, type: "error" });
    return;
  }

  $("btn-tts-run").disabled = true;
  $("tts-status").textContent = t("voice.synthesizing", "合成中...");
  try {
    const selectedModel = ttsMossEnabled ? $("tts-model")?.value || "" : "";
    const isMoss = selectedModel.toLowerCase().startsWith("moss");
    const payload = {
      input,
      voice: $("tts-voice").value,
      language: $("tts-lang").value,
      temperature: parseFloatOr($("tts-temp").value, isMoss ? 0.8 : 0.78),
      top_p: parseFloatOr($("tts-top-p")?.value, 0.95),
      top_k: isMoss ? 25 : parseIntOr($("tts-top-k")?.value, 50),
      repetition_penalty: parseFloatOr($("tts-rep-penalty")?.value, isMoss ? 1.2 : 1.15),
      seed: parseIntOr($("tts-seed").value, 102515),
      loudnorm: $("tts-loudnorm").checked,
      verify_asr: $("tts-verify-asr").checked,
      max_retries: parseIntOr($("tts-retries").value, 1),
    };
    if (selectedModel) {
      payload.model = selectedModel;
    }
    if (voice?.mode === "clone" && selectedTtsStyleId) {
      payload.style = selectedTtsStyleId;
    }
    if (voice?.mode === "custom" && !isMoss) {
      const instruct = ($("tts-instruct")?.value || "").trim();
      if (instruct) payload.instruct = instruct;
    }

    const res = await apiJson("/api/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("tts-result").classList.remove("hidden");
    const safeAudio = safeUrl(res.artifact_url);
    $("tts-audio").src = safeAudio;
    $("tts-meta").innerHTML = `<span>${escapeHtml(res.duration_sec)}s · RTF ${escapeHtml(res.rtf)}</span><a class="link-btn" href="${escapeAttr(safeAudio)}" download>${escapeHtml(t("voice.download_wav", "下载 WAV"))}</a>`;
    renderVerificationDiff($("tts-diff-box"), res.verification);
    $("tts-status").textContent = "";
    hooks.markOverviewDirty();
  } catch (err) {
    showVoiceError($("tts-status"), err);
  } finally {
    $("btn-tts-run").disabled = false;
  }
}

function renderVerificationDiff(diffBox, verification) {
  if (!diffBox) return;
  if (!verification) {
    diffBox.classList.add("hidden");
    return;
  }
  diffBox.classList.remove("hidden");
  const v = verification;
  if (v.verified === false || v.status === "unverified") {
    const badgeText = t("voice.asr_unverified", "未核验");
    const reason = v.error
      ? escapeHtml(v.error)
      : escapeHtml(t("voice.asr_unverified_hint", "ASR 复听失败，已返回原始合成音频"));
    diffBox.innerHTML = `<div class="node-foot-row"><span>${escapeHtml(t("voice.asr_diff_title", "ASR 核字对比"))}</span><span class="pill pill-amber">${escapeHtml(badgeText)}</span></div><div style="margin-top:6px;color:var(--text-secondary)">${reason}</div>`;
  } else {
    const simPct = (Number(v.similarity || 0) * 100).toFixed(1);
    const badgeText = t("voice.asr_badge", { pct: simPct, attempts: v.attempts ?? 1 }, `复听 ${simPct}% (${v.attempts ?? 1}x)`);
    const badge = `<span class="pill ${v.passed ? "pill-green" : "pill-amber"}">${escapeHtml(badgeText)}</span>`;
    const allowedOps = new Set(["equal", "delete", "insert", "replace", "missing", "extra"]);
    const spans = (v.diff || [])
      .map((s) => `<span class="diff-${allowedOps.has(s.op) ? s.op : "equal"}">${escapeHtml(s.text)}</span>`)
      .join("");
    diffBox.innerHTML = `<div class="node-foot-row"><span>${escapeHtml(t("voice.asr_diff_title", "ASR 核字对比"))}</span>${badge}</div><div style="margin-top:6px">${spans}</div>`;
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
    showVoiceError($("asr-status"), err, true);
  } finally {
    $("btn-asr-run").disabled = false;
  }
}

/* --- Voice Profiles Studio (vtab-profiles) --- */

function getClonedVoices() {
  return (state.voices || []).filter((v) => v.mode === "clone");
}

function getSelectedProfile() {
  const cloned = getClonedVoices();
  if (!cloned.length) {
    selectedProfileId = null;
    return null;
  }
  const found = cloned.find((v) => v.id === selectedProfileId);
  if (found) return found;
  selectedProfileId = cloned[0].id;
  return cloned[0];
}

function jumpToProfile(voiceId, { openEdit = false, focusCapture = true } = {}) {
  selectedProfileId = voiceId;
  activateVoiceTab("profiles");
  if (openEdit) {
    openProfileEditForm();
  } else {
    $("voice-edit-form")?.classList.add("hidden");
  }
  if (focusCapture) {
    requestAnimationFrame(() => {
      $("voice-capture-box")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  }
}

function jumpToTtsWithVoice(voiceId, styleId = null) {
  if ($("tts-voice") && (state.voices || []).some((v) => v.id === voiceId)) {
    $("tts-voice").value = voiceId;
  }
  if (styleId) selectedTtsStyleId = styleId;
  syncTtsVoiceControls({ applyParams: true, syncLanguage: true });
  activateVoiceTab("tts");
}

function renderProfilesView() {
  renderRoster();
  renderWorkbench();
  renderPromptCards();
  if (lastQualityReport) renderQualityReport(lastQualityReport);
}

function renderRoster() {
  const listEl = $("voice-profile-list");
  if (!listEl) return;
  const cloned = getClonedVoices();
  const active = getSelectedProfile();

  if (!cloned.length) {
    const vState = getLoadState("voices");
    if (vState.status === "error" && (!Array.isArray(state.voices) || state.voices.length === 0)) {
      listEl.innerHTML = renderInlineErrorHtml(vState.error, {
        resource: "voices",
        variant: "panel",
        titleKey: "error.voices_title",
        titleFallback: "无法加载音色列表",
      });
      return;
    }
    listEl.innerHTML =
      `<div class="voice-roster-empty">` +
      `<div class="empty-title" style="font-size:15px">${escapeHtml(t("voice.empty_roster_title", "创建你的第一个声音角色"))}</div>` +
      `<div class="empty-sub">${escapeHtml(t("voice.empty_roster_sub", "只需录制或上传 6–12 秒清晰人声，即可在本地克隆专属音色并管理多种情绪风格。"))}</div>` +
      `</div>`;
    return;
  }

  listEl.innerHTML = cloned
    .map((v) => {
      const isSel = active && v.id === active.id;
      const stylesCount = Array.isArray(v.styles) ? v.styles.length : 0;
      const langBadge =
        String(v.language || "").toLowerCase().startsWith("en")
          ? t("lang.en", "English")
          : t("lang.zh", "中文");
      const grade = overallCharacterGrade(v);
      const qInfo = grade ? qualityGradeInfo(grade) : null;
      const countPill =
        stylesCount > 0
          ? `<span class="pill">${escapeHtml(t("voice.styles_count", { count: stylesCount }, `${stylesCount} 种风格`))}</span>`
          : `<span class="pill pill-amber">${escapeHtml(t("voice.styles_empty_badge", "待录制"))}</span>`;

      return (
        `<div class="voice-char-card${isSel ? " is-selected" : ""}" data-select-profile="${escapeAttr(v.id)}" role="button" tabindex="0">` +
        `<div class="voice-char-top">` +
        `<div class="voice-char-name">${escapeHtml(v.name || v.id)}</div>` +
        `<span class="pill">${escapeHtml(langBadge)}</span>` +
        `</div>` +
        (v.description ? `<div class="voice-char-desc">${escapeHtml(v.description)}</div>` : "") +
        `<div class="voice-char-badges">` +
        countPill +
        (qInfo ? `<span class="pill ${qInfo.cls}">${escapeHtml(qInfo.label)}</span>` : "") +
        `</div>` +
        `<div class="voice-char-actions">` +
        `<button type="button" class="btn-soft voice-btn-sm" data-roster-use="${escapeAttr(v.id)}">${escapeHtml(t("voice.use_in_tts", "去配音"))}</button>` +
        `<button type="button" class="btn-soft voice-btn-sm" data-roster-edit="${escapeAttr(v.id)}">${escapeHtml(t("voice.edit_profile", "编辑"))}</button>` +
        `<button type="button" class="link-btn" style="color:var(--red);margin-left:auto" data-roster-del="${escapeAttr(v.id)}">${escapeHtml(t("action.delete", "删除"))}</button>` +
        `</div>` +
        `</div>`
      );
    })
    .join("");
}

function renderWorkbench() {
  const emptyEl = $("voice-wb-empty");
  const activeEl = $("voice-wb-active");
  const headEl = $("voice-wb-header");
  const stylesEl = $("voice-styles-list");
  const summaryEl = $("voice-styles-summary");
  if (!emptyEl || !activeEl || !headEl || !stylesEl) return;

  const profile = getSelectedProfile();
  if (!profile) {
    emptyEl.classList.remove("hidden");
    activeEl.classList.add("hidden");
    return;
  }

  emptyEl.classList.add("hidden");
  activeEl.classList.remove("hidden");

  const styles = Array.isArray(profile.styles) ? profile.styles : [];
  const langBadge =
    String(profile.language || "").toLowerCase().startsWith("en")
      ? t("lang.en", "English")
      : t("lang.zh", "中文");

  headEl.innerHTML =
    `<div>` +
    `<div class="voice-wb-title-row">` +
    `<h2 class="voice-wb-title">${escapeHtml(profile.name || profile.id)}</h2>` +
    `<span class="pill">${escapeHtml(langBadge)}</span>` +
    `<span class="pill mono-input">${escapeHtml(profile.id)}</span>` +
    `</div>` +
    (profile.description ? `<div class="voice-wb-desc">${escapeHtml(profile.description)}</div>` : "") +
    `</div>` +
    `<div class="inline-actions">` +
    `<button type="button" class="btn-cta voice-btn-sm" data-wb-use="${escapeAttr(profile.id)}">${escapeHtml(t("voice.use_in_tts", "去配音"))}</button>` +
    `<button type="button" class="btn-soft voice-btn-sm" id="btn-wb-edit-toggle">${escapeHtml(t("voice.edit_profile", "编辑"))}</button>` +
    `<button type="button" class="btn-soft voice-btn-sm" id="btn-wb-refresh">${escapeHtml(t("action.refresh", "刷新"))}</button>` +
    `</div>`;

  if (summaryEl) {
    summaryEl.textContent = t("voice.styles_count", { count: styles.length }, `${styles.length} 种风格`);
  }

  // Auto-check "set as default" when character has 0 styles yet
  if ($("voice-opt-set-default")) {
    $("voice-opt-set-default").checked = styles.length === 0;
  }

  if (!styles.length) {
    stylesEl.innerHTML = `<div class="studio-inline-notice">${escapeHtml(t("voice.styles_empty_hint", "暂无风格样本，请在下方「现场提词录制」或「上传音频与裁剪」中添加第一段 6–12 秒样本。"))}</div>`;
  } else {
    stylesEl.innerHTML = styles
      .map((st) => {
        const isDef = profile.default_style === st.id || (!profile.default_style && styles[0]?.id === st.id);
        const q = qualityGradeInfo(st.quality_grade);
        const safeAudio = safeUrl(st.audio_url || `/api/voices/${encodeURIComponent(profile.id)}/styles/${encodeURIComponent(st.id)}/audio`);
        const warnings = Array.isArray(st.warnings) ? st.warnings.map(formatWarningText).filter(Boolean) : [];
        const metrics = [];
        if (Number.isFinite(Number(st.duration_sec))) metrics.push(`${t("voice.metric_duration", "有效时长")} ${formatSec(st.duration_sec)}`);
        if (Number.isFinite(Number(st.dynamic_range_db))) metrics.push(`${t("voice.metric_dynamic_range", "动态范围")} ${formatDb(st.dynamic_range_db)}`);
        if (Number.isFinite(Number(st.peak_db))) metrics.push(`${t("voice.metric_peak", "峰值电平")} ${formatDb(st.peak_db)}`);
        if (Number.isFinite(Number(st.temperature))) metrics.push(`T ${Number(st.temperature).toFixed(2)}`);

        return (
          `<div class="voice-style-row">` +
          `<div class="voice-style-row-top">` +
          `<div class="voice-style-row-title">` +
          `<span>${escapeHtml(st.label || moodDisplayLabel(st.mood))}</span>` +
          `<span class="pill">${escapeHtml(moodDisplayLabel(st.mood))}</span>` +
          `<span class="pill ${q.cls}">${escapeHtml(q.label)}</span>` +
          (isDef ? `<span class="pill pill-amber">${escapeHtml(t("voice.badge_default", "默认"))}</span>` : "") +
          `</div>` +
          `<div class="inline-actions">` +
          (!isDef
            ? `<button type="button" class="btn-soft voice-btn-sm" data-style-default="${escapeAttr(st.id)}">${escapeHtml(t("voice.set_default", "设为默认"))}</button>`
            : "") +
          `<button type="button" class="btn-soft voice-btn-sm" data-style-audition="${escapeAttr(st.id)}">${escapeHtml(t("voice.audition", "试听合成"))}</button>` +
          `<a class="link-btn" href="${escapeAttr(safeAudio)}" download="${escapeAttr(`${profile.id}-${st.id}.wav`)}">${escapeHtml(t("voice.export_audio", "导出音频"))}</a>` +
          `<button type="button" class="link-btn" style="color:var(--red)" data-style-del="${escapeAttr(st.id)}" data-style-label="${escapeAttr(st.label || st.id)}">${escapeHtml(t("action.delete", "删除"))}</button>` +
          `</div>` +
          `</div>` +
          (metrics.length ? `<div class="voice-style-metrics">${metrics.map((m) => `<span>${escapeHtml(m)}</span>`).join("<span>·</span>")}</div>` : "") +
          (st.ref_text ? `<div class="voice-style-ref-preview">${escapeHtml(st.ref_text)}</div>` : "") +
          (warnings.length
            ? `<div class="voice-style-warnings">${warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("")}</div>`
            : "") +
          `<div class="voice-style-audio-row">` +
          `<audio controls preload="none" src="${escapeAttr(safeAudio)}"></audio>` +
          `</div>` +
          `</div>`
        );
      })
      .join("");
  }

  // Keep edit form dropdown synced if open
  populateProfileEditForm(profile);
}

function populateProfileEditForm(profile) {
  if (!profile) return;
  if ($("voice-edit-name")) $("voice-edit-name").value = profile.name || "";
  if ($("voice-edit-lang")) {
    $("voice-edit-lang").value = String(profile.language || "").toLowerCase().startsWith("en") ? "english" : "chinese";
  }
  if ($("voice-edit-desc")) $("voice-edit-desc").value = profile.description || "";
  if ($("voice-edit-temp")) {
    const val = Number.isFinite(Number(profile.default_temperature)) ? Number(profile.default_temperature) : ttsDefaultTemp;
    $("voice-edit-temp").value = val.toFixed(2);
  }
  const defSel = $("voice-edit-default-style");
  if (defSel) {
    const styles = Array.isArray(profile.styles) ? profile.styles : [];
    defSel.innerHTML = styles.length
      ? styles.map((s) => `<option value="${escapeAttr(s.id)}">${escapeHtml(s.label || moodDisplayLabel(s.mood))}</option>`).join("")
      : `<option value="">${escapeHtml(t("voice.styles_empty_badge", "待录制"))}</option>`;
    if (profile.default_style && styles.some((s) => s.id === profile.default_style)) {
      defSel.value = profile.default_style;
    }
  }
}

function openProfileEditForm() {
  const profile = getSelectedProfile();
  if (!profile) return;
  populateProfileEditForm(profile);
  $("voice-edit-form")?.classList.remove("hidden");
  $("voice-edit-name")?.focus();
}

async function handleCreateCharacter(e) {
  e.preventDefault();
  const name = ($("voice-new-name")?.value || "").trim();
  if (!name) {
    showToast({ message: t("voice.char_name_required", "请输入声音角色名称"), type: "error" });
    $("voice-new-name")?.focus();
    return;
  }
  const btn = $("btn-voice-create-submit");
  if (btn) btn.disabled = true;
  try {
    const res = await apiJson("/api/voices", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name,
        language: $("voice-new-lang")?.value || "chinese",
        description: ($("voice-new-desc")?.value || "").trim(),
        default_temperature: ttsDefaultTemp,
      }),
    });
    const createdId = res?.voice?.id || null;
    $("voice-create-form")?.reset();
    $("voice-create-form")?.classList.add("hidden");
    showToast({ message: t("voice.char_created", { name }, `已创建声音角色「${name}」`), type: "ok" });
    await refreshVoices({ selectProfile: createdId });
  } catch (err) {
    showToast({ message: err.message, type: "error" });
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function handleUpdateCharacter(e) {
  e.preventDefault();
  const profile = getSelectedProfile();
  if (!profile) return;
  const name = ($("voice-edit-name")?.value || "").trim();
  if (!name) {
    showToast({ message: t("voice.char_name_required", "请输入声音角色名称"), type: "error" });
    return;
  }
  const btn = $("btn-voice-edit-submit");
  if (btn) btn.disabled = true;
  try {
    const body = {
      name,
      language: $("voice-edit-lang")?.value || "chinese",
      description: ($("voice-edit-desc")?.value || "").trim(),
      default_temperature: parseFloatOr($("voice-edit-temp")?.value, ttsDefaultTemp),
    };
    const defStyle = $("voice-edit-default-style")?.value;
    if (defStyle) body.default_style = defStyle;

    await apiJson(`/api/voices/${encodeURIComponent(profile.id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    $("voice-edit-form")?.classList.add("hidden");
    showToast({ message: t("voice.char_updated", "已更新声音角色资料"), type: "ok" });
    await refreshVoices({ selectProfile: profile.id });
  } catch (err) {
    showToast({ message: err.message, type: "error" });
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function handleDeleteCharacter(voiceId) {
  const voice = getClonedVoices().find((v) => v.id === voiceId);
  if (!voice) return;
  const ok = await confirmDialog(
    t("voice.char_delete_confirm", { name: voice.name || voice.id }, `确定要删除声音角色「${voice.name || voice.id}」及其所有风格样本吗？此操作无法撤销。`),
    { confirmLabel: t("action.delete", "删除") }
  );
  if (!ok) return;
  try {
    await apiJson(`/api/voices/${encodeURIComponent(voice.id)}`, { method: "DELETE" });
    if (selectedProfileId === voice.id) selectedProfileId = null;
    showToast({ message: t("voice.char_deleted", { name: voice.name || voice.id }, `已删除声音角色「${voice.name || voice.id}」`), type: "ok" });
    await refreshVoices();
  } catch (err) {
    showToast({ message: err.message, type: "error" });
  }
}

async function handleSetDefaultStyle(styleId) {
  const profile = getSelectedProfile();
  if (!profile || !styleId) return;
  try {
    await apiJson(`/api/voices/${encodeURIComponent(profile.id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ default_style: styleId }),
    });
    showToast({ message: t("voice.default_updated", "已设为默认风格"), type: "ok", durationMs: 2000 });
    await refreshVoices({ selectProfile: profile.id });
  } catch (err) {
    showToast({ message: err.message, type: "error" });
  }
}

async function handleDeleteStyle(styleId, styleLabel) {
  const profile = getSelectedProfile();
  if (!profile || !styleId) return;
  const ok = await confirmDialog(
    t("voice.style_delete_confirm", { label: styleLabel || styleId }, `确定要删除风格样本「${styleLabel || styleId}」吗？`),
    { confirmLabel: t("action.delete", "删除") }
  );
  if (!ok) return;
  try {
    await apiJson(`/api/voices/${encodeURIComponent(profile.id)}/styles/${encodeURIComponent(styleId)}`, {
      method: "DELETE",
    });
    showToast({ message: t("voice.style_deleted", "已删除风格样本"), type: "ok", durationMs: 2200 });
    await refreshVoices({ selectProfile: profile.id });
  } catch (err) {
    showToast({ message: err.message, type: "error" });
  }
}

async function handleAuditionStyle(styleId, btnEl) {
  const profile = getSelectedProfile();
  if (!profile || !styleId) return;
  const style = (profile.styles || []).find((s) => s.id === styleId);
  const lang = String(profile.language || "").toLowerCase().startsWith("en") ? "english" : "chinese";
  const sampleText = lang === "english" ? AUDITION_SAMPLES.english : AUDITION_SAMPLES.chinese;

  if (btnEl) btnEl.disabled = true;
  const box = $("voice-audition-box");
  const meta = $("voice-audition-meta");
  const labelEl = $("voice-audition-label");
  const audioEl = $("voice-audition-audio");
  if (box) box.classList.remove("hidden");
  if (labelEl) labelEl.textContent = `${t("voice.audition_title", "风格试听合成")} · ${style?.label || styleId}`;
  if (meta) meta.textContent = t("voice.auditioning", "正在生成试听...");

  try {
    const res = await apiJson("/api/voice/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input: sampleText,
        voice: profile.id,
        style: styleId,
        language: lang,
        temperature: Number.isFinite(Number(style?.temperature)) ? Number(style.temperature) : 0.78,
        top_p: Number.isFinite(Number(style?.top_p)) ? Number(style.top_p) : 0.95,
        top_k: Number.isFinite(Number(style?.top_k)) ? Number(style.top_k) : 50,
        repetition_penalty: Number.isFinite(Number(style?.repetition_penalty)) ? Number(style.repetition_penalty) : 1.15,
        seed: 102515,
        loudnorm: true,
        verify_asr: false,
        max_retries: 0,
      }),
    });
    const safeAudio = safeUrl(res.artifact_url);
    lastAuditionInfo = { styleLabel: style?.label || styleId, duration: res.duration_sec, rtf: res.rtf };
    if (audioEl) {
      audioEl.src = safeAudio;
      audioEl.play().catch(() => {});
    }
    if (meta) meta.textContent = `${res.duration_sec}s · RTF ${res.rtf}`;
    hooks.markOverviewDirty();
  } catch (err) {
    if (meta) meta.textContent = err.message;
    showToast({ message: err.message, type: "error" });
  } finally {
    if (btnEl) btnEl.disabled = false;
  }
}

/* --- Prompt Cards & Capture Mode Switching --- */

function renderMoodSelect() {
  const sel = $("voice-style-mood");
  if (!sel) return;
  const prev = sel.value;
  const seen = new Set();
  const options = [];
  for (const card of getPromptCards()) {
    const m = String(card.mood || "").toLowerCase();
    if (!m || seen.has(m)) continue;
    seen.add(m);
    options.push({ value: m, label: cardLabel(card) });
  }
  for (const m of Object.keys(MOOD_KEY_MAP)) {
    if (seen.has(m)) continue;
    seen.add(m);
    options.push({ value: m, label: moodDisplayLabel(m) });
  }
  sel.innerHTML = options
    .map((o) => `<option value="${escapeAttr(o.value)}">${escapeHtml(o.label)}</option>`)
    .join("");
  if (prev && seen.has(prev)) sel.value = prev;
  else {
    const card = getActivePromptCard();
    if (card?.mood && seen.has(card.mood.toLowerCase())) sel.value = card.mood.toLowerCase();
  }
}

function renderPromptCards() {
  const container = $("voice-prompt-cards");
  if (!container) return;
  const cards = getPromptCards();
  activePromptIdx = clamp(activePromptIdx, 0, Math.max(0, cards.length - 1));

  container.innerHTML = cards
    .map((card, idx) => {
      const active = idx === activePromptIdx;
      return `<button type="button" class="style-chip${active ? " active" : ""}" data-prompt-idx="${idx}">${escapeHtml(cardLabel(card))}</button>`;
    })
    .join("");

  const activeCard = getActivePromptCard();
  if ($("voice-prompt-cue-text")) $("voice-prompt-cue-text").textContent = cardCue(activeCard);
  if ($("voice-prompt-script-text")) $("voice-prompt-script-text").textContent = cardText(activeCard);

  renderMoodSelect();
  syncFormFromPromptCard();
}

function syncFormFromPromptCard() {
  const card = getActivePromptCard();
  if (!card) return;
  if (captureMode === "record") {
    if (!styleLabelManual && $("voice-style-label")) {
      $("voice-style-label").value = cardLabel(card);
    }
    if ($("voice-style-mood") && card.mood) {
      $("voice-style-mood").value = String(card.mood).toLowerCase();
    }
    if ($("voice-style-temp") && Number.isFinite(Number(card.recommended_temp))) {
      $("voice-style-temp").value = Number(card.recommended_temp).toFixed(2);
    }
    if (!refTextManual && $("voice-style-ref-text")) {
      $("voice-style-ref-text").value = cardText(card);
    }
  }
}

function switchCaptureMode(mode) {
  if (mode !== "record" && mode !== "upload") return;
  captureMode = mode;
  stopTrimPreview();

  $("voice-capture-tabs")?.querySelectorAll("[data-capture-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.captureMode === mode);
  });
  $("voice-capture-record")?.classList.toggle("active", mode === "record");
  $("voice-capture-upload")?.classList.toggle("active", mode === "upload");

  const autoWrap = $("voice-opt-autotranscribe-wrap");
  const checkWrap = $("voice-opt-checkasr-wrap");
  const autoCb = $("voice-opt-auto-transcribe");
  const checkCb = $("voice-opt-check-asr");

  if (mode === "record") {
    autoWrap?.classList.add("hidden");
    checkWrap?.classList.remove("hidden");
    if (autoCb) autoCb.checked = false;
    if (checkCb) checkCb.checked = true;
    syncFormFromPromptCard();
  } else {
    autoWrap?.classList.remove("hidden");
    checkWrap?.classList.add("hidden");
    if (checkCb) checkCb.checked = false;
    if (!refTextManual && $("voice-style-ref-text")) {
      $("voice-style-ref-text").value = "";
    }
    if (autoCb) autoCb.checked = !($("voice-style-ref-text")?.value || "").trim();
  }
}

/* --- Mode 1: Guided Live Recording (MediaRecorder + AnalyserNode) --- */

function revokeRecordedUrl() {
  if (recObjectUrl) {
    URL.revokeObjectURL(recObjectUrl);
    recObjectUrl = null;
  }
  const audio = $("voice-rec-audio");
  if (audio) {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
  }
}

function stopActiveRecordingResources() {
  if (recRafId) {
    cancelAnimationFrame(recRafId);
    recRafId = null;
  }
  if (recTimerId) {
    clearInterval(recTimerId);
    recTimerId = null;
  }
  if (recStream) {
    try {
      recStream.getTracks().forEach((tr) => tr.stop());
    } catch {
      // noop
    }
    recStream = null;
  }
  if (recAudioCtx) {
    try {
      recAudioCtx.close();
    } catch {
      // noop
    }
    recAudioCtx = null;
  }
  recAnalyser = null;
}

function drawIdleRecCanvas() {
  const canvas = $("voice-rec-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = getCssColor("--hairline", "rgba(128,128,128,0.2)");
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();
}

function drawLiveWaveform() {
  const canvas = $("voice-rec-canvas");
  if (!canvas || !recAnalyser || !isRecording) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const bufferLen = recAnalyser.frequencyBinCount;
  const dataArr = new Uint8Array(bufferLen);
  recAnalyser.getByteTimeDomainData(dataArr);

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Subtle center guideline
  ctx.strokeStyle = getCssColor("--hairline", "rgba(128,128,128,0.18)");
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  const barCount = 48;
  const step = Math.max(1, Math.floor(bufferLen / barCount));
  const barW = Math.max(3, (w - 24) / barCount - 3);
  const inGolden = recDurationSec >= 6 && recDurationSec <= 12;
  ctx.fillStyle = inGolden
    ? getCssColor("--green", "#227641")
    : getCssColor("--amber", "#B46A1A");

  for (let i = 0; i < barCount; i++) {
    let peak = 0;
    const start = i * step;
    for (let j = 0; j < step && start + j < bufferLen; j++) {
      const dist = Math.abs(dataArr[start + j] - 128) / 128;
      if (dist > peak) peak = dist;
    }
    const barH = Math.max(4, Math.min(h - 12, peak * h * 1.65));
    const x = 12 + i * ((w - 24) / barCount);
    const y = (h - barH) / 2;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(x, y, barW, barH, 3) : ctx.fillRect(x, y, barW, barH);
    ctx.fill();
  }

  recRafId = requestAnimationFrame(drawLiveWaveform);
}

function updateRecMeterUi(sec, recordingNow) {
  const fill = $("voice-rec-fill");
  const timer = $("voice-rec-timer");
  const hint = $("voice-rec-zone-hint");
  if (timer) timer.textContent = formatTimer(sec);
  if (fill) {
    const pct = clamp((sec / 15) * 100, 0, 100);
    fill.style.width = `${pct.toFixed(1)}%`;
    fill.classList.toggle("is-golden", sec >= 6 && sec <= 12);
    fill.classList.toggle("is-over", sec > 12);
  }
  if (hint) {
    hint.classList.toggle("is-golden", sec >= 6 && sec <= 12);
    if (!recordingNow && sec <= 0) {
      hint.textContent = t("voice.rec_zone_idle", "点击开始，自然朗读 6–12 秒");
    } else if (sec < 6) {
      hint.textContent = t("voice.rec_zone_short", "继续朗读（建议 ≥6 秒）");
    } else if (sec <= 12) {
      hint.textContent = t("voice.rec_zone_good", "黄金区间 · 可在句子结束时停止");
    } else {
      hint.textContent = t("voice.rec_zone_long", "时长已充足，建议停止录制");
    }
  }
}

function showMicError(message) {
  const box = $("voice-mic-error");
  const msg = $("voice-mic-error-msg");
  if (msg) msg.textContent = message;
  box?.classList.remove("hidden");
}

function hideMicError() {
  $("voice-mic-error")?.classList.add("hidden");
}

function pickRecorderMimeType() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/mp4",
    "audio/webm",
    "audio/ogg;codecs=opus",
  ];
  return candidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
}

async function startRecording() {
  if (isRecording) return;
  hideMicError();

  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function" || typeof MediaRecorder === "undefined") {
    showMicError(t("voice.rec_mic_unavailable", "当前环境无法访问麦克风设备，请检查连接或切换到「上传音频与裁剪」。"));
    return;
  }

  try {
    recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    const name = String(err?.name || "");
    if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
      showMicError(
        t(
          "voice.rec_mic_denied",
          "麦克风权限被拒绝。请在 macOS「系统设置 → 隐私与安全性 → 麦克风」中允许访问，或切换到「上传音频与裁剪」导入已有录音。"
        )
      );
    } else {
      showMicError(t("voice.rec_mic_unavailable", "当前环境无法访问麦克风设备，请检查连接或切换到「上传音频与裁剪」。"));
    }
    return;
  }

  revokeRecordedUrl();
  recBlob = null;
  recChunks = [];
  recDurationSec = 0;
  $("voice-rec-preview")?.classList.add("hidden");

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      recAudioCtx = new AudioCtx();
      const source = recAudioCtx.createMediaStreamSource(recStream);
      recAnalyser = recAudioCtx.createAnalyser();
      recAnalyser.fftSize = 256;
      source.connect(recAnalyser);
    }
  } catch {
    recAnalyser = null;
  }

  const mimeType = pickRecorderMimeType();
  try {
    recRecorder = mimeType ? new MediaRecorder(recStream, { mimeType }) : new MediaRecorder(recStream);
  } catch {
    recRecorder = new MediaRecorder(recStream);
  }

  recRecorder.ondataavailable = (ev) => {
    if (ev.data && ev.data.size > 0) recChunks.push(ev.data);
  };

  recRecorder.onstop = () => {
    const type = recRecorder?.mimeType || mimeType || "audio/webm";
    const blob = new Blob(recChunks, { type });
    stopActiveRecordingResources();
    isRecording = false;
    drawIdleRecCanvas();

    $("btn-voice-rec-start")?.classList.add("hidden");
    $("btn-voice-rec-stop")?.classList.add("hidden");
    $("btn-voice-rec-reset")?.classList.remove("hidden");

    if (blob.size > 0) {
      recBlob = blob;
      recObjectUrl = URL.createObjectURL(blob);
      const audio = $("voice-rec-audio");
      if (audio) audio.src = recObjectUrl;
      const lbl = $("voice-rec-preview-label");
      if (lbl) {
        lbl.textContent = t(
          "voice.rec_preview_ready",
          { sec: recDurationSec.toFixed(1) },
          `录音完成（${recDurationSec.toFixed(1)}s），可先试听再保存`
        );
      }
      $("voice-rec-preview")?.classList.remove("hidden");
    }
    updateRecMeterUi(recDurationSec, false);
  };

  isRecording = true;
  recStartedAt = performance.now();
  recRecorder.start(100);

  $("btn-voice-rec-start")?.classList.add("hidden");
  $("btn-voice-rec-reset")?.classList.add("hidden");
  $("btn-voice-rec-stop")?.classList.remove("hidden");

  updateRecMeterUi(0, true);
  recTimerId = setInterval(() => {
    recDurationSec = (performance.now() - recStartedAt) / 1000;
    updateRecMeterUi(recDurationSec, true);
  }, 80);
  if (recAnalyser) drawLiveWaveform();
}

function stopRecording() {
  if (!isRecording || !recRecorder) return;
  recDurationSec = (performance.now() - recStartedAt) / 1000;
  try {
    if (recRecorder.state !== "inactive") recRecorder.stop();
  } catch {
    stopActiveRecordingResources();
    isRecording = false;
  }
}

function resetRecording() {
  if (isRecording) stopRecording();
  revokeRecordedUrl();
  recBlob = null;
  recChunks = [];
  recDurationSec = 0;
  $("voice-rec-preview")?.classList.add("hidden");
  $("btn-voice-rec-stop")?.classList.add("hidden");
  $("btn-voice-rec-reset")?.classList.add("hidden");
  $("btn-voice-rec-start")?.classList.remove("hidden");
  updateRecMeterUi(0, false);
  drawIdleRecCanvas();
}

/* --- Mode 2: Upload & Trim --- */

function revokeUploadUrl() {
  stopTrimPreview();
  if (uploadObjectUrl) {
    URL.revokeObjectURL(uploadObjectUrl);
    uploadObjectUrl = null;
  }
  const audio = $("voice-upload-audio");
  if (audio) {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
  }
}

function stopTrimPreview() {
  trimPlaying = false;
  if (trimPreviewTimer) {
    clearTimeout(trimPreviewTimer);
    trimPreviewTimer = null;
  }
  const audio = $("voice-upload-audio");
  if (audio) audio.pause();
  const btn = $("btn-voice-trim-preview");
  if (btn) btn.textContent = t("voice.trim_preview", "试听截取片段");
}

function drawTrimWaveform() {
  const canvas = $("voice-trim-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const total = Math.max(0.1, uploadDurationSec || Math.max(trimEnd, 10));
  const startX = clamp(trimStart / total, 0, 1) * w;
  const endX = clamp(trimEnd / total, 0, 1) * w;

  // Highlight selected window
  ctx.fillStyle = getCssColor("--amber-soft", "rgba(180,106,26,0.12)");
  ctx.fillRect(startX, 0, Math.max(2, endX - startX), h);

  if (Array.isArray(uploadPeaks) && uploadPeaks.length > 0) {
    const count = uploadPeaks.length;
    const stepX = w / count;
    const barW = Math.max(1.5, stepX - 1.5);
    const activeColor = getCssColor("--amber", "#B46A1A");
    const mutedColor = getCssColor("--text-tertiary", "#7A746C");

    for (let i = 0; i < count; i++) {
      const x = i * stepX;
      const inSel = x >= startX && x <= endX;
      ctx.fillStyle = inSel ? activeColor : mutedColor;
      ctx.globalAlpha = inSel ? 0.95 : 0.35;
      const barH = Math.max(4, uploadPeaks[i] * (h - 14));
      const y = (h - barH) / 2;
      ctx.fillRect(x, y, barW, barH);
    }
    ctx.globalAlpha = 1;
  } else {
    ctx.strokeStyle = getCssColor("--amber", "#B46A1A");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(startX, h / 2);
    ctx.lineTo(endX, h / 2);
    ctx.stroke();
  }

  // Trim handle lines
  ctx.strokeStyle = getCssColor("--amber", "#B46A1A");
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(startX, 0);
  ctx.lineTo(startX, h);
  ctx.moveTo(endX, 0);
  ctx.lineTo(endX, h);
  ctx.stroke();
}

function syncTrimControlsUi() {
  const maxDur = uploadDurationSec > 0 ? uploadDurationSec : Math.max(30, trimEnd);
  const startRange = $("voice-trim-start-range");
  const endRange = $("voice-trim-end-range");
  const startNum = $("voice-trim-start");
  const endNum = $("voice-trim-end");
  const pillEl = $("voice-trim-duration-pill");

  if (startRange) {
    startRange.max = maxDur.toFixed(1);
    startRange.value = trimStart.toFixed(1);
  }
  if (endRange) {
    endRange.max = maxDur.toFixed(1);
    endRange.value = trimEnd.toFixed(1);
  }
  if (startNum) {
    startNum.max = maxDur.toFixed(1);
    startNum.value = trimStart.toFixed(1);
  }
  if (endNum) {
    endNum.max = maxDur.toFixed(1);
    endNum.value = trimEnd.toFixed(1);
  }

  const selDur = Math.max(0, trimEnd - trimStart);
  if (pillEl) {
    pillEl.textContent = t("voice.trim_selected", { sec: selDur.toFixed(1) }, `截取时长 ${selDur.toFixed(1)}s`);
    pillEl.className = `pill ${selDur >= 6 && selDur <= 12 ? "pill-green" : "pill-amber"}`;
  }
  drawTrimWaveform();
}

async function handleUploadFile(file) {
  if (!file) return;
  revokeUploadUrl();
  uploadFile = file;
  uploadPeaks = null;
  uploadDurationSec = 0;

  const nameEl = $("voice-upload-filename");
  if (nameEl) {
    nameEl.textContent = file.name;
    nameEl.classList.remove("hidden");
  }
  $("voice-trim-box")?.classList.remove("hidden");
  $("voice-trim-fallback-note")?.classList.add("hidden");

  if (!styleLabelManual && $("voice-style-label") && !($("voice-style-label").value || "").trim()) {
    const base = file.name.replace(/\.[^.]+$/, "").slice(0, 32);
    $("voice-style-label").value = base;
  }

  uploadObjectUrl = URL.createObjectURL(file);
  const audio = $("voice-upload-audio");
  if (audio) audio.src = uploadObjectUrl;

  let decoded = false;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      const ctx = new AudioCtx();
      try {
        const arrBuf = await file.arrayBuffer();
        const audioBuf = await ctx.decodeAudioData(arrBuf.slice(0));
        uploadDurationSec = Number(audioBuf.duration) || 0;
        const chan = audioBuf.getChannelData(0);
        const buckets = 160;
        const blockSize = Math.max(1, Math.floor(chan.length / buckets));
        const peaks = [];
        for (let i = 0; i < buckets; i++) {
          let max = 0;
          const offset = i * blockSize;
          for (let j = 0; j < blockSize && offset + j < chan.length; j += Math.max(1, Math.floor(blockSize / 64))) {
            const v = Math.abs(chan[offset + j]);
            if (v > max) max = v;
          }
          peaks.push(Math.min(1, max));
        }
        uploadPeaks = peaks;
        decoded = true;
      } finally {
        ctx.close().catch(() => {});
      }
    }
  } catch {
    decoded = false;
  }

  if (!decoded) {
    $("voice-trim-fallback-note")?.classList.remove("hidden");
    // Try fallback duration from <audio> metadata
    if (audio) {
      await new Promise((resolve) => {
        const done = () => resolve();
        audio.addEventListener("loadedmetadata", done, { once: true });
        audio.addEventListener("error", done, { once: true });
        setTimeout(done, 800);
      });
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        uploadDurationSec = audio.duration;
      }
    }
  }

  trimStart = 0;
  trimEnd = uploadDurationSec > 0 ? Math.min(uploadDurationSec, uploadDurationSec <= 12 ? uploadDurationSec : 10) : 10;
  syncTrimControlsUi();
}

function toggleTrimPreview() {
  if (trimPlaying) {
    stopTrimPreview();
    return;
  }
  const audio = $("voice-upload-audio");
  if (!audio || !uploadObjectUrl) return;
  if (trimEnd <= trimStart) {
    showToast({ message: t("voice.trim_range_invalid", "结束秒数必须大于开始秒数"), type: "error" });
    return;
  }
  try {
    audio.currentTime = trimStart;
    trimPlaying = true;
    const btn = $("btn-voice-trim-preview");
    if (btn) btn.textContent = t("voice.trim_stop_preview", "停止试听");
    audio.play().catch(() => stopTrimPreview());
    const ms = Math.max(200, Math.round((trimEnd - trimStart) * 1000) + 120);
    trimPreviewTimer = setTimeout(() => stopTrimPreview(), ms);
  } catch {
    stopTrimPreview();
  }
}

/* --- Save Style & Acoustic Quality Report --- */

function renderQualityReport(res) {
  const box = $("voice-quality-report");
  if (!box || !res) return;
  const q = res.quality || res.style || {};
  const grade = q.quality_grade || q.grade || res.style?.quality_grade || "fair";
  const gInfo = qualityGradeInfo(grade);
  const warnings = Array.isArray(q.warnings || res.style?.warnings)
    ? (q.warnings || res.style?.warnings).map(formatWarningText).filter(Boolean)
    : [];

  const dur = q.duration_sec ?? res.style?.duration_sec;
  const dr = q.dynamic_range_db ?? res.style?.dynamic_range_db;
  const vr = q.voiced_ratio ?? res.style?.voiced_ratio;
  const pk = q.peak_db ?? res.style?.peak_db;

  box.className = `voice-quality-card ${gInfo.card}`;
  let asrHtml = "";
  if (res.asr_used) {
    asrHtml += `<div class="pill pill-green">${escapeHtml(t("voice.asr_auto_filled", "已通过本地 ASR 自动识别参考文本"))}</div>`;
  }
  if (res.asr_check) {
    const chk = res.asr_check;
    const pct = Number.isFinite(Number(chk.similarity)) ? `${(Number(chk.similarity) * 100).toFixed(1)}%` : "";
    const passed = chk.passed !== false;
    asrHtml +=
      `<div class="diff-box">` +
      `<div class="node-foot-row"><span>${escapeHtml(t("voice.asr_check_label", "读音核对"))}</span>` +
      `<span class="pill ${passed ? "pill-green" : "pill-amber"}">${escapeHtml(pct || (passed ? "OK" : "Diff"))}</span></div>` +
      (chk.transcript ? `<div style="margin-top:6px;font-size:12.5px;color:var(--text-secondary)">${escapeHtml(chk.transcript)}</div>` : "") +
      `</div>`;
  }

  box.innerHTML =
    `<div class="voice-section-head">` +
    `<strong class="voice-section-title">${escapeHtml(t("voice.quality_title", "声学质量评估报告"))}</strong>` +
    `<span class="pill ${gInfo.cls}">${escapeHtml(gInfo.label)}</span>` +
    `</div>` +
    `<div class="voice-quality-metrics">` +
    `<div class="voice-metric-cell"><span class="voice-metric-k">${escapeHtml(t("voice.metric_duration", "有效时长"))}</span><span class="voice-metric-v">${escapeHtml(formatSec(dur))}</span></div>` +
    `<div class="voice-metric-cell"><span class="voice-metric-k">${escapeHtml(t("voice.metric_dynamic_range", "动态范围"))}</span><span class="voice-metric-v">${escapeHtml(formatDb(dr))}</span></div>` +
    `<div class="voice-metric-cell"><span class="voice-metric-k">${escapeHtml(t("voice.metric_voiced_ratio", "人声占比"))}</span><span class="voice-metric-v">${escapeHtml(formatPct(vr))}</span></div>` +
    `<div class="voice-metric-cell"><span class="voice-metric-k">${escapeHtml(t("voice.metric_peak", "峰值电平"))}</span><span class="voice-metric-v">${escapeHtml(formatDb(pk))}</span></div>` +
    `</div>` +
    (warnings.length
      ? `<div class="voice-style-warnings">${warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("")}</div>`
      : "") +
    asrHtml;
}

async function handleSaveStyle(e) {
  e.preventDefault();
  if ($("btn-voice-save-style").disabled) return;
  const profile = getSelectedProfile();
  if (!profile) return;

  let fileToUpload = null;
  if (captureMode === "record") {
    if (!recBlob) {
      showToast({ message: t("voice.need_audio_clip", "请先录制人声或上传音频文件"), type: "error" });
      return;
    }
    const ext = recBlob.type.includes("mp4") ? "m4a" : recBlob.type.includes("ogg") ? "ogg" : "webm";
    fileToUpload = new File([recBlob], `recording.${ext}`, { type: recBlob.type || "audio/webm" });
  } else {
    if (!uploadFile) {
      showToast({ message: t("voice.need_audio_clip", "请先录制人声或上传音频文件"), type: "error" });
      return;
    }
    if (trimEnd <= trimStart) {
      showToast({ message: t("voice.trim_range_invalid", "结束秒数必须大于开始秒数"), type: "error" });
      return;
    }
    fileToUpload = uploadFile;
  }

  const label = ($("voice-style-label")?.value || "").trim() || moodDisplayLabel($("voice-style-mood")?.value);
  const mood = $("voice-style-mood")?.value || "neutral";
  const refText = ($("voice-style-ref-text")?.value || "").trim();
  const moodCard =
    getPromptCards().find((c) => String(c.mood || "").toLowerCase() === String(mood).toLowerCase()) || null;
  const temp = parseFloatOr($("voice-style-temp")?.value, moodCard?.recommended_temp ?? 0.78);
  const topP = Number.isFinite(Number(moodCard?.recommended_top_p)) ? Number(moodCard.recommended_top_p) : 0.95;

  const fd = new FormData();
  fd.append("file", fileToUpload);
  fd.append("label", label);
  fd.append("mood", mood);
  if (refText) fd.append("ref_text", refText);
  fd.append("auto_transcribe", $("voice-opt-auto-transcribe")?.checked ? "true" : "false");
  fd.append("check_asr", $("voice-opt-check-asr")?.checked ? "true" : "false");
  fd.append("trim_silence", $("voice-opt-trim-silence")?.checked ? "true" : "false");
  fd.append("temperature", temp.toFixed(2));
  fd.append("top_p", topP.toFixed(2));
  fd.append("top_k", "50");
  fd.append("repetition_penalty", "1.15");
  fd.append("set_default", $("voice-opt-set-default")?.checked ? "true" : "false");
  if (captureMode === "upload") {
    fd.append("trim_start", trimStart.toFixed(2));
    fd.append("trim_end", trimEnd.toFixed(2));
  }

  const btn = $("btn-voice-save-style");
  const statusEl = $("voice-save-status");
  if (btn) btn.disabled = true;
  if (statusEl) statusEl.textContent = t("voice.saving_style", "正在处理音频并分析质量...");

  try {
    const res = await apiJson(`/api/voices/${encodeURIComponent(profile.id)}/styles`, {
      method: "POST",
      body: fd,
    });
    lastQualityReport = res;
    renderQualityReport(res);
    showToast({ message: t("voice.style_saved", { label }, `风格样本「${label}」已保存`), type: "ok" });
    if (statusEl) statusEl.textContent = "";

    // Clean up captured clip after successful save
    if (captureMode === "record") {
      resetRecording();
    } else {
      stopTrimPreview();
    }
    styleLabelManual = false;
    refTextManual = false;

    await refreshVoices({ selectProfile: profile.id });
  } catch (err) {
    showVoiceError(statusEl, err, true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderVoiceLocaleRefresh() {
  if (getLoadState("voices").status !== "error" || (Array.isArray(state.voices) && state.voices.length > 0)) {
    renderTtsVoiceOptions();
  }
  renderVoiceErrorState();
  syncTtsVoiceControls({ applyParams: false, syncLanguage: false });
  renderProfilesView();
  updateRecMeterUi(recDurationSec, isRecording);
  if (uploadFile) syncTrimControlsUi();
  if (lastAuditionInfo && $("voice-audition-label")) {
    $("voice-audition-label").textContent = `${t("voice.audition_title", "风格试听合成")} · ${lastAuditionInfo.styleLabel}`;
  }
}

export function bindVoiceEvents() {
  $("voice-tabs")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-tab");
    if (!b) return;
    activateVoiceTab(b.dataset.vtab);
  });

  // TTS voice selector & style pills & expressiveness & CustomVoice instruct
  $("tts-voice")?.addEventListener("change", () => {
    syncTtsVoiceControls({ applyParams: true, syncLanguage: true });
  });

  $("tts-model")?.addEventListener("change", () => {
    ttsModelTouched = true;
    syncTtsVoiceControls({ applyParams: false });
  });

  $("tts-style-bar")?.addEventListener("click", (e) => {
    const styleBtn = e.target.closest("[data-tts-style]");
    if (styleBtn) {
      selectedTtsStyleId = styleBtn.dataset.ttsStyle;
      const voice = getSelectedTtsVoice();
      const style = (voice?.styles || []).find((s) => s.id === selectedTtsStyleId);
      if (style) applyStyleParamsToTts(style);
      syncTtsVoiceControls({ applyParams: false });
      return;
    }
    const jumpBtn = e.target.closest("[data-jump-profile]");
    if (jumpBtn) {
      jumpToProfile(jumpBtn.dataset.jumpProfile);
    }
  });

  $("tts-expressiveness")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-expr]");
    if (!btn) return;
    applyExpressivenessPreset(btn.dataset.expr);
  });

  $("tts-temp")?.addEventListener("input", () => {
    ttsTempTouched = true;
    syncExpressivenessHighlight();
  });
  $("tts-top-p")?.addEventListener("input", () => {
    syncExpressivenessHighlight();
  });

  $("tts-instruct-chips")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-instruct-chip]");
    if (!btn) return;
    const chip = INSTRUCT_CHIPS[btn.dataset.instructChip];
    if (!chip || !$("tts-instruct")) return;
    const useEn = $("tts-lang")?.value === "english";
    $("tts-instruct").value = useEn ? chip.en : chip.zh;
    syncInstructChipHighlight();
  });
  $("tts-instruct")?.addEventListener("input", syncInstructChipHighlight);

  $("btn-tts-opts")?.addEventListener("click", () => {
    const drawer = $("tts-opts-drawer");
    if (!drawer) return;
    const isHidden = drawer.classList.toggle("hidden");
    $("btn-tts-opts")?.setAttribute("aria-expanded", isHidden ? "false" : "true");
  });
  $("btn-tts-run")?.addEventListener("click", runTts);
  $("btn-asr-run")?.addEventListener("click", runAsr);

  $("asr-file")?.addEventListener("change", () => {
    const picked = $("asr-file")?.files?.[0] || null;
    droppedAsrFile = picked;
    if (picked && $("asr-status")) {
      $("asr-status").textContent = t("voice.asr_file_loaded", { name: picked.name }, `已载入 ${picked.name}，点击“开始转写”`);
    }
  });

  // Native drag-and-drop of audio/video files onto Voice view -> ASR tab (except upload dropzone in Profiles)
  const voiceView = $("view-voice");
  if (voiceView) {
    voiceView.addEventListener("dragover", (e) => {
      if (e.dataTransfer?.types?.includes("Files")) {
        e.preventDefault();
      }
    });
    voiceView.addEventListener("drop", (e) => {
      if (e.target.closest("#voice-upload-dropzone")) return;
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

  // --- Voice Profiles Roster & Workbench Events ---
  const openCreateForm = () => {
    $("voice-create-form")?.classList.remove("hidden");
    $("voice-new-name")?.focus();
  };
  $("btn-voice-new-char")?.addEventListener("click", openCreateForm);
  $("btn-voice-empty-create")?.addEventListener("click", openCreateForm);
  $("btn-voice-create-cancel")?.addEventListener("click", () => {
    $("voice-create-form")?.classList.add("hidden");
  });
  $("voice-create-form")?.addEventListener("submit", handleCreateCharacter);

  $("voice-profile-list")?.addEventListener("click", (e) => {
    const useBtn = e.target.closest("[data-roster-use]");
    if (useBtn) {
      e.stopPropagation();
      jumpToTtsWithVoice(useBtn.dataset.rosterUse);
      return;
    }
    const editBtn = e.target.closest("[data-roster-edit]");
    if (editBtn) {
      e.stopPropagation();
      jumpToProfile(editBtn.dataset.rosterEdit, { openEdit: true, focusCapture: false });
      return;
    }
    const delBtn = e.target.closest("[data-roster-del]");
    if (delBtn) {
      e.stopPropagation();
      handleDeleteCharacter(delBtn.dataset.rosterDel);
      return;
    }
    const card = e.target.closest("[data-select-profile]");
    if (card) {
      const nextId = card.dataset.selectProfile;
      if (nextId !== selectedProfileId) {
        selectedProfileId = nextId;
        lastQualityReport = null;
        $("voice-edit-form")?.classList.add("hidden");
        $("voice-audition-box")?.classList.add("hidden");
        $("voice-quality-report")?.classList.add("hidden");
        renderRoster();
        renderWorkbench();
      }
    }
  });

  $("voice-profile-list")?.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const card = e.target.closest("[data-select-profile]");
    if (!card || e.target !== card) return;
    e.preventDefault();
    const nextId = card.dataset.selectProfile;
    if (nextId !== selectedProfileId) {
      selectedProfileId = nextId;
      lastQualityReport = null;
      $("voice-edit-form")?.classList.add("hidden");
      $("voice-audition-box")?.classList.add("hidden");
      $("voice-quality-report")?.classList.add("hidden");
      renderRoster();
      renderWorkbench();
    }
  });

  $("voice-wb-header")?.addEventListener("click", (e) => {
    const useBtn = e.target.closest("[data-wb-use]");
    if (useBtn) {
      jumpToTtsWithVoice(useBtn.dataset.wbUse);
      return;
    }
    if (e.target.closest("#btn-wb-edit-toggle")) {
      const form = $("voice-edit-form");
      if (form?.classList.contains("hidden")) openProfileEditForm();
      else form?.classList.add("hidden");
      return;
    }
    if (e.target.closest("#btn-wb-refresh")) {
      refreshVoices({ selectProfile: selectedProfileId });
    }
  });

  $("btn-voice-edit-cancel")?.addEventListener("click", () => {
    $("voice-edit-form")?.classList.add("hidden");
  });
  $("voice-edit-form")?.addEventListener("submit", handleUpdateCharacter);

  $("voice-styles-list")?.addEventListener("click", (e) => {
    const defBtn = e.target.closest("[data-style-default]");
    if (defBtn) {
      handleSetDefaultStyle(defBtn.dataset.styleDefault);
      return;
    }
    const audBtn = e.target.closest("[data-style-audition]");
    if (audBtn) {
      handleAuditionStyle(audBtn.dataset.styleAudition, audBtn);
      return;
    }
    const delBtn = e.target.closest("[data-style-del]");
    if (delBtn) {
      handleDeleteStyle(delBtn.dataset.styleDel, delBtn.dataset.styleLabel);
    }
  });

  // Capture mode switcher
  $("voice-capture-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-capture-mode]");
    if (!btn) return;
    switchCaptureMode(btn.dataset.captureMode);
  });
  $("btn-voice-fallback-upload")?.addEventListener("click", () => switchCaptureMode("upload"));

  // Prompt cards selection
  $("voice-prompt-cards")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-prompt-idx]");
    if (!btn) return;
    activePromptIdx = parseIntOr(btn.dataset.promptIdx, 0);
    styleLabelManual = false;
    refTextManual = false;
    renderPromptCards();
  });

  // Live Recording buttons
  $("btn-voice-rec-start")?.addEventListener("click", startRecording);
  $("btn-voice-rec-stop")?.addEventListener("click", stopRecording);
  $("btn-voice-rec-reset")?.addEventListener("click", resetRecording);

  // Upload dropzone & trim controls
  const dropzone = $("voice-upload-dropzone");
  const fileInput = $("voice-upload-file");
  if (dropzone && fileInput) {
    dropzone.addEventListener("click", (e) => {
      if (e.target !== fileInput) fileInput.click();
    });
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("is-dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleUploadFile(file);
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file) handleUploadFile(file);
    });
  }

  const updateStart = (raw) => {
    const maxDur = uploadDurationSec > 0 ? uploadDurationSec : Math.max(30, trimEnd);
    trimStart = clamp(parseFloatOr(raw, 0), 0, Math.max(0, maxDur - 0.1));
    if (trimEnd <= trimStart) trimEnd = Math.min(maxDur, trimStart + 0.5);
    stopTrimPreview();
    syncTrimControlsUi();
  };
  const updateEnd = (raw) => {
    const maxDur = uploadDurationSec > 0 ? uploadDurationSec : Math.max(30, parseFloatOr(raw, 10));
    trimEnd = clamp(parseFloatOr(raw, 10), trimStart + 0.1, maxDur);
    stopTrimPreview();
    syncTrimControlsUi();
  };

  $("voice-trim-start-range")?.addEventListener("input", (e) => updateStart(e.target.value));
  $("voice-trim-start")?.addEventListener("change", (e) => updateStart(e.target.value));
  $("voice-trim-end-range")?.addEventListener("input", (e) => updateEnd(e.target.value));
  $("voice-trim-end")?.addEventListener("change", (e) => updateEnd(e.target.value));
  $("btn-voice-trim-preview")?.addEventListener("click", toggleTrimPreview);

  $("voice-upload-audio")?.addEventListener("timeupdate", () => {
    const audio = $("voice-upload-audio");
    if (trimPlaying && audio && audio.currentTime >= trimEnd) {
      stopTrimPreview();
    }
  });

  // Shared style save form tracking
  $("voice-style-label")?.addEventListener("input", () => {
    styleLabelManual = true;
  });
  $("voice-style-ref-text")?.addEventListener("input", () => {
    refTextManual = true;
    if (captureMode === "upload" && $("voice-opt-auto-transcribe")) {
      const hasText = Boolean(($("voice-style-ref-text")?.value || "").trim());
      if (hasText) $("voice-opt-auto-transcribe").checked = false;
    }
  });
  $("voice-style-form")?.addEventListener("submit", handleSaveStyle);

  // Cleanup ObjectURLs & media tracks on page unload
  window.addEventListener("beforeunload", () => {
    stopActiveRecordingResources();
    revokeRecordedUrl();
    revokeUploadUrl();
  });

  // Initial capture UI state + locale change subscription
  switchCaptureMode("record");
  renderPromptCards();
  drawIdleRecCanvas();
  syncExpressivenessHighlight();
  onLocaleChange(renderVoiceLocaleRefresh);
}
