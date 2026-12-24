import { recoveryHint } from "./errors.js";
import { state, $, escapeHtml, escapeAttr, hooks } from "./state.js";
import { t, normalizeStatusKey } from "./i18n.js";
import { apiJson, safeUrl, buildAudioDownloadUrl, watchJobEvents, normalizeApiError, formatApiErrorInline } from "./api.js";
import { showToast } from "./modal.js";

const WAVE_BAR_COUNT = 32;
let activeMusicWatcher = null;
let waveRafId = null;

const MUSIC_CHIP_META = {
  genre: {
    indie_folk: { zh: "独立民谣", en: "Indie Folk", tag: "Warm acoustic indie folk, fingerpicked acoustic guitar, soft upright piano" },
    city_pop: { zh: "City Pop", en: "City Pop", tag: "Retro 80s Japanese City Pop, glossy Rhodes electric piano, funky slap bass, breezy groove" },
    guofeng: { zh: "国风抒情", en: "Guofeng Ballad", tag: "Cinematic Chinese Guofeng ballad, expressive guzheng, bamboo dizi flute, lush orchestral strings" },
    lofi: { zh: "Lo-Fi", en: "Lo-Fi", tag: "Chill Lo-Fi hip-hop beats, warm dusty vinyl texture, mellow jazz Rhodes chords" },
    cinematic: { zh: "影视配乐", en: "Cinematic Score", tag: "Sweeping orchestral cinematic soundtrack, soaring strings, warm brass swell, resonant percussion" },
    electronic: { zh: "电子氛围", en: "Ambient Synth", tag: "Dreamy ambient synthwave, shimmering arpeggios, wide atmospheric pads, crisp electronic pulse" },
  },
  vocal: {
    female: { zh: "温柔女声", en: "Soft Female Vocal", tag: "intimate gentle female vocal" },
    male: { zh: "磁性男声", en: "Warm Male Vocal", tag: "warm husky baritone male vocal" },
    cantonese: { zh: "粤语人声", en: "Cantonese Vocal", tag: "expressive Cantonese vocal, classic Hong Kong pop timbre" },
    instrumental: { zh: "纯音乐", en: "Instrumental", tag: "pure instrumental arrangement, no vocals" },
  },
  tempo: {
    slow: { zh: "慢板", en: "Slow", tag: "slow tender ballad tempo, 72 BPM" },
    medium: { zh: "中板", en: "Medium", tag: "relaxed mid-tempo groove, 96 BPM" },
    upbeat: { zh: "轻快", en: "Upbeat", tag: "upbeat bright energetic tempo, 122 BPM" },
  },
};

const MUSIC_INSPIRATIONS = [
  {
    titleZh: "夏夜雨后单车民谣",
    titleEn: "Summer Rain Indie Folk",
    idea: "夏夜雨后骑着单车穿过橘色路灯回家的温柔心情",
    genre: "indie_folk",
    vocal: "female",
    tempo: "medium",
    instrumental: false,
    duration: 60,
    prompt: "Warm acoustic indie folk, 94 BPM, fingerpicked acoustic guitar, soft upright piano, subtle brush drums, intimate Mandarin female vocal, nostalgic summer evening warmth",
    lyrics: `[Intro]
(轻柔木吉他分解和弦与夏夜微风)

[Verse]
阵雨刚刚停在街角便利店门口
积水倒映着橘黄路灯轻轻颤抖
单车链条转动着未说完的温柔
晚风把湿漉漉的发梢吹向身后

[Chorus]
踩着星光慢慢往回家的路走
所有疲惫都融化在夏夜的微风
如果时间能停在这首歌的节奏
就让今晚的月色陪我多停留一分钟

[Bridge]
远处高架桥的车灯连成一条银河
耳边回响着那句轻轻的晚安承诺

[Outro]
(吉他渐弱，轻声哼唱收尾)`,
  },
  {
    titleZh: "霓虹海滨 City Pop",
    titleEn: "Neon Coastline City Pop",
    idea: "傍晚沿着海滨公路开车兜风，粉色晚霞与霓虹闪烁的复古浪漫",
    genre: "city_pop",
    vocal: "female",
    tempo: "upbeat",
    instrumental: false,
    duration: 60,
    prompt: "Retro 80s Japanese City Pop, 118 BPM, glossy Rhodes electric piano, funky slap bass, crisp snare groove, shimmering synth brass, breezy Mandarin female vocal",
    lyrics: `[Intro]
(复古合成器铜管与轻快贝斯律动切入)

[Verse]
晚霞把海平面染成微醺的粉红
摇下车窗听见海浪拍打着节奏
收音机正播放八十年代的旧梦
后视镜里的城市亮起霓虹闪烁

[Chorus]
沿着海岸线一直开到夜色尽头
把烦恼丢进咸咸海风里随波漂流
心跳跟着复古鼓点自由地舞动
这一刻你就是夏夜最亮的霓虹

[Bridge]
挡风玻璃映出漫天流动的星河
副驾驶的笑声让夜色不再寂寞

[Outro]
(电钢琴solo与贝斯律动缓缓淡出)`,
  },
  {
    titleZh: "江南烟雨国风抒情",
    titleEn: "Misty Jiangnan Guofeng",
    idea: "烟雨朦胧的江南古镇，石板桥边一袭青衫遥望故人的思念",
    genre: "guofeng",
    vocal: "male",
    tempo: "slow",
    instrumental: false,
    duration: 60,
    prompt: "Cinematic Chinese Guofeng ballad, 74 BPM, expressive guzheng plucks, melancholic bamboo dizi flute, sweeping strings, warm husky Mandarin male vocal, poetic atmosphere",
    lyrics: `[Intro]
(古筝流水泛音，竹笛悠远吹响)

[Verse]
细雨打湿青石板与画舫船篷
远山如墨晕开在江南的朦胧
折一枝柳色寄给渡口的秋风
灯火阑珊处谁曾与我共茶浓

[Chorus]
烟雨落满桥头，旧梦何处重逢
一曲离愁随流水淌过岁月匆匆
哪怕山海相隔，心事仍与你相通
待来年春风再起，仍记初见惊鸿

[Bridge]
檐下风铃轻响，翻开泛黄的诗行
墨迹未干处，仍是那年星河滚烫

[Outro]
(竹笛与弦乐渐远，余韵悠长)`,
  },
  {
    titleZh: "午夜港风粤语情歌",
    titleEn: "Midnight Hong Kong Cantonese Ballad",
    idea: "凌晨维港渡轮与叮叮车灯影中，克制而深情的粤语思念",
    genre: "indie_folk",
    vocal: "cantonese",
    tempo: "slow",
    instrumental: false,
    duration: 60,
    prompt: "Classic Hong Kong Cantonese pop ballad, 76 BPM, warm grand piano, lush acoustic strings, soft electric guitar fills, expressive emotional Cantonese vocal",
    lyrics: `[Intro]
(清澈钢琴独奏与温暖弦乐铺垫)

[Verse]
夜色轻轻落喺维港嘅微风里
街灯拉长我独自归家嘅背影
叮叮车声穿过霓虹闪烁嘅城
脑海依然记得你温柔嘅笑声

[Chorus]
纵使岁月匆匆流走唔肯暂停
仍想为你留住这一刻最真心情
夜深人静听见海浪轻声回应
你系我生命里最温柔嘅风景

[Bridge]
如果某天街角再次与你擦肩
愿这一句保重仍能温暖彼此心田

[Outro]
(钢琴轻缓收束，人声低吟渐隐)`,
  },
  {
    titleZh: "Midnight Rain Lo-Fi (EN)",
    titleEn: "Midnight Rain Lo-Fi (EN)",
    idea: "Late-night study session by a rain-streaked window with warm tea and quiet hope",
    genre: "lofi",
    vocal: "female",
    tempo: "medium",
    instrumental: false,
    duration: 60,
    prompt: "Chill Lo-Fi indie pop, 88 BPM, warm vinyl crackle, mellow Rhodes chords, soft muted bass, airy intimate English female vocal, cozy midnight rain atmosphere",
    lyrics: `[Intro]
(Soft rain drops and warm vinyl Rhodes chords)

[Verse]
Raindrops trace a silver line across the glass
Streetlights blur in amber while the hours pass
Steam curls slowly upward from a porcelain cup
Quiet little melodies to lift my spirit up

[Chorus]
Hold on to the midnight glow, breathe it in slow
Every scattered thought can find a gentle flow
Underneath the falling rain we are safe and warm
Finding little pockets of peace inside the storm

[Bridge]
Pages turn in rhythm with the distant train
Tomorrow waits in sunlight past the windowpane

[Outro]
(Mellow Rhodes chords fade with gentle rain)`,
  },
  {
    titleZh: "Starlight Horizon Synthwave (EN)",
    titleEn: "Starlight Horizon Synthwave (EN)",
    idea: "Cruising beneath a starry desert sky toward a glowing golden sunrise",
    genre: "electronic",
    vocal: "male",
    tempo: "upbeat",
    instrumental: false,
    duration: 60,
    prompt: "Dreamy melodic synthwave, 118 BPM, shimmering analog arpeggios, wide atmospheric pads, crisp retro drums, soaring warm English male vocal, cinematic horizon feel",
    lyrics: `[Intro]
(Shimmering analog synth arpeggios rising over wide pads)

[Verse]
Headlights cutting through the silver desert night
Countless constellations burning clear and bright
Every mile behind us turns to fading dust
Chasing down a skyline built on hope and trust

[Chorus]
We are racing toward the starlight horizon
Feel the midnight pulse begin to rise again
Hands up to the wind beneath the open sky
Watch the golden morning wake and come alive

[Bridge]
Static clears away and every shadow breaks
A brand new song is waiting as the sunrise wakes

[Outro]
(Soaring synth lead and warm pads fading into dawn)`,
  },
];

function deterministicWaveHeights(seedStr) {
  let h = 2166136261;
  for (let i = 0; i < seedStr.length; i++) {
    h ^= seedStr.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const bars = [];
  for (let i = 0; i < WAVE_BAR_COUNT; i++) {
    h = Math.imul(h ^ (i * 2654435761), 16777619) >>> 0;
    const wave = 24 + ((h % 66) + Math.round(Math.sin(i * 0.45) * 10));
    bars.push(Math.max(16, Math.min(96, wave)));
  }
  return bars;
}

function fmtClock(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function renderMusicStage(items) {
  const stage = $("music-preview");
  if (!stage) return;
  if (waveRafId) {
    cancelAnimationFrame(waveRafId);
    waveRafId = null;
  }

  if (!items.length) {
    stage.innerHTML = `<div class="empty-canvas">
      <div class="vinyl-icon" aria-hidden="true">♪</div>
      <div class="empty-title">${escapeHtml(t("music.stage_title", "MiniMax-Music3 44.1kHz 立体声试听"))}</div>
      <div class="empty-sub">${escapeHtml(t("music.stage_sub", "首次运行会自动从 ModelScope 国内直连缓存 13.2 GB 8-bit 权重（零代理流量）。"))}</div>
    </div>`;
    return;
  }

  if (!state.selectedMusicJobId || !items.some((x) => x.job_id === state.selectedMusicJobId)) {
    state.selectedMusicJobId = items[0].job_id;
  }
  const current = items.find((x) => x.job_id === state.selectedMusicJobId) || items[0];
  const curUrl = safeUrl(current.media_url);
  const bars = deterministicWaveHeights(current.job_id || "mira");
  const rawLyrics = String(current.metadata?.lyrics || "").trim();
  const lyricLines = rawLyrics ? rawLyrics.split("\n").filter((l) => l.trim() !== "") : [];

  const nowPlayingHtml = `<div class="music-now-playing" id="music-now-playing">
    <div class="music-np-top">
      <div class="vinyl-icon" id="music-vinyl-disc" aria-hidden="true">♪</div>
      <div style="min-width:0;flex:1">
        <div class="asset-foot">
          <strong>${escapeHtml((current.model || "").split("/").pop())}</strong>
          <span class="mono-input" id="music-np-clock">0:00 / --:--</span>
        </div>
        <div class="asset-prompt">${escapeHtml(current.prompt || current.job_id)}</div>
      </div>
    </div>
    <div class="music-wave-wrap" id="music-wave-wrap" role="slider" aria-label="Seek audio" tabindex="0">
      ${bars.map((pct, i) => `<span class="music-wave-bar" data-bar-idx="${i}" style="height:${pct}%"></span>`).join("")}
    </div>
    <audio id="music-main-audio" src="${escapeAttr(curUrl)}" controls style="width:100%"></audio>
    ${
      lyricLines.length
        ? `<div class="music-lyrics-panel" id="music-lyrics-panel">${lyricLines
            .map((line, i) => `<div class="music-lyric-line" data-lyric-idx="${i}">${escapeHtml(line)}</div>`)
            .join("")}</div>`
        : ""
    }
  </div>`;

  const listHtml = `<div class="music-list">${items
    .map((it) => {
      const mediaUrl = safeUrl(it.media_url);
      const flacUrl = safeUrl(buildAudioDownloadUrl(mediaUrl, "flac"));
      const selected = it.job_id === current.job_id;
      return `<div class="music-item${selected ? " is-selected" : ""}" data-asset-card="${escapeAttr(it.job_id)}">
        <div class="asset-foot">
          <strong>${escapeHtml((it.model || "").split("/").pop())}</strong>
          <span>${it.gen_sec ? `${escapeHtml(it.gen_sec)}s` : ""}</span>
        </div>
        <div class="asset-prompt">${escapeHtml(it.prompt || it.job_id)}</div>
        <div class="asset-foot">
          <div class="inline-actions">
            <button type="button" class="link-btn" data-music-select="${escapeAttr(it.job_id)}">${selected ? escapeHtml(t("music.now_playing", "当前试听")) : escapeHtml(t("music.play_track", "试听"))}</button>
            <button type="button" class="link-btn" data-quick-remix="${escapeAttr(it.job_id)}">${escapeHtml(t("action.remix", "复用"))}</button>
            <button type="button" class="link-btn" data-meta-job="${escapeAttr(it.job_id)}">${escapeHtml(t("action.details", "详情"))}</button>
          </div>
          <div class="inline-actions">
            <div class="format-download-group" data-music-dl-group>
              <select class="format-select" data-music-fmt-select data-base-url="${escapeAttr(mediaUrl)}" aria-label="Audio format">
                <option value="flac" selected>${escapeHtml(t("format.flac", "FLAC 无损"))}</option>
                <option value="m4a">${escapeHtml(t("format.m4a", "M4A 音频"))}</option>
                <option value="mp3">${escapeHtml(t("format.mp3", "MP3 320k"))}</option>
                <option value="wav">${escapeHtml(t("format.wav", "WAV 原档"))}</option>
              </select>
              <a class="link-btn" data-music-dl-link href="${escapeAttr(flacUrl)}" download>${escapeHtml(t("action.download", "下载"))}</a>
            </div>
            <button type="button" class="danger-link" data-del-job="${escapeAttr(it.job_id)}" data-del-mod="music">${escapeHtml(t("action.delete", "删除"))}</button>
          </div>
        </div>
      </div>`;
    })
    .join("")}</div>`;

  stage.innerHTML = nowPlayingHtml + listHtml;

  // Bind interactive waveform visualizer + synced lyrics highlight
  const audio = $("music-main-audio");
  const disc = $("music-vinyl-disc");
  const waveWrap = $("music-wave-wrap");
  const clockEl = $("music-np-clock");
  const lyricPanel = $("music-lyrics-panel");
  const barEls = Array.from(stage.querySelectorAll(".music-wave-bar"));
  const lyricEls = Array.from(stage.querySelectorAll(".music-lyric-line"));

  const updateProgress = () => {
    if (!audio) return;
    const dur = audio.duration || 0;
    const cur = audio.currentTime || 0;
    const ratio = dur > 0 ? Math.min(1, cur / dur) : 0;
    if (clockEl) clockEl.textContent = `${fmtClock(cur)} / ${dur ? fmtClock(dur) : "--:--"}`;
    const activeIdx = Math.floor(ratio * barEls.length);
    const tNow = performance.now() / 220;
    barEls.forEach((b, idx) => {
      b.classList.toggle("is-passed", idx <= activeIdx && cur > 0);
      if (!audio.paused) {
        const pulse = Math.round(Math.sin(tNow + idx * 0.55) * 14);
        b.style.height = `${Math.max(14, Math.min(98, bars[idx] + pulse))}%`;
      } else {
        b.style.height = `${bars[idx]}%`;
      }
    });
    if (lyricEls.length && dur > 0) {
      const lIdx = Math.min(lyricEls.length - 1, Math.floor(ratio * lyricEls.length));
      lyricEls.forEach((el, idx) => el.classList.toggle("is-active", idx === lIdx));
      const activeLine = lyricEls[lIdx];
      if (activeLine && lyricPanel && !audio.paused) {
        const targetScroll = activeLine.offsetTop - lyricPanel.offsetTop - lyricPanel.clientHeight / 2;
        lyricPanel.scrollTop = Math.max(0, targetScroll);
      }
    }
    if (!audio.paused) {
      waveRafId = requestAnimationFrame(updateProgress);
    }
  };

  if (audio) {
    audio.addEventListener("loadedmetadata", updateProgress);
    audio.addEventListener("timeupdate", updateProgress);
    audio.addEventListener("play", () => {
      disc?.classList.add("is-playing");
      updateProgress();
    });
    audio.addEventListener("pause", () => {
      disc?.classList.remove("is-playing");
      if (waveRafId) {
        cancelAnimationFrame(waveRafId);
        waveRafId = null;
      }
      updateProgress();
    });
    audio.addEventListener("ended", () => {
      disc?.classList.remove("is-playing");
      if (waveRafId) {
        cancelAnimationFrame(waveRafId);
        waveRafId = null;
      }
    });
  }

  waveWrap?.addEventListener("click", (e) => {
    if (!audio || !audio.duration) return;
    const rect = waveWrap.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    audio.currentTime = frac * audio.duration;
    updateProgress();
  });

  stage.querySelectorAll("button[data-music-select]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedMusicJobId = btn.dataset.musicSelect;
      renderMusicStage(items);
      $("music-main-audio")?.play().catch(() => {});
    });
  });
}

function setMusicDuration(dur) {
  const allowed = [15, 30, 60, 120];
  let best = 30;
  let minDiff = Infinity;
  const target = Number(dur) || 30;
  for (const d of allowed) {
    const diff = Math.abs(d - target);
    if (diff < minDiff) {
      minDiff = diff;
      best = d;
    }
  }
  state.musicDur = best;
  $("music-dur-group")?.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", parseInt(b.dataset.dur, 10) === best);
  });
}

function syncMusicChipUi() {
  for (const group of ["genre", "vocal", "tempo"]) {
    const row = $(`music-${group}-chips`);
    if (!row) continue;
    row.querySelectorAll(".style-chip").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.val === state.musicChips[group]);
    });
  }
}

function applyMusicChipsToPrompt() {
  const parts = [];
  if (state.musicChips.genre && MUSIC_CHIP_META.genre[state.musicChips.genre]) {
    parts.push(MUSIC_CHIP_META.genre[state.musicChips.genre].tag);
  }
  if (state.musicChips.tempo && MUSIC_CHIP_META.tempo[state.musicChips.tempo]) {
    parts.push(MUSIC_CHIP_META.tempo[state.musicChips.tempo].tag);
  }
  if (state.musicChips.vocal && MUSIC_CHIP_META.vocal[state.musicChips.vocal]) {
    parts.push(MUSIC_CHIP_META.vocal[state.musicChips.vocal].tag);
  }
  if (parts.length) $("music-prompt").value = parts.join(", ");
}

function saveMusicUndoSnapshot() {
  state.musicUndo = {
    prompt: $("music-prompt").value,
    lyrics: $("music-lyrics").value,
    instrumental: $("music-instrumental").checked,
    duration: state.musicDur,
    chips: { ...state.musicChips },
  };
}

function undoMusicCompose() {
  const saved = state.musicUndo;
  if (!saved) return;
  $("music-prompt").value = saved.prompt;
  $("music-lyrics").value = saved.lyrics;
  $("music-instrumental").checked = Boolean(saved.instrumental);
  setMusicDuration(saved.duration);
  state.musicChips = { ...(saved.chips || { genre: null, vocal: null, tempo: null }) };
  syncMusicChipUi();
  state.musicUndo = null;
  $("btn-music-undo")?.classList.add("hidden");
  const metaEl = $("music-ai-meta");
  if (metaEl) {
    metaEl.textContent = "";
    metaEl.classList.add("hidden");
    metaEl.classList.remove("is-error");
  }
}

async function generateMusicWithAi() {
  const btn = $("btn-music-ai");
  const undoBtn = $("btn-music-undo");
  const metaEl = $("music-ai-meta");
  const rawIdea = $("music-idea").value.trim();
  const chipGenre = state.musicChips.genre ? MUSIC_CHIP_META.genre[state.musicChips.genre] : null;
  const chipVocal = state.musicChips.vocal ? MUSIC_CHIP_META.vocal[state.musicChips.vocal] : null;
  const chipTempo = state.musicChips.tempo ? MUSIC_CHIP_META.tempo[state.musicChips.tempo] : null;
  const locKey = state.locale === "zh-CN" ? "zh" : "en";
  const fallbackIdea =
    [chipGenre?.[locKey], chipVocal?.[locKey], chipTempo?.[locKey]].filter(Boolean).join(" · ") ||
    $("music-prompt").value.trim() ||
    t("music.default_idea", "温柔治愈的独立民谣歌曲");

  btn.disabled = true;
  btn.textContent = t("music.ai_working", "作曲写词中...");
  metaEl.classList.add("hidden");
  metaEl.classList.remove("is-error");

  try {
    const res = await apiJson("/api/prompts/music", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        idea: rawIdea || fallbackIdea,
        genre: chipGenre ? chipGenre[locKey] : null,
        mood: null,
        vocal: chipVocal
          ? chipVocal[locKey]
          : $("music-instrumental").checked
          ? t("music.vocal_instrumental", "纯音乐")
          : null,
        tempo: chipTempo ? chipTempo[locKey] : null,
        language: state.locale,
        chat_model: null,
      }),
    });

    saveMusicUndoSnapshot();
    if (res.prompt) $("music-prompt").value = res.prompt;
    if (res.lyrics != null) $("music-lyrics").value = res.lyrics;
    if (typeof res.instrumental === "boolean") {
      $("music-instrumental").checked = res.instrumental;
      if (res.instrumental) {
        state.musicChips.vocal = "instrumental";
        syncMusicChipUi();
      } else if (state.musicChips.vocal === "instrumental") {
        state.musicChips.vocal = null;
        syncMusicChipUi();
      }
    }
    if (res.duration_sec) setMusicDuration(res.duration_sec);

    undoBtn.classList.remove("hidden");
    const shortChat = (res.chat_model || "").split("/").pop();
    const sec = res.duration_ms != null ? `${(res.duration_ms / 1000).toFixed(1)}s` : "";
    metaEl.textContent = [shortChat, sec].filter(Boolean).join(" · ");
    metaEl.classList.toggle("hidden", !metaEl.textContent);
  } catch (err) {
    const apiErr = normalizeApiError(err);
    const hint = apiErr.hint || recoveryHint(apiErr.status, err?.data?.error) || null;
    metaEl.textContent = formatApiErrorInline({ ...apiErr, hint });
    metaEl.classList.remove("hidden");
    metaEl.classList.add("is-error");
    showToast({
      message: apiErr.message,
      hint,
      type: "error",
      onRetry: apiErr.retryable ? () => generateMusicWithAi() : null,
    });
  } finally {
    btn.disabled = false;
    btn.textContent = t("music.ai_compose", "✨ AI 作曲写词");
  }
}

function applyRandomMusicInspiration() {
  saveMusicUndoSnapshot();
  const tpl = MUSIC_INSPIRATIONS[state.musicInspireIdx % MUSIC_INSPIRATIONS.length];
  state.musicInspireIdx = (state.musicInspireIdx + 1) % MUSIC_INSPIRATIONS.length;

  state.musicChips = { genre: tpl.genre, vocal: tpl.vocal, tempo: tpl.tempo };
  syncMusicChipUi();
  $("music-idea").value = tpl.idea;
  $("music-prompt").value = tpl.prompt;
  $("music-lyrics").value = tpl.lyrics;
  $("music-instrumental").checked = Boolean(tpl.instrumental);
  setMusicDuration(tpl.duration);

  $("btn-music-undo")?.classList.remove("hidden");
  const metaEl = $("music-ai-meta");
  if (metaEl) {
    metaEl.textContent = `🎲 ${state.locale === "zh-CN" ? tpl.titleZh : tpl.titleEn}`;
    metaEl.classList.remove("hidden", "is-error");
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
    const monitor = $("music-monitor");
    const step = $("music-step-text");
    const bar = $("music-progress-bar");
    const logs = $("music-logs");
    const cancelBtn = $("btn-music-cancel");
    monitor.classList.remove("hidden");
    logs.textContent = "";
    bar.style.width = "3%";
    step.textContent = t("studio.job_running", { id: res.job_id }, `任务 ${res.job_id} 运行中...`);
    cancelBtn.classList.remove("hidden");

    if (activeMusicWatcher) activeMusicWatcher.close();
    activeMusicWatcher = watchJobEvents(res.job_id, {
      onLog(d) {
        logs.textContent += (d.message || "") + "\n";
        logs.scrollTop = logs.scrollHeight;
      },
      onStatus(d) {
        if (d.message) step.textContent = d.message;
        if (d.data?.progress_pct != null) bar.style.width = `${Math.min(100, d.data.progress_pct)}%`;
      },
      onFinish(d) {
        activeMusicWatcher = null;
        state.activeJobs.music = null;
        cancelBtn.classList.add("hidden");
        const st = normalizeStatusKey(d.data?.status || d.kind || "done");
        step.textContent = `${t(`status.${st}`, st)} · ${d.message || ""}`;
        if (d.kind === "done") {
          bar.style.width = "100%";
          state.selectedMusicJobId = res.job_id;
        }
        $("btn-music-gen").disabled = false;
        hooks.markOverviewDirty();
        hooks.refreshGallery("music");
      },
    });
  } catch (err) {
    $("btn-music-gen").disabled = false;
    const apiErr = normalizeApiError(err);
    const hint = apiErr.hint || recoveryHint(apiErr.status, err?.data?.error) || null;
    showToast({
      message: apiErr.message,
      hint,
      type: "error",
      onRetry: apiErr.retryable ? () => runMusicGen() : null,
    });
  }
}

export function bindMusicEvents() {
  $("music-presets")?.addEventListener("click", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    $("music-presets").querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
    c.classList.add("active");
    state.musicModel = c.dataset.model;
  });

  $("music-dur-group")?.addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    $("music-dur-group").querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.musicDur = parseInt(b.dataset.dur, 10);
  });

  $("music-tags")?.addEventListener("click", (e) => {
    const b = e.target.closest(".tag-chip");
    if (!b) return;
    const ta = $("music-lyrics");
    ta.value = `${ta.value.trimEnd()}\n${b.textContent}\n`;
    ta.focus();
  });

  $("music-style-chips")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".style-chip");
    const row = btn?.closest("[data-chip-group]");
    if (!btn || !row) return;
    const group = row.dataset.chipGroup;
    const val = btn.dataset.val;
    state.musicChips[group] = state.musicChips[group] === val ? null : val;
    if (group === "vocal") {
      $("music-instrumental").checked = state.musicChips.vocal === "instrumental";
    }
    syncMusicChipUi();
    applyMusicChipsToPrompt();
  });

  $("music-instrumental")?.addEventListener("change", (e) => {
    if (e.target.checked) state.musicChips.vocal = "instrumental";
    else if (state.musicChips.vocal === "instrumental") state.musicChips.vocal = null;
    syncMusicChipUi();
  });

  $("btn-music-ai")?.addEventListener("click", generateMusicWithAi);
  $("btn-music-undo")?.addEventListener("click", undoMusicCompose);
  $("btn-music-inspire")?.addEventListener("click", applyRandomMusicInspiration);
  $("music-idea")?.addEventListener("keydown", (e) => {
    if (e.isComposing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      generateMusicWithAi();
    }
  });

  $("btn-music-gen")?.addEventListener("click", runMusicGen);
  $("btn-music-cancel")?.addEventListener("click", () => {
    if (state.activeJobs.music) apiJson(`/api/jobs/${encodeURIComponent(state.activeJobs.music)}/cancel`, { method: "POST" });
  });
}
