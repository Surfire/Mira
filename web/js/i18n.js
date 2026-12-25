import { state, $, escapeHtml } from "./state.js";

const localeListeners = [];

export function onLocaleChange(fn) {
  if (typeof fn === "function") localeListeners.push(fn);
}

/**
 * Translate a locale key with optional `{var}` interpolation.
 * Supports both `t(key, vars, fallback)` and legacy `t(key, fallback)`.
 */
export function t(key, varsOrFallback, fallback) {
  let vars = null;
  let fb = fallback;
  if (typeof varsOrFallback === "string") {
    fb = varsOrFallback;
  } else if (varsOrFallback && typeof varsOrFallback === "object") {
    vars = varsOrFallback;
  }
  let raw = state.dict[key] || fb || key;
  if (vars) {
    raw = raw.replace(/\{([a-zA-Z0-9_]+)\}/g, (_, k) =>
      vars[k] != null ? String(vars[k]) : `{${k}}`
    );
  }
  return raw;
}

export function modalityLabel(m) {
  const k = String(m || "").toLowerCase();
  return t(`modality.${k}`, k);
}

export function normalizeStatusKey(st) {
  const raw = String(st || "stopped").toLowerCase();
  if (raw === "asleep") return "sleeping";
  return raw;
}

export function pill(st) {
  const norm = normalizeStatusKey(st);
  const label = t(`status.${norm}`, norm);
  if (["loaded", "succeeded", "online", "ready", "drive_verified", "cached", "local"].includes(norm)) {
    return `<span class="pill pill-green">${escapeHtml(label)}</span>`;
  }
  if (["released", "running", "queued", "paused", "cancelling", "waking", "sleeping", "remote", "fetch_failed"].includes(norm)) {
    return `<span class="pill pill-amber">${escapeHtml(label)}</span>`;
  }
  if (["failed", "offline", "expired"].includes(norm)) {
    return `<span class="pill pill-red">${escapeHtml(label)}</span>`;
  }
  return `<span class="pill">${escapeHtml(label)}</span>`;
}

export function catalogNodeMeta(node) {
  const raw = String(node || "").trim();
  const k = raw.toLowerCase();
  if (k === "mac_local" || k === "local_mac") {
    return { key: "mac_local", filterKey: "mac_local", cls: "is-mac", label: t("catalog.node_mac", "本机 Mac"), short: "Mac" };
  }
  if (k === "colab" || k === "colab_gate") {
    return { key: "colab", filterKey: "colab", cls: "is-colab", label: t("catalog.node_colab", "云端 Colab"), short: "Colab" };
  }
  const nodes = Array.isArray(state.nodes) ? state.nodes : [];
  const matched = nodes.find((n) => String(n.id || "").toLowerCase() === k);
  const rawKind = String(matched?.kind || "").toLowerCase();
  const isCloud =
    ["openai_provider", "openai-provider", "provider", "external"].includes(rawKind) ||
    ["openai", "deepseek", "gemini", "openrouter"].includes(k) ||
    k === "cloud";
  if (isCloud) {
    const presetLabels = {
      openai: "OpenAI",
      deepseek: "DeepSeek",
      gemini: "Google AI Studio",
      openrouter: "OpenRouter",
    };
    const label = matched?.label || presetLabels[k] || t("catalog.node_cloud", "云端 API");
    const short = label.length > 14 ? `${label.slice(0, 12)}…` : label;
    return { key: matched?.id || k, filterKey: "cloud", cls: "is-colab", label, short };
  }
  return { key: "wsl_cuda", filterKey: "wsl_cuda", cls: "is-wsl", label: t("catalog.node_wsl", "远端 WSL"), short: "WSL" };
}

export function applyTranslations(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.dataset.i18n;
    if (state.dict[k]) el.textContent = state.dict[k];
  });
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const k = el.dataset.i18nPlaceholder;
    if (state.dict[k]) el.placeholder = state.dict[k];
  });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const k = el.dataset.i18nTitle;
    if (state.dict[k]) el.title = state.dict[k];
  });
  root.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
    const k = el.dataset.i18nAriaLabel;
    if (state.dict[k]) el.setAttribute("aria-label", state.dict[k]);
  });
}

export async function loadLocale(loc) {
  state.locale = loc;
  localStorage.setItem("mira.locale", loc);
  document.documentElement.lang = loc;
  const locBtn = $("btn-locale");
  if (locBtn) locBtn.textContent = loc === "zh-CN" ? "EN" : "中";
  try {
    const resp = await fetch(`/api/i18n/${encodeURIComponent(loc)}`, { credentials: "same-origin" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.dict = await resp.json();
    applyTranslations(document);
    for (const fn of localeListeners) {
      try {
        fn(loc);
      } catch (err) {
        console.warn("locale listener failed", err);
      }
    }
  } catch (e) {
    console.warn("i18n load failed", e);
  }
}
