import { escapeHtml, escapeAttr } from "./state.js";
import { t } from "./i18n.js";

export function recoveryHint(status, detail) {
  if (status === 401) return t("error.auth_desc", { status });
  if (status === 413) return t("error.request_limit");
  if (detail?.code === "model_not_found") return t("error.model_hint");
  if (detail?.code === "service_unavailable" || detail?.code === "bad_gateway") return t("error.engine_hint");
  return typeof detail?.hint === "string" ? detail.hint.trim() : "";
}

export function submissionError(err) {
  const hint = recoveryHint(err.status, err.data?.error);
  return [err.message, hint].filter(Boolean).join(" ");
}

/**
 * Classify errors thrown by `apiJson` or `fetch` into:
 * - `auth`: HTTP 401 or 403 (missing/invalid Bearer Token or insufficient permissions)
 * - `network`: unreachable gateway / network failure / aborted fetch with no HTTP status
 * - `server`: non-2xx HTTP status (e.g., 404, 500, 502, 503)
 */
export function classifyApiError(err) {
  if (err && typeof err === "object" && (err.kind === "auth" || err.kind === "network" || err.kind === "server")) {
    return err;
  }
  const status = Number(err?.status || 0);
  const rawMessage = String(err?.message || "").trim();
  const code = typeof err?.code === "string" ? err.code : "";
  const hint = typeof err?.data?.error?.hint === "string" ? err.data.error.hint.trim() : "";
  if (status === 401 || status === 403) {
    return { kind: "auth", status, rawMessage, code, hint };
  }
  if (status > 0) {
    return { kind: "server", status, rawMessage, code, hint };
  }
  return { kind: "network", status: 0, rawMessage, code, hint };
}

function defaultTitleFor(errInfo, titleKey, titleFallback) {
  if (errInfo.kind === "auth") {
    return t("error.auth_title", "认证失败，请检查 API Token");
  }
  if (titleKey) {
    return t(titleKey, titleFallback || titleKey);
  }
  if (titleFallback) {
    return titleFallback;
  }
  if (errInfo.kind === "network") {
    return t("error.network_title", "无法连接到 Mira 网关");
  }
  return t("error.server_title", "数据加载失败");
}

function defaultDescFor(errInfo, { descKey, descFallback, cached = false } = {}) {
  if (errInfo.hint) {
    return cached
      ? `${errInfo.hint} ${t("error.cached_desc", "当前显示上次加载的数据。")}`
      : errInfo.hint;
  }
  if (errInfo.code === "ledger_unavailable") {
    return cached ? t("error.cached_desc", "当前显示上次加载的数据。") : "";
  }
  if (errInfo.kind === "auth") {
    const status = errInfo.status || 401;
    if (cached) {
      return t(
        "error.auth_cached_desc",
        { status },
        `刷新失败（HTTP ${status}），当前仍显示上次已加载的数据。请在设置中检查或更新 API Bearer Token。`
      );
    }
    return t(
      "error.auth_desc",
      { status },
      `网关拒绝了当前请求（HTTP ${status}）。请在设置中检查或更新 API Bearer Token 后重试。`
    );
  }
  if (cached) {
    if (errInfo.kind === "server" && errInfo.status) {
      return t(
        "error.cached_server_desc",
        { status: errInfo.status },
        `刷新失败（HTTP ${errInfo.status}），当前仍保留上次已加载的数据。可点击重试重新同步。`
      );
    }
    return t(
      "error.cached_network_desc",
      "刷新失败，当前仍保留上次已加载的数据。请确认 Mira 网关运行正常后重试。"
    );
  }
  if (descKey && errInfo.kind !== "server") {
    return t(descKey, descFallback || descKey);
  }
  if (errInfo.kind === "network") {
    return t(
      "error.network_desc",
      "本机网关暂时无响应。请确认 Mira 服务已启动或检查连接设置。"
    );
  }
  const detail = errInfo.rawMessage && !/^HTTP\s+\d+$/i.test(errInfo.rawMessage) ? ` (${errInfo.rawMessage})` : "";
  return t(
    "error.server_desc",
    { status: errInfo.status || 500, detail },
    `网关返回异常（HTTP ${errInfo.status || 500}）${detail}。请确认 Mira 服务状态或稍后重试。`
  );
}

/**
 * Render a localized inline error panel with Retry and (when auth error or requested) Settings actions.
 *
 * Variants:
 * - `banner`: Prominent rose-tinted card (used on Overview top banner, matches Stitch design)
 * - `panel`: Centered inline error panel (used inside empty table rows, media stages, voice roster)
 * - `notice`: Compact non-destructive inline notice (used when cached data exists or inline voice bar)
 * - `chart`: Centered chart-card unavailable placeholder with warning icon & Retry link
 */
export function renderInlineErrorHtml(err, options = {}) {
  const errInfo = classifyApiError(err);
  const {
    resource = "",
    variant = "panel",
    title = "",
    titleKey = "",
    titleFallback = "",
    descKey = "",
    descFallback = "",
    retryLabelKey = "",
    retryLabelFallback = "",
    showSettings = false,
    cached = false,
  } = options;

  const isAuth = errInfo.kind === "auth";
  const includeSettings = isAuth || Boolean(showSettings);
  const retryText = retryLabelKey
    ? t(retryLabelKey, retryLabelFallback || "重试")
    : variant === "banner"
    ? t("action.retry_load", "重试加载")
    : t("action.retry", "重试");
  const settingsText = isAuth
    ? t("action.update_token", "配置 Token")
    : t("action.check_settings", "检查设置");

  const retryAttr = resource ? ` data-retry-resource="${escapeAttr(resource)}"` : "";

  if (variant === "chart") {
    const msg = isAuth
      ? t("error.charts_auth", "需要有效 API Token 才能加载图表")
      : t("error.charts_unavailable", "暂时无法获取图表数据");
    const settingsLink = includeSettings
      ? `<button type="button" class="link-btn chart-error-link" data-open-settings="1">${escapeHtml(settingsText)}</button>`
      : "";
    return `<div class="chart-error-state" role="alert">
      <svg class="chart-error-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M12 9v3.5m0 3.5h.01M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
      </svg>
      <p class="chart-error-msg">${escapeHtml(msg)}</p>
      <div class="chart-error-actions">
        <button type="button" class="link-btn chart-error-retry"${retryAttr}>${escapeHtml(retryText)}</button>
        ${settingsLink}
      </div>
    </div>`;
  }

  const resolvedTitle = defaultTitleFor(errInfo, titleKey, title || titleFallback);
  const desc = defaultDescFor(errInfo, { descKey, descFallback, cached });

  if (variant === "banner") {
    const settingsBtn = includeSettings
      ? `<button type="button" class="btn-soft inline-error-settings-btn" data-open-settings="1">${escapeHtml(settingsText)}</button>`
      : "";
    return `<div class="inline-error-copy">
      <div class="inline-error-title">${escapeHtml(resolvedTitle)}</div>
      <div class="inline-error-desc">${escapeHtml(desc)}</div>
    </div>
    <div class="inline-error-actions">
      <button type="button" class="btn-cta"${retryAttr}>${escapeHtml(retryText)}</button>
      ${settingsBtn}
    </div>`;
  }

  if (variant === "notice") {
    const settingsBtn = includeSettings
      ? `<button type="button" class="btn-soft inline-error-btn-sm" data-open-settings="1">${escapeHtml(settingsText)}</button>`
      : "";
    return `<div class="inline-error-notice${isAuth ? " is-auth" : ""}">
      <div class="inline-error-copy">
        <div class="inline-error-notice-title">${escapeHtml(resolvedTitle)}</div>
        <div class="inline-error-desc">${escapeHtml(desc)}</div>
      </div>
      <div class="inline-error-actions">
        <button type="button" class="btn-cta inline-error-btn-sm"${retryAttr}>${escapeHtml(retryText)}</button>
        ${settingsBtn}
      </div>
    </div>`;
  }

  // Default: centered panel (for empty table rows, media stages, voice roster)
  const settingsBtn = includeSettings
    ? `<button type="button" class="btn-soft" data-open-settings="1">${escapeHtml(settingsText)}</button>`
    : "";
  return `<div class="inline-error-panel${isAuth ? " is-auth" : ""}" role="alert">
    <svg class="inline-error-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M12 9v3.5m0 3.5h.01M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
    </svg>
    <div class="inline-error-title">${escapeHtml(resolvedTitle)}</div>
    <div class="inline-error-desc">${escapeHtml(desc)}</div>
    <div class="inline-error-actions">
      <button type="button" class="btn-cta"${retryAttr}>${escapeHtml(retryText)}</button>
      ${settingsBtn}
    </div>
  </div>`;
}

const renderedNotices = new WeakMap();

export function renderLoadNotice(container, error, options = {}) {
  if (!container) return;
  const html = error
    ? renderInlineErrorHtml(error, { ...options, variant: options.variant || "notice" })
    : "";
  if (renderedNotices.get(container) !== html) {
    container.innerHTML = html;
    renderedNotices.set(container, html);
  }
  container.classList.toggle("hidden", !error);
}
