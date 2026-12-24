import { escapeHtml, escapeAttr } from "./state.js";
import { t } from "./i18n.js";

const renderedNotices = new WeakMap();

function renderInlineErrorHtml(error, { resource, title, cached = false }) {
  const status = error?.status;
  const needsToken = status === 401;
  const heading = needsToken ? t("error.auth_title", "认证失败") : title;
  const hint = typeof error?.data?.error?.hint === "string" ? error.data.error.hint.trim() : "";
  const detail = status
    ? t("error.server_desc", { status }, `网关返回 HTTP ${status}。`)
    : t("error.network_desc", "请确认 Mira 网关已启动，并检查连接。");
  const explanation = hint || (needsToken
    ? t("error.auth_desc", "请在设置中检查 API Token。")
    : error?.code === "ledger_unavailable"
    ? ""
    : detail);
  const previous = cached ? t("error.cached_desc", "当前显示上次加载的数据。") : "";
  const settings = needsToken
    ? `<button type="button" class="btn-soft" data-open-settings>${escapeHtml(t("action.update_token", "配置 Token"))}</button>`
    : "";
  return `<div class="inline-error-notice">
    <div class="inline-error-copy">
      <strong>${escapeHtml(heading)}</strong>
      <span>${escapeHtml([explanation, previous].filter(Boolean).join(" "))}</span>
    </div>
    <div class="inline-error-actions">
      <button type="button" class="btn-soft" data-retry-resource="${escapeAttr(resource)}">${escapeHtml(t("action.retry", "重试"))}</button>
      ${settings}
    </div>
  </div>`;
}

export function renderLoadNotice(container, error, options) {
  if (!container) return;
  const html = error ? renderInlineErrorHtml(error, options) : "";
  if (renderedNotices.get(container) !== html) {
    container.innerHTML = html;
    renderedNotices.set(container, html);
  }
  container.classList.toggle("hidden", !error);
}
