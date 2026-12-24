import { $, escapeHtml, hooks } from "./state.js";
import { t } from "./i18n.js";

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled]):not([type='hidden'])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  "summary",
  "[tabindex]:not([tabindex='-1'])",
].join(",");

const modalStack = [];
const closeCallbacks = new Map();
const pendingSoftDeletes = new Map();
const activeToasts = new Map();
const MAX_VISIBLE_TOASTS = 4;

let confirmResolve = null;

function getFocusable(container) {
  return Array.from(container.querySelectorAll(FOCUSABLE_SELECTOR)).filter(
    (el) => el.offsetParent !== null && !el.closest(".hidden")
  );
}

export function isModalOpen(id) {
  const el = $(id);
  return Boolean(el && !el.classList.contains("hidden"));
}

export function openModal(id, { focusEl = null, onClose = null } = {}) {
  const backdrop = $(id);
  if (!backdrop) return;
  const prevFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;

  // Remove if already on stack, then push to top
  const idx = modalStack.findIndex((m) => m.id === id);
  if (idx >= 0) modalStack.splice(idx, 1);
  modalStack.push({ id, prevFocus });
  if (typeof onClose === "function") closeCallbacks.set(id, onClose);
  else closeCallbacks.delete(id);

  backdrop.classList.remove("hidden");

  requestAnimationFrame(() => {
    const target = focusEl || getFocusable(backdrop)[0];
    if (target && typeof target.focus === "function") target.focus();
  });
}

export function closeModal(id) {
  const backdrop = $(id);
  if (!backdrop || backdrop.classList.contains("hidden")) return;
  backdrop.classList.add("hidden");

  const cb = closeCallbacks.get(id);
  closeCallbacks.delete(id);
  if (typeof cb === "function") {
    try {
      cb();
    } catch {
      // noop
    }
  }

  const idx = modalStack.findIndex((m) => m.id === id);
  let prevFocus = null;
  if (idx >= 0) {
    prevFocus = modalStack[idx].prevFocus;
    modalStack.splice(idx, 1);
  }
  if (modalStack.length === 0 && prevFocus && prevFocus.isConnected) {
    try {
      prevFocus.focus();
    } catch {
      // noop
    }
  }
}

export function closeTopModal() {
  if (modalStack.length > 0) {
    const top = modalStack[modalStack.length - 1];
    closeModal(top.id);
    return true;
  }
  // Fallback for any open modal backdrop
  const openBackdrops = Array.from(document.querySelectorAll(".modal-backdrop:not(.hidden)"));
  if (openBackdrops.length > 0) {
    closeModal(openBackdrops[openBackdrops.length - 1].id);
    return true;
  }
  return false;
}

export function closeAllModals() {
  while (modalStack.length > 0) {
    closeModal(modalStack[modalStack.length - 1].id);
  }
  document.querySelectorAll(".modal-backdrop:not(.hidden)").forEach((el) => {
    if (el.id) closeModal(el.id);
    else el.classList.add("hidden");
  });
}

/**
 * Non-blocking Toast notification with deduplication, optional hint line, and Undo/Retry actions.
 */
export function showToast({
  message,
  hint = null,
  type = "info",
  undoLabel = null,
  onUndo = null,
  retryLabel = null,
  onRetry = null,
  durationMs = null,
} = {}) {
  const stack = $("toast-stack");
  const text = String(message ?? "").trim();
  const hintText = String(hint ?? "").trim();
  if (!stack || !text) return null;

  const hasInteractiveAction = typeof onUndo === "function" || typeof onRetry === "function";
  const defaultDuration = hintText || hasInteractiveAction ? 5200 : 3600;
  const ttl = Math.max(1500, durationMs ?? defaultDuration);
  const dedupKey = hasInteractiveAction ? null : `${type}:${text}:${hintText}`;

  if (dedupKey && activeToasts.has(dedupKey)) {
    const existing = activeToasts.get(dedupKey);
    if (existing && existing.el.isConnected) {
      clearTimeout(existing.timer);
      existing.timer = setTimeout(existing.dismiss, ttl);
      existing.el.classList.remove("is-refreshed");
      void existing.el.offsetWidth;
      existing.el.classList.add("is-refreshed");
      return { dismiss: existing.dismiss };
    }
    activeToasts.delete(dedupKey);
  }

  // Cap stack height by evicting oldest non-undo toast if crowded
  while (stack.children.length >= MAX_VISIBLE_TOASTS) {
    const candidate = Array.from(stack.children).find((node) => !node.classList.contains("is-undo"));
    if (!candidate) break;
    candidate.remove();
  }

  const el = document.createElement("div");
  el.className = `toast-item${type === "error" ? " is-error" : type === "ok" ? " is-ok" : type === "undo" ? " is-undo" : ""}${hintText ? " has-hint" : ""}`;
  el.setAttribute("role", type === "error" ? "alert" : "status");

  const body = document.createElement("div");
  body.className = "toast-body";

  const msgSpan = document.createElement("span");
  msgSpan.className = "toast-message";
  msgSpan.textContent = text;
  body.appendChild(msgSpan);

  if (hintText) {
    const hintSpan = document.createElement("span");
    hintSpan.className = "toast-hint";
    hintSpan.textContent = hintText;
    body.appendChild(hintSpan);
  }

  el.appendChild(body);

  let dismissed = false;
  const entry = { el, timer: null, dismiss: null };
  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    clearTimeout(entry.timer);
    if (dedupKey && activeToasts.get(dedupKey) === entry) {
      activeToasts.delete(dedupKey);
    }
    el.remove();
  };
  entry.dismiss = dismiss;

  if (typeof onRetry === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "toast-retry-btn";
    btn.textContent = retryLabel || t("chat.retry", "重试");
    btn.addEventListener("click", () => {
      dismiss();
      onRetry();
    });
    el.appendChild(btn);
  }

  if (typeof onUndo === "function") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "toast-undo-btn";
    btn.textContent = undoLabel || t("action.undo", "撤销");
    btn.addEventListener("click", () => {
      dismiss();
      onUndo();
    });
    el.appendChild(btn);
  }

  stack.appendChild(el);
  entry.timer = setTimeout(dismiss, ttl);
  if (dedupKey) activeToasts.set(dedupKey, entry);
  return { dismiss };
}

/**
 * 5-second non-blocking soft-delete queue with Undo.
 */
export function scheduleSoftDelete({ key, message, commit, rollback, durationMs = 5000 }) {
  if (pendingSoftDeletes.has(key)) return;

  let undone = false;
  const timer = setTimeout(async () => {
    pendingSoftDeletes.delete(key);
    if (undone) return;
    try {
      await commit();
    } catch (err) {
      if (typeof rollback === "function") rollback();
      showToast({
        message: err?.message || t("toast.delete_failed", "删除失败"),
        type: "error",
        durationMs: 4200,
      });
    }
  }, durationMs);

  pendingSoftDeletes.set(key, { timer, rollback });

  showToast({
    message,
    type: "undo",
    undoLabel: t("action.undo", "撤销"),
    durationMs,
    onUndo: () => {
      undone = true;
      clearTimeout(timer);
      pendingSoftDeletes.delete(key);
      if (typeof rollback === "function") rollback();
      showToast({ message: t("toast.restored", "已恢复"), type: "ok", durationMs: 2000 });
    },
  });
}

/**
 * Non-blocking accessible confirmation dialog replacing native browser dialogs.
 */
export function confirmDialog(message, { title = null, confirmLabel = null } = {}) {
  return new Promise((resolve) => {
    confirmResolve = resolve;
    const titleEl = $("confirm-title");
    const msgEl = $("confirm-message");
    const okBtn = $("btn-confirm-ok");
    if (titleEl) titleEl.textContent = title || t("confirm.title", "确认操作");
    if (msgEl) msgEl.textContent = message;
    if (okBtn) okBtn.textContent = confirmLabel || t("action.confirm", "确认");

    openModal("confirm-modal", {
      focusEl: $("btn-confirm-cancel"),
      onClose: () => {
        if (confirmResolve) {
          const r = confirmResolve;
          confirmResolve = null;
          r(false);
        }
      },
    });
  });
}

export function initModalManager() {
  $("btn-confirm-cancel")?.addEventListener("click", () => {
    const r = confirmResolve;
    confirmResolve = null;
    closeModal("confirm-modal");
    if (r) r(false);
  });
  $("btn-confirm-ok")?.addEventListener("click", () => {
    const r = confirmResolve;
    confirmResolve = null;
    closeModal("confirm-modal");
    if (r) r(true);
  });
  $("confirm-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "confirm-modal") closeModal("confirm-modal");
  });

  // Outside-click closes settings popover
  document.addEventListener("click", (e) => {
    const pop = $("settings-popover");
    const btn = $("btn-settings");
    if (!pop || pop.classList.contains("hidden")) return;
    if (pop.contains(e.target) || btn?.contains(e.target) || e.target.closest("[data-open-settings]")) return;
    pop.classList.add("hidden");
    btn?.setAttribute("aria-expanded", "false");
  });

  // Focus trap (Tab / Shift+Tab cycling) & Escape handling
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      const pop = $("settings-popover");
      if (pop && !pop.classList.contains("hidden")) {
        pop.classList.add("hidden");
        $("btn-settings")?.setAttribute("aria-expanded", "false");
        $("btn-settings")?.focus();
        return;
      }
      if (modalStack.length > 0) {
        e.preventDefault();
        closeTopModal();
        return;
      }
      hooks.closeMobileNav?.();
      return;
    }
    if (e.key === "Tab" && modalStack.length > 0) {
      const top = modalStack[modalStack.length - 1];
      const container = $(top.id);
      if (!container) return;
      const focusables = getFocusable(container);
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });
}

export function safeHtmlLabel(text) {
  return escapeHtml(text);
}
