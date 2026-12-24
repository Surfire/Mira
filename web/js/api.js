import { $ } from "./state.js";
import { t } from "./i18n.js";

export function authHeaders(extra = {}) {
  const h = { ...extra };
  const inputVal = $("api-key-input")?.value.trim();
  const k = inputVal || localStorage.getItem("mira.apiKey") || "";
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

function extractInnerError(payload) {
  if (!payload || typeof payload !== "object") return null;
  if (payload.error && typeof payload.error === "object") return payload.error;
  return payload;
}

function cleanOptionalString(value) {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

export function normalizeApiError(
  input,
  { status = null, statusText = "", fallbackMessage = "" } = {}
) {
  let resolvedStatus = status != null && Number.isFinite(Number(status)) ? Number(status) : null;
  let inner = null;
  let plainText = "";
  let explicitRetryable = null;
  let explicitHint = null;
  let explicitCode = null;
  let explicitType = null;

  if (input instanceof Error) {
    if (resolvedStatus == null && Number.isFinite(Number(input.status))) {
      resolvedStatus = Number(input.status);
    }
    if (typeof input.retryable === "boolean") explicitRetryable = input.retryable;
    explicitHint = cleanOptionalString(input.hint);
    explicitCode = cleanOptionalString(input.code);
    explicitType = cleanOptionalString(input.type);

    if (input.apiError && typeof input.apiError === "object") {
      inner = input.apiError;
    } else if (input.data && typeof input.data === "object") {
      inner = extractInnerError(input.data);
    }

    const msgText = String(input.message ?? "").trim();
    if (!inner && msgText) {
      const parsedFromMsg = safeParseJson(msgText);
      if (parsedFromMsg && typeof parsedFromMsg === "object") {
        inner = extractInnerError(parsedFromMsg);
      } else {
        plainText = msgText;
      }
    } else if (msgText) {
      plainText = msgText;
    }
  } else if (typeof input === "string") {
    const trimmed = input.trim();
    if (trimmed) {
      const parsed = safeParseJson(trimmed);
      if (parsed && typeof parsed === "object") {
        inner = extractInnerError(parsed);
        if (!inner?.message && typeof parsed.error === "string") {
          plainText = parsed.error.trim();
        }
      } else {
        plainText = trimmed;
      }
    }
  } else if (input && typeof input === "object") {
    if (resolvedStatus == null && Number.isFinite(Number(input.status))) {
      resolvedStatus = Number(input.status);
    }
    inner = extractInnerError(input);
    if (!inner?.message && typeof input.error === "string") {
      plainText = input.error.trim();
    }
  }

  const message =
    cleanOptionalString(inner?.message) ||
    cleanOptionalString(plainText) ||
    cleanOptionalString(fallbackMessage) ||
    cleanOptionalString(statusText) ||
    (resolvedStatus != null ? `HTTP ${resolvedStatus}` : "Request failed");

  const type = cleanOptionalString(inner?.type) || explicitType;
  const code = cleanOptionalString(inner?.code) || explicitCode;
  const hint = cleanOptionalString(inner?.hint) || explicitHint;
  const retryable =
    typeof inner?.retryable === "boolean"
      ? inner.retryable
      : typeof explicitRetryable === "boolean"
      ? explicitRetryable
      : false;

  return {
    message,
    type,
    code,
    retryable,
    hint,
    status: resolvedStatus,
  };
}

export function formatApiErrorInline(input, opts = {}) {
  const err = normalizeApiError(input, opts);
  return err.hint ? `${err.message} — ${err.hint}` : err.message;
}

export async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    credentials: "same-origin",
    ...opts,
    headers: authHeaders(opts.headers || {}),
  });
  if (!resp.ok) throw await responseError(resp);
  return resp.json().catch(() => ({}));
}

export function apiError(data, status, statusText = "") {
  const normalized = normalizeApiError(data, {
    status,
    statusText,
    fallbackMessage: status ? `HTTP ${status}` : t("status.failed", "失败"),
  });
  const error = new Error(normalized.message);
  error.status = status ?? normalized.status;
  error.data = data && typeof data === "object" ? data : {};
  error.type = normalized.type;
  error.code = normalized.code;
  error.retryable = normalized.retryable;
  error.hint = normalized.hint;
  error.apiError = normalized;
  return error;
}

export async function responseError(resp) {
  const rawText = await resp.text().catch(() => "");
  const parsed = safeParseJson(rawText);
  return apiError(parsed ?? rawText, resp.status, resp.statusText);
}

export function safeUrl(raw, { allowExternal = false } = {}) {
  const s = String(raw ?? "").trim();
  if (!s) return "";
  if (s.startsWith("/") && !s.startsWith("//")) return s;
  if (s.startsWith("blob:") || s.startsWith("data:image/")) return s;
  if (allowExternal) {
    try {
      const u = new URL(s);
      if (u.protocol === "http:" || u.protocol === "https:") return u.href;
    } catch {
      return "";
    }
  }
  return "";
}

export function buildAudioDownloadUrl(baseUrl, fmt = "flac") {
  if (!baseUrl) return "#";
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}format=${encodeURIComponent(fmt)}`;
}

function safeParseJson(raw) {
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function isActiveJobStatus(st) {
  return ["running", "queued", "paused", "cancelling"].includes(String(st || "").toLowerCase());
}

export function isTerminalJobStatus(st) {
  const norm = String(st || "").toLowerCase();
  return norm === "succeeded" || norm === "failed" || norm === "cancelled";
}

export function extractJobErrorMessage(job) {
  if (!job || typeof job !== "object") return "";
  return String(job.error || job.error_message || job.message || "").trim();
}

const QUIET_STREAM_RECONCILE_MS = 10_000;

/**
 * Resilient job SSE watcher:
 * - Immediately reconciles once via `GET /api/jobs/{id}` after opening EventSource
 *   so fast or already-finished jobs never hang.
 * - Runs a periodic quiet-stream safety reconcile every ~10s in case an intermediate
 *   proxy swallows SSE close.
 * - On network disconnect while the job is active, emits an honest localized
 *   "connection lost; checking job status" update and keeps polling instead of
 *   falsely marking a server job failed.
 * - Guarantees `onFinish` fires at most once.
 */
export function watchJobEvents(jobId, handlers = {}) {
  const { onLog, onStatus, onTelemetry, onFinish } = handlers;
  let closed = false;
  let finished = false;
  let reconnectErrors = 0;
  let pollErrors = 0;
  let reconcileInFlight = false;
  let statusVersion = 0;
  let pollTimer = null;
  let initTimer = null;
  let safetyTimer = null;
  let lastEventAt = Date.now();
  let connectionDegraded = false;

  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);

  const clearTimers = () => {
    if (initTimer) {
      clearTimeout(initTimer);
      initTimer = null;
    }
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    if (safetyTimer) {
      clearInterval(safetyTimer);
      safetyTimer = null;
    }
  };

  const finalize = (payload) => {
    if (finished) return;
    finished = true;
    closed = true;
    clearTimers();
    try {
      es.close();
    } catch {
      // noop
    }
    if (typeof onFinish === "function") {
      try {
        onFinish(payload || { kind: "done", data: { status: "succeeded" }, message: "" });
      } catch (err) {
        console.error("watchJobEvents onFinish error", err);
      }
    }
  };

  const emitConnectionLost = () => {
    connectionDegraded = true;
    if (typeof onStatus === "function") {
      onStatus({
        message: t("job.connection_lost", "连接中断，任务状态待确认"),
        data: { connection_lost: true },
      });
    }
  };

  const schedulePoll = (delayMs) => {
    if (closed || finished || pollTimer) return;
    pollTimer = setTimeout(() => {
      pollTimer = null;
      reconcileOnce("poll");
    }, delayMs);
  };

  const reconcileOnce = async (reason = "poll") => {
    if (closed || finished || reconcileInFlight) return;
    reconcileInFlight = true;
    const requestedVersion = statusVersion;
    try {
      const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (closed || finished || requestedVersion !== statusVersion) return;
      pollErrors = 0;
      reconnectErrors = 0;
      lastEventAt = Date.now();

      const job = data?.job || data;
      const st = String(job?.status || "").toLowerCase();
      if (isTerminalJobStatus(st)) {
        finalize({
          kind: st === "succeeded" ? "done" : "error",
          data: {
            status: st,
            cleanup_state: job?.cleanup_state || null,
            delivery_state: job?.delivery_state || null,
            fetch_retryable: Boolean(job?.fetch_retryable),
            artifact_missing: Boolean(job?.artifact_missing),
            progress_pct: job?.progress_pct ?? (st === "succeeded" ? 100 : null),
            job,
          },
          message: extractJobErrorMessage(job) || job?.step_info || st,
        });
        return;
      }

      const wasDegraded = connectionDegraded;
      connectionDegraded = false;
      if (typeof onStatus === "function" && (wasDegraded || job?.step_info || job?.progress_pct != null)) {
        onStatus({
          message: job?.step_info || t("studio.job_running", { id: jobId }, `任务 ${jobId} 运行中...`),
          data: {
            ...job,
            status: st || "running",
            progress_pct: job?.progress_pct ?? undefined,
            reconciled: true,
          },
        });
      }

      if (reason === "poll" && es.readyState === EventSource.CLOSED) {
        schedulePoll(3000);
      }
    } catch (err) {
      if (closed || finished || requestedVersion !== statusVersion) return;
      // Only an authoritative lookup can end tracking without a terminal job state.
      if (err?.status === 404 && err.data?.error?.code === "job_not_found") {
        finalize({
          kind: "error",
          data: { status: "unknown" },
          message: t("job.not_found", "未找到该任务详情"),
        });
        return;
      }
      pollErrors += 1;
      // Never declare a server job failed solely because a browser fetch/SSE failed!
      emitConnectionLost();
      const backoffMs = Math.min(15_000, Math.round(2500 * Math.pow(1.4, Math.min(pollErrors - 1, 5))));
      schedulePoll(backoffMs);
    } finally {
      reconcileInFlight = false;
    }
  };

  es.addEventListener("log", (ev) => {
    reconnectErrors = 0;
    pollErrors = 0;
    connectionDegraded = false;
    lastEventAt = Date.now();
    const d = safeParseJson(ev.data);
    if (d && typeof onLog === "function") onLog(d);
  });

  es.addEventListener("status", (ev) => {
    statusVersion += 1;
    reconnectErrors = 0;
    pollErrors = 0;
    connectionDegraded = false;
    lastEventAt = Date.now();
    const d = safeParseJson(ev.data);
    if (d && typeof onStatus === "function") onStatus(d);
  });

  es.addEventListener("telemetry", (ev) => {
    reconnectErrors = 0;
    pollErrors = 0;
    connectionDegraded = false;
    lastEventAt = Date.now();
    const d = safeParseJson(ev.data);
    if (d && typeof onTelemetry === "function") onTelemetry(d);
  });

  es.addEventListener("done", (ev) => {
    const d = safeParseJson(ev.data) || { kind: "done", data: { status: "succeeded" }, message: "" };
    finalize(d);
  });

  es.addEventListener("error", (ev) => {
    if (ev.data) {
      const d = safeParseJson(ev.data) || { kind: "error", data: { status: "failed" }, message: String(ev.data) };
      finalize(d);
      return;
    }
    reconnectErrors += 1;
    emitConnectionLost();
    if (es.readyState === EventSource.CLOSED || reconnectErrors >= 1) {
      schedulePoll(1200);
    }
  });

  // Immediate post-subscribe reconciliation + 10s quiet-stream safety reconciliation
  initTimer = setTimeout(() => {
    initTimer = null;
    reconcileOnce("initial");
  }, 50);

  safetyTimer = setInterval(() => {
    if (closed || finished || reconcileInFlight) return;
    if (Date.now() - lastEventAt >= QUIET_STREAM_RECONCILE_MS - 500) {
      reconcileOnce("safety");
    }
  }, QUIET_STREAM_RECONCILE_MS);

  return {
    close() {
      closed = true;
      clearTimers();
      try {
        es.close();
      } catch {
        // noop
      }
    },
  };
}
