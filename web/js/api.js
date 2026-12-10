import { $ } from "./state.js";

export function authHeaders(extra = {}) {
  const h = { ...extra };
  const inputVal = $("api-key-input")?.value.trim();
  const k = inputVal || localStorage.getItem("mira.apiKey") || "";
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

export async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    credentials: "same-origin",
    ...opts,
    headers: authHeaders(opts.headers || {}),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data?.error?.message || `HTTP ${resp.status}`);
  return data;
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

/**
 * Unified job SSE watcher with safe JSON parsing, reconnect/error fallback,
 * and guaranteed single-fire `onFinish` so action buttons never get stuck disabled.
 */
export function watchJobEvents(jobId, handlers = {}) {
  const { onLog, onStatus, onTelemetry, onFinish } = handlers;
  let closed = false;
  let finished = false;
  let reconnectErrors = 0;
  let pollErrors = 0;
  let pollActive = false;
  let pollTimer = null;

  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);

  const finalize = (payload) => {
    if (finished) return;
    finished = true;
    closed = true;
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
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

  const pollFallback = async () => {
    pollTimer = null;
    if (closed || finished || pollActive) return;
    pollActive = true;
    try {
      const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      pollErrors = 0;
      const job = data?.job || data;
      const st = String(job?.status || "").toLowerCase();
      if (["succeeded", "failed", "cancelled"].includes(st)) {
        finalize({
          kind: st === "succeeded" ? "done" : "error",
          data: { status: st },
          message: job?.error_message || job?.message || st,
        });
        return;
      }
      if (!closed && !finished) {
        pollTimer = setTimeout(pollFallback, 2500);
      }
    } catch {
      pollErrors += 1;
      if (pollErrors >= 4) {
        finalize({
          kind: "error",
          data: { status: "failed" },
          message: "SSE connection lost",
        });
      } else if (!closed && !finished) {
        pollTimer = setTimeout(pollFallback, 3000);
      }
    } finally {
      pollActive = false;
    }
  };

  es.addEventListener("log", (ev) => {
    reconnectErrors = 0;
    pollErrors = 0;
    const d = safeParseJson(ev.data);
    if (d && typeof onLog === "function") onLog(d);
  });

  es.addEventListener("status", (ev) => {
    reconnectErrors = 0;
    pollErrors = 0;
    const d = safeParseJson(ev.data);
    if (d && typeof onStatus === "function") onStatus(d);
  });

  es.addEventListener("telemetry", (ev) => {
    reconnectErrors = 0;
    pollErrors = 0;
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
    if (es.readyState === EventSource.CLOSED || reconnectErrors >= 2) {
      if (!pollTimer && !pollActive) pollTimer = setTimeout(pollFallback, 1200);
    }
  });

  return {
    close() {
      closed = true;
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      try {
        es.close();
      } catch {
        // noop
      }
    },
  };
}
