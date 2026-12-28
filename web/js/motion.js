/**
 * Mira Web Studio Motion Core — "Calibrated Bus / Rail" Motif
 *
 * Zero-dependency native ES module compliant with strict self-only CSP.
 * Primary feel: Precision (k=300, c=34, mass=1; enter easeOut 0.24–0.38s, leave easeIn 0.7x).
 * Five standard actions: appear, idle, busy, change, complete (or red rewind on error/cancel).
 * Hard invariant: zero requestAnimationFrame callbacks while idle, offscreen, or tab-hidden.
 */

export const MOTION_TOKENS = Object.freeze({
  spring: Object.freeze({
    k: 300,
    c: 34,
    mass: 1,
    eps: 0.001,
    vEps: 0.002,
  }),
  duration: Object.freeze({
    fast: 180,
    enter: 260,
    leave: 182,
    settle: 280,
    collapse: 350,
    hold: 800,
  }),
  staggerMs: 20,
  maxDtSec: 0.034,
});

const activeClocks = new Set();
const transitionCleanups = new WeakMap();
const numberStates = new WeakMap();

let reducedMotionQuery = null;
let liveRegionEl = null;

function getReducedMotionQuery() {
  if (reducedMotionQuery !== null) return reducedMotionQuery;
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  }
  return reducedMotionQuery;
}

export function prefersReducedMotion() {
  return Boolean(getReducedMotionQuery()?.matches);
}

export function getActiveClockCount() {
  return activeClocks.size;
}

// Expose read-only diagnostic helper for automated 0-rAF verification
if (typeof window !== "undefined") {
  window.__miraMotion = Object.freeze({
    getActiveClockCount,
    prefersReducedMotion,
    tokens: MOTION_TOKENS,
  });
}

/**
 * Announce polite accessibility feedback via a single shared aria-live region.
 */
export function announceMotion(message) {
  const text = String(message ?? "").trim();
  if (!text || typeof document === "undefined" || !document.body) return;
  if (!liveRegionEl || !liveRegionEl.isConnected) {
    liveRegionEl = document.getElementById("mira-motion-live");
    if (!liveRegionEl) {
      liveRegionEl = document.createElement("div");
      liveRegionEl.id = "mira-motion-live";
      liveRegionEl.className = "sr-only";
      liveRegionEl.setAttribute("role", "status");
      liveRegionEl.setAttribute("aria-live", "polite");
      liveRegionEl.setAttribute("aria-atomic", "true");
      document.body.appendChild(liveRegionEl);
    }
  }
  liveRegionEl.textContent = "";
  queueMicrotask(() => {
    if (liveRegionEl && liveRegionEl.isConnected) {
      liveRegionEl.textContent = text;
    }
  });
}

/**
 * Interruptible critically-calibrated spring integrator (k=300, c=34, mass=1).
 * Changing goal at any time seamlessly continues from current position & velocity.
 * Clamps dt <= 0.034s and uses 2-substep semi-implicit Euler to prevent overshoot spikes.
 */
export function spring({
  x = 0,
  goal = x,
  v = 0,
  k = MOTION_TOKENS.spring.k,
  c = MOTION_TOKENS.spring.c,
  mass = MOTION_TOKENS.spring.mass,
  eps = MOTION_TOKENS.spring.eps,
  vEps = MOTION_TOKENS.spring.vEps,
} = {}) {
  let pos = Number.isFinite(x) ? x : 0;
  let target = Number.isFinite(goal) ? goal : pos;
  let vel = Number.isFinite(v) ? v : 0;
  const m = mass > 0 ? mass : 1;

  function isSettled() {
    return Math.abs(pos - target) <= eps && Math.abs(vel) <= vEps;
  }

  return {
    get value() {
      return pos;
    },
    get velocity() {
      return vel;
    },
    get target() {
      return target;
    },
    get settled() {
      return isSettled();
    },
    setGoal(nextGoal) {
      if (Number.isFinite(nextGoal)) target = nextGoal;
      return target;
    },
    snap(value) {
      const n = Number.isFinite(value) ? value : target;
      pos = n;
      target = n;
      vel = 0;
      return pos;
    },
    step(dtSec) {
      const clamped = Math.min(Math.max(Number(dtSec) || 0, 0), MOTION_TOKENS.maxDtSec);
      if (clamped <= 0) {
        if (isSettled()) {
          pos = target;
          vel = 0;
        }
        return { x: pos, v: vel, settled: isSettled() };
      }
      const substeps = 2;
      const h = clamped / substeps;
      for (let i = 0; i < substeps; i++) {
        const force = -k * (pos - target) - c * vel;
        vel += (force / m) * h;
        pos += vel * h;
      }
      if (isSettled()) {
        pos = target;
        vel = 0;
        return { x: pos, v: 0, settled: true };
      }
      return { x: pos, v: vel, settled: false };
    },
  };
}

/**
 * Visibility- and viewport-aware rAF clock.
 * - Stops immediately when `frame(dt, ctx)` returns false
 * - Pauses when `el` scrolls offscreen (IntersectionObserver) or `document.hidden === true`
 * - Snaps straight to terminal state with 0 rAF under `prefers-reduced-motion: reduce`
 */
export function clock(el, frame) {
  let rafId = 0;
  let active = false;
  let destroyed = false;
  let visible = true;
  let lastTs = 0;
  let io = null;

  const token = { el };

  const cancelFrame = () => {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    lastTs = 0;
    activeClocks.delete(token);
  };

  const canTick = () => {
    if (!active || destroyed || !visible) return false;
    if (typeof document !== "undefined" && document.hidden) return false;
    if (el instanceof Element && !el.isConnected) return false;
    return true;
  };

  const schedule = () => {
    if (rafId || !canTick()) return;
    activeClocks.add(token);
    rafId = requestAnimationFrame(tick);
  };

  const tick = (ts) => {
    rafId = 0;
    if (!canTick()) {
      activeClocks.delete(token);
      return;
    }
    const dt = lastTs > 0 ? Math.min(Math.max((ts - lastTs) / 1000, 0), MOTION_TOKENS.maxDtSec) : 1 / 60;
    lastTs = ts;
    let keepGoing = false;
    try {
      keepGoing = frame(dt, { reduced: false, now: ts }) !== false;
    } catch {
      keepGoing = false;
    }
    if (keepGoing && canTick()) {
      rafId = requestAnimationFrame(tick);
    } else {
      active = false;
      activeClocks.delete(token);
      lastTs = 0;
    }
  };

  const onVisibility = () => {
    if (destroyed) return;
    if (document.hidden) {
      cancelFrame();
    } else if (active) {
      schedule();
    }
  };

  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibility);
  }

  if (el instanceof Element && typeof IntersectionObserver !== "undefined") {
    io = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        visible = Boolean(entry?.isIntersecting);
        if (!visible) {
          cancelFrame();
        } else if (active) {
          schedule();
        }
      },
      { threshold: 0 }
    );
    io.observe(el);
  }

  return {
    start() {
      if (destroyed) return;
      if (el instanceof Element && el.isConnected) {
        const rect = el.getBoundingClientRect();
        if (rect.width > 0 || rect.height > 0) visible = true;
      }
      if (prefersReducedMotion()) {
        active = false;
        cancelFrame();
        try {
          frame(MOTION_TOKENS.maxDtSec, { reduced: true, now: performance.now() });
        } catch {
          // noop
        }
        return;
      }
      active = true;
      schedule();
    },
    stop() {
      active = false;
      cancelFrame();
    },
    isRunning() {
      return active && rafId !== 0;
    },
    destroy() {
      destroyed = true;
      active = false;
      cancelFrame();
      if (io) {
        io.disconnect();
        io = null;
      }
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibility);
      }
    },
  };
}

/**
 * Safe enter transition compatible with `.hidden { display: none !important; }`
 * and `prefers-reduced-motion: reduce` (0.01ms CSS rule).
 */
export function transitionEnter(
  el,
  { className = "motion-enter", activeClass = "motion-enter-active", durationMs = MOTION_TOKENS.duration.enter } = {}
) {
  if (!(el instanceof HTMLElement)) return;
  const prev = transitionCleanups.get(el);
  if (prev) prev();

  el.classList.remove("hidden", "motion-leave", "motion-leave-active");
  if (prefersReducedMotion()) {
    el.classList.remove(className, activeClass);
    return;
  }

  el.classList.add(className);
  void el.offsetWidth;
  el.classList.add(activeClass);

  let done = false;
  let timer = 0;
  const finish = () => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    el.removeEventListener("transitionend", onEnd);
    el.classList.remove(className, activeClass);
    if (transitionCleanups.get(el) === finish) transitionCleanups.delete(el);
  };
  const onEnd = (ev) => {
    if (ev.target === el) finish();
  };
  el.addEventListener("transitionend", onEnd);
  timer = window.setTimeout(finish, Math.max(60, durationMs + 70));
  transitionCleanups.set(el, finish);
}

/**
 * Safe leave transition that adds `.hidden` synchronously under reduced motion
 * and always falls back to a bounded timeout so modals/panels never jam.
 */
export function transitionLeave(
  el,
  {
    className = "motion-leave",
    activeClass = "motion-leave-active",
    durationMs = MOTION_TOKENS.duration.leave,
    onDone = null,
  } = {}
) {
  if (!(el instanceof HTMLElement)) {
    onDone?.();
    return;
  }
  const prev = transitionCleanups.get(el);
  if (prev) prev();

  el.classList.remove("motion-enter", "motion-enter-active");
  if (el.classList.contains("hidden") || prefersReducedMotion()) {
    el.classList.remove(className, activeClass);
    el.classList.add("hidden");
    onDone?.();
    return;
  }

  el.classList.add(className);
  void el.offsetWidth;
  el.classList.add(activeClass);

  let done = false;
  let timer = 0;
  const finish = (cancelled = false) => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    el.removeEventListener("transitionend", onEnd);
    el.classList.remove(className, activeClass);
    if (transitionCleanups.get(el) === cancel) transitionCleanups.delete(el);
    if (!cancelled) {
      el.classList.add("hidden");
      onDone?.();
    }
  };
  const cancel = () => finish(true);
  const onEnd = (ev) => {
    if (ev.target === el) finish(false);
  };
  el.addEventListener("transitionend", onEnd);
  timer = window.setTimeout(() => finish(false), Math.max(60, durationMs + 70));
  transitionCleanups.set(el, cancel);
}

/**
 * Tabular-nums short value transition that suppresses rolling on high-frequency (<3.5s) telemetry updates.
 */
export function animateNumber(
  el,
  nextValue,
  { format = (n) => String(Math.round(n)), durationMs = 200, minIntervalMs = 3500 } = {}
) {
  if (!(el instanceof HTMLElement)) return;
  const target = Number(nextValue);
  if (!Number.isFinite(target)) {
    el.textContent = format(nextValue);
    return;
  }
  el.style.fontVariantNumeric = "tabular-nums";

  const now = performance.now();
  let st = numberStates.get(el);
  if (!st) {
    st = { current: target, lastSetAt: now, clk: null };
    numberStates.set(el, st);
    el.textContent = format(target);
    return;
  }

  const rapid = now - st.lastSetAt < minIntervalMs;
  st.lastSetAt = now;
  if (st.clk) {
    st.clk.stop();
    st.clk.destroy();
    st.clk = null;
  }

  if (rapid || prefersReducedMotion() || Math.abs(target - st.current) < 1e-6) {
    st.current = target;
    el.textContent = format(target);
    return;
  }

  const from = st.current;
  let elapsed = 0;
  const durSec = Math.max(0.08, durationMs / 1000);
  const clk = clock(el, (dt, ctx) => {
    if (ctx.reduced) {
      st.current = target;
      el.textContent = format(target);
      return false;
    }
    elapsed += dt;
    const t = Math.min(1, elapsed / durSec);
    const eased = 1 - Math.pow(1 - t, 3); // cubic easeOut
    st.current = from + (target - from) * eased;
    el.textContent = format(st.current);
    if (t >= 1) {
      st.current = target;
      el.textContent = format(target);
      st.clk = null;
      return false;
    }
    return true;
  });
  st.clk = clk;
  clk.start();
}

/**
 * Calibrated Bus / Rail controller for asynchronous progress strips (Sample A).
 * Implements the 5 standard motif actions:
 *   appear -> busy (spring-smoothed real progress or restrained scan) -> change -> complete (lock + optional collapse) | fail (red rewind to 0)
 */
export function createRailController(barEl, { monitorEl = null } = {}) {
  const hostEl = monitorEl || barEl?.closest(".job-strip") || barEl?.parentElement || null;
  const meterEl = barEl?.closest(".meter") || barEl?.parentElement || null;
  const sp = spring({ x: 0, goal: 0, eps: 0.08, vEps: 0.15 });
  let mode = "idle"; // idle | busy | paused | done | error
  let phaseTimers = [];
  let onRewindDone = null;

  const ensureCursor = () => {
    if (!(meterEl instanceof HTMLElement)) return null;
    meterEl.classList.add("calibrated-rail");
    let cursor = meterEl.querySelector(".rail-cursor");
    if (!cursor) {
      cursor = document.createElement("span");
      cursor.className = "rail-cursor";
      cursor.setAttribute("aria-hidden", "true");
      meterEl.appendChild(cursor);
    }
    return cursor;
  };

  const clearTimers = () => {
    for (const id of phaseTimers) clearTimeout(id);
    phaseTimers = [];
  };

  const paint = (pct) => {
    const clamped = Math.max(0, Math.min(100, pct));
    if (barEl instanceof HTMLElement) {
      barEl.style.width = `${clamped.toFixed(2)}%`;
    }
    if (meterEl instanceof HTMLElement) {
      meterEl.style.setProperty("--rail-pct", `${clamped.toFixed(2)}%`);
      meterEl.dataset.railState = mode;
    }
    if (hostEl instanceof HTMLElement) {
      hostEl.dataset.railState = mode;
    }
  };

  const clk = clock(hostEl || barEl, (dt, ctx) => {
    if (ctx.reduced) {
      sp.snap(sp.target);
      paint(sp.value);
      if (mode === "error" && onRewindDone) {
        const cb = onRewindDone;
        onRewindDone = null;
        cb();
      }
      return false;
    }
    const { x, settled } = sp.step(dt);
    paint(x);
    if (settled) {
      if (mode === "error" && onRewindDone) {
        const cb = onRewindDone;
        onRewindDone = null;
        cb();
      }
      return false;
    }
    return true;
  });

  const setIndeterminate = (flag) => {
    if (meterEl instanceof HTMLElement) {
      meterEl.dataset.railIndeterminate = flag ? "true" : "false";
    }
  };

  return {
    appear(initialPct = 3) {
      clearTimers();
      onRewindDone = null;
      ensureCursor();
      mode = "busy";
      if (hostEl instanceof HTMLElement) {
        hostEl.style.removeProperty("max-height");
        hostEl.classList.remove("rail-collapsing", "rail-done", "rail-error");
        transitionEnter(hostEl, {
          className: "rail-appear",
          activeClass: "rail-appear-active",
          durationMs: MOTION_TOKENS.duration.enter,
        });
      }
      sp.snap(0);
      paint(0);
      setIndeterminate(true);
      sp.setGoal(Math.max(2, Math.min(100, initialPct)));
      clk.start();
    },

    setProgress(pct) {
      const n = Number(pct);
      if (!Number.isFinite(n)) return;
      if (mode === "done" || mode === "error") return;
      mode = "busy";
      setIndeterminate(false);
      sp.setGoal(Math.max(0, Math.min(100, n)));
      clk.start();
    },

    setPaused(paused) {
      if (mode === "done" || mode === "error") return;
      mode = paused ? "paused" : "busy";
      if (paused) {
        setIndeterminate(false);
        clk.stop();
        paint(sp.value);
      } else {
        paint(sp.value);
      }
    },

    /**
     * Completion choreography (total 0.75s):
     *   0.00–0.28s: glide smoothly to 100% & lock terminal green tick
     *   0.20–0.55s: overlapping 30% collapse (calls onCollapseStart so new card unfolds in place)
     *   0.50–0.75s: settle to 0% rAF idle state & call onSettled
     */
    complete({ collapse = false, onCollapseStart = null, onSettled = null, livePreviewEl = null } = {}) {
      clearTimers();
      onRewindDone = null;
      mode = "done";
      setIndeterminate(false);
      if (hostEl instanceof HTMLElement) {
        hostEl.classList.remove("rail-error");
        hostEl.classList.add("rail-done");
      }

      if (prefersReducedMotion()) {
        clk.stop();
        sp.snap(100);
        paint(100);
        if (livePreviewEl instanceof HTMLElement) {
          livePreviewEl.classList.add("hidden");
        }
        onCollapseStart?.();
        if (collapse && hostEl instanceof HTMLElement) {
          hostEl.classList.remove("rail-collapsing");
          hostEl.classList.add("hidden");
        }
        onSettled?.();
        return;
      }

      sp.setGoal(100);
      clk.start();

      // Overlap 30%: trigger collapse / card arrival at 200ms while terminal tick locks
      phaseTimers.push(
        window.setTimeout(() => {
          if (livePreviewEl instanceof HTMLElement && !livePreviewEl.classList.contains("hidden")) {
            transitionLeave(livePreviewEl, {
              className: "rail-preview-leave",
              activeClass: "rail-preview-leave-active",
              durationMs: 240,
            });
          }
          if (collapse && hostEl instanceof HTMLElement) {
            hostEl.style.maxHeight = `${Math.max(hostEl.scrollHeight, 64)}px`;
            void hostEl.offsetHeight;
            hostEl.classList.add("rail-collapsing");
          }
          onCollapseStart?.();
        }, 200)
      );

      phaseTimers.push(
        window.setTimeout(() => {
          clk.stop();
          sp.snap(100);
          paint(100);
          if (collapse && hostEl instanceof HTMLElement) {
            hostEl.classList.remove("rail-collapsing");
            hostEl.style.removeProperty("max-height");
            hostEl.classList.add("hidden");
          }
          onSettled?.();
        }, 720)
      );
    },

    /**
     * Error / cancellation choreography:
     * Switches rail to --red and rewinds cursor cleanly back to 0 along the same track.
     */
    fail({ cancelled = false, onSettled = null } = {}) {
      clearTimers();
      mode = "error";
      setIndeterminate(false);
      if (hostEl instanceof HTMLElement) {
        hostEl.classList.remove("rail-done", "rail-collapsing");
        hostEl.classList.add("rail-error");
        hostEl.dataset.railCancelled = cancelled ? "true" : "false";
      }
      if (prefersReducedMotion()) {
        clk.stop();
        sp.snap(0);
        paint(0);
        onSettled?.();
        return;
      }
      onRewindDone = () => {
        clk.stop();
        onSettled?.();
      };
      // Ensure visible rewind even if error hit very early near 0%
      if (sp.value < 6) {
        sp.snap(14);
        paint(14);
      }
      sp.setGoal(0);
      clk.start();
    },

    idle() {
      clearTimers();
      onRewindDone = null;
      mode = "idle";
      setIndeterminate(false);
      clk.stop();
      sp.snap(0);
      paint(0);
      if (hostEl instanceof HTMLElement) {
        hostEl.classList.remove("rail-done", "rail-error", "rail-collapsing");
      }
    },

    destroy() {
      clearTimers();
      onRewindDone = null;
      clk.destroy();
    },
  };
}

/**
 * Sample B: High-risk 0.8s linear hold-to-confirm primitive.
 * - Supports mouse, touch (pointer events), and keyboard (Space / Enter hold)
 * - Optional dynamic `isArmed()` gate: when false, falls back to standard instant click
 * - Early release (< durationMs) springs the fill rail precisely back to 0 without firing `onConfirm`
 * - Zero lingering rAF once settled; works cleanly with `prefers-reduced-motion: reduce`
 */
export function attachHoldToConfirm(
  btn,
  {
    durationMs = MOTION_TOKENS.duration.hold,
    tone = "amber", // "amber" | "danger"
    isArmed = () => true,
    getHoldHint = null,
    getCancelMessage = null,
    getConfirmedMessage = null,
    onConfirm,
    onCancel = null,
  } = {}
) {
  if (!(btn instanceof HTMLElement)) {
    return { destroy() {}, sync() {}, reset() {} };
  }

  let holding = false;
  let holdStartTs = 0;
  let progress = 0; // 0..1
  let activePointerId = null;
  let activeKey = null;
  let suppressNextClick = false;
  let reducedTimer = 0;
  let confirmedLockTimer = 0;
  let destroyed = false;

  const sp = spring({ x: 0, goal: 0, k: MOTION_TOKENS.spring.k, c: MOTION_TOKENS.spring.c, eps: 0.006, vEps: 0.015 });

  const ensureRailEl = () => {
    let rail = btn.querySelector(":scope > .hold-rail");
    if (!rail) {
      rail = document.createElement("span");
      rail.className = "hold-rail";
      rail.setAttribute("aria-hidden", "true");
      rail.innerHTML = `<span class="hold-rail-fill"></span><span class="hold-rail-tick"></span>`;
      btn.prepend(rail);
    }
    return rail;
  };

  const paintProgress = (p) => {
    const clamped = Math.max(0, Math.min(1, p));
    progress = clamped;
    btn.style.setProperty("--hold-pct", `${(clamped * 100).toFixed(2)}%`);
    if (clamped > 0.002) {
      btn.setAttribute("data-hold-active", "true");
    } else {
      btn.removeAttribute("data-hold-active");
    }
  };

  const clk = clock(btn, (dt, ctx) => {
    if (holding) {
      const elapsed = performance.now() - holdStartTs;
      const p = Math.min(1, elapsed / durationMs);
      sp.snap(p);
      paintProgress(p);
      if (p >= 1) {
        completeHold();
        return false;
      }
      return true;
    }
    if (ctx.reduced) {
      sp.snap(0);
      paintProgress(0);
      return false;
    }
    const { x, settled } = sp.step(dt);
    paintProgress(x);
    return !settled;
  });

  const sync = () => {
    if (destroyed) return;
    const armed = Boolean(isArmed());
    btn.classList.toggle("hold-confirm-btn", armed);
    btn.dataset.holdTone = tone;
    if (armed) {
      ensureRailEl();
      btn.dataset.holdArmed = "true";
      const hint = typeof getHoldHint === "function" ? getHoldHint() : null;
      if (hint) btn.setAttribute("title", hint);
    } else {
      btn.removeAttribute("data-hold-armed");
      if (holding || progress > 0) reset();
    }
  };

  const clearTimers = () => {
    if (reducedTimer) {
      clearTimeout(reducedTimer);
      reducedTimer = 0;
    }
    if (confirmedLockTimer) {
      clearTimeout(confirmedLockTimer);
      confirmedLockTimer = 0;
    }
  };

  const reset = () => {
    clearTimers();
    holding = false;
    activePointerId = null;
    activeKey = null;
    clk.stop();
    sp.snap(0);
    paintProgress(0);
    btn.classList.remove("is-holding", "is-hold-confirmed");
    btn.removeAttribute("data-hold-state");
  };

  const completeHold = () => {
    clearTimers();
    holding = false;
    activePointerId = null;
    activeKey = null;
    suppressNextClick = true;
    clk.stop();
    sp.snap(1);
    paintProgress(1);
    btn.classList.remove("is-holding");
    btn.classList.add("is-hold-confirmed");
    btn.dataset.holdState = "confirmed";

    const msg = typeof getConfirmedMessage === "function" ? getConfirmedMessage() : null;
    if (msg) announceMotion(msg);

    confirmedLockTimer = window.setTimeout(() => {
      confirmedLockTimer = 0;
      if (destroyed) return;
      btn.classList.remove("is-hold-confirmed");
      btn.removeAttribute("data-hold-state");
      sp.snap(0);
      paintProgress(0);
    }, 380);

    try {
      onConfirm?.();
    } catch {
      // let caller handle errors
    }
  };

  const cancelHold = (announce = true) => {
    if (!holding) return;
    clearTimers();
    const hadProgress = progress;
    holding = false;
    activePointerId = null;
    activeKey = null;
    btn.classList.remove("is-holding");
    btn.dataset.holdState = "rebound";

    if (prefersReducedMotion()) {
      clk.stop();
      sp.snap(0);
      paintProgress(0);
      btn.removeAttribute("data-hold-state");
    } else {
      // Even a quick tap gives a tiny 6% calibrated impulse that springs cleanly back to 0
      const startFrom = Math.max(hadProgress, 0.06);
      sp.snap(startFrom);
      paintProgress(startFrom);
      sp.setGoal(0);
      clk.start();
    }

    if (announce) {
      const cancelMsg = typeof getCancelMessage === "function" ? getCancelMessage() : null;
      if (cancelMsg) announceMotion(cancelMsg);
      onCancel?.({ progress: hadProgress });
    }
  };

  const startHold = () => {
    if (destroyed || holding || btn.disabled || btn.getAttribute("aria-disabled") === "true") return false;
    if (!isArmed()) return false;
    clearTimers();
    ensureRailEl();
    holding = true;
    holdStartTs = performance.now();
    btn.classList.remove("is-hold-confirmed");
    btn.classList.add("is-holding");
    btn.dataset.holdState = "charging";

    if (prefersReducedMotion()) {
      paintProgress(0.2);
      reducedTimer = window.setTimeout(() => {
        reducedTimer = 0;
        if (holding) completeHold();
      }, durationMs);
    } else {
      clk.start();
    }
    return true;
  };

  const onPointerDown = (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (!isArmed()) return;
    if (btn.disabled) return;
    suppressNextClick = true;
    activePointerId = e.pointerId;
    try {
      btn.setPointerCapture?.(e.pointerId);
    } catch {
      // synthetic events may not have an active pointer
    }
    startHold();
  };

  const onPointerUpOrCancel = (e) => {
    if (activePointerId !== null && e.pointerId !== activePointerId) return;
    if (holding) {
      suppressNextClick = true;
      cancelHold(true);
    }
    activePointerId = null;
  };

  const onPointerLeave = (e) => {
    if (e.pointerType === "mouse" && holding && !btn.hasPointerCapture?.(e.pointerId)) {
      cancelHold(true);
    }
  };

  const onKeyDown = (e) => {
    if (e.key !== " " && e.key !== "Enter") return;
    if (!isArmed()) return;
    if (btn.disabled) return;
    e.preventDefault();
    if (e.repeat || holding) return;
    activeKey = e.key;
    suppressNextClick = true;
    startHold();
  };

  const onKeyUp = (e) => {
    if (activeKey && e.key === activeKey) {
      e.preventDefault();
      activeKey = null;
      if (holding) cancelHold(true);
    }
  };

  const onBlur = () => {
    if (holding) cancelHold(false);
  };

  const onClick = (e) => {
    if (!isArmed()) {
      suppressNextClick = false;
      if (!btn.disabled) onConfirm?.();
      return;
    }
    e.preventDefault();
    e.stopImmediatePropagation();
    if (suppressNextClick) {
      suppressNextClick = false;
      return;
    }
    // Programmatic or click-only attempt when armed: give brief rebound feedback without confirming
    if (!holding && !btn.disabled) {
      ensureRailEl();
      if (!prefersReducedMotion()) {
        sp.snap(0.1);
        paintProgress(0.1);
        sp.setGoal(0);
        clk.start();
      }
      const cancelMsg = typeof getCancelMessage === "function" ? getCancelMessage() : null;
      if (cancelMsg) announceMotion(cancelMsg);
      onCancel?.({ progress: 0 });
    }
  };

  btn.addEventListener("pointerdown", onPointerDown);
  btn.addEventListener("pointerup", onPointerUpOrCancel);
  btn.addEventListener("pointercancel", onPointerUpOrCancel);
  btn.addEventListener("pointerleave", onPointerLeave);
  btn.addEventListener("keydown", onKeyDown);
  btn.addEventListener("keyup", onKeyUp);
  btn.addEventListener("blur", onBlur);
  btn.addEventListener("click", onClick);

  sync();

  return {
    sync,
    reset,
    startExternalHold: startHold,
    cancelExternalHold: () => cancelHold(true),
    isHolding: () => holding,
    destroy() {
      destroyed = true;
      clearTimers();
      clk.destroy();
      btn.removeEventListener("pointerdown", onPointerDown);
      btn.removeEventListener("pointerup", onPointerUpOrCancel);
      btn.removeEventListener("pointercancel", onPointerUpOrCancel);
      btn.removeEventListener("pointerleave", onPointerLeave);
      btn.removeEventListener("keydown", onKeyDown);
      btn.removeEventListener("keyup", onKeyUp);
      btn.removeEventListener("blur", onBlur);
      btn.removeEventListener("click", onClick);
      btn.classList.remove("hold-confirm-btn", "is-holding", "is-hold-confirmed");
      btn.removeAttribute("data-hold-armed");
      btn.removeAttribute("data-hold-active");
      btn.removeAttribute("data-hold-state");
      btn.style.removeProperty("--hold-pct");
    },
  };
}
