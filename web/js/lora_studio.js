import { state, $, escapeHtml, escapeAttr } from "./state.js";
import { t } from "./i18n.js";
import { apiJson, safeUrl } from "./api.js";
import { openModal, closeModal, showToast } from "./modal.js";

const MAX_LORA_SLOTS = 3;
const LORA_FETCH_TTL_MS = 30_000;

const loraCache = new Map(); // key `${node}|${model}` -> { ts, data }
const loraInflight = new Map();

const studioLoraState = {
  image: {
    enabled: false,
    panelOpen: false,
    filterMode: "matched", // "matched" | "all"
    query: "",
    slots: [{ name: "", scale: 1.0, manual: false }],
    lastNode: "",
    lastModel: "",
  },
  video: {
    enabled: false,
    panelOpen: false,
    filterMode: "matched",
    query: "",
    slots: [{ name: "", scale: 1.0, manual: false }],
    lastNode: "",
    lastModel: "",
  },
};

const comparePickState = {
  image: null, // job_id waiting for second pick
  video: null,
};

function bi(zh, en) {
  return String(state.locale || "").toLowerCase().startsWith("en") ? en : zh;
}

function prefixFor(modality) {
  return modality === "video" ? "vid" : "img";
}

function currentNodeModel(modality) {
  const p = prefixFor(modality);
  return {
    node: $(`${p}-node`)?.value || "wsl_cuda",
    model: $(`${p}-model`)?.value?.trim() || "",
  };
}

function cacheKey(node, model) {
  return `${node}|${model}`;
}

export async function fetchLorasForStudio(modality, { refresh = false } = {}) {
  const { node, model } = currentNodeModel(modality);
  const key = cacheKey(node, model);
  const cached = loraCache.get(key);
  if (!refresh && cached && Date.now() - cached.ts < LORA_FETCH_TTL_MS) {
    return cached.data;
  }
  if (!refresh && loraInflight.has(key)) {
    return loraInflight.get(key);
  }
  const qs = new URLSearchParams();
  if (node) qs.set("node", node);
  if (model) qs.set("model", model);
  if (refresh) qs.set("refresh", "true");

  const req = apiJson(`/api/loras?${qs.toString()}`)
    .then((data) => {
      loraCache.set(key, { ts: Date.now(), data });
      return data;
    })
    .catch((err) => ({
      node,
      loras_dir: "",
      loras: [],
      supported: false,
      offline: true,
      error: err?.message || "fetch failed",
    }))
    .finally(() => {
      loraInflight.delete(key);
    });
  loraInflight.set(key, req);
  return req;
}

function getCachedCatalog(modality) {
  const { node, model } = currentNodeModel(modality);
  return loraCache.get(cacheKey(node, model))?.data || null;
}

export function getActiveStudioLoras(modality) {
  const st = studioLoraState[modality];
  if (!st || !st.enabled) return [];
  return st.slots
    .map((s) => ({
      name: String(s.name || "").trim(),
      scale: Number.isFinite(Number(s.scale)) ? Math.max(-2, Math.min(2, Number(s.scale))) : 1.0,
    }))
    .filter((s) => s.name.length > 0)
    .slice(0, MAX_LORA_SLOTS);
}

export function applyLorasToPayload(modality, payload) {
  const active = getActiveStudioLoras(modality);
  if (!active.length) return;
  payload.loras = active;
  payload.lora =
    active.length === 1
      ? active[0].name
      : active.map((x) => `${x.name}:${x.scale}`).join(", ");
  payload.lora_scale = active[0].scale;
}

export function setStudioLorasFromGalleryItem(modality, item) {
  const st = studioLoraState[modality];
  if (!st) return;
  const structured = Array.isArray(item?.loras)
    ? item.loras
        .filter((x) => x && typeof x.name === "string" && x.name.trim())
        .slice(0, MAX_LORA_SLOTS)
        .map((x) => ({
          name: x.name.trim(),
          scale: Number.isFinite(Number(x.scale)) ? Number(x.scale) : 1.0,
          manual: false,
        }))
    : [];
  if (structured.length) {
    st.slots = structured;
    st.enabled = true;
  } else if (typeof item?.lora === "string" && item.lora.trim()) {
    const fallbackScale = Number.isFinite(Number(item.lora_scale)) ? Number(item.lora_scale) : 1.0;
    const parts = item.lora
      .split(",")
      .map((tok) => tok.trim())
      .filter(Boolean)
      .slice(0, MAX_LORA_SLOTS)
      .map((tok) => {
        const colon = tok.lastIndexOf(":");
        if (colon > 0) {
          const maybeNum = Number(tok.slice(colon + 1).trim());
          if (Number.isFinite(maybeNum)) {
            return { name: tok.slice(0, colon).trim(), scale: maybeNum, manual: false };
          }
        }
        return { name: tok, scale: fallbackScale, manual: false };
      });
    st.slots = parts.length ? parts : [{ name: "", scale: 1.0, manual: false }];
    st.enabled = parts.length > 0;
  } else {
    st.enabled = false;
  }
  syncLoraUiForModality(modality, true);
}

function shortLoraName(id, catalog) {
  if (!id) return "";
  const hit = catalog?.loras?.find((l) => l.id === id || l.filename === id);
  if (hit?.title) return hit.title.length > 26 ? `${hit.title.slice(0, 24)}…` : hit.title;
  const base = id.split("/").pop().replace(/\.safetensors$/i, "");
  return base.length > 24 ? `${base.slice(0, 22)}…` : base;
}

function findLoraEntry(name, catalog) {
  if (!name || !catalog?.loras?.length) return null;
  const clean = name.trim();
  const low = clean.toLowerCase();
  return (
    catalog.loras.find((l) => l.id === clean) ||
    catalog.loras.find((l) => l.id.toLowerCase() === low || l.filename.toLowerCase() === low) ||
    null
  );
}

function insertTriggerIntoPrompt(modality, trigger) {
  const promptEl = $(`${prefixFor(modality)}-prompt`);
  if (!promptEl || !trigger) return;
  const cur = promptEl.value || "";
  if (cur.toLowerCase().includes(trigger.toLowerCase())) {
    showToast({
      message: bi(`提示词已包含触发词：${trigger}`, `Prompt already contains: ${trigger}`),
      type: "info",
      durationMs: 2000,
    });
    return;
  }
  const sep = cur.trim().length > 0 ? (/[,\uFF0C]\s*$/.test(cur) ? " " : ", ") : "";
  promptEl.value = `${cur.trimEnd()}${sep}${trigger}`;
  promptEl.focus();
  showToast({
    message: bi(`已填入触发词：${trigger}`, `Inserted trigger word: ${trigger}`),
    type: "ok",
    durationMs: 2000,
  });
}

function renderLoraPanel(modality, supportsLora) {
  const p = prefixFor(modality);
  const st = studioLoraState[modality];
  const toggleBtn = $(`btn-${p}-lora-toggle`);
  const panelEl = $(`${p}-lora-panel`);
  const abBtn = $(`btn-${p}-ab`);
  const catalog = getCachedCatalog(modality);

  const activeLoras = supportsLora ? getActiveStudioLoras(modality) : [];

  if (toggleBtn) {
    toggleBtn.disabled = !supportsLora;
    toggleBtn.classList.toggle("is-unsupported", !supportsLora);
    toggleBtn.classList.toggle("is-lora-active", activeLoras.length > 0);
    toggleBtn.setAttribute("aria-expanded", String(st.panelOpen && supportsLora));
    if (!supportsLora) {
      toggleBtn.textContent = t("lora.btn_label", "LoRA");
    } else if (activeLoras.length === 1) {
      const label = shortLoraName(activeLoras[0].name, catalog);
      toggleBtn.textContent = `LoRA · ${label} (${activeLoras[0].scale})`;
    } else if (activeLoras.length > 1) {
      toggleBtn.textContent = bi(`LoRA · ${activeLoras.length} 项叠加`, `LoRA · ${activeLoras.length} stacked`);
    } else {
      toggleBtn.textContent = t("lora.btn_label", "LoRA");
    }
  }

  if (abBtn) {
    abBtn.classList.toggle("hidden", !supportsLora || activeLoras.length === 0);
  }

  if (!panelEl) return;
  if (!supportsLora || !st.panelOpen) {
    panelEl.classList.add("hidden");
    return;
  }
  panelEl.classList.remove("hidden");

  const allItems = Array.isArray(catalog?.loras) ? catalog.loras : [];
  const q = st.query.trim().toLowerCase();
  const matchedCount = allItems.filter((l) => l.matched !== false).length;
  const effectiveFilter = st.filterMode === "matched" && matchedCount > 0 ? "matched" : "all";

  const visibleItems = allItems.filter((l) => {
    if (effectiveFilter === "matched" && l.matched === false) return false;
    if (!q) return true;
    const hay = `${l.id} ${l.title} ${l.scope} ${(l.trigger_words || []).join(" ")}`.toLowerCase();
    return hay.includes(q);
  });

  // Group visible options by scope subfolder
  const byScope = new Map();
  for (const item of visibleItems) {
    const sc = item.scope || "general";
    if (!byScope.has(sc)) byScope.set(sc, []);
    byScope.get(sc).push(item);
  }

  const slotsHtml = st.slots
    .map((slot, idx) => {
      const entry = findLoraEntry(slot.name, catalog);
      const scaleVal = Number.isFinite(Number(slot.scale)) ? Number(slot.scale) : 1.0;

      let selectorHtml;
      if (slot.manual) {
        selectorHtml = `<input type="text" class="lora-manual-input" data-lora-manual-input="${modality}:${idx}" value="${escapeAttr(slot.name)}" placeholder="${escapeAttr(
          t("lora.manual_placeholder", "输入本地相对路径或 HF LoRA 仓库")
        )}" />`;
      } else {
        let optionsHtml = `<option value="">${escapeHtml(
          allItems.length
            ? t("lora.select_placeholder", "— 选择已安装的 LoRA —")
            : catalog?.offline
            ? t("lora.offline_placeholder", "远端节点离线，可切换手动输入")
            : t("lora.empty_placeholder", "暂无已发现的 LoRA（可刷新或手动输入）")
        )}</option>`;

        const seenIds = new Set();
        for (const [scope, list] of byScope.entries()) {
          optionsHtml += `<optgroup label="${escapeAttr(scope)} (${list.length})">`;
          for (const item of list) {
            seenIds.add(item.id);
            const selected = item.id === slot.name ? " selected" : "";
            const displayTitle = item.title && item.title !== item.filename ? `${item.title} · ` : "";
            const trigMark = item.trigger_words?.length ? " ★" : "";
            const label = `${displayTitle}${item.filename.replace(/\.safetensors$/i, "")} (${item.size_mb}M)${trigMark}`;
            optionsHtml += `<option value="${escapeAttr(item.id)}"${selected}>${escapeHtml(label)}</option>`;
          }
          optionsHtml += `</optgroup>`;
        }
        if (slot.name && !seenIds.has(slot.name)) {
          optionsHtml += `<option value="${escapeAttr(slot.name)}" selected>${escapeHtml(slot.name)}</option>`;
        }
        selectorHtml = `<select class="lora-select" data-lora-select="${modality}:${idx}">${optionsHtml}</select>`;
      }

      const triggersHtml = entry?.trigger_words?.length
        ? `<div class="lora-triggers-row">
            <span class="lora-triggers-label">${escapeHtml(t("lora.triggers_label", "触发词"))}</span>
            ${entry.trigger_words
              .map(
                (tw) =>
                  `<button type="button" class="lora-trigger-chip" data-lora-trigger="${modality}" data-trigger-text="${escapeAttr(tw)}">+ ${escapeHtml(tw)}</button>`
              )
              .join("")}
          </div>`
        : "";

      return `<div class="lora-slot-card">
        <div class="lora-slot-row">
          <span class="lora-slot-idx">#${idx + 1}</span>
          <div class="lora-slot-picker">${selectorHtml}</div>
          <div class="lora-scale-box" title="${escapeAttr(t("studio.lora_scale", "LoRA 权重"))}">
            <input type="range" min="-2" max="2" step="0.05" value="${escapeAttr(String(scaleVal))}" data-lora-range="${modality}:${idx}" aria-label="${escapeAttr(t("studio.lora_scale", "LoRA 权重"))}" />
            <input type="number" min="-2" max="2" step="0.05" value="${escapeAttr(String(scaleVal))}" data-lora-scale="${modality}:${idx}" aria-label="${escapeAttr(t("studio.lora_scale", "LoRA 权重"))}" />
          </div>
          <button type="button" class="link-btn lora-mode-btn" data-lora-manual-toggle="${modality}:${idx}" title="${escapeAttr(t("lora.toggle_manual_hint", "切换下拉 / 手动输入"))}">${escapeHtml(
            slot.manual ? t("lora.mode_list", "列表") : t("lora.mode_manual", "手填")
          )}</button>
          <button type="button" class="link-btn lora-rm-btn" data-lora-remove="${modality}:${idx}" aria-label="${escapeAttr(t("action.remove", "移除"))}">×</button>
        </div>
        ${triggersHtml}
      </div>`;
    })
    .join("");

  const statusText = catalog
    ? catalog.offline
      ? bi(`节点离线：${catalog.error || "无法连接"}`, `Node offline: ${catalog.error || "unreachable"}`)
      : bi(
          `${catalog.node} · 已发现 ${allItems.length} 个 LoRA${matchedCount > 0 ? `（匹配当前模型 ${matchedCount} 个）` : ""}`,
          `${catalog.node} · ${allItems.length} LoRAs found${matchedCount > 0 ? ` (${matchedCount} matched)` : ""}`
        )
    : t("lora.loading", "正在扫描节点 LoRA 目录...");

  panelEl.innerHTML = `
    <div class="lora-panel-head">
      <div class="lora-panel-left">
        <label class="check-pill lora-enable-pill">
          <input type="checkbox" data-lora-enable="${modality}" ${st.enabled ? "checked" : ""} />
          <span>${escapeHtml(t("lora.enable_label", "启用 LoRA"))}</span>
        </label>
        <div class="seg-mini">
          <button type="button" class="seg-btn ${st.filterMode === "matched" ? "active" : ""}" data-lora-filter="${modality}:matched">${escapeHtml(t("lora.filter_matched", "匹配当前模型"))}</button>
          <button type="button" class="seg-btn ${st.filterMode === "all" ? "active" : ""}" data-lora-filter="${modality}:all">${escapeHtml(t("lora.filter_all", "全部"))}</button>
        </div>
      </div>
      <div class="lora-panel-right">
        <input type="search" class="lora-search-input" data-lora-search="${modality}" value="${escapeAttr(st.query)}" placeholder="${escapeAttr(t("lora.search_placeholder", "筛选名称 / 触发词..."))}" />
        <button type="button" class="btn-soft lora-refresh-btn" data-lora-refresh="${modality}">${escapeHtml(t("action.refresh", "刷新"))}</button>
      </div>
    </div>
    <div class="lora-slots-list">${slotsHtml}</div>
    <div class="lora-panel-foot">
      <span class="lora-status-text">${escapeHtml(statusText)}</span>
      <div class="inline-actions">
        ${
          st.slots.length < MAX_LORA_SLOTS
            ? `<button type="button" class="link-btn" data-lora-add="${modality}">+ ${escapeHtml(t("lora.add_slot", "叠加 LoRA"))}</button>`
            : ""
        }
        ${
          st.enabled && activeLoras.length > 0
            ? `<button type="button" class="link-btn" data-lora-clear="${modality}">${escapeHtml(t("lora.clear_all", "清空"))}</button>`
            : ""
        }
      </div>
    </div>
  `;
}

export function syncLoraUiForModality(modality, supportsLora) {
  const st = studioLoraState[modality];
  if (!st) return;
  const { node, model } = currentNodeModel(modality);
  const changed = node !== st.lastNode || model !== st.lastModel;
  st.lastNode = node;
  st.lastModel = model;

  renderLoraPanel(modality, supportsLora);

  if (supportsLora && (changed || (st.panelOpen && !getCachedCatalog(modality)))) {
    fetchLorasForStudio(modality, { refresh: false }).then(() => {
      renderLoraPanel(modality, supportsLora);
    });
  }
}

export function bindLoraStudioEvents({ getSupportsLora, onRunAbCompare }) {
  for (const modality of ["image", "video"]) {
    const p = prefixFor(modality);
    const toggleBtn = $(`btn-${p}-lora-toggle`);
    const panelEl = $(`${p}-lora-panel`);
    const abBtn = $(`btn-${p}-ab`);

    toggleBtn?.addEventListener("click", () => {
      const supports = getSupportsLora(modality);
      if (!supports) return;
      const st = studioLoraState[modality];
      st.panelOpen = !st.panelOpen;
      renderLoraPanel(modality, supports);
      if (st.panelOpen) {
        fetchLorasForStudio(modality, { refresh: false }).then(() => {
          renderLoraPanel(modality, getSupportsLora(modality));
        });
      }
    });

    abBtn?.addEventListener("click", () => {
      onRunAbCompare(modality);
    });

    panelEl?.addEventListener("click", (e) => {
      const st = studioLoraState[modality];
      const filterBtn = e.target.closest("[data-lora-filter]");
      if (filterBtn) {
        const [, mode] = filterBtn.dataset.loraFilter.split(":");
        st.filterMode = mode === "all" ? "all" : "matched";
        renderLoraPanel(modality, getSupportsLora(modality));
        return;
      }
      const refreshBtn = e.target.closest("[data-lora-refresh]");
      if (refreshBtn) {
        refreshBtn.disabled = true;
        fetchLorasForStudio(modality, { refresh: true }).then((res) => {
          renderLoraPanel(modality, getSupportsLora(modality));
          if (!res?.offline) {
            showToast({
              message: bi(`已刷新：共 ${res.loras?.length || 0} 个 LoRA`, `Refreshed: ${res.loras?.length || 0} LoRAs`),
              type: "ok",
              durationMs: 2200,
            });
          }
        });
        return;
      }
      const addBtn = e.target.closest("[data-lora-add]");
      if (addBtn && st.slots.length < MAX_LORA_SLOTS) {
        st.slots.push({ name: "", scale: 1.0, manual: false });
        renderLoraPanel(modality, getSupportsLora(modality));
        return;
      }
      const clearBtn = e.target.closest("[data-lora-clear]");
      if (clearBtn) {
        st.enabled = false;
        st.slots = [{ name: "", scale: 1.0, manual: false }];
        renderLoraPanel(modality, getSupportsLora(modality));
        return;
      }
      const rmBtn = e.target.closest("[data-lora-remove]");
      if (rmBtn) {
        const [, idxStr] = rmBtn.dataset.loraRemove.split(":");
        const idx = Number(idxStr);
        if (st.slots.length > 1) {
          st.slots.splice(idx, 1);
        } else {
          st.slots[0] = { name: "", scale: 1.0, manual: false };
          st.enabled = false;
        }
        renderLoraPanel(modality, getSupportsLora(modality));
        return;
      }
      const modeBtn = e.target.closest("[data-lora-manual-toggle]");
      if (modeBtn) {
        const [, idxStr] = modeBtn.dataset.loraManualToggle.split(":");
        const slot = st.slots[Number(idxStr)];
        if (slot) {
          slot.manual = !slot.manual;
          renderLoraPanel(modality, getSupportsLora(modality));
        }
        return;
      }
      const trigBtn = e.target.closest("[data-lora-trigger]");
      if (trigBtn) {
        insertTriggerIntoPrompt(modality, trigBtn.dataset.triggerText || "");
      }
    });

    panelEl?.addEventListener("change", (e) => {
      const st = studioLoraState[modality];
      const en = e.target.closest("[data-lora-enable]");
      if (en) {
        st.enabled = Boolean(en.checked);
        renderLoraPanel(modality, getSupportsLora(modality));
        return;
      }
      const sel = e.target.closest("[data-lora-select]");
      if (sel) {
        const [, idxStr] = sel.dataset.loraSelect.split(":");
        const slot = st.slots[Number(idxStr)];
        if (slot) {
          slot.name = sel.value;
          const entry = findLoraEntry(slot.name, getCachedCatalog(modality));
          if (entry && Number.isFinite(Number(entry.recommended_scale))) {
            slot.scale = Number(entry.recommended_scale);
          }
          if (slot.name) st.enabled = true;
          renderLoraPanel(modality, getSupportsLora(modality));
        }
        return;
      }
      const num = e.target.closest("[data-lora-scale]");
      if (num) {
        const [, idxStr] = num.dataset.loraScale.split(":");
        const slot = st.slots[Number(idxStr)];
        if (slot) {
          const val = Number(num.value);
          slot.scale = Number.isFinite(val) ? Math.max(-2, Math.min(2, val)) : 1.0;
          renderLoraPanel(modality, getSupportsLora(modality));
        }
      }
    });

    panelEl?.addEventListener("input", (e) => {
      const st = studioLoraState[modality];
      const searchEl = e.target.closest("[data-lora-search]");
      if (searchEl) {
        const pos = searchEl.selectionStart;
        st.query = searchEl.value;
        renderLoraPanel(modality, getSupportsLora(modality));
        const nextSearch = panelEl.querySelector(`[data-lora-search="${modality}"]`);
        if (nextSearch) {
          nextSearch.focus();
          if (pos != null) nextSearch.setSelectionRange(pos, pos);
        }
        return;
      }
      const rangeEl = e.target.closest("[data-lora-range]");
      if (rangeEl) {
        const [, idxStr] = rangeEl.dataset.loraRange.split(":");
        const slot = st.slots[Number(idxStr)];
        if (slot) {
          slot.scale = Number(rangeEl.value);
          const numEl = panelEl.querySelector(`[data-lora-scale="${modality}:${idxStr}"]`);
          if (numEl) numEl.value = String(slot.scale);
          const toggleBtnEl = $(`btn-${prefixFor(modality)}-lora-toggle`);
          if (toggleBtnEl && st.enabled && getActiveStudioLoras(modality).length === 1) {
            const label = shortLoraName(slot.name, getCachedCatalog(modality));
            toggleBtnEl.textContent = `LoRA · ${label} (${slot.scale})`;
          }
        }
        return;
      }
      const manualEl = e.target.closest("[data-lora-manual-input]");
      if (manualEl) {
        const [, idxStr] = manualEl.dataset.loraManualInput.split(":");
        const slot = st.slots[Number(idxStr)];
        if (slot) {
          slot.name = manualEl.value.trim();
          if (slot.name) st.enabled = true;
          const abEl = $(`btn-${prefixFor(modality)}-ab`);
          if (abEl) abEl.classList.toggle("hidden", getActiveStudioLoras(modality).length === 0);
        }
      }
    });
  }
}

/* --- Side-by-Side Gallery Comparison Modal (Generic for Image & Video) --- */

export function findComparePartner(item, list) {
  if (!item?.compare_group || !Array.isArray(list)) return null;
  return (
    list.find(
      (other) =>
        other &&
        other.job_id !== item.job_id &&
        other.compare_group === item.compare_group &&
        other.modality === item.modality
    ) || null
  );
}

export function getPickedCompareJobId(modality) {
  return comparePickState[modality] || null;
}

export function clearComparePick(modality) {
  comparePickState[modality] = null;
}

export function toggleComparePick(modality, jobId, onRefreshCards) {
  const cur = comparePickState[modality];
  if (!cur) {
    comparePickState[modality] = jobId;
    if (onRefreshCards) onRefreshCards();
    showToast({
      message: t("compare.pick_second", "已选中对比项 A，请再点任意作品的「对比」即可并排查看"),
      type: "info",
      durationMs: 3200,
    });
    return;
  }
  if (cur === jobId) {
    comparePickState[modality] = null;
    if (onRefreshCards) onRefreshCards();
    return;
  }
  const firstId = cur;
  comparePickState[modality] = null;
  if (onRefreshCards) onRefreshCards();
  openMediaCompareModal(firstId, jobId);
}

let activeComparePair = { a: null, b: null };

function formatLoraDisplay(it) {
  if (Array.isArray(it?.loras) && it.loras.length) {
    return it.loras
      .map((l) => `${String(l.name || "").split("/").pop()} (${l.scale})`)
      .join(" + ");
  }
  if (it?.lora) {
    return it.lora_scale != null ? `${String(it.lora).split("/").pop()} (${it.lora_scale})` : String(it.lora);
  }
  return t("compare.no_lora", "无 LoRA（基线）");
}

function renderCompareModalContent() {
  const itemA = state.galleryById[activeComparePair.a];
  const itemB = state.galleryById[activeComparePair.b];
  const body = $("compare-modal-body");
  const sub = $("compare-modal-subtitle");
  const vidControls = $("compare-video-controls");
  if (!itemA || !itemB || !body) return;

  const isVideo = itemA.modality === "video" && itemB.modality === "video";
  const sameSeed = itemA.seed != null && itemB.seed != null && String(itemA.seed) === String(itemB.seed);
  if (sub) {
    sub.textContent = sameSeed
      ? bi(`同 Seed 对比 · Seed ${itemA.seed}`, `Same-Seed Comparison · Seed ${itemA.seed}`)
      : bi("并排作品对比", "Side-by-Side Asset Comparison");
  }
  if (vidControls) {
    vidControls.classList.toggle("hidden", !isVideo);
  }

  const renderSide = (it, badgeLabel, other) => {
    const url = safeUrl(it.media_url);
    const loraStr = formatLoraDisplay(it);
    const otherLoraStr = formatLoraDisplay(other);
    const loraDiff = loraStr !== otherLoraStr;
    const dim = it.width && it.height ? `${it.width}×${it.height}` : "-";
    const gen = it.gen_sec != null ? `${it.gen_sec}s` : it.duration_ms ? `${(it.duration_ms / 1000).toFixed(1)}s` : "-";
    const vram = it.peak_vram_mb ? `${Math.round(it.peak_vram_mb)} MiB` : "-";
    const mediaHtml = isVideo
      ? `<video class="compare-video" data-compare-video controls loop playsinline src="${escapeAttr(url)}"></video>`
      : `<img class="compare-image" src="${escapeAttr(url)}" alt="${escapeAttr(badgeLabel)}" />`;

    return `<div class="compare-pane">
      <div class="compare-pane-head">
        <span class="pill ${loraDiff && (it.lora || (it.loras && it.loras.length)) ? "pill-amber" : ""}">${escapeHtml(badgeLabel)}</span>
        <span class="compare-lora-title ${loraDiff ? "is-diff" : ""}" title="${escapeAttr(loraStr)}">${escapeHtml(loraStr)}</span>
      </div>
      <div class="compare-media-wrap">${mediaHtml}</div>
      <div class="compare-meta-grid">
        <div class="meta-kv"><span class="meta-k">Model</span><span class="meta-v">${escapeHtml((it.model || "").split("/").pop() || "-")}</span></div>
        <div class="meta-kv"><span class="meta-k">Seed</span><span class="meta-v ${sameSeed ? "is-same" : ""}">${escapeHtml(it.seed != null ? String(it.seed) : "-")}</span></div>
        <div class="meta-kv"><span class="meta-k">${escapeHtml(t("meta.field_resolution", "分辨率"))}</span><span class="meta-v">${escapeHtml(dim)} · ${escapeHtml(it.steps != null ? `${it.steps} steps` : "-")}</span></div>
        <div class="meta-kv"><span class="meta-k">${escapeHtml(t("meta.field_duration", "耗时"))} / VRAM</span><span class="meta-v">${escapeHtml(gen)} · ${escapeHtml(vram)}</span></div>
      </div>
      <div class="compare-prompt-box" title="${escapeAttr(it.prompt || "")}">${escapeHtml(it.prompt || "-")}</div>
    </div>`;
  };

  // Put baseline (no LoRA) on the left automatically when comparing baseline vs LoRA
  let left = itemA;
  let right = itemB;
  const aHasLora = Boolean(itemA.lora || (Array.isArray(itemA.loras) && itemA.loras.length));
  const bHasLora = Boolean(itemB.lora || (Array.isArray(itemB.loras) && itemB.loras.length));
  if (aHasLora && !bHasLora) {
    left = itemB;
    right = itemA;
    activeComparePair = { a: left.job_id, b: right.job_id };
  }

  const leftTag = !Boolean(left.lora || left.loras?.length) && Boolean(right.lora || right.loras?.length)
    ? t("compare.badge_baseline", "A · 基线")
    : "A";
  const rightTag = !Boolean(left.lora || left.loras?.length) && Boolean(right.lora || right.loras?.length)
    ? t("compare.badge_lora", "B · LoRA")
    : "B";

  body.innerHTML = `<div class="compare-grid">${renderSide(left, leftTag, right)}${renderSide(right, rightTag, left)}</div>`;
}

export function openMediaCompareModal(jobIdA, jobIdB) {
  if (!state.galleryById[jobIdA] || !state.galleryById[jobIdB]) return;
  activeComparePair = { a: jobIdA, b: jobIdB };
  renderCompareModalContent();
  openModal("compare-modal", {
    focusEl: $("btn-compare-close"),
    onClose: () => {
      document.querySelectorAll("#compare-modal video[data-compare-video]").forEach((v) => {
        v.pause();
        v.removeAttribute("src");
        v.load();
      });
    },
  });
}

export function bindCompareModalEvents() {
  $("btn-compare-close")?.addEventListener("click", () => closeModal("compare-modal"));
  $("compare-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "compare-modal") closeModal("compare-modal");
  });
  $("btn-compare-swap")?.addEventListener("click", () => {
    if (!activeComparePair.a || !activeComparePair.b) return;
    const itemA = state.galleryById[activeComparePair.a];
    const itemB = state.galleryById[activeComparePair.b];
    if (!itemA || !itemB) return;
    // Manual swap renders B on left and A on right without auto-reordering
    const body = $("compare-modal-body");
    const grid = body?.querySelector(".compare-grid");
    if (grid && grid.children.length === 2) {
      grid.appendChild(grid.children[0]);
      activeComparePair = { a: activeComparePair.b, b: activeComparePair.a };
    }
  });
  $("btn-compare-sync-play")?.addEventListener("click", () => {
    const vids = Array.from(document.querySelectorAll("#compare-modal video[data-compare-video]"));
    if (!vids.length) return;
    const anyPaused = vids.some((v) => v.paused);
    vids.forEach((v) => {
      if (anyPaused) v.play().catch(() => {});
      else v.pause();
    });
  });
  $("btn-compare-sync-restart")?.addEventListener("click", () => {
    const vids = Array.from(document.querySelectorAll("#compare-modal video[data-compare-video]"));
    vids.forEach((v) => {
      v.currentTime = 0;
      v.play().catch(() => {});
    });
  });
}
