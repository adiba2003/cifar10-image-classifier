const state = {
  selectedFile: null,
  selectedSampleId: null,
  models: [],
  bestModel: null,
  metrics: null,
  eda: null,
  lastSingleResult: null,
  camView: "overlay",
};

const qs = (sel) => document.querySelector(sel);
const qsa = (sel) => Array.from(document.querySelectorAll(sel));

function showError(msg) {
  const el = qs("#predict-error");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function fmtPct(v) {
  return `${(v * 100).toFixed(2)}%`;
}

function fmtNum(v) {
  return Number(v).toLocaleString();
}

function setPredictButtonEnabled() {
  qs("#predict-btn").disabled = !(state.selectedFile || state.selectedSampleId);
}

function setupTabs() {
  qsa(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      qsa(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      qsa(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
    });
  });
}

function setupUpload() {
  const dropzone = qs("#dropzone");
  const fileInput = qs("#file-input");

  const useFile = (file) => {
    if (!file) return;
    showError("");
    state.selectedFile = file;
    state.selectedSampleId = null;
    qsa(".sample-tile").forEach((t) => t.classList.remove("active"));

    const reader = new FileReader();
    reader.onload = (e) => {
      const img = qs("#preview-thumb");
      img.src = e.target.result;
      img.classList.remove("hidden");
      qs("#dropzone-empty").classList.add("hidden");
    };
    reader.readAsDataURL(file);
    setPredictButtonEnabled();
  };

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => useFile(fileInput.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) useFile(file);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) useFile(file);
        break;
      }
    }
  });

  qs("#alpha-slider").addEventListener("input", (e) => {
    qs("#alpha-value").textContent = `${e.target.value}%`;
  });

  qs("#compare-toggle").addEventListener("change", (e) => {
    qs("#model-select").disabled = e.target.checked;
  });

  qs("#clear-btn").addEventListener("click", () => {
    state.selectedFile = null;
    state.selectedSampleId = null;
    fileInput.value = "";
    qs("#preview-thumb").classList.add("hidden");
    qs("#dropzone-empty").classList.remove("hidden");
    qsa(".sample-tile").forEach((t) => t.classList.remove("active"));
    qs("#single-result").classList.add("hidden");
    qs("#compare-result").classList.add("hidden");
    qs("#result-empty").classList.remove("hidden");
    qs("#result-meta").textContent = "Waiting for image";
    showError("");
    setPredictButtonEnabled();
  });

  qsa(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.camView = btn.dataset.camView;
      qsa(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateGradcamDisplay();
    });
  });

  qs("#predict-btn").addEventListener("click", runPrediction);
}

function updateGradcamDisplay() {
  const res = state.lastSingleResult;
  if (!res) return;
  const img = qs("#gradcam-img");
  if (!res.gradcam) {
    qs("#gradcam-panel").classList.add("hidden");
    return;
  }
  qs("#gradcam-panel").classList.remove("hidden");
  if (state.camView === "original") {
    img.src = res.input_preview_data_url;
  } else if (state.camView === "heatmap") {
    img.src = res.gradcam.heatmap_data_url;
  } else {
    img.src = res.gradcam.overlay_data_url;
  }
}

async function runPrediction() {
  showError("");
  const form = new FormData();
  if (state.selectedSampleId) {
    form.append("sample_id", state.selectedSampleId);
  } else if (state.selectedFile) {
    form.append("image", state.selectedFile);
  } else {
    return;
  }

  const compareAll = qs("#compare-toggle").checked;
  const gradcam = qs("#gradcam-toggle").checked;
  const alpha = Number(qs("#alpha-slider").value) / 100;

  form.append("compare_all", String(compareAll));
  form.append("gradcam", String(gradcam));
  form.append("alpha", String(alpha));
  if (!compareAll) {
    form.append("model", qs("#model-select").value);
  }

  qs("#result-empty").classList.add("hidden");
  qs("#single-result").classList.add("hidden");
  qs("#compare-result").classList.add("hidden");
  qs("#result-loading").classList.remove("hidden");
  qs("#result-meta").textContent = "Inferring...";

  try {
    const resp = await fetch("/api/predict", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    qs("#result-loading").classList.add("hidden");

    if (data.mode === "compare") {
      renderCompareResult(data);
    } else {
      renderSingleResult(data);
    }
  } catch (err) {
    qs("#result-loading").classList.add("hidden");
    qs("#result-empty").classList.remove("hidden");
    qs("#result-meta").textContent = "Error";
    showError(err.message);
  }
}

function renderSampleMatch(el, sample, predictedClass) {
  if (!sample) {
    el.classList.add("hidden");
    return;
  }
  const ok = predictedClass === sample.true_label;
  el.className = `match-banner ${ok ? "ok" : "miss"}`;
  el.textContent = ok
    ? `✓ Correct! Matches ground-truth CIFAR-10 label: ${sample.true_label}`
    : `✗ Misclassified — Ground-truth label is "${sample.true_label}", predicted "${predictedClass}"`;
}

function renderSingleResult(data) {
  state.lastSingleResult = data;
  qs("#single-result").classList.remove("hidden");
  qs("#result-meta").textContent = `Input ${data.image_size[0]}×${data.image_size[1]}px`;

  qs("#verdict-emoji").textContent = data.emoji;
  qs("#verdict-class").textContent = data.predicted_class;
  qs("#verdict-model").textContent = `${data.model_name} • ${data.family}`;
  qs("#verdict-conf").textContent = `${data.confidence_percent.toFixed(1)}%`;
  qs("#verdict-latency").textContent = `${data.latency_ms.toFixed(1)} ms`;

  renderSampleMatch(qs("#sample-match-banner"), data.sample, data.predicted_class);
  updateGradcamDisplay();

  const list = qs("#probs-list");
  list.innerHTML = data.probabilities
    .map(
      (item, idx) => `
      <div class="prob-row ${idx === 0 ? "top" : ""}">
        <span class="prob-label">${item.emoji} ${item.class_name}</span>
        <div class="prob-track"><div class="prob-fill" style="width: ${Math.max(item.percent, 0.5)}%"></div></div>
        <span class="prob-pct">${item.percent.toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

function renderCompareResult(data) {
  qs("#compare-result").classList.remove("hidden");
  qs("#result-meta").textContent = `${data.results.length} models compared`;

  const banner = qs("#compare-sample-banner");
  if (data.sample) {
    const correctCount = data.results.filter((r) => r.predicted_class === data.sample.true_label).length;
    banner.className = `match-banner ${correctCount === data.results.length ? "ok" : "miss"}`;
    banner.textContent = `Ground-truth label: "${data.sample.true_label}" — ${correctCount}/${data.results.length} models predicted correctly`;
  } else {
    banner.classList.add("hidden");
  }

  const grid = qs("#compare-grid");
  grid.innerHTML = data.results
    .map((r) => {
      const isBest = r.model_id === data.best_model;
      const imgUrl = r.gradcam ? r.gradcam.overlay_data_url : r.input_preview_data_url;
      const correctBadge = data.sample
        ? r.predicted_class === data.sample.true_label
          ? '<span class="status-ok">✓</span>'
          : '<span class="status-warn">✗</span>'
        : "";
      return `
        <div class="compare-card ${isBest ? "best" : ""}">
          <div class="compare-title">
            <span>${r.model_name}</span>
            ${isBest ? '<span class="badge">Best</span>' : ""}
          </div>
          <img src="${imgUrl}" alt="${r.model_name} prediction" />
          <div class="compare-pred">${r.emoji} ${r.predicted_class} ${correctBadge}</div>
          <div class="compare-meta">Confidence: <strong>${r.confidence_percent.toFixed(1)}%</strong> &bull; ${r.latency_ms.toFixed(1)} ms</div>
        </div>`;
    })
    .join("");
}

async function loadModelsAndHealth() {
  try {
    const [healthRes, modelsRes] = await Promise.all([fetch("/health"), fetch("/api/models")]);
    const health = await healthRes.json();
    const modelsData = await modelsRes.json();

    qs("#device-pill").textContent = `Device: ${health.device.toUpperCase()}`;
    state.models = modelsData.models || [];
    state.bestModel = modelsData.best_model;

    const select = qs("#model-select");
    select.innerHTML = state.models
      .map(
        (m) =>
          `<option value="${m.id}" ${m.is_best ? "selected" : ""}>${m.display_name}${m.is_best ? " ★" : ""} (${(m.test_accuracy * 100).toFixed(1)}%)</option>`
      )
      .join("");

    const bestObj = state.models.find((m) => m.is_best);
    if (bestObj) {
      qs("#best-model-pill").textContent = `Best: ${bestObj.short_name} • ${(bestObj.test_accuracy * 100).toFixed(2)}%`;
    } else {
      qs("#best-model-pill").textContent = "No models trained yet";
    }
  } catch (err) {
    qs("#best-model-pill").textContent = "Model registry unavailable";
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const grid = qs("#samples-grid");
    const samples = (data.samples || []).slice(0, 10);
    // Show one sample per class first, or toggle cleanly
    const uniquePerClass = [];
    const seen = new Set();
    for (const s of data.samples || []) {
      if (!seen.has(s.true_label)) {
        seen.add(s.true_label);
        uniquePerClass.push(s);
      }
    }
    const chosen = uniquePerClass.length ? uniquePerClass : samples;
    grid.innerHTML = chosen
      .map(
        (s) => `
        <button type="button" class="sample-tile" data-id="${s.id}" data-url="${s.url}" title="True label: ${s.true_label}">
          <img src="${s.url}" alt="${s.true_label} sample" loading="lazy" />
          <span>${data.emojis[s.true_label] || ""} ${s.true_label}</span>
        </button>`
      )
      .join("");

    qsa(".sample-tile").forEach((tile) => {
      tile.addEventListener("click", () => {
        showError("");
        state.selectedFile = null;
        state.selectedSampleId = tile.dataset.id;
        qsa(".sample-tile").forEach((t) => t.classList.toggle("active", t === tile));
        const img = qs("#preview-thumb");
        img.src = tile.dataset.url;
        img.classList.remove("hidden");
        qs("#dropzone-empty").classList.add("hidden");
        setPredictButtonEnabled();
        runPrediction();
      });
    });
  } catch (err) {
    console.warn("Could not load samples:", err);
  }
}

function hydrateReportImages(plots) {
  if (!plots) return;
  qsa("[data-report-src]").forEach((img) => {
    const key = img.dataset.reportSrc;
    if (plots[key]) img.src = plots[key];
  });
}

async function loadMetrics() {
  const res = await fetch("/api/metrics");
  if (!res.ok) return;
  const data = await res.json();
  state.metrics = data;
  hydrateReportImages(data.plots);

  const bestId = data.best_model;
  const best = data.models[bestId];
  const sp = data.split_info;
  qs("#split-badge").textContent = `${fmtNum(sp.train_samples)} train / ${fmtNum(sp.val_samples)} val / ${fmtNum(sp.test_samples)} test (${sp.mode})`;

  qs("#comparison-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Best Model</div>
      <div class="kpi-value">${best.short_name}</div>
      <div class="kpi-sub">${best.family}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Test Top-1 Accuracy</div>
      <div class="kpi-value">${fmtPct(best.metrics.accuracy)}</div>
      <div class="kpi-sub">95% CI: ${(best.metrics.accuracy_ci95.low * 100).toFixed(1)}–${(best.metrics.accuracy_ci95.high * 100).toFixed(1)}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Macro F1-Score</div>
      <div class="kpi-value">${fmtPct(best.metrics.macro_f1)}</div>
      <div class="kpi-sub">Top-3 Acc: ${fmtPct(best.metrics.top3_accuracy)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">CPU Latency &amp; Size</div>
      <div class="kpi-value">${best.latency_ms.toFixed(1)} ms</div>
      <div class="kpi-sub">${best.model_size_mb.toFixed(2)} MB &bull; ECE ${best.metrics.ece.toFixed(3)}</div>
    </div>`;

  const tbody = qs("#comparison-table tbody");
  tbody.innerHTML = Object.entries(data.models)
    .map(([id, m]) => {
      const met = m.metrics;
      return `
        <tr class="${id === bestId ? "best-row" : ""}">
          <td><strong>${m.display_name}</strong> ${id === bestId ? '<span class="badge">Best</span>' : ""}</td>
          <td>${m.family}</td>
          <td>${fmtPct(met.accuracy)}</td>
          <td>${(met.accuracy_ci95.low * 100).toFixed(1)}–${(met.accuracy_ci95.high * 100).toFixed(1)}%</td>
          <td>${fmtPct(met.top3_accuracy)}</td>
          <td>${fmtPct(met.macro_f1)}</td>
          <td>${met.log_loss.toFixed(3)}</td>
          <td>${met.ece.toFixed(3)}</td>
          <td>${fmtNum(m.total_params)}</td>
          <td>${m.model_size_mb.toFixed(2)}</td>
          <td>${m.latency_ms.toFixed(2)}</td>
        </tr>`;
    })
    .join("");

  qs("#per-class-model-name").textContent = best.display_name;
  qs("#per-class-table tbody").innerHTML = best.metrics.per_class
    .map(
      (r) => `
      <tr>
        <td style="text-transform:capitalize"><strong>${r.class_name}</strong></td>
        <td>${fmtPct(r.precision)}</td>
        <td>${fmtPct(r.recall)}</td>
        <td>${fmtPct(r.f1)}</td>
        <td>${r.support}</td>
      </tr>`
    )
    .join("");

  // Confusion matrix switcher
  const cmSelect = qs("#cm-model-select");
  const cmMap = data.plots.confusion_matrices || {};
  const cmIds = Object.keys(cmMap);
  cmSelect.innerHTML = cmIds
    .map((id) => `<option value="${id}" ${id === bestId ? "selected" : ""}>${data.models[id].display_name}</option>`)
    .join("");

  const renderCm = (id) => {
    qs("#cm-image").src = cmMap[id];
    const pairs = data.models[id].metrics.top_confusions || [];
    qs("#confused-pairs-list").innerHTML = pairs
      .map((p) => `<span class="pair-pill">${p.true_class} → ${p.predicted_class} (${p.count})</span>`)
      .join("");
  };
  cmSelect.addEventListener("change", () => renderCm(cmSelect.value));
  if (cmIds.includes(bestId)) renderCm(bestId);
  else if (cmIds.length) renderCm(cmIds[0]);

  // Slice table
  const brightRows = best.metrics.slices.brightness || [];
  const contrastRows = best.metrics.slices.contrast || [];
  qs("#slices-table-wrap").innerHTML = `
    <table class="data-table">
      <thead><tr><th>Slice</th><th>Count</th><th>Accuracy</th><th>Macro F1</th></tr></thead>
      <tbody>
        ${[...brightRows, ...contrastRows]
          .map(
            (r) => `<tr><td>${r.slice}</td><td>${r.count}</td><td>${fmtPct(r.accuracy)}</td><td>${fmtPct(r.macro_f1)}</td></tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

async function loadEda() {
  const res = await fetch("/api/eda");
  if (!res.ok) return;
  const data = await res.json();
  state.eda = data;

  const ic = data.integrity_checks;
  qs("#eda-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Official Dataset</div>
      <div class="kpi-value">60,000</div>
      <div class="kpi-sub">32×32×3 RGB (${data.dtype})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Stratified Train / Val</div>
      <div class="kpi-value">${fmtNum(data.splits.train)} / ${fmtNum(data.splits.val)}</div>
      <div class="kpi-sub">Official test: ${fmtNum(data.splits.test)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Train↔Test Exact Overlap</div>
      <div class="kpi-value">${ic.train_test_exact_overlap}</div>
      <div class="kpi-sub">Train↔Val overlap: ${ic.train_val_exact_overlap}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Missing / Corrupt / Blank</div>
      <div class="kpi-value">${ic.train_nan_or_inf_count + ic.test_nan_or_inf_count + ic.train_constant_blank_images}</div>
      <div class="kpi-sub">0 bad shapes &bull; 0 invalid labels</div>
    </div>`;

  const checks = [
    ["Bad Image Shape (train/test)", ic.train_bad_shape_count + ic.test_bad_shape_count],
    ["NaN / Inf Pixel Values", ic.train_nan_or_inf_count + ic.test_nan_or_inf_count],
    ["Missing / Invalid Labels", ic.train_invalid_or_missing_labels + ic.test_invalid_or_missing_labels],
    ["Constant / Blank Images", ic.train_constant_blank_images + ic.test_constant_blank_images],
    ["Internal Exact Duplicates (train)", ic.train_internal_exact_duplicates],
    ["Internal Exact Duplicates (test)", ic.test_internal_exact_duplicates],
    ["Train ↔ Val Exact Overlap", ic.train_val_exact_overlap],
    ["Train ↔ Test Exact Overlap", ic.train_test_exact_overlap],
  ];

  qs("#audit-table tbody").innerHTML = checks
    .map(
      ([label, count]) => `
      <tr>
        <td>${label}</td>
        <td>${count}</td>
        <td>${count === 0 ? '<span class="status-ok">PASS</span>' : '<span class="status-warn">CHECK</span>'}</td>
      </tr>`
    )
    .join("");

  const norm = data.train_split_normalization;
  qs("#norm-box").innerHTML = `
    <strong>Strict Train-Split-Only Normalization (Custom CNN):</strong><br/>
    RGB Mean: <code>[${norm.mean.map((v) => v.toFixed(4)).join(", ")}]</code><br/>
    RGB Std: <code>[${norm.std.map((v) => v.toFixed(4)).join(", ")}]</code>`;
}

document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  setupUpload();
  await Promise.all([loadModelsAndHealth(), loadSamples(), loadMetrics(), loadEda()]);
});
