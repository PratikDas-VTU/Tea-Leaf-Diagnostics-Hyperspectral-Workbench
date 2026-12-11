// Tea Leaf Diagnostics & Hyperspectral Workbench — Frontend Controller

const state = {
  diagnostics: null,
  staged: null, // { type: 'file'|'sample', file?: File, sampleName?: string, url: string, name: string, dims: string }
  currentResult: null,
  history: [],
  camMode: "slider",
  camSplit: 50,
  probFilter: "all",
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function severityClass(label) {
  const l = (label || "").toLowerCase();
  if (l.includes("healthy")) return "sev-healthy";
  if (l.includes("high")) return "sev-high";
  if (l.includes("medium") && !l.includes("low")) return "sev-med";
  return "sev-low";
}

// ---------------------------------------------------------------------------
// Initialization & Telemetry
// ---------------------------------------------------------------------------

async function initApp() {
  setupTabs();
  setupRgbControls();
  setupCamSlider();
  setupHsiControls();

  try {
    const [diagRes, samplesRes, hsiSamplesRes] = await Promise.all([
      fetch("/api/diagnostics"),
      fetch("/api/samples"),
      fetch("/api/hsi-samples"),
    ]);

    if (diagRes.ok) {
      state.diagnostics = await diagRes.json();
      renderHeaderPills(state.diagnostics);
      renderDiagnosticsTab(state.diagnostics);
    }

    if (samplesRes.ok) {
      const data = await samplesRes.json();
      renderSamples(data.samples || []);
    }

    if (hsiSamplesRes.ok) {
      const hsiData = await hsiSamplesRes.json();
      renderHsiSampleOptions(hsiData.samples || []);
    }
  } catch (err) {
    console.error("Failed to load initial telemetry:", err);
  }

  renderRgbOverview();
  renderHsiEmpty();
}

function renderHeaderPills(diag) {
  const hw = diag.cuda_available
    ? `CUDA · ${diag.gpu_name.replace("NVIDIA GeForce ", "").replace(" GPU", "")}`
    : "CPU";

  $("header-pills").innerHTML = `
    <div class="pill">
      <span class="pill-dot ${diag.rgb_ready ? "ok" : "err"}"></span>
      <span>RGB Classifier</span>
      <strong>${diag.rgb_ready ? "Ready" : "Missing"}</strong>
    </div>
    <div class="pill">
      <span class="pill-dot ${diag.hsi_ready ? "ok" : "err"}"></span>
      <span>HSI Regressor</span>
      <strong>${diag.hsi_ready ? "Ready" : "Missing"}</strong>
    </div>
    <div class="pill">
      <span class="pill-dot hw"></span>
      <strong>${escapeHtml(hw)}</strong>
    </div>
  `;
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });
}

// ---------------------------------------------------------------------------
// RGB Input Staging (Never auto-runs on upload)
// ---------------------------------------------------------------------------

function setupRgbControls() {
  const dropzone = $("rgb-dropzone");
  const fileInput = $("rgb-file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) stageFile(file);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      stageFile(file);
    }
  });

  // Clipboard paste when RGB tab is active
  document.addEventListener("paste", (e) => {
    if (!$("tab-rgb").classList.contains("active")) return;
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          stageFile(file, "pasted_leaf.png");
          break;
        }
      }
    }
  });

  $("classify-btn").addEventListener("click", runClassification);
  $("clear-rgb-btn").addEventListener("click", () => clearRgbWorkspace(false));
  $("clear-history-btn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  document.querySelectorAll("#prob-filter-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#prob-filter-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.probFilter = btn.dataset.filter;
      if (state.currentResult) renderProbList(state.currentResult);
    });
  });
}

function stageFile(file, overrideName = null) {
  const url = URL.createObjectURL(file);
  const name = overrideName || file.name;
  const img = new Image();
  img.onload = () => {
    const dims = `${img.naturalWidth} x ${img.naturalHeight} px`;
    setStagedState({ type: "file", file, url, name, dims });
  };
  img.src = url;
}

function stageSample(sampleName, url) {
  const img = new Image();
  img.onload = () => {
    const dims = `${img.naturalWidth} x ${img.naturalHeight} px`;
    setStagedState({ type: "sample", sampleName, url, name: sampleName, dims });
  };
  img.src = url;
}

function setInputStatus(mode) {
  const pill = $("input-status-pill");
  if (!pill) return;
  pill.className = "status-tag";
  if (mode === "staged") {
    pill.classList.add("status-staged");
    pill.textContent = "Staged · Ready";
  } else if (mode === "done") {
    pill.classList.add("status-done");
    pill.textContent = "Analysed";
  } else {
    pill.classList.add("status-idle");
    pill.textContent = "No Image";
  }
}

function setStagedState(staged) {
  if (state.staged && state.staged.type === "file" && state.staged.url) {
    URL.revokeObjectURL(state.staged.url);
  }
  state.staged = staged;
  state.currentResult = null;

  $("dropzone-empty").classList.add("hidden");
  $("rgb-dropzone").classList.add("has-image");
  $("rgb-preview").src = staged.url;
  $("rgb-preview").classList.remove("hidden");

  $("staged-filename").textContent = staged.name;
  $("staged-dims").textContent = staged.dims;
  $("staged-meta").classList.remove("hidden");

  $("classify-btn").disabled = false;
  $("clear-rgb-btn").disabled = false;
  setInputStatus("staged");

  document.querySelectorAll(".sample-card").forEach((el) => {
    el.classList.toggle("selected", el.dataset.sample === staged.sampleName);
  });

  $("rgb-viz-row").classList.add("hidden");
  renderRgbOverview(staged);
}

function clearRgbWorkspace(openPicker = false) {
  if (state.staged && state.staged.type === "file" && state.staged.url) {
    URL.revokeObjectURL(state.staged.url);
  }
  state.staged = null;
  state.currentResult = null;

  $("rgb-file-input").value = "";
  $("rgb-preview").src = "";
  $("rgb-preview").classList.add("hidden");
  $("dropzone-empty").classList.remove("hidden");
  $("rgb-dropzone").classList.remove("has-image");
  $("staged-meta").classList.add("hidden");

  $("classify-btn").disabled = true;
  $("clear-rgb-btn").disabled = true;
  setInputStatus("idle");
  $("rgb-viz-row").classList.add("hidden");

  document.querySelectorAll(".sample-card").forEach((el) => el.classList.remove("selected"));
  renderRgbOverview(null);

  if (openPicker) {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
}

function renderSamples(samples) {
  const block = $("samples-block");
  const grid = $("samples-grid");
  if (!samples.length) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");
  grid.innerHTML = samples
    .map(
      (s) => `
      <button type="button" class="sample-card" data-sample="${escapeHtml(s.name)}" title="Load ${escapeHtml(s.name)}">
        <img class="sample-thumb" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.name)}" loading="lazy" />
        <div class="sample-name">${escapeHtml(s.name)}</div>
      </button>`
    )
    .join("");

  grid.querySelectorAll(".sample-card").forEach((card) => {
    card.addEventListener("click", () => {
      const name = card.dataset.sample;
      const item = samples.find((x) => x.name === name);
      if (item) stageSample(item.name, item.url);
    });
  });
}

// ---------------------------------------------------------------------------
// RGB Pre-Scan Overview, Loading, & Result Rendering
// ---------------------------------------------------------------------------

function renderRgbOverview(staged = null) {
  const diag = state.diagnostics;
  const gpu = diag ? (diag.cuda_available ? diag.gpu_name.replace("NVIDIA GeForce ", "").replace(" GPU", "") : "CPU") : "CUDA";
  const acc = diag && diag.rgb_val_acc ? diag.rgb_val_acc : "--";

  const stagedBanner = staged
    ? `
      <div class="advisory-box" style="background:#f0fdf4;border-color:#bbf7d0;border-left-color:#15803d;color:#14532d;margin-bottom:16px;">
        <strong>Image Staged:</strong> ${escapeHtml(staged.name)} (${escapeHtml(staged.dims)}).
        Click <strong>Classify Leaf</strong> on the left to run inference, or <strong>Clear</strong> to change image.
      </div>`
    : "";

  $("rgb-stage").innerHTML = `
    <div class="overview-header">
      <div>
        <div class="section-kicker">${staged ? "Ready for Inference" : "Diagnostic Workbench"}</div>
        <h2 class="overview-title">${staged ? "Confirm Input & Run Classification" : "Tea Leaf Pathology Classifier"}</h2>
        <p class="overview-desc">
          Identifies 13 foliar conditions using fine-tuned EfficientNetV2-S with Grad-CAM lesion localization.
        </p>
      </div>
    </div>

    ${stagedBanner}

    <div class="spec-row">
      <div class="spec-box">
        <div class="spec-k">Backbone</div>
        <div class="spec-v">EfficientNetV2-S</div>
      </div>
      <div class="spec-box">
        <div class="spec-k">Best Val Accuracy</div>
        <div class="spec-v">${escapeHtml(acc)}</div>
      </div>
      <div class="spec-box">
        <div class="spec-k">Compute</div>
        <div class="spec-v">${escapeHtml(gpu)}</div>
      </div>
    </div>

    <div class="section-kicker">Supported 13-Class Taxonomy</div>
    <div class="taxonomy-grid">
      <div class="tax-group">
        <div class="tax-title"><span class="tax-dot" style="background:#dc2626;"></span>Fungal Blights</div>
        <div class="tax-pills">
          <span class="tax-pill">Blister Blight</span>
          <span class="tax-pill">Brown Blight</span>
          <span class="tax-pill">Gray Blight</span>
          <span class="tax-pill">Anthracnose</span>
        </div>
      </div>
      <div class="tax-group">
        <div class="tax-title"><span class="tax-dot" style="background:#ca8a04;"></span>Leaf Spots &amp; Rust</div>
        <div class="tax-pills">
          <span class="tax-pill">Algal Leaf Spot</span>
          <span class="tax-pill">Bird Eye Spot</span>
          <span class="tax-pill">White Spot</span>
          <span class="tax-pill">Leaf Red Rust</span>
        </div>
      </div>
      <div class="tax-group">
        <div class="tax-title"><span class="tax-dot" style="background:#ea580c;"></span>Pest &amp; Sap Injury</div>
        <div class="tax-pills">
          <span class="tax-pill">Red Spider Mite</span>
          <span class="tax-pill">Tea Mosquito Bug</span>
          <span class="tax-pill">Helopeltis</span>
          <span class="tax-pill">Green Mirid Bug</span>
        </div>
      </div>
      <div class="tax-group">
        <div class="tax-title"><span class="tax-dot" style="background:#15803d;"></span>Reference &amp; Framing</div>
        <div class="tax-pills">
          <span class="tax-pill" style="color:#15803d;border-color:#bbf7d0;background:#f0fdf4;">Healthy</span>
          <span class="tax-pill">Single-leaf close-up</span>
          <span class="tax-pill">Daylight preferred</span>
        </div>
      </div>
    </div>

    <div class="workflow-steps">
      <div class="wf-step">
        <span class="wf-num">1</span>
        <span>Upload a photograph or pick a sample leaf to stage it.</span>
      </div>
      <div class="wf-step">
        <span class="wf-num">2</span>
        <span>Click <strong>Classify Leaf</strong> to execute model inference.</span>
      </div>
      <div class="wf-step">
        <span class="wf-num">3</span>
        <span>Inspect Grad-CAM attribution, probabilities, or run another test.</span>
      </div>
    </div>
  `;
}

function renderLoadingStage(stageText, pct) {
  $("rgb-stage").innerHTML = `
    <div class="loading-panel">
      <div class="section-kicker">Running Diagnostics</div>
      <div class="loading-head">
        <span class="spinner"></span>
        <strong style="font-size:15px;color:var(--text-primary);">${escapeHtml(stageText)}</strong>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:${pct}%;"></div>
      </div>
      <div class="skeleton sk-title"></div>
      <div class="skeleton sk-bar"></div>
      <div class="skeleton sk-line"></div>
      <div class="skeleton sk-row"></div>
      <div class="skeleton sk-row"></div>
    </div>
  `;
}

async function runClassification() {
  if (!state.staged) return;

  const btn = $("classify-btn");
  const clearBtn = $("clear-rgb-btn");
  btn.disabled = true;
  clearBtn.disabled = true;
  btn.textContent = "Classifying...";

  renderLoadingStage("Preprocessing leaf image and running EfficientNetV2-S...", 35);

  const form = new FormData();
  if (state.staged.type === "file") {
    form.append("file", state.staged.file);
  } else {
    form.append("sample_name", state.staged.sampleName);
  }

  try {
    const timer = setTimeout(() => {
      if (btn.disabled) renderLoadingStage("Computing Grad-CAM spatial attribution...", 78);
    }, 300);

    const res = await fetch("/api/classify", { method: "POST", body: form });
    clearTimeout(timer);

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Classification failed.");
    }

    data.source_name = state.staged.name;
    state.currentResult = data;

    // Save to in-memory session history
    state.history.unshift({
      id: Date.now(),
      name: state.staged.name,
      thumb: data.original_b64,
      result: data,
    });
    if (state.history.length > 10) state.history.pop();

    displayClassificationResult(data);
    setInputStatus("done");
    renderHistory();
  } catch (err) {
    $("rgb-stage").innerHTML = `
      <div class="error-banner">
        <strong>Classification Error:</strong> ${escapeHtml(err.message)}
      </div>
    `;
  } finally {
    btn.disabled = false;
    clearBtn.disabled = false;
    btn.textContent = "Classify Leaf";
  }
}

function severityColor(label) {
  const l = (label || "").toLowerCase();
  if (l.includes("healthy")) return "#15803d";
  if (l.includes("high")) return "#dc2626";
  if (l.includes("medium") && !l.includes("low")) return "#d97706";
  return "#ca8a04";
}

function displayClassificationResult(data) {
  const conf = data.confidence;
  let tier = "High confidence";
  let barColor = "#15803d";
  if (conf < 50) {
    tier = "Low confidence — verify framing";
    barColor = "#dc2626";
  } else if (conf < 75) {
    tier = "Moderate confidence";
    barColor = "#d97706";
  }

  const aspect = Math.max(data.orig_w / Math.max(1, data.orig_h), data.orig_h / Math.max(1, data.orig_w));
  const advisory =
    conf < 60 || aspect > 1.85
      ? `<div class="advisory-box">
          <strong>Framing / Uncertainty Note:</strong>
          Check the Grad-CAM Comparison below to verify attention falls on leaf lesions rather than stems or background.
        </div>`
      : "";

  const runnerUp = data.probabilities[1] || { label: "--", prob: 0 };
  const margin = Math.max(0, conf - runnerUp.prob);
  const runners = data.probabilities.slice(1, 4);
  const runnerPills = runners
    .map(
      (item) =>
        `<span class="runner-pill">${escapeHtml(item.label)}<strong>${item.prob.toFixed(1)}%</strong></span>`
    )
    .join("");

  $("rgb-stage").innerHTML = `
    <div class="diag-stage-wrap">
      <div>
        <div class="diag-top">
          <div>
            <div class="section-kicker">Primary Diagnosis</div>
            <h2 class="diag-name">${escapeHtml(data.predicted_label)}</h2>
          </div>
          <div class="diag-actions">
            <span class="sev-badge ${severityClass(data.severity)}">${escapeHtml(data.severity)}</span>
            <button type="button" id="run-another-btn" class="btn btn-primary btn-sm">Run Another Test</button>
          </div>
        </div>

        <div class="meta-strip">
          <span>Source: <strong>${escapeHtml(data.source_name || "Upload")}</strong></span>
          <span>Input: <strong>${data.orig_w} x ${data.orig_h} px</strong></span>
          <span>Network: <strong>224 x 224</strong></span>
        </div>

        <div class="conf-header">
          <span class="section-kicker" style="margin:0;">Model Confidence</span>
          <span class="conf-tier">${tier}</span>
        </div>
        <div class="conf-track">
          <div class="conf-fill" style="width:${Math.min(conf, 100).toFixed(2)}%;background:${barColor};"></div>
          <span class="conf-val ${conf < 18 ? "dark-text" : ""}">${conf.toFixed(1)}%</span>
        </div>

        <div class="diag-metrics-grid">
          <div class="diag-metric-box">
            <div class="diag-metric-k">Top Margin</div>
            <div class="diag-metric-v">+${margin.toFixed(1)}%</div>
          </div>
          <div class="diag-metric-box">
            <div class="diag-metric-k">Runner-Up</div>
            <div class="diag-metric-v" style="font-family:var(--font-sans);font-size:13.5px;">${escapeHtml(runnerUp.label)}</div>
          </div>
          <div class="diag-metric-box">
            <div class="diag-metric-k">Latency</div>
            <div class="diag-metric-v">${data.latency_ms.toFixed(0)} ms</div>
          </div>
        </div>

        <div class="pathology-note">${escapeHtml(data.pathology_note)}</div>

        <div class="management-box">
          <div class="management-title">Recommended Field Action</div>
          <div class="management-text">${escapeHtml(data.management_note || "Inspect adjacent bushes for symptom progression.")}</div>
        </div>

        ${advisory}
      </div>

      <div class="runner-section">
        <div>
          <div class="section-kicker" style="margin-bottom:6px;">Next Candidates</div>
          <div class="runner-pills">${runnerPills}</div>
        </div>
      </div>
    </div>
  `;

  $("run-another-btn").addEventListener("click", () => clearRgbWorkspace(true));

  // Populate visualizations
  $("cam-orig-img").src = data.original_b64;
  $("cam-heat-img").src = data.heatmap_b64;
  $("cam-side-orig").src = data.original_b64;
  $("cam-side-base").src = data.original_b64;
  $("cam-side-heat").src = data.heatmap_b64;
  updateCamView();
  renderProbList(data);
  $("rgb-viz-row").classList.remove("hidden");
}

function renderProbList(data) {
  const list = state.probFilter === "top6" ? data.probabilities.slice(0, 6) : data.probabilities;
  $("prob-list").innerHTML = list
    .map((item, idx) => {
      const cls = idx === 0 ? "leader" : item.prob >= 2.0 ? "secondary" : "";
      return `
        <div class="prob-row ${cls}">
          <span class="prob-rank">#${idx + 1}</span>
          <span class="prob-label" title="${escapeHtml(item.label)}">${escapeHtml(item.label)}</span>
          <div class="prob-track">
            <div class="prob-bar" style="width:${Math.min(item.prob, 100).toFixed(2)}%;"></div>
          </div>
          <span class="prob-num">${item.prob.toFixed(1)}%</span>
        </div>`;
    })
    .join("");
}

function renderHistory() {
  const card = $("history-card");
  const strip = $("history-strip");
  if (!state.history.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  const activeId = state.currentResult ? state.currentResult.scan_id : null;

  strip.innerHTML = state.history
    .map(
      (entry) => `
      <button type="button" class="history-item ${entry.result.scan_id === activeId ? "active" : ""}" data-id="${entry.id}">
        <img class="history-thumb" src="${entry.thumb}" alt="${escapeHtml(entry.name)}" />
        <div style="min-width:0;text-align:left;">
          <div class="history-cls">
            <span class="history-dot" style="background:${severityColor(entry.result.severity)};"></span>${escapeHtml(entry.result.predicted_label)}
          </div>
          <div class="history-conf">${entry.result.confidence.toFixed(1)}% · ${escapeHtml(entry.name)}</div>
        </div>
      </button>`
    )
    .join("");

  strip.querySelectorAll(".history-item").forEach((item) => {
    item.addEventListener("click", () => {
      const entry = state.history.find((h) => String(h.id) === item.dataset.id);
      if (entry) {
        state.currentResult = entry.result;
        displayClassificationResult(entry.result);
        renderHistory();
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Interactive Grad-CAM Slider + Live Client-Side Opacity
// ---------------------------------------------------------------------------

function setupCamSlider() {
  const viewport = $("cam-viewport");
  const divider = $("cam-divider");
  const opacityRange = $("opacity-range");

  let dragging = false;

  const setSplitFromClientX = (clientX) => {
    const rect = viewport.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    state.camSplit = pct;
    updateCamView();
  };

  divider.addEventListener("pointerdown", (e) => {
    dragging = true;
    divider.setPointerCapture(e.pointerId);
    setSplitFromClientX(e.clientX);
  });

  viewport.addEventListener("pointerdown", (e) => {
    if (state.camMode !== "slider") return;
    dragging = true;
    setSplitFromClientX(e.clientX);
  });

  window.addEventListener("pointermove", (e) => {
    if (!dragging || state.camMode !== "slider") return;
    setSplitFromClientX(e.clientX);
  });

  window.addEventListener("pointerup", () => {
    dragging = false;
  });

  document.querySelectorAll("#cam-mode-group .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#cam-mode-group .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.camMode = btn.dataset.mode;
      updateCamView();
    });
  });

  opacityRange.addEventListener("input", () => {
    $("opacity-val").textContent = `${Math.round(parseFloat(opacityRange.value) * 100)}%`;
    updateCamView();
  });

  $("download-cam-btn").addEventListener("click", downloadCompositeCam);
}

function updateCamView() {
  const viewport = $("cam-viewport");
  const sideGrid = $("cam-side-grid");
  const clip = $("cam-overlay-clip");
  const heatImg = $("cam-heat-img");
  const sideHeat = $("cam-side-heat");
  const divider = $("cam-divider");
  const tagL = $("cam-tag-left");
  const tagR = $("cam-tag-right");
  const opacity = parseFloat($("opacity-range").value);

  heatImg.style.opacity = opacity;
  if (sideHeat) sideHeat.style.opacity = opacity;

  if (state.camMode === "side") {
    viewport.classList.add("hidden");
    sideGrid.classList.remove("hidden");
    return;
  }

  viewport.classList.remove("hidden");
  sideGrid.classList.add("hidden");

  if (state.camMode === "slider") {
    const pct = state.camSplit;
    clip.style.clipPath = `inset(0 0 0 ${pct}%)`;
    divider.style.left = `${pct}%`;
    divider.classList.remove("hidden");
    tagL.classList.remove("hidden");
    tagR.classList.remove("hidden");
  } else if (state.camMode === "overlay") {
    clip.style.clipPath = "inset(0 0 0 0)";
    divider.classList.add("hidden");
    tagL.classList.add("hidden");
    tagR.classList.remove("hidden");
  } else {
    clip.style.clipPath = "inset(0 0 0 100%)";
    divider.classList.add("hidden");
    tagL.classList.remove("hidden");
    tagR.classList.add("hidden");
  }
}

function downloadCompositeCam() {
  const orig = $("cam-orig-img");
  const heat = $("cam-heat-img");
  if (!orig.src || !heat.src) return;

  const canvas = document.createElement("canvas");
  canvas.width = orig.naturalWidth || orig.width;
  canvas.height = orig.naturalHeight || orig.height;
  const ctx = canvas.getContext("2d");

  ctx.drawImage(orig, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = parseFloat($("opacity-range").value);
  ctx.drawImage(heat, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 1.0;

  const link = document.createElement("a");
  const label = state.currentResult ? state.currentResult.predicted_class : "leaf";
  link.download = `gradcam_${label}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

// ---------------------------------------------------------------------------
// Tab 2: HSI Biochemical Analyser (Manual trigger, never auto-runs)
// ---------------------------------------------------------------------------

function setupHsiControls() {
  const sampleSel = $("hsi-sample-select");
  const npyInput = $("hsi-npy-input");
  const tiffInput = $("hsi-tiff-input");
  const analyseBtn = $("hsi-analyse-btn");
  const clearBtn = $("hsi-clear-btn");

  const syncButtons = () => {
    const hasAny = Boolean(sampleSel.value || (npyInput.files && npyInput.files[0]) || (tiffInput.files && tiffInput.files[0]));
    analyseBtn.disabled = !hasAny;
    clearBtn.disabled = !hasAny;
  };

  sampleSel.addEventListener("change", syncButtons);
  npyInput.addEventListener("change", syncButtons);
  tiffInput.addEventListener("change", syncButtons);

  analyseBtn.addEventListener("click", runHsiAnalysis);
  clearBtn.addEventListener("click", () => {
    sampleSel.value = "";
    npyInput.value = "";
    tiffInput.value = "";
    syncButtons();
    $("hsi-spectrum-card").classList.add("hidden");
    renderHsiEmpty();
  });
}

function renderHsiSampleOptions(samples) {
  const sel = $("hsi-sample-select");
  samples.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.label;
    sel.appendChild(opt);
  });
}

function renderHsiEmpty() {
  $("hsi-stage").innerHTML = `
    <div class="overview-header">
      <div>
        <div class="section-kicker">Biochemical Regression</div>
        <h2 class="overview-title">Hyperspectral Quality Workbench</h2>
        <p class="overview-desc">
          Predicts GrainWeight, Stomatal Conductance (Gsw), and Photosystem II Efficiency (PhiPS2) from 30-band PCA cubes.
        </p>
      </div>
    </div>
    <div class="workflow-steps" style="border-top:none;padding-top:0;">
      <div class="wf-step">
        <span class="wf-num">1</span>
        <span>Select a test sample from <code>hsi_test.csv</code> or upload a <code>.npy</code> cube.</span>
      </div>
      <div class="wf-step">
        <span class="wf-num">2</span>
        <span>Optionally attach the raw 204-band TIFF for full reflectance plotting.</span>
      </div>
      <div class="wf-step">
        <span class="wf-num">3</span>
        <span>Click <strong>Analyse Cube</strong> to compute targets and spectral profile.</span>
      </div>
    </div>
  `;
}

async function runHsiAnalysis() {
  const analyseBtn = $("hsi-analyse-btn");
  const clearBtn = $("hsi-clear-btn");
  analyseBtn.disabled = true;
  clearBtn.disabled = true;
  analyseBtn.textContent = "Analysing...";

  $("hsi-stage").innerHTML = `
    <div class="loading-panel" style="min-height:220px;">
      <div class="loading-head">
        <span class="spinner"></span>
        <strong style="font-size:15px;">Running 3D-CNN + Swin Transformer regression...</strong>
      </div>
      <div class="progress-track"><div class="progress-fill" style="width:65%;"></div></div>
      <div class="skeleton sk-bar"></div>
      <div class="skeleton sk-line"></div>
    </div>
  `;

  const form = new FormData();
  const sampleVal = $("hsi-sample-select").value;
  const npyFile = $("hsi-npy-input").files[0];
  const tiffFile = $("hsi-tiff-input").files[0];

  if (npyFile) form.append("npy_file", npyFile);
  if (tiffFile) form.append("tiff_file", tiffFile);
  if (!npyFile && sampleVal) form.append("sample_id", sampleVal);

  try {
    const res = await fetch("/api/hsi", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "HSI analysis failed.");

    renderHsiResults(data);
  } catch (err) {
    $("hsi-stage").innerHTML = `<div class="error-banner"><strong>HSI Error:</strong> ${escapeHtml(err.message)}</div>`;
  } finally {
    analyseBtn.disabled = false;
    clearBtn.disabled = false;
    analyseBtn.textContent = "Analyse Cube";
  }
}

function renderHsiResults(data) {
  if (!data.predictions || !data.predictions.length) {
    renderHsiEmpty();
  } else {
    const kpiHtml = data.predictions
      .map((p) => {
        let rangeHtml = "";
        if (p.max > p.min) {
          const span = p.max - p.min;
          const pct = Math.max(0, Math.min(100, ((p.value - p.min) / span) * 100));
          const meanPct = Math.max(0, Math.min(100, ((p.mean - p.min) / span) * 100));
          rangeHtml = `
            <div class="range-track">
              <div class="range-mean" style="left:${meanPct.toFixed(1)}%;" title="Dataset mean: ${p.mean.toFixed(3)}"></div>
              <div class="range-pin" style="left:${pct.toFixed(1)}%;"></div>
            </div>
            <div class="range-labels">
              <span>Min ${p.min.toFixed(2)}</span>
              <span>Mean ${p.mean.toFixed(2)}</span>
              <span>Max ${p.max.toFixed(2)}</span>
            </div>
          `;
        }

        const gtHtml =
          p.actual !== null && p.actual !== undefined
            ? `<div class="gt-row">Actual: <strong>${p.actual.toFixed(4)}</strong> | Delta: <strong>${(p.value - p.actual >= 0 ? "+" : "") + (p.value - p.actual).toFixed(4)}</strong></div>`
            : "";

        return `
          <div class="kpi-card">
            <div class="section-kicker" style="margin-bottom:2px;">${escapeHtml(p.label)}</div>
            <div class="kpi-val-row">
              <span class="kpi-val">${p.value.toFixed(4)}</span>
              <span class="kpi-unit">${escapeHtml(p.unit)}</span>
            </div>
            <div class="kpi-desc">${escapeHtml(p.description)}</div>
            ${rangeHtml}
            ${gtHtml}
          </div>`;
      })
      .join("");

    $("hsi-stage").innerHTML = `
      <div class="diag-top">
        <div>
          <div class="section-kicker">Biochemical Telemetry</div>
          <h2 class="card-title" style="font-size:18px;">${escapeHtml(data.source_label)}</h2>
        </div>
        <div class="meta-strip" style="margin:0;">
          <span>Cube: <strong>${escapeHtml(data.cube_shape)}</strong></span>
          <span>Latency: <strong>${data.latency_ms.toFixed(0)} ms</strong></span>
        </div>
      </div>
      <div class="kpi-grid">${kpiHtml}</div>
    `;
  }

  if (data.spectrum) {
    renderSpectrumSvg(data.spectrum);
    $("hsi-spectrum-card").classList.remove("hidden");
  } else {
    $("hsi-spectrum-card").classList.add("hidden");
  }
}

function renderSpectrumSvg(spec) {
  const svg = $("spectrum-svg");
  $("spectrum-title").textContent = spec.title;

  const W = 900, H = 280;
  const padL = 54, padR = 20, padT = 20, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xs = spec.x;
  const ys = spec.y;
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  let minY = Math.min(...ys), maxY = Math.max(...ys);
  if (maxY === minY) {
    maxY += 1;
    minY -= 1;
  }
  const padY = (maxY - minY) * 0.08;
  minY -= padY;
  maxY += padY;

  const sx = (x) => padL + ((x - minX) / Math.max(1e-8, maxX - minX)) * plotW;
  const sy = (y) => padT + plotH - ((y - minY) / Math.max(1e-8, maxY - minY)) * plotH;

  const pts = xs.map((x, i) => `${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`);
  const linePath = `M ${pts.join(" L ")}`;
  const areaPath = `${linePath} L ${sx(xs[xs.length - 1]).toFixed(1)},${(padT + plotH).toFixed(1)} L ${sx(xs[0]).toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

  // 4 horizontal gridlines
  let gridHtml = "";
  for (let i = 0; i <= 4; i++) {
    const val = minY + ((maxY - minY) * i) / 4;
    const y = sy(val);
    gridHtml += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="4 4" />`;
    gridHtml += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="11" font-family="Consolas, monospace">${val.toFixed(2)}</text>`;
  }

  // X ticks
  let xTickHtml = "";
  for (let i = 0; i <= 5; i++) {
    const val = minX + ((maxX - minX) * i) / 5;
    const x = sx(val);
    xTickHtml += `<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#64748b" font-size="11" font-family="Consolas, monospace">${Math.round(val)}</text>`;
  }

  const dotsHtml =
    xs.length <= 40
      ? xs.map((x, i) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(ys[i]).toFixed(1)}" r="3.5" fill="#15803d" />`).join("")
      : "";

  svg.innerHTML = `
    ${gridHtml}
    ${xTickHtml}
    <path d="${areaPath}" fill="rgba(21, 128, 61, 0.12)" />
    <path d="${linePath}" fill="none" stroke="#15803d" stroke-width="2.2" />
    ${dotsHtml}
    <line id="spec-cross" x1="0" y1="${padT}" x2="0" y2="${padT + plotH}" stroke="#94a3b8" stroke-dasharray="3 3" visibility="hidden" />
    <circle id="spec-dot" cx="0" cy="0" r="5" fill="#15803d" stroke="#ffffff" stroke-width="2" visibility="hidden" />
    <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" id="spec-hit" />
  `;

  const hit = $("spec-hit");
  const cross = $("spec-cross");
  const dot = $("spec-dot");

  hit.addEventListener("pointermove", (e) => {
    const rect = svg.getBoundingClientRect();
    const viewX = ((e.clientX - rect.left) / rect.width) * W;
    const clampedX = Math.max(padL, Math.min(padL + plotW, viewX));
    const ratio = (clampedX - padL) / plotW;
    const idx = Math.min(xs.length - 1, Math.max(0, Math.round(ratio * (xs.length - 1))));
    const px = sx(xs[idx]);
    const py = sy(ys[idx]);
    cross.setAttribute("x1", px.toFixed(1));
    cross.setAttribute("x2", px.toFixed(1));
    cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", px.toFixed(1));
    dot.setAttribute("cy", py.toFixed(1));
    dot.setAttribute("visibility", "visible");
    $("spectrum-hover").textContent = `${spec.x_label}: ${xs[idx].toFixed(1)} | ${spec.y_label}: ${ys[idx].toFixed(4)}`;
  });

  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    dot.setAttribute("visibility", "hidden");
    $("spectrum-hover").textContent = "Hover chart to inspect";
  });
}

// ---------------------------------------------------------------------------
// Tab 3: System Diagnostics
// ---------------------------------------------------------------------------

function renderDiagnosticsTab(diag) {
  $("diagnostics-container").innerHTML = `
    <div class="diag-grid">
      <div class="card">
        <div class="section-kicker">Trained Models</div>
        <table class="data-table">
          <thead><tr><th>Pipeline</th><th>Architecture</th><th>Checkpoint</th></tr></thead>
          <tbody>
            <tr>
              <td><strong>RGB Classifier</strong></td>
              <td>EfficientNetV2-S (13 classes)</td>
              <td>${escapeHtml(diag.rgb_ckpt_summary)}</td>
            </tr>
            <tr>
              <td><strong>HSI Regressor</strong></td>
              <td>3D-CNN + Swin Tiny (3 targets)</td>
              <td>${escapeHtml(diag.hsi_ckpt_summary)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="card">
        <div class="section-kicker">Datasets</div>
        <table class="data-table">
          <thead><tr><th>Source</th><th>Modality</th><th>Scope</th></tr></thead>
          <tbody>
            <tr><td>Assam CSD</td><td>RGB</td><td>5 diseases + healthy</td></tr>
            <tr><td>Kaggle TeaLeafBD</td><td>RGB</td><td>7 classes</td></tr>
            <tr><td>Kaggle TeaLeafNet</td><td>RGB</td><td>8 classes</td></tr>
            <tr><td>HyperLeaf2024</td><td>204-band HSI</td><td>GrainWeight, Gsw, PhiPS2</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="section-kicker">Runtime Environment</div>
      <div class="meta-strip" style="margin-bottom:0;">
        <span>Device: <strong>${escapeHtml(diag.gpu_name)}</strong></span>
        <span>PyTorch: <strong>${escapeHtml(diag.torch_version)}</strong></span>
        <span>FastAPI: <strong>${escapeHtml(diag.fastapi_version)}</strong></span>
        <span>RGB Weights: <strong>${escapeHtml(diag.rgb_ckpt_path)}</strong></span>
        <span>HSI Weights: <strong>${escapeHtml(diag.hsi_ckpt_path)}</strong></span>
      </div>
    </div>
  `;
}

document.addEventListener("DOMContentLoaded", initApp);
