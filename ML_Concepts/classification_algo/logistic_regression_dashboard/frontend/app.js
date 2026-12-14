(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const CHART_W = 640;
  const CHART_H = 260;
  const PAD = { top: 12, right: 16, bottom: 24, left: 46 };

  const LOSS_TITLES = {
    logistic_regression: "Log loss (binary cross-entropy) per epoch",
    svm: "Hinge loss per epoch",
  };

  const seriesColorVar = (i) => `var(--series-${i + 1})`;
  const $ = (id) => document.getElementById(id);

  const form = $("train-form");
  const sweepForm = $("sweep-form");
  const modelSelect = $("model");
  const datasetSelect = $("dataset");
  const hyperparamsBox = $("hyperparams");
  const sweepParamSelect = $("sweep-param");
  const syntheticFields = $("synthetic-fields");
  const csvFields = $("csv-fields");
  const standardizeLabel = $("standardize-label");
  const testSplit = $("test-split");
  const testSplitValue = $("test-split-value");
  const errorBanner = $("error-banner");
  const trainButton = $("train-button");
  const sweepButton = $("sweep-button");
  const compareButton = $("compare-button");
  const cvForm = $("cv-form");
  const cvButton = $("cv-button");
  const cvAllButton = $("cv-all-button");
  const epochScrubber = $("epoch-scrubber");

  let catalog = {};
  let builtinDatasets = {};
  let lastResult = null;
  let compareRows = [];
  const savedParams = {}; // model -> hyperparameters last entered for it

  // ---------- startup ----------

  init();

  async function init() {
    try {
      const response = await fetch("/api/models");
      const payload = await response.json();
      catalog = payload.models;
      builtinDatasets = payload.builtin_datasets;
    } catch (err) {
      showError("Could not reach the backend: " + (err.message || err));
      return;
    }

    for (const [key, model] of Object.entries(catalog)) {
      modelSelect.appendChild(new Option(model.label, key));
    }
    modelSelect.value = "logistic_regression";

    for (const [key, label] of Object.entries(builtinDatasets)) {
      datasetSelect.appendChild(new Option(label, key));
    }
    [
      ["default_small", "Toy — 8 points (2D)"],
      ["default_blob", "Toy — 100-point blobs (2D)"],
      ["synthetic", "Generate synthetic (2D)"],
      ["csv", "Upload CSV"],
    ].forEach(([key, label]) => datasetSelect.appendChild(new Option(label, key)));
    onDatasetChange();

    buildHyperparamForm();
  }

  // ---------- form wiring ----------

  modelSelect.addEventListener("change", buildHyperparamForm);
  datasetSelect.addEventListener("change", onDatasetChange);
  sweepParamSelect.addEventListener("change", onSweepParamChange);

  testSplit.addEventListener("input", () => {
    testSplitValue.textContent = `${testSplit.value}%`;
  });

  epochScrubber.addEventListener("input", () => {
    if (lastResult) renderScrubberSnapshot(Number(epochScrubber.value));
  });

  function onDatasetChange() {
    const value = datasetSelect.value;
    syntheticFields.hidden = value !== "synthetic";
    csvFields.hidden = value !== "csv";
    standardizeLabel.hidden = value in builtinDatasets; // built-in sets are already scaled
  }

  function currentSpecs() {
    return catalog[modelSelect.value].params;
  }

  function buildHyperparamForm() {
    hyperparamsBox.innerHTML = "";
    for (const spec of currentSpecs()) {
      const label = document.createElement("label");
      label.dataset.param = spec.name;
      label.appendChild(document.createTextNode(spec.label));

      let input;
      if (spec.type === "choice") {
        input = document.createElement("select");
        spec.options.forEach((opt) => input.appendChild(new Option(opt, opt)));
        input.value = initialValue(spec);
      } else {
        input = document.createElement("input");
        input.type = "number";
        input.step = spec.step;
        input.min = spec.min;
        input.max = spec.max;
        input.value = initialValue(spec);
        input.required = true;
      }
      input.id = `hp-${spec.name}`;
      input.addEventListener("change", () => {
        savedParams[modelSelect.value] = collectHyperparams();
        updateConditionalParams();
      });
      label.appendChild(input);

      if (spec.hint) {
        const hint = document.createElement("span");
        hint.className = "hint";
        hint.textContent = spec.hint;
        label.appendChild(hint);
      }
      hyperparamsBox.appendChild(label);
    }
    updateConditionalParams();
  }

  function initialValue(spec) {
    const saved = savedParams[modelSelect.value];
    return saved && spec.name in saved ? saved[spec.name] : spec.default;
  }

  function isApplicable(spec) {
    if (!spec.when) return true;
    return Object.entries(spec.when).every(([name, allowed]) => {
      const input = $(`hp-${name}`);
      return input && allowed.includes(input.value);
    });
  }

  // Hide hyperparameters that don't apply (e.g. "degree" for a linear kernel) and rebuild
  // the sweep selector so only applicable ones can be swept.
  function updateConditionalParams() {
    for (const spec of currentSpecs()) {
      hyperparamsBox.querySelector(`[data-param="${spec.name}"]`).hidden = !isApplicable(spec);
    }

    const previous = sweepParamSelect.value;
    sweepParamSelect.innerHTML = "";
    for (const spec of currentSpecs().filter(isApplicable)) {
      sweepParamSelect.appendChild(new Option(spec.label, spec.name));
    }
    if ([...sweepParamSelect.options].some((o) => o.value === previous)) {
      sweepParamSelect.value = previous;
    } else {
      onSweepParamChange();
    }
  }

  function currentSweepSpec() {
    return currentSpecs().find((s) => s.name === sweepParamSelect.value);
  }

  function onSweepParamChange() {
    const spec = currentSweepSpec();
    if (!spec) return;
    $("sweep-range").hidden = spec.type === "choice";
    if (spec.type === "choice") return;

    // Sensible default range around the current default value.
    let from;
    let to;
    let scale = "linear";
    if (spec.min > 0 && spec.max / spec.min >= 100) {
      from = Math.max(spec.min, spec.default / 10);
      to = Math.min(spec.max, spec.default * 10);
      scale = "log";
    } else if (spec.type === "int") {
      from = spec.min;
      to = Math.min(spec.max, Math.max(spec.default * 3, spec.min + 10));
    } else {
      from = spec.min;
      to = spec.max;
    }
    $("sweep-from").value = from;
    $("sweep-to").value = to;
    $("sweep-scale").value = scale;
  }

  function collectHyperparams() {
    const values = {};
    for (const spec of currentSpecs()) {
      const input = $(`hp-${spec.name}`);
      values[spec.name] = spec.type === "choice" ? input.value : Number(input.value);
    }
    return values;
  }

  function buildRequest(extra) {
    const dataset = datasetSelect.value;
    const config = {
      model: modelSelect.value,
      hyperparams: collectHyperparams(),
      dataset,
      test_size: Number(testSplit.value) / 100,
      standardize: $("standardize").checked,
      ...extra,
    };

    if (dataset === "synthetic") {
      config.n_samples = parseInt($("n-samples").value, 10);
      config.separation = parseFloat($("separation").value);
      config.noise = parseFloat($("noise").value);
    }

    const formData = new FormData();
    formData.append("params", JSON.stringify(config));

    if (dataset === "csv") {
      const fileInput = $("csv-file");
      if (!fileInput.files.length) {
        throw new Error("Please choose a CSV file to upload.");
      }
      formData.append("file", fileInput.files[0]);
    }
    return formData;
  }

  async function post(url, body, button, busyText, idleText) {
    hideError();
    const buttons = [trainButton, sweepButton, compareButton, cvButton, cvAllButton];
    buttons.forEach((b) => (b.disabled = true));
    button.textContent = busyText;
    try {
      const response = await fetch(url, { method: "POST", body });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Request failed.");
      return payload;
    } finally {
      buttons.forEach((b) => (b.disabled = false));
      button.textContent = idleText;
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      const body = buildRequest({});
      const result = await post("/api/train", body, trainButton, "Training…", "Train model");
      renderResult(result);
    } catch (err) {
      showError(err.message || String(err));
    }
  });

  compareButton.addEventListener("click", async () => {
    try {
      savedParams[modelSelect.value] = collectHyperparams();
      const hyperparamsByModel = {};
      for (const name of Object.keys(catalog)) hyperparamsByModel[name] = savedParams[name] || {};
      const body = buildRequest({ hyperparams_by_model: hyperparamsByModel });
      const result = await post(
        "/api/compare", body, compareButton, "Training all models…", "Train all models & compare"
      );
      renderCompare(result);
    } catch (err) {
      showError(err.message || String(err));
    }
  });

  async function runCrossValidation(allModels, button, idleText) {
    try {
      savedParams[modelSelect.value] = collectHyperparams();
      const hyperparamsByModel = {};
      for (const name of Object.keys(catalog)) hyperparamsByModel[name] = savedParams[name] || {};
      const body = buildRequest({
        model: allModels ? "all" : modelSelect.value,
        hyperparams_by_model: hyperparamsByModel,
        folds: parseInt($("cv-folds").value, 10),
      });
      const result = await post("/api/cross_validate", body, button, "Cross-validating…", idleText);
      renderCrossValidation(result, allModels);
    } catch (err) {
      showError(err.message || String(err));
    }
  }

  cvForm.addEventListener("submit", (event) => {
    event.preventDefault();
    runCrossValidation(false, cvButton, "Cross-validate this model");
  });

  cvAllButton.addEventListener("click", () =>
    runCrossValidation(true, cvAllButton, "Cross-validate all models")
  );

  sweepForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const spec = currentSweepSpec();
    if (!spec) return;
    try {
      const sweep =
        spec.type === "choice"
          ? {}
          : {
              from: Number($("sweep-from").value),
              to: Number($("sweep-to").value),
              steps: Number($("sweep-steps").value),
              scale: $("sweep-scale").value,
            };
      const body = buildRequest({ sweep_param: spec.name, sweep });
      const result = await post("/api/sweep", body, sweepButton, "Sweeping…", "Run sweep");
      renderSweep(result);
    } catch (err) {
      showError(err.message || String(err));
    }
  });

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function hideError() {
    errorBanner.hidden = true;
  }

  // ---------- rendering a training run ----------

  function renderResult(result, detailNote) {
    lastResult = result;
    const title = $("detail-title");
    title.hidden = !detailNote;
    if (detailNote) title.textContent = `${catalog[result.model].label} — ${detailNote}`;
    const { history, train, test } = result;
    const hasHistory = !!history;

    $("stat-train-acc").textContent = formatPct(train.accuracy);
    $("stat-test-acc").textContent = formatPct(test.accuracy);
    $("stat-train-loss").textContent = hasHistory ? formatNumber(last(history.train_loss)) : "–";
    $("stat-test-loss").textContent =
      hasHistory && history.test_loss ? formatNumber(last(history.test_loss)) : "–";

    $("metrics-card").hidden = false;
    for (const [split, metrics] of [["train", train], ["test", test]]) {
      for (const key of ["accuracy", "precision", "recall", "f1", "roc_auc"]) {
        $(`m-${split}-${key}`).textContent =
          metrics[key] === null || metrics[key] === undefined ? "–" : metrics[key].toFixed(3);
      }
    }
    $("run-summary").textContent =
      `${catalog[result.model].label} · ${result.n_train} train / ${result.n_test} test samples · ` +
      `${result.n_features} features · fit in ${result.fit_seconds.toFixed(2)}s`;

    $("confusion-card").hidden = false;
    for (const split of ["train", "test"]) {
      const cm = result[split].confusion;
      for (const cell of ["tn", "fp", "fn", "tp"]) setText(`cm-${split}-${cell}`, cm[cell]);
    }

    $("no-history-note").hidden = hasHistory;
    for (const id of ["loss-card", "acc-card", "scrubber-card"]) $(id).hidden = !hasHistory;
    $("params-card").hidden = !(hasHistory && history.weights);

    if (!hasHistory) return;

    $("loss-title").textContent = LOSS_TITLES[result.model] || "Loss per epoch";
    renderChart("loss-chart", "loss-legend", "loss-tooltip", splitSeries(history, "loss", "loss"));
    renderChart("acc-chart", "acc-legend", "acc-tooltip", splitSeries(history, "accuracy", "accuracy"), {
      format: formatPct,
    });

    if (history.weights) {
      renderChart(
        "params-chart",
        "params-legend",
        "params-tooltip",
        buildParamSeries(history, result.feature_names)
      );
    }

    $("scrub-bias-tile").hidden = !history.bias;
    const epochs = history.train_loss.length;
    epochScrubber.min = "1";
    epochScrubber.max = String(epochs);
    epochScrubber.value = String(epochs);
    epochScrubber.disabled = false;
    renderScrubberSnapshot(epochs);
  }

  function splitSeries(history, metric, label) {
    const series = [{ label: `Train ${label}`, values: history[`train_${metric}`] }];
    if (history[`test_${metric}`]) {
      series.push({ label: `Test ${label}`, values: history[`test_${metric}`] });
    }
    return series;
  }

  function buildParamSeries(history, featureNames) {
    const nFeatures = history.weights[0].length;
    const series = [];
    if (nFeatures <= 2) {
      for (let f = 0; f < nFeatures; f++) {
        const label = featureNames && featureNames[f] ? `weight (${featureNames[f]})` : `weight ${f + 1}`;
        series.push({ label, values: history.weights.map((w) => w[f]) });
      }
    } else {
      series.push({
        label: "‖weights‖ (L2 norm)",
        values: history.weights.map((w) => Math.sqrt(w.reduce((s, v) => s + v * v, 0))),
      });
    }
    series.push({ label: "bias", values: history.bias });
    return series;
  }

  function renderScrubberSnapshot(epoch) {
    const idx = epoch - 1;
    const { history } = lastResult;
    const at = (key, fmt) => (history[key] ? fmt(history[key][idx]) : "–");
    setText("scrub-epoch", epoch);
    setText("scrub-train-loss", at("train_loss", formatNumber));
    setText("scrub-test-loss", at("test_loss", formatNumber));
    setText("scrub-train-acc", at("train_accuracy", formatPct));
    setText("scrub-test-acc", at("test_accuracy", formatPct));
    if (history.bias) setText("scrub-bias", formatNumber(history.bias[idx]));
  }

  // ---------- rendering a hyperparameter sweep ----------

  function renderSweep(sweep) {
    const { results, label } = sweep;
    $("sweep-card").hidden = false;
    $("sweep-title").textContent = `Sweep: ${label}`;

    const xLabels = results.map((r) => formatNumber(r.value));
    renderChart(
      "sweep-chart",
      "sweep-legend",
      "sweep-tooltip",
      [
        { label: "Train accuracy", values: results.map((r) => r.train_accuracy) },
        { label: "Test accuracy", values: results.map((r) => r.test_accuracy) },
      ],
      {
        format: formatPct,
        markers: true,
        xLabel: (i) => xLabels[i],
        pointTitle: (i) => `${label} = ${xLabels[i]}`,
      }
    );

    const best = results.reduce((b, r, i) => (r.test_accuracy > results[b].test_accuracy ? i : b), 0);
    const table = $("sweep-table");
    table.innerHTML = "";
    const head = table.createTHead().insertRow();
    ["Value", "Train acc", "Test acc", "Test F1", "Fit time"].forEach((h) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = h;
      head.appendChild(th);
    });
    const body = table.createTBody();
    results.forEach((r, i) => {
      const row = body.insertRow();
      if (i === best) row.className = "best-row";
      [
        formatNumber(r.value) + (i === best ? " ★" : ""),
        formatPct(r.train_accuracy),
        formatPct(r.test_accuracy),
        r.test_f1.toFixed(3),
        `${r.fit_seconds.toFixed(2)}s`,
      ].forEach((text) => (row.insertCell().textContent = text));
    });
  }

  // ---------- rendering the all-model comparison ----------

  function shortName(label) {
    return label.replace(/ \(.*\)/, "");
  }

  function renderCompare(payload) {
    const rows = payload.results.map((r) => ({
      ...r,
      n_features: payload.n_features,
    }));
    compareRows = rows;
    const ok = rows.filter((r) => !r.error);
    $("compare-card").hidden = false;

    const best = ok[0];
    const failed = rows.filter((r) => r.error);
    $("compare-summary").textContent = best
      ? `Best model: ${best.label} — ${formatPct(best.test.accuracy)} test accuracy ` +
        `(${payload.n_train} train / ${payload.n_test} test samples, ${payload.n_features} features).` +
        (failed.length ? ` ${failed.map((r) => r.label).join(", ")} failed.` : "")
      : "No model trained successfully.";

    renderBars(ok);

    const table = $("compare-table");
    table.innerHTML = "";
    const head = table.createTHead().insertRow();
    ["#", "Model", "Train acc", "Test acc", "Gap", "Precision", "Recall", "F1", "ROC-AUC", "Fit time"].forEach(
      (h) => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = h;
        head.appendChild(th);
      }
    );
    const body = table.createTBody();
    for (const r of rows) {
      const row = body.insertRow();
      if (r.error) {
        row.insertCell().textContent = "–";
        row.insertCell().textContent = r.label;
        const cell = row.insertCell();
        cell.colSpan = 8;
        cell.textContent = `Failed: ${r.error}`;
        continue;
      }
      row.className = "clickable-row" + (r.best ? " best-row" : "");
      row.title = "Click to see this model's loss and accuracy graphs";
      row.dataset.model = r.model;
      row.addEventListener("click", () => inspectModel(r.model, true));
      [
        r.best ? "★ 1" : String(r.rank),
        r.label,
        formatPct(r.train.accuracy),
        formatPct(r.test.accuracy),
        `${r.gap >= 0 ? "+" : ""}${(r.gap * 100).toFixed(1)}`,
        r.test.precision.toFixed(3),
        r.test.recall.toFixed(3),
        r.test.f1.toFixed(3),
        r.test.roc_auc === null ? "–" : r.test.roc_auc.toFixed(3),
        `${r.fit_seconds.toFixed(2)}s`,
      ].forEach((text, i) => {
        const cell = row.insertCell();
        cell.textContent = text;
        if (i === 1) cell.className = "left";
      });
    }
    if (best) inspectModel(best.model, false);
    $("compare-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Show a model from the last comparison in the detail area (no retraining) and load
  // the hyperparameters it was trained with into the sidebar.
  function inspectModel(name, scroll) {
    const row = compareRows.find((r) => r.model === name);
    if (!row || row.error) return;

    document.querySelectorAll("#compare-table tr.clickable-row").forEach((tr) => {
      tr.classList.toggle("selected-row", tr.dataset.model === name);
    });

    savedParams[name] = { ...row.params };
    modelSelect.value = name;
    buildHyperparamForm();

    renderResult(row, `rank ${row.rank} of ${compareRows.filter((r) => !r.error).length}` +
      (row.best ? " (best)" : "") + " · click another model above to switch");
    if (scroll) $("detail-title").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Grouped bars (train vs test accuracy per model), best model first.
  // opts: { svg, legend, tooltip, testName } — row.test.std (optional) draws a ±std whisker.
  function renderBars(rows, opts = {}) {
    const svg = $(opts.svg || "compare-chart");
    const legend = $(opts.legend || "compare-legend");
    const tooltip = $(opts.tooltip || "compare-tooltip");
    const testName = opts.testName || "Test";
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    legend.innerHTML = "";
    ["Train accuracy", `${testName} accuracy`].forEach((label, i) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = seriesColorVar(i);
      item.appendChild(swatch);
      item.appendChild(document.createTextNode(label));
      legend.appendChild(item);
    });
    if (!rows.length) return;

    const innerW = CHART_W - PAD.left - PAD.right;
    const innerH = CHART_H - PAD.top - PAD.bottom - 8;
    const yFor = (v) => PAD.top + 8 + innerH - v * innerH;

    [0, 0.5, 1].forEach((v) => {
      svg.appendChild(line(PAD.left, yFor(v), CHART_W - PAD.right, yFor(v), v === 0 ? "baseline" : "gridline"));
      svg.appendChild(textEl(PAD.left - 6, yFor(v) + 3, formatPct(v), "end"));
    });

    const groupW = innerW / rows.length;
    const barW = Math.min(34, groupW * 0.3);
    const gap = 2;
    rows.forEach((r, g) => {
      const cx = PAD.left + groupW * (g + 0.5);
      [r.train.accuracy, r.test.accuracy].forEach((v, i) => {
        const x = cx + (i === 0 ? -barW - gap / 2 : gap / 2);
        const rect = document.createElementNS(SVG_NS, "rect");
        rect.setAttribute("x", x);
        rect.setAttribute("y", yFor(v));
        rect.setAttribute("width", barW);
        rect.setAttribute("height", Math.max(0, yFor(0) - yFor(v)));
        rect.setAttribute("rx", 3);
        rect.setAttribute("fill", seriesColorVar(i));
        if (r.best && i === 1) {
          rect.setAttribute("stroke", "var(--text-primary)");
          rect.setAttribute("stroke-width", 2);
        }
        svg.appendChild(rect);
        svg.appendChild(textEl(x + barW / 2, yFor(v) - 3, `${(v * 100).toFixed(0)}`, "middle"));
        if (i === 1 && r.test.std) {
          const mid = x + barW / 2;
          const lo = Math.max(0, v - r.test.std);
          const hi = Math.min(1, v + r.test.std);
          const whisker = line(mid, yFor(hi), mid, yFor(lo), "crosshair");
          whisker.removeAttribute("class");
          whisker.setAttribute("stroke", "var(--text-primary)");
          whisker.setAttribute("stroke-width", 1.5);
          svg.appendChild(whisker);
        }
      });
      svg.appendChild(
        textEl(cx, CHART_H - PAD.bottom + 16, (r.best ? "★ " : "") + shortName(r.label), "middle")
      );

      const hit = document.createElementNS(SVG_NS, "rect");
      hit.setAttribute("x", PAD.left + groupW * g);
      hit.setAttribute("y", PAD.top);
      hit.setAttribute("width", groupW);
      hit.setAttribute("height", CHART_H - PAD.top - PAD.bottom);
      hit.setAttribute("fill", "transparent");
      hit.addEventListener("mousemove", () => {
        tooltip.hidden = false;
        tooltip.style.left = `${(cx / CHART_W) * 100}%`;
        tooltip.style.top = `${(yFor(Math.max(r.train.accuracy, r.test.accuracy)) / CHART_H) * 100}%`;
        tooltip.textContent = "";
        [
          r.label,
          `Train: ${formatPct(r.train.accuracy)}`,
          `${testName}: ${formatPct(r.test.accuracy)}` +
            (r.test.std ? ` ± ${(r.test.std * 100).toFixed(1)}` : ""),
        ].forEach(
          (text, i) => {
            if (i) tooltip.appendChild(document.createElement("br"));
            tooltip.appendChild(document.createTextNode(text));
          }
        );
      });
      hit.addEventListener("mouseleave", () => (tooltip.hidden = true));
      svg.appendChild(hit);
    });
  }

  // ---------- rendering cross-validation ----------

  function renderCrossValidation(payload, allModels) {
    const rows = payload.results;
    const ok = rows.filter((r) => !r.error);
    const k = payload.k;
    $("cv-card").hidden = false;
    $("cv-title").textContent = allModels
      ? `${k}-fold cross-validation — all models`
      : `${k}-fold cross-validation — ${rows[0].label}`;

    const pct = (v) => `${(v * 100).toFixed(1)}%`;
    if (!ok.length) {
      $("cv-summary").textContent = `Cross-validation failed: ${rows[0] ? rows[0].error : "no results"}`;
      return;
    }
    const best = ok[0];
    const capNote =
      payload.k_requested > k
        ? ` K=${payload.k_requested} exceeds the ${payload.n_samples} rows, so it ran as leave-one-out (K=${k}).`
        : "";
    $("cv-summary").textContent = allModels
      ? `Best by cross-validation: ${best.label} — ${pct(best.mean)} ± ${(best.std * 100).toFixed(1)} mean validation accuracy ` +
        `over ${k} folds (${payload.n_samples} samples).${capNote}`
      : `${best.label}: ${pct(best.mean)} ± ${(best.std * 100).toFixed(1)} mean validation accuracy over ${k} folds ` +
        `(${payload.n_samples} samples). Bars below show each fold.${capNote}`;

    const chartRows = allModels
      ? ok.map((r) => ({
          label: r.label,
          best: r.best,
          train: { accuracy: r.train_mean },
          test: { accuracy: r.mean, std: r.std },
        }))
      : best.fold_scores.map((v, i) => ({
          label: `Fold ${i + 1}`,
          best: false,
          train: { accuracy: best.train_scores[i] },
          test: { accuracy: v },
        }));
    renderBars(chartRows, {
      svg: "cv-chart", legend: "cv-legend", tooltip: "cv-tooltip", testName: "Validation",
    });

    const table = $("cv-table");
    table.innerHTML = "";
    const head = table.createTHead().insertRow();
    ["#", "Model", "Mean val acc", "± Std", "Mean train acc", "Gap", "Fold accuracies", "Time"].forEach((h) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = h;
      head.appendChild(th);
    });
    const body = table.createTBody();
    for (const r of rows) {
      const row = body.insertRow();
      if (r.error) {
        row.insertCell().textContent = "–";
        row.insertCell().textContent = r.label;
        const cell = row.insertCell();
        cell.colSpan = 6;
        cell.textContent = `Failed: ${r.error}`;
        continue;
      }
      if (r.best && allModels) row.className = "best-row";
      const gap = r.train_mean - r.mean;
      [
        allModels ? (r.best ? "★ 1" : String(r.rank)) : "1",
        r.label,
        pct(r.mean),
        `${(r.std * 100).toFixed(1)}`,
        pct(r.train_mean),
        `${gap >= 0 ? "+" : ""}${(gap * 100).toFixed(1)}`,
        r.fold_scores.map((v) => (v * 100).toFixed(1)).join(" · "),
        `${r.fit_seconds.toFixed(1)}s`,
      ].forEach((text, i) => {
        const cell = row.insertCell();
        cell.textContent = text;
        if (i === 1 || i === 6) cell.className = "left";
      });
    }
    $("cv-hint").textContent =
      "Std is the spread of accuracy across folds: a small std means the model is stable, a large one means its result depends heavily on which rows it saw. " +
      "Unlike the single train/test split, every row is used for validation exactly once.";
    $("cv-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------- helpers ----------

  function last(arr) {
    return arr[arr.length - 1];
  }

  function setText(id, value) {
    $(id).textContent = String(value);
  }

  function formatNumber(v) {
    if (typeof v === "string") return v;
    if (v === undefined || v === null || Number.isNaN(v)) return "–";
    const abs = Math.abs(v);
    if (abs !== 0 && (abs < 0.001 || abs >= 100000)) return v.toExponential(2);
    return Number(v.toFixed(4)).toString();
  }

  function formatPct(v) {
    if (v === undefined || v === null || Number.isNaN(v)) return "–";
    return `${(v * 100).toFixed(1)}%`;
  }

  // ---------- hand-rolled SVG line charts ----------
  // opts: { format(v), markers, xLabel(i), pointTitle(i) }

  function renderChart(svgId, legendId, tooltipId, series, opts = {}) {
    const svg = $(svgId);
    const legend = $(legendId);
    const tooltip = $(tooltipId);
    const format = opts.format || formatNumber;
    const xLabel = opts.xLabel || ((i) => `epoch ${i + 1}`);
    const pointTitle = opts.pointTitle || ((i) => `epoch ${i + 1}`);

    while (svg.firstChild) svg.removeChild(svg.firstChild);
    legend.innerHTML = "";

    const n = series[0].values.length;
    let min = Infinity;
    let max = -Infinity;
    for (const s of series) {
      for (const v of s.values) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (min === max) {
      min -= 1;
      max += 1;
    }
    const yPad = (max - min) * 0.08;
    min -= yPad;
    max += yPad;
    if (format === formatPct) {
      // accuracy can't leave 0-100%
      min = Math.max(0, min);
      max = Math.min(1, max);
    }

    const innerW = CHART_W - PAD.left - PAD.right;
    const innerH = CHART_H - PAD.top - PAD.bottom;

    const xFor = (i) => PAD.left + (n === 1 ? innerW / 2 : (i / (n - 1)) * innerW);
    const yFor = (v) => PAD.top + innerH - ((v - min) / (max - min)) * innerH;

    // gridlines + y-axis labels (min / mid / max)
    [min, (min + max) / 2, max].forEach((val) => {
      const y = yFor(val);
      svg.appendChild(line(PAD.left, y, CHART_W - PAD.right, y, "gridline"));
      svg.appendChild(textEl(PAD.left - 6, y + 3, format(val), "end"));
    });

    // baseline + x-axis labels (every point when few, otherwise first/last)
    svg.appendChild(line(PAD.left, CHART_H - PAD.bottom, CHART_W - PAD.right, CHART_H - PAD.bottom, "baseline"));
    const tickIdx = n <= 10 ? [...Array(n).keys()] : [0, n - 1];
    tickIdx.forEach((i) => {
      const anchor = n > 10 ? (i === 0 ? "start" : "end") : "middle";
      svg.appendChild(textEl(xFor(i), CHART_H - PAD.bottom + 16, xLabel(i), anchor));
    });

    const hoverGroup = document.createElementNS(SVG_NS, "g");
    hoverGroup.setAttribute("visibility", "hidden");

    series.forEach((s, i) => {
      const color = seriesColorVar(i);
      const points = s.values.map((v, idx) => `${xFor(idx)},${yFor(v)}`).join(" ");
      const polyline = document.createElementNS(SVG_NS, "polyline");
      polyline.setAttribute("points", points);
      polyline.setAttribute("class", "series-line");
      polyline.setAttribute("stroke", color);
      svg.appendChild(polyline);

      if (opts.markers) {
        s.values.forEach((v, idx) => {
          const marker = document.createElementNS(SVG_NS, "circle");
          marker.setAttribute("cx", xFor(idx));
          marker.setAttribute("cy", yFor(v));
          marker.setAttribute("r", 3.5);
          marker.setAttribute("fill", color);
          marker.setAttribute("class", "hover-dot");
          svg.appendChild(marker);
        });
      }

      const legendItem = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = color;
      legendItem.appendChild(swatch);
      legendItem.appendChild(document.createTextNode(s.label));
      legend.appendChild(legendItem);

      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("r", 4);
      dot.setAttribute("fill", color);
      dot.setAttribute("class", "hover-dot");
      hoverGroup.appendChild(dot);
    });

    const crosshair = line(0, PAD.top, 0, CHART_H - PAD.bottom, "crosshair");
    hoverGroup.insertBefore(crosshair, hoverGroup.firstChild);
    svg.appendChild(hoverGroup);

    const hitArea = document.createElementNS(SVG_NS, "rect");
    hitArea.setAttribute("x", PAD.left);
    hitArea.setAttribute("y", PAD.top);
    hitArea.setAttribute("width", innerW);
    hitArea.setAttribute("height", innerH);
    hitArea.setAttribute("fill", "transparent");
    svg.appendChild(hitArea);

    hitArea.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / rect.width) * CHART_W;
      const idx = n === 1 ? 0 : Math.round(((relX - PAD.left) / innerW) * (n - 1));
      const clamped = Math.max(0, Math.min(n - 1, idx));
      const x = xFor(clamped);

      hoverGroup.setAttribute("visibility", "visible");
      crosshair.setAttribute("x1", x);
      crosshair.setAttribute("x2", x);

      const dots = hoverGroup.querySelectorAll("circle");
      dots.forEach((dot, i) => {
        dot.setAttribute("cx", x);
        dot.setAttribute("cy", yFor(series[i].values[clamped]));
      });

      tooltip.hidden = false;
      tooltip.style.left = `${(x / CHART_W) * 100}%`;
      tooltip.style.top = `${(yFor(series[0].values[clamped]) / CHART_H) * 100}%`;
      tooltip.textContent = "";
      tooltip.appendChild(document.createTextNode(pointTitle(clamped)));
      series.forEach((s) => {
        tooltip.appendChild(document.createElement("br"));
        tooltip.appendChild(document.createTextNode(`${s.label}: ${format(s.values[clamped])}`));
      });
    });

    hitArea.addEventListener("mouseleave", () => {
      hoverGroup.setAttribute("visibility", "hidden");
      tooltip.hidden = true;
    });
  }

  function textEl(x, y, content, anchor) {
    const text = document.createElementNS(SVG_NS, "text");
    text.setAttribute("x", x);
    text.setAttribute("y", y);
    text.setAttribute("text-anchor", anchor);
    text.setAttribute("class", "axis-label");
    text.textContent = content;
    return text;
  }

  function line(x1, y1, x2, y2, className) {
    const el = document.createElementNS(SVG_NS, "line");
    el.setAttribute("x1", x1);
    el.setAttribute("y1", y1);
    el.setAttribute("x2", x2);
    el.setAttribute("y2", y2);
    el.setAttribute("class", className);
    return el;
  }
})();
