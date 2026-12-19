"use strict";

(() => {
  let lastLink = null;
  let highlight = null;
  let clearHighlight;

  function locate(node) {
    clearTimeout(clearHighlight);
    highlight?.classList.remove("guide-destination");
    if (!node.matches("button, input, select, summary, a, [tabindex]")) node.tabIndex = -1;
    node.focus({preventScroll: true});
    highlight = node.closest(".file-picker") || node;
    highlight.classList.add("guide-destination");
    highlight.scrollIntoView({block: "center", inline: "nearest"});
    clearHighlight = setTimeout(() => highlight.classList.remove("guide-destination"), 2400);
  }

  function sampleControl(prefix) {
    if (!$(prefix + "Enabled").checked || $(prefix + "Apply").disabled) return null;
    return ["Rows", "Seed"].map(field => $(prefix + field)).find(node => !node.validity.valid)
      || $(prefix + "Apply");
  }

  function dataSource() {
    if ($("dataset").value !== "upload") return $("useFile");
    const limit = $("fileLimitMiB");
    if (!limit.validity.valid || fileLimits.issue($("file").files[0])) return limit;
    if (!$("file").files.length) return $("file");
    if (!$("sheetWrap").hidden && !$("sheet").value) return $("sheet");
    return sampleControl("sample") || $("file");
  }

  function visitFeatures() {
    showView("data");
    $("roleEditor").open = true;
    locate($("roleEditor").querySelector("summary"));
  }

  function visitRun() {
    if ($("dataset").value === "upload") {
      const source = dataSource();
      if (source !== $("file")) return locate(source);
    }
    if (!profile) return locate(dataSource());
    if (!studies.features().length) return visitFeatures();
    if ($("target").getAttribute("aria-invalid") === "true") return locate($("target"));
    locate($("run").disabled ? $("modelChoices") : $("run"));
  }

  function visitResults(key) {
    if (!result) {
      showView("scores");
      $("summary").textContent = tr(
        "还没有评估结果。请选择数据和模型并点击「运行评估」，或从「历史实验」打开已有结果。",
        "No results yet. Choose data and models, then select Run comparison or open a result from Experiment history."
      );
      return visitRun();
    }
    if (key === "predictions") {
      showView("pred");
      return locate($("pred").querySelector("h2"));
    }
    showView("scores");
    if (key === "interpret" && $("resultModel")) {
      $("openInterpretation").click();
      return locate($("interpretContent").hidden ? $("interpretStart") : $("interpretMethod"));
    }
    if (key === "distribution" && !$("distributionView").disabled) {
      $("distributionView").checked = true;
      renderResult();
      return locate($("distributionView").closest("label"));
    }
    if (key === "metric" || key === "distribution") return locate($("rankMetric"));
    if (key === "reuse" && $("resultModel")) return locate($("resultModel"));
    locate($("scores").querySelector("h2"));
  }

  function visit(key) {
    if (key === "library" || key === "custom") {
      showSection("models");
      if (key === "custom" && !$("importArchitecture")) return locate($("openModelImport"));
      if (key === "custom") showModelImport(true);
      return locate($(key === "custom" ? "importArchitecture" : "modelSearch"));
    }
    if (key === "predict") {
      showSection("predict");
      const recipe = predictionPage.usingRecipe();
      const train = recipe ? null : $("predict-train").files[0];
      const test = $("predict-test").files[0];
      const limit = $("predictFileLimitMiB");
      if (!limit.validity.valid || fileLimits.issue(train) || fileLimits.issue(test)) return locate(limit);
      if (train) {
        if (!$("predict-train-sheets").hidden && !$("predict-train-sheet").value)
          return locate($("predict-train-sheet"));
        const sample = sampleControl("predictSample");
        if (sample) return locate(sample);
      }
      if (test && !$("predict-test-sheets").hidden && !$("predict-test-sheet").value)
        return locate($("predict-test-sheet"));
      return locate($(recipe || (train && !test) ? "predict-test" : "predict-train"));
    }
    if (key === "history") {
      showSection("experiments");
      return locate($("experiments").querySelector("h1"));
    }

    showSection("workbench");
    if (busy) return locate($("evaluationProgress").hidden ? $("workbench").querySelector(".intro") : $("evaluationProgress"));
    if (key === "inference" || key === "conformal") {
      $("evaluation").value = "inference";
      $("evaluation").dispatchEvent(new Event("change", {bubbles: true}));
      const method = key === "conformal" ? "split_conformal" : "tabcuq";
      if ($("intervalMethod").value !== method) {
        $("intervalMethod").value = method;
        $("intervalMethod").dispatchEvent(new Event("change", {bubbles: true}));
      }
      return locate($("intervalMethod"));
    }

    usePredictionSettings();
    if (["comparison", "predictions", "reuse", "distribution", "interpret"].includes(key))
      return visitResults(key);
    if (key === "tuning") {
      const controls = $("tuningSettings");
      controls.open = true;
      return locate(controls.querySelector("summary"));
    }
    if (key === "metric") return visitResults(key);
    const advanced = {
      advanced: "summary", split: "#splitMode",
      timeout: "#timeout"
    };
    if (advanced[key]) {
      $("advancedSettings").open = true;
      return locate($("advancedSettings").querySelector(advanced[key]));
    }

    showView("data");
    // Point to the source switch without clearing an upload or resetting a split.
    if (key === "example") return locate($($("examplePicker").hidden ? "useExampleData" : "dataset"));
    if (key === "upload" || !profile || ($("dataset").value === "upload" && evaluationSample.pending()))
      return locate(dataSource());
    if (key === "features") return visitFeatures();
    if (key === "target") return locate($("target"));
    if (key === "run") return visitRun();
    locate($("modelChoices"));
  }

  $("guide").addEventListener("click", event => {
    const link = event.target.closest("[data-guide]");
    if (!link) return;
    lastLink = link;
    visit(link.dataset.guide);
  });
  // Keep the original question open when returning via the Guide tab.
  document.querySelector('[data-section="guide"]').addEventListener("click", () => {
    if (lastLink?.getClientRects().length) locate(lastLink);
    lastLink = null;
  });
})();
