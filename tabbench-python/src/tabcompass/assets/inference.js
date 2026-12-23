"use strict";

const isConformal = settings => settings?.method === "split_conformal";
const conformalMode = () => $("intervalMethod")?.value === "split_conformal";
const intervalName = settings => isConformal(settings) ? "Split Conformal" : "TabCUQ";
const cuqList = value => Array.isArray(value) ? value : [value];
// Keep server capabilities separate from the visible choices. A model that
// is absent from the shared list must still be discoverable in the library.
const cuqSupported = new Set(Array.from(document.querySelectorAll("#inferenceChoices input"), input => input.value));
const cuqSupports = id => cuqSupported.has(id);
const cuqModelSelection = () => Array.from($("inferenceChoices").querySelectorAll("input:checked"), input => input.value);
const cuqModelName = id => id === "kernel" ? tr("高斯核回归", "Gaussian kernel regression") : modelName(id, "regression");
const cuqAccelerated = new Set(Array.from(document.querySelectorAll("#inferenceModel input[data-accelerated]"), item => item.value));
function updateCuqChoices() {
  renderModelOptions("inference", $("inferenceChoices"), "foldInferenceModels", "regression", id => {
    if (!cuqSupports(id)) return {blocked:true, reason:tr("不支持区间估计", "Intervals unavailable")};
    const state = inferenceAvailability;
    if (id === "kernel" || !state || state.pending) return {};
    // A failed status request must not strand a checked model behind a disabled control.
    if (state.failed) return {reason:tr("状态未知", "Unknown")};
    const status = state.statuses?.[id];
    if (status?.ready) return {};
    const reason = status?.requires_platform ? tr("环境不兼容", "Incompatible platform") :
      tr("需准备回归版本", "Set up for regression");
    return {blocked:true, reason};
  });
  $("inferenceDevice").disabled = !cuqModelSelection().some(id => cuqAccelerated.has(id));
}
const cuqTokens = () => $("contextSize").value.split(/[\s,，]+/).filter(Boolean);

// Inference always needs regression weights, even when the evaluation form
// in the other mode still points at a classification dataset.
let inferenceAvailability = null;
function cuqSetupIssue() {
  const device = $("inferenceDevice").value || "auto";
  const extras = modelList.ids().filter(cuqSupports).filter(id => catalogAdapters.get(id)?.adapter === "optional" ||
    ["xgboost","catboost","mlp","tabm"].includes(id));
  const key = device + "-" + setupRevision + "-" + extras.join(",");
  if (inferenceAvailability?.key !== key) {
    const state = inferenceAvailability = {key, pending:true};
    updateCuqChoices();
    const query = new URLSearchParams({task:"regression",device,scope:"inference"});
    extras.forEach(id => query.append("selected", id));
    api("/models?" + query)
      .then(payload => { state.statuses = payload.statuses; })
      .catch(() => { state.failed = true; })
      .finally(() => {
        state.pending = false;
        if (inferenceAvailability !== state) return;
        updateCuqChoices();
        if ($("evaluation").value === "inference") runEnabled();
      });
  }
  if (!cuqModelSelection().some(id => id !== "kernel")) return "";
  if (inferenceAvailability.pending) return tr("正在检查回归模型环境…", "Checking regression model availability…");
  if (inferenceAvailability.failed)
    return tr("无法确认回归模型状态，请在模型库中重新检查。", "Open the model library to retry the availability check.");
  return "";
}

function toggleCuqSize(event) {
  if (event.target.tagName !== "BUTTON") return;
  const size = Number(event.target.value);
  const sizes = new Set(cuqTokens().map(Number).filter(n => Number.isInteger(n) && n >= 5 && n <= 2000));
  if (sizes.has(size)) sizes.delete(size);
  else sizes.add(size);
  $("contextSize").value = [...sizes].sort((a, b) => a - b).join(", ");
  $("contextSize").dispatchEvent(new Event("input", {bubbles: true}));
}

const realCuq = () => $("evaluation").value === "inference";

const manualCuq = () => realCuq() && $("cuqQueryMode").value === "manual";

function syncQueryControls() {
  const real = realCuq(), manual = manualCuq();
  $("cuqTargetHelp").hidden = $("querySetting").hidden = !real;
  $("cuqRandomSetting").hidden = $("cuqQuerySize").disabled = !real || manual;
  $("cuqManualSetting").hidden = $("cuqQueryRows").disabled = !manual;
  $("cuqRowPicker").hidden = !manual || !profile;
}

function parseCuqRows(text) {
  const rows = new Set(), invalid = tr("请输入行号或升序范围，例如 2, 5, 8-10。", "Enter row numbers or ascending ranges, e.g. 2, 5, 8-10.");
  const limit = profile?.original_n ?? profile?.n;
  const tooMany = tr("每次最多指定 2000 行。", "Select at most 2000 rows per run.");
  const tokens = text.trim().replace(/(\d)\s*[-–—]\s*(?=\d)/g, "$1-").split(/[\s,，、]+/);
  if (!text.trim()) return {rows};
  for (const token of tokens) {
    if (!/^\d{1,15}(-\d{1,15})?$/.test(token)) return {issue:invalid};
    const [first, last=first] = token.split("-").map(Number);
    if (first < 1 || last < first) return {issue:invalid};
    if (last > limit) return {issue:tr("请输入 1 至 " + limit + " 之间的原始行号。", "Choose source rows from 1 to " + limit + ".")};
    if (last - first + 1 > 2000 - rows.size) return {issue:tooMany};
    for (let i=first; i<=last; i++) {
      if (rows.has(i)) return {issue:tr("第 " + i + " 行重复，请检查行号和范围。", "Row " + i + " appears more than once. Check for overlapping ranges.")};
      rows.add(i);
    }
  }
  return {rows};
}

function setCuqRows(rows) {
  const input = $("cuqQueryRows");
  input.value = Array.from(rows).join(", ");
  input.dispatchEvent(new Event("input", {bubbles:true}));
}

// Use only the existing preview. The entire table stays out of the browser.
let cuqPreviewKey;
function renderCuqRows() {
  const holder = $("cuqRowPreview"), input = $("cuqQueryRows");
  const {rows, issue} = parseCuqRows(input.value);
  const features = studies.features().slice(0, 12);
  const key = JSON.stringify([lang, profile.fingerprint, features]);
  if (cuqPreviewKey !== key) {
    cuqPreviewKey = key;
    const n = profile.rows.length;
    $("cuqPreviewHint").textContent = tr("预览前 " + n + " 行，最多显示 12 个特征。其余记录可直接输入原始行号。",
      "Preview of the first " + n + " rows and up to 12 features. Enter source row numbers to select other rows.");
    table("cuqRowPreview", [tr("原始行号", "Source row"), ...features],
      profile.rows.map(row => ["", ...features.map(c => row[c])]));
    Array.from(holder.querySelectorAll("tbody tr")).forEach((row, i) => {
      const label = el("label"), check = el("input"), number = profile.row_numbers[i];
      check.type = "checkbox";
      check.value = number;
      check.setAttribute("aria-label", tr("第 " + number + " 行", "Row " + number));
      check.onchange = () => {
        const selection = parseCuqRows(input.value).rows;
        if (!selection) return;
        if (check.checked) selection.add(number);
        else selection.delete(number);
        setCuqRows(selection);
      };
      label.append(check, String(number));
      row.cells[0].append(label);
    });
  }
  for (const check of holder.querySelectorAll("input")) {
    check.checked = Boolean(rows?.has(Number(check.value)));
    check.disabled = Boolean(issue) || (!check.checked && rows?.size >= 2000);
    check.closest("tr").classList.toggle("selected", check.checked);
  }
  $("cuqClearRows").disabled = !input.value;
  $("cuqPickedCount").textContent = rows?.size ? tr(" · 已选 " + rows.size + " 行", " · " + rows.size + " selected") : "";
  return {rows,issue};
}

function calibrationPlan() {
  const requested = $("calibrationSize")?.value;
  const level = Math.round(Number($("inferenceConfidence").value) * 100);
  const min = {90:9, 95:19, 99:99}[level];
  return {level, min, reserve: requested ? Number(requested) : min, automatic: !requested};
}

function calibrationIssue() {
  if (!conformalMode()) return "";
  const {level, min, automatic} = calibrationPlan(), field = $("calibrationSize");
  field.min = min;
  field.placeholder = tr("自动", "Auto");
  const issue = field.validity.valid ? "" : tr(
    level + "% 预测区间需 " + min + " 至 2000 行校准数据。请填写整数或留空自动分配。",
    "For " + level + "% coverage, use " + min + "–2000 calibration rows or leave blank for automatic allocation.");
  field.setAttribute("aria-invalid", String(Boolean(issue)));
  $("calibrationHelp").classList.toggle("issue", Boolean(issue));
  $("calibrationHelp").textContent = issue || (automatic ?
    tr("自动留出最多 100 行用于校准，至少需 " + min + " 行。校准行不计入训练样本量。",
       "Auto reserves up to 100 calibration rows, at least " + min + ". They are separate from training rows.") :
    tr("校准行用于计算预测误差，不参与模型拟合。", "Calibration rows measure prediction errors and stay out of training."));
  return issue;
}

function cuqDataIssue(sizes) {
  const upload = $("dataset").value === "upload";
  const target = profile?.targets?.[$("target").value];
  $("cuqQueryHelp").textContent = "";
  $("cuqQueryHelp").classList.remove("issue");
  $("cuqQueryRows").removeAttribute("aria-invalid");
  syncQueryControls();
  const selected = manualCuq() && profile ? renderCuqRows() : null;
  $("cuqTargetHelp").textContent = tr("请选择数值型目标列。", "Choose a numeric target column.");
  if (loading) return tr("正在读取数据…", "Reading data…");
  if (upload && fileLimits.issue($("file").files[0])) return fileLimits.issue($("file").files[0]);
  if (evaluationSample.pending())
    return tr("请应用抽样或取消勾选「随机抽样」。", "Apply the sample or clear Random sample.");
  if (profile && !target) return $("cuqTargetHelp").textContent;
  if (!target)
    return tr("请先选择数据集或上传文件。", "Choose a dataset or upload a file.");
  if (!target.finite_numeric) {
    $("cuqTargetHelp").textContent = tr("当前目标列含非数值。请选择数值列或回归数据集。", "This target has nonnumeric values. Choose a numeric column or a regression dataset.");
    return $("cuqTargetHelp").textContent;
  }
  $("cuqTargetHelp").textContent = tr(target.rows + " 行目标值可用 · " + studies.features().length + " 个特征",
    target.rows + " observed targets · " + studies.features().length + " features");
  if (!studies.features().length) return tr("请至少勾选一个特征。", "Select at least one feature.");
  const split = conformalMode(), plan = calibrationPlan(), reserve = split ? plan.reserve : 0;
  const fit = sizes.size ? Math.max(...sizes) : 0;
  if (selected) {
    const count = selected.rows?.size || 0;
    const available = Math.min(target.rows, profile.n - count);
    const issue = selected.issue || (!count ? tr("请至少指定一行。", "Select at least one row.") :
      split && fit && fit + reserve > available ? tr(
        "指定行之外至少需要 " + (fit + reserve) + " 行已知目标值。请减少训练或查询行数。",
        "Keep at least " + (fit + reserve) + " labelled rows outside the selection. Reduce the training or query size.") :
      sizes.size && Math.max(...sizes) > available ?
        tr("剩余样本不足，请减少指定行数或上下文样本量。", "Too few rows remain. Select fewer rows or reduce the context size.") : "");
    if (issue) {
      $("cuqQueryRows").setAttribute("aria-invalid", String(Boolean(count || selected.issue)));
      $("cuqQueryHelp").classList.toggle("issue", Boolean(count || selected.issue));
      $("cuqQueryHelp").textContent = issue;
      return issue;
    }
    $("cuqQueryHelp").textContent = tr("已指定 " + count + " 行。按输入顺序输出。目标值可为空，指定行不参与" + (split ? "训练或校准。" : "训练。"),
      count + (count === 1 ? " row selected." : " rows selected.") + " Rows stay in order, may have missing targets and are excluded from " + (split ? "training and calibration." : "training.")) +
      (profile.sample_rows ? tr(" 仅可选取本次样本中的原始行号。", " Use only source rows included in the current sample.") : "");
    return "";
  }
  if (!$("cuqQuerySize").checkValidity()) return tr("查询行数上限应为 1 至 2000 的整数。", "Enter a query limit from 1 to 2000.");
  if (sizes.size) {
    const rows = Math.min(target.rows - fit - reserve, Number($("cuqQuerySize").value));
    if (split) {
      if (rows < 1) {
        const limit = target.rows - reserve - 1;
        return limit >= 5 ? tr("请将训练样本量减至 " + limit + " 或以下，需另留 " + reserve + " 行校准及至少 1 行预测。",
          "Use at most " + limit + " training rows to leave " + reserve + " for calibration and at least one for prediction.") :
          tr("校准和预测所需的行数不足。请降低目标覆盖率或选择更大的数据集。",
            "Too few rows for calibration and prediction. Lower the target coverage or choose a larger dataset.");
      }
      const m = plan.automatic ? Math.min(100, target.rows - fit - rows) : reserve;
      $("cuqQueryHelp").textContent = tr("随机留出 " + rows + " 行预测，另留 " + m + " 行校准。两组均不参与训练。",
        "Reserve " + rows + " rows for prediction and " + m + " for calibration. Neither set is used for training.");
      return "";
    }
    if (rows < 1) return tr("请减少上下文样本量，至少保留一行用于查询。", "Reduce the context size to leave at least one query row.");
    $("cuqQueryHelp").textContent = tr("随机留出 " + rows + " 行计算区间。留出的记录不参与拟合。",
      rows + " randomly selected rows will be held out for intervals and excluded from fitting.");
  }
  return "";
}

function reuseCounts({reused, runs, skipped}) {
  const parts = [tr("复用 " + reused + " 组", reused + " reused"), tr("本次计算 " + runs + " 组", runs + " to compute")];
  if (skipped) parts.push(tr("保留 " + skipped + " 组原失败记录", skipped === 1 ? "1 previous failure kept" : skipped + " previous failures kept"));
  return parts.join(" · ");
}

// Preview only. The server checks the saved record, data fingerprint and rows
// again on submission. No interval values are accepted from the browser.
function intervalReusePlan() {
  const result = inferenceResult, old = result?._settings;
  if (!realCuq() || !result?.experiment_id || old?.scenario !== "real" ||
      (result._savedVersion && result._savedVersion !== $("cuqReusePanel").dataset.version) ||
      !profile || profile.fingerprint !== result.source?.fingerprint || result.source.dataset !== $("dataset").value)
    return null;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const requestedRows = manualCuq() ? [...(parseCuqRows($("cuqQueryRows").value).rows || [])] : null;
  const sizes = [...new Set(cuqTokens().map(Number))];
  const split = conformalMode();
  if (split !== isConformal(old) || old.target !== $("target").value ||
      !same(old.features, studies.features()) || old.seed !== Number($("inferenceSeed").value) ||
      old.device !== ($("inferenceDevice").disabled ? "auto" : $("inferenceDevice").value) ||
      old.confidence !== Number($("inferenceConfidence").value) ||
      !same([...cuqList(old.context_size)].sort(), [...sizes].sort()) ||
      !same(old.query_rows ?? null, requestedRows) ||
      (!requestedRows && old.query_size !== Number($("cuqQuerySize").value)) ||
      (split ? old.calibration_size !== (Number($("calibrationSize").value) || null) :
        old.bootstrap !== Number($("wildBoot").value))) return null;
  const models = cuqModelSelection(), adding = models.some(m => !cuqList(old.model).includes(m));
  const existing = (result.results || [result]).filter(r => models.includes(r.model));
  const reused = existing.filter(r => r.curve?.length).length;
  const skipped = adding ? existing.length - reused : 0;
  const runs = sizes.length * models.length - reused - skipped;
  return reused || skipped ? {id:result.experiment_id, reused, skipped, runs, adding} : null;
}

function showIntervalReuse() {
  const plan = intervalReusePlan(), reuse = $("cuqReuse");
  $("cuqReusePanel").hidden = !plan;
  const label = $("run").firstElementChild;
  label.textContent = conformalMode() ? tr("后台计算预测区间", "Run Split Conformal") :
    tr("后台运行 TabCUQ", "Run TabCUQ in background");
  if (!plan) {
    if (inferenceResult?.experiment_id && inferenceResult.scenario === "real" && profile && !loading) {
      $("cuqReusePanel").hidden = false;
      reuse.closest("label").hidden = true;
      $("cuqReuseNote").textContent = tr("当前选择与原结果不匹配，将重新计算全部勾选项。",
        "These selections do not match the saved results. All selected models will run.");
    }
    return true;
  }
  reuse.closest("label").hidden = false;
  const note = $("cuqReuseNote");
  if (!reuse.checked) {
    note.textContent = tr("将重新计算所有勾选的模型。", "All selected models will run again.");
    return true;
  }
  if (!plan.runs) {
    note.textContent = tr("已有全部结果。添加模型可继续比较，取消复用可重新计算。",
      "All results are available. Add a model or clear this option to rerun.");
    label.textContent = tr("已计算全部区间", "All intervals available");
    return false;
  }
  note.textContent = reuseCounts(plan);
  label.textContent = plan.adding ? tr("仅运行新增模型", "Run added models only") :
    tr("仅重试失败项", "Retry failed runs only");
  return true;
}

function explainIntervalTarget() {
  // Results stay visible while the user edits the next run.
  const target = inferenceResult?.target || $("target").value;
  const label = target ? tr("（目标列 " + target + "）", " (column " + target + ")") : "";
  for (const node of document.querySelectorAll(".uq-target")) {
    if (node.textContent !== label) node.textContent = label;
  }
}

function checkCuqSelection() {
  explainIntervalTarget();
  const setupIssue = cuqSetupIssue();
  const models = cuqModelSelection();
  const tokens = cuqTokens();
  const valid = tokens.length && tokens.every(t => /^\d+$/.test(t) && Number(t) >= 5 && Number(t) <= 2000);
  $("contextSize").setAttribute("aria-invalid", String(!valid));
  const sizes = new Set(tokens.map(Number));
  for (const button of $("cuqSizes").children) button.setAttribute("aria-pressed", String(sizes.has(Number(button.value))));
  const count = sizes.size * models.length;
  const issue = calibrationIssue() || (realCuq() ? cuqDataIssue(valid ? sizes : new Set()) : "") || setupIssue;
  const canRun = showIntervalReuse();
  const ready = !issue && models.length > 0 && Boolean(valid) && canRun;
  $("inferenceSettings").classList.toggle("cuq-ready", ready);
  $("runHint").textContent = issue || (!models.length ? tr("请至少选择一个模型。", "Select at least one model.") :
    !valid ? tr("请输入 5–2000 的整数，多个值用逗号分隔。", "Enter comma-separated integers from 5 to 2000.") :
    count > 1 ? tr(count + " 组设置将使用相同的查询行。", count + " combinations will use the same query rows.") : "");
  return ready;
}

function usePredictionSettings() {
  if ($("evaluation").value === "inference") {
    $("evaluation").value = "performance";
    syncInferenceMode();
    renderChoices();
    runEnabled();
  }
}

function syncInferenceMode() {
  const active = realCuq();
  const selector = $("dataset");
  if (selector.dataset.mode !== $("evaluation").value) {
    const previous = selector.value;
    renderDatasetSelector();
    if (previous && selector.value !== previous) {
      importEntry = null;
      $("sheet").replaceChildren();
      void preview();
    }
  }
  for (const id of ["inferenceData", "predictionSettings", "predictionAdvanced", "inferenceSettings"]) {
    const off = id.startsWith("inference") ? !active : active;
    $(id).hidden = off;
    $(id).disabled = off;
  }
  $("taskSetting").hidden = $("task").disabled = active;
  syncQueryControls();
  const split = conformalMode();
  $("cuqFeatureSlot").hidden = !active;
  const legacy = inferenceResult && inferenceResult.scenario !== "real";
  $("cuqRealInfo").hidden = !active || split || Boolean(legacy);
  $("conformalRealInfo").hidden = !active || !split || Boolean(legacy);
  $("meanMethod").hidden = split;
  $("conformalMethod").hidden = !split;
  $("cuqBootSetting").hidden = $("cuqBootHelp").hidden = $("wildBoot").disabled = split;
  $("calibrationSetting").hidden = $("calibrationHelp").hidden = $("calibrationSize").disabled = !split;
  $("levelLabel").textContent = split ? tr("目标边际覆盖率","Target marginal coverage") : tr("逐点置信水平","Confidence");
  $("contextLabel").textContent = split ? tr("训练样本量 n（可多选）","Training sizes (n)") :
    tr("上下文样本量 n（可多选）","Context sizes (n)");
  const editor = $("roleEditor");
  if (active !== (editor.parentElement === $("cuqFeatureSlot"))) {
    if (active) $("cuqFeatureSlot").append($("dataHealth"), editor);
    else $("stats").after($("dataHealth"), editor);
    studies.renderRoles();
  }
  $("predictionWorkspace").hidden = active;
  $("storagePerformance").hidden = active;
  $("storageInference").hidden = !active;
  for (const button of $("objectiveSwitch").children) {
    button.setAttribute("aria-pressed", String(button.dataset.objective === $("evaluation").value));
  }
  $("evalIntro").hidden = active;
  $("cuqIntro").hidden = !active;
  $("inferenceWorkspace").hidden = !active;
  updateCuqChoices();
  $("run").firstElementChild.textContent = !active ? tr("运行评估", "Run comparison") :
    split ? tr("后台计算预测区间", "Run Split Conformal") : tr("后台运行 TabCUQ", "Run TabCUQ in background");
  if (!active) return;
  checkCuqSelection();
  $("cuqIntro").querySelector("p").textContent = split
    ? tr("使用 Split Conformal 为单条新记录的结果构造预测区间。", "Use Split Conformal to estimate a range for an individual outcome.")
    : tr("使用 TabCUQ 估计相同特征下平均结果的置信区间。", "Use TabCUQ to estimate a confidence interval for the mean outcome at given feature values.");
  $("scenarioTitle").textContent = legacy ? tr("历史结果", "Saved result") :
    split ? tr("新观测值的预测区间", "Prediction intervals for new observations") :
      tr("条件均值置信区间", "Confidence intervals for the conditional mean");
  $("cuqEmpty").textContent = split
    ? tr("运行后可查看所选记录的预测值和预测区间。", "Run to see a prediction and interval for each selected row.")
    : tr("运行后可查看所选记录的条件均值置信区间。", "Run to see a confidence interval for the conditional mean on each selected row.");
}

let cuqIndex = 0;
let cuqLastPayload = null;
function selectedCuq(payload) {
  return payload?.results ? payload.results[cuqIndex] : payload;
}

// Stored experiments keep coverage flags only. Numeric outcomes stay in the current session.
function conformalPoints(entry, parent = inferenceResult) {
  if (!entry.curve || entry.scenario !== "real" || !isConformal(entry)) return entry.curve;
  const misses = new Set(entry.outside_rows || []), missing = new Set(entry.missing_rows || []);
  return entry.curve.map(p => ({
    ...p, actual:parent?.observed_by_row?.[p.row] ?? null,
    covered:entry.outside_rows && !missing.has(p.row) ? !misses.has(p.row) : null,
  }));
}

function downloadConformal(results) {
  const rows = results.flatMap(r => (conformalPoints(r) || []).map(point => ({
    method:r.method, model:r.model, context_size:r.context_size, calibration_size:r.calibration_size,
    target_coverage:r.nominal, scenario:r.scenario, seed:r.seed, repetitions:r.repetitions,
    ...(r.scenario === "real" ? {target:r.target} : {sample:1}),
    empirical_coverage:r.empirical_coverage ?? "", covered_count:r.covered_count ?? "",
    observation_count:r.observation_count ?? "",
    mean_width:r.mean_width, ...point,
  })));
  if (rows.length) downloadCsv("tabcompass-split-conformal.csv", Object.keys(rows[0]), rows);
}

function exportCuqComparison() {
  if (isConformal(inferenceResult)) return downloadConformal(inferenceResult.results);
  const rows = inferenceResult?.results?.flatMap(r => (r.curve || []).map(point => inferenceResult.scenario === "real" ?
    {model: r.model, context_size: r.context_size, confidence: r.nominal, ...point} : ({
    model: r.model, context_size: r.context_size, scenario: r.scenario, seed: r.seed, confidence: r.nominal,
    bootstrap: r.bootstrap, repetitions: r.repetitions, ...point,
  })));
  if (rows?.length) downloadCsv("tabcompass-tabcuq.csv", Object.keys(rows[0]), rows);
}

function buildCuqMatrix(payload) {
  const real = payload?.scenario === "real", split = isConformal(payload);
  $("cuqCompare").hidden = !real && !payload?.results;
  $("cuqMatrix").replaceChildren();
  const coverage = real && split;
  const compare = (payload?.results?.length || 0) > 1;
  $("cuqMatrix").classList.toggle("interval-comparison", real && !split);
  $("cuqCompareTitle").hidden = $("cuqCompareHint").hidden = $("cuqMatrix").hidden = coverage && !compare;
  $("cuqCompareTitle").textContent = coverage ? tr("各模型的实测覆盖率", "Observed coverage by model")
    : tr("模型与样本量对比","Compare models and context sizes");
  $("cuqRowLabel").textContent = coverage ? tr("定位到原始行", "Go to source row") : tr("比较同一行的区间","Compare intervals for row");
  const anchor = coverage ? $("cuqDetails") : $("cuqCompareHint");
  if (anchor.previousElementSibling !== $("cuqCompareRow")) anchor.before($("cuqCompareRow"));
  $("cuqAddModels").hidden = !real;
  $("cuqDownload").hidden = !payload?.results || (coverage && !compare);
  if ($("cuqCompare").hidden) return;
  $("cuqCompareRow").hidden = !real && !split;
  $("cuqDownload").textContent = (real || split ? tr("导出所有区间", "Export all intervals") : tr("导出所有曲线","Export all curves")) + " ↓";
  if (real || split) {
    const old = $("cuqRow").value;
    $("cuqRow").replaceChildren(...selectedCuq(payload).curve.map((r,i) => new Option(r.row, i)));
    if (old && $("cuqRow").options[old]) $("cuqRow").value = old;
  }
  if (coverage) {
    if (compare) buildCoverageTable(payload);
    return;
  }
  if (real) return buildIntervalChart(payload);
  const grid = el("table");
  const head = grid.createTHead().insertRow();
  const models = cuqList(payload.model);
  for (const title of [tr("样本量 n","Size n"), ...models.map(cuqModelName)]) {
    const th = el("th", title);
    th.scope = "col";
    head.append(th);
  }
  const body = grid.createTBody();
  const cells = new Map(payload.results.map((r, i) => [r.model + "@" + r.context_size, i]));
  for (const size of cuqList(payload.context_size)) {
    const row = body.insertRow();
    const label = el("th", size);
    label.scope = "row";
    row.append(label);
    for (const model of models) {
      const cell = row.insertCell(), i = cells.get(model + "@" + size), entry = payload.results[i];
      if (!entry?.curve) {
        cell.className = "cuq-issue";
        cell.textContent = diagnostic(entry?.error) || tr("未完成", "Unavailable");
        continue;
      }
      const button = action("", () => {
        cuqIndex = i;
        showCuqDetails(entry);
      }, "cuq-combination");
      button.dataset.index = i;
      button.append(el("strong", split ? observedPercent(entry.empirical_coverage) : val(100 * entry.mean_pointwise_coverage) + "%"));
      button.append(el("small"));
      cell.append(button);
    }
  }
  $("cuqMatrix").append(grid);
}

function buildCoverageTable(payload) {
  const pct = Math.round(payload.nominal * 100) + "%";
  $("cuqCompareHint").textContent = tr("目标覆盖率为 " + pct + "。每个模型分别统计实际值已知的行。点击模型查看逐行区间。",
    "The target is " + pct + ". Coverage is measured separately for each model on rows with known outcomes. Select a model for its intervals.");
  const table = el("table", undefined, "coverage-table");
  const header = table.createTHead().insertRow();
  for (const title of [tr("模型","Model"), tr("训练行数","Train size"), tr("覆盖行数 / 已知行数","Covered / known"),
                       tr("实测覆盖率","Observed coverage"), tr("平均区间宽度","Mean width")]) {
    const th = el("th", title);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  payload.results.forEach((entry, i) => {
    const row = body.insertRow(), name = cuqModelName(entry.model);
    const label = el("th");
    label.scope = "row";
    row.append(label);
    row.insertCell().textContent = entry.context_size;
    if (!entry.curve?.length) {
      label.textContent = name;
      const cell = row.insertCell();
      cell.colSpan = 3;
      cell.className = "cuq-issue";
      cell.textContent = diagnostic(entry.error) || tr("未完成","Unavailable");
      return;
    }
    const button = action(name, () => {
      cuqIndex = i;
      showCuqDetails(entry);
    }, "cuq-combination");
    button.dataset.index = i;
    button.setAttribute("aria-label", name + " · n = " + entry.context_size);
    label.append(button);
    if (entry.retained) label.append(el("small", tr("已复用","Reused")));
    row.insertCell().textContent = entry.observation_count > 0 && entry.covered_count != null ?
      entry.covered_count + " / " + entry.observation_count : "—";
    row.insertCell().textContent = entry.empirical_coverage == null ? "—" : observedPercent(entry.empirical_coverage);
    row.insertCell().textContent = Number.isFinite(entry.mean_width) ? val(entry.mean_width) : "—";
  });
  $("cuqMatrix").append(table);
}

function buildIntervalChart(payload) {
  const plot = $("cuqMatrix");
  const header = el("div", undefined, "uq-chart-head");
  const title = el("span", tr("模型 · 样本量", "Model · n"));
  const axis = el("div", undefined, "uq-ticks");
  for (let i=0; i<=4; i++) axis.append(el("span"));
  const level = Math.round(payload.nominal * 100) + "%";
  header.append(title, axis, el("span", level + tr(" 置信区间", " confidence interval")));
  plot.append(header);
  const rows = payload.results || [payload];
  for (const [i, entry] of rows.entries()) {
    const label = cuqModelName(entry.model);
    const item = entry.curve?.length ? action("", () => {
      cuqIndex = i;
      showCuqDetails(entry);
    }, "uq-chart-item") : el("div", undefined, "uq-chart-item uq-chart-failure");
    const caption = el("span", undefined, "uq-chart-model");
    caption.append(el("strong", label), el("small", "n = " + entry.context_size));
    if (entry.retained && entry.curve?.length) caption.append(el("small", tr("已复用","Reused"), "uq-used"));
    item.append(caption);
    if (entry.curve?.length) {
      item.dataset.index = i;
      const track = el("span", undefined, "uq-track");
      track.setAttribute("aria-hidden","true");
      track.append(el("span", undefined, "uq-range"));
      item.append(track, el("span", undefined, "uq-limits"));
    } else {
      const failure = (entry.retained ? tr("上次运行 · ", "Previous run · ") : "") +
        (entry.status === "timeout" ? tr("已超时", "Timed out") : tr("未完成","Unavailable"));
      const why = el("details"), summary = el("summary", failure + " · " + tr("查看原因", "Show reason"));
      why.append(summary, el("span", diagnostic(entry.error) || failure));
      item.append(why);
    }
    plot.append(item);
  }
}

function positionIntervals(payload, query) {
  const entries = payload.results || [payload], plot = $("cuqMatrix");
  const points = entries.map(entry => entry.curve?.[query]);
  const valid = points.filter(Boolean);
  const left = Math.min(...valid.map(p => p.lower));
  const right = Math.max(...valid.map(p => p.upper));
  const span = right - left;
  const pos = value => (span ? 100 * (value - left) / span : 50) + "%";
  const ticks = plot.querySelectorAll(".uq-ticks span");
  ticks.forEach((tick,i) => {
    tick.textContent = span || i === 2 ? val(left + span * i / 4) : "";
  });
  for (const button of plot.querySelectorAll("button")) {
    const i = Number(button.dataset.index), point = points[i], entry = entries[i];
    const bar = button.querySelector(".uq-range");
    bar.style.left = pos(point.lower);
    bar.style.width = (span ? 100 * (point.upper - point.lower) / span : 0) + "%";
    const label = "[" + val(point.lower) + ", " + val(point.upper) + "]";
    button.querySelector(".uq-limits").textContent = label;
    button.setAttribute("aria-pressed", String(i === cuqIndex));
    button.title = cuqModelName(entry.model) + " · n = " + entry.context_size + " · " + label;
    button.setAttribute("aria-label", button.title + (entry.retained ? tr(" · 已复用", " · Reused") : ""));
  }
  $("cuqCompareHint").textContent = tr("横线表示所选行的条件均值置信区间。选择模型可查看逐行结果。",
    "Lines show confidence intervals for the conditional mean on the selected row. Select a model to see its results by row.");
}

function updateCuqMatrix(query, x) {
  if (!inferenceResult) return;
  const pct = Math.round(inferenceResult.nominal * 100) + "%";
  const real = inferenceResult.scenario === "real", split = isConformal(inferenceResult);
  if (real || split) {
    const rows = $("cuqTable").querySelectorAll("tbody tr");
    rows.forEach((line, i) => line.classList.toggle("selected", i === query));
    if (rows[query] && $("cuqDetails").open)
      $("cuqTable").scrollTop = Math.max(0, rows[query].offsetTop - $("cuqTable").clientHeight / 2);
  }
  if (real && split) {
    for (const button of $("cuqMatrix").querySelectorAll("button[data-index]"))
      button.setAttribute("aria-pressed", String(Number(button.dataset.index) === cuqIndex));
    return;
  }
  if (real) return positionIntervals(inferenceResult, query);
  if (!inferenceResult.results) return;
  $("cuqCompareHint").textContent = split ?
    tr("每格显示所有模拟观测的覆盖率和首次模拟中所选记录的预测区间。", "Each cell shows coverage across simulated outcomes and the selected row’s prediction interval in the first sample.") : tr(
    "每个单元格显示平均逐点覆盖率，以及首次抽样在 x = " + val(x) + " 的 " + pct + " 置信区间。点击查看对应曲线。",
    "Each cell shows mean pointwise coverage and the first sample’s " + pct + " CI at x = " + val(x) + ". Select a cell to inspect its curve.");
  for (const button of $("cuqMatrix").querySelectorAll("button")) {
    const i = Number(button.dataset.index), r = inferenceResult.results[i], point = r.curve[query];
    button.setAttribute("aria-pressed", String(i === cuqIndex));
    button.lastChild.textContent = "[" + val(point.lower) + ", " + val(point.upper) + "]";
    button.setAttribute("aria-label", cuqModelName(r.model) + ", n = " + r.context_size + ", " +
      button.firstChild.textContent + ", " + button.lastChild.textContent);
  }
}

function renderCuq(payload) {
  explainIntervalTarget();
  if (cuqLastPayload !== payload) {
    const extending = payload?.interval_reuse?.experiment_id &&
      payload.interval_reuse.experiment_id === cuqLastPayload?.experiment_id;
    if (!extending) $("cuqRow").replaceChildren();
    const firstNew = payload?.results?.findIndex(row => !row.retained && row.curve?.length);
    cuqIndex = firstNew >= 0 ? firstNew : payload?.results?.findIndex(row => row.curve?.length) ?? 0;
    cuqLastPayload = payload;
    $("cuqDetails").open = payload?.scenario === "real" || isConformal(payload);
    $("cuqRowPicker").open = !payload;
  }
  buildCuqMatrix(payload);
  showCuqDetails(selectedCuq(payload));
}

function cuqNumber(caption, value) {
  const item = el("div"), title = el("small");
  title.append(caption);
  item.append(title, el("strong", value));
  return item;
}

function realIntervalTable(payload) {
  // Draw only the supplied endpoints. Neither a prediction, an observed
  // outcome nor coverage is available for the true conditional mean.
  const rows = payload.curve, left = Math.min(...rows.map(r => r.lower)), right = Math.max(...rows.map(r => r.upper));
  const span = right - left;
  const axis = el("span", undefined, "interval-axis");
  axis.append(el("span",val(left)), el("span",val(right)));
  axis.title = tr("各行使用相同的数值范围","Rows share the same scale");
  table("cuqTable", [tr("原始行号", "Source row"), tr("下限", "Lower"), axis, tr("上限", "Upper")],
    rows.map(r => [r.row, val(r.lower), "", val(r.upper)]));
  [...$("cuqTable").querySelectorAll("tbody tr")].forEach((line,i) => {
    const {lower,upper} = rows[i];
    const track = el("div", undefined, "interval-track"), bar = el("span");
    bar.style.left = (span > 0 ? 100*(lower-left)/span : 50) + "%";
    bar.style.width = (span > 0 ? 100*(upper-lower)/span : 0) + "%";
    track.setAttribute("aria-hidden","true");
    track.append(bar);
    line.cells[2].append(track);
  });
}

function conformalTable(payload) {
  const rows = conformalPoints(payload), real = payload.scenario === "real";
  const left = Math.min(...rows.map(r => Math.min(r.lower, r.actual ?? r.lower)));
  const right = Math.max(...rows.map(r => Math.max(r.upper, r.actual ?? r.upper)));
  const position = v => right === left ? 50 : 100 * (v - left) / (right - left);
  const axis = el("span", undefined, "interval-axis");
  axis.append(el("span",val(left)), el("span",val(right)));
  const header = [real ? tr("原始行号","Source row") : tr("样本","Row"), tr("预测值","Prediction"), axis,
    tr("预测区间","Prediction interval")];
  const hasFlags = !real || Boolean(payload.outside_rows);
  if (hasFlags) header.push(real && !inferenceResult.observed_by_row ? tr("是否覆盖","Coverage") : tr("实际值 Y","Observed Y"));
  table("cuqTable", header, rows.map(r => {
    const values = [r.row, val(r.prediction), "", "[" + val(r.lower) + ", " + val(r.upper) + "]"];
    if (hasFlags) values.push(r.covered == null ? tr("缺失", "Missing") :
      (r.covered ? "✓ " : "× ") + (r.actual != null ? val(r.actual) :
        r.covered ? tr("已覆盖","Inside") : tr("未覆盖","Outside")));
    return values;
  }));
  [...$("cuqTable").querySelectorAll("tbody tr")].forEach((line, i) => {
    const r = rows[i], track = el("div", undefined, "interval-track");
    track.setAttribute("aria-hidden", "true");
    const bar = el("span"), estimate = el("i", undefined, "pi-estimate");
    bar.style.left = position(r.lower) + "%";
    bar.style.width = (position(r.upper) - position(r.lower)) + "%";
    estimate.style.left = position(r.prediction) + "%";
    track.append(bar, estimate);
    if (r.covered === false) {
      line.classList.add("pi-missed-row");
      line.cells[4].className = "pi-outside";
    }
    if (Number.isFinite(r.actual)) {
      const observed = el("i", undefined, r.covered ? "pi-actual" : "pi-actual miss");
      observed.style.left = position(r.actual) + "%";
      track.append(observed);
    }
    line.cells[2].append(track);
  });
}

function observedPercent(value) {
  return value.toLocaleString(lang, {style:"percent", maximumFractionDigits:1});
}

function coverageNote(payload) {
  const {observation_count:count, covered_count:hits} = payload;
  if (count == null) return tr("这次历史实验未记录实测覆盖率。", "This saved run did not record observed coverage.");
  if (!count) return tr("所有预测行的 Y 均缺失，无法计算实测覆盖率。",
    "Observed coverage is unavailable because all held-out outcomes are missing.");
  const missing = payload.curve.length - count;
  return tr("已知 Y 的 " + count + " 行中，" + hits + " 行的实际值落在预测区间内。",
    "Intervals contained the observed Y in " + hits + " of " + count + " rows with known outcomes.") +
    tr("目标覆盖率描述长期表现，每批数据的实测比例可能不同。", " Coverage can vary from one sample to another.") +
    (missing ? tr("另有 " + missing + " 行缺少 Y，未计入覆盖率。",
      missing === 1 ? " One row with missing Y was excluded." : " Excluded " + missing + " rows with missing Y.") : "");
}

function showConformal(payload, name, deviceLabel, download) {
  const real = payload.scenario === "real", level = Math.round(payload.nominal * 100) + "%";
  $("cuqDemoPlot").hidden = true;
  $("cuqStats").hidden = $("cuqProgressNote").hidden = false;
  $("cuqStats").replaceChildren(cuqNumber(tr("目标边际覆盖率", "Target marginal coverage"), level),
    cuqNumber(payload.query_rows ? tr("所选行覆盖率","Coverage on selected rows") :
      tr("实测边际覆盖率", "Empirical marginal coverage"),
      payload.empirical_coverage == null ? "—" : observedPercent(payload.empirical_coverage)),
    real ? cuqNumber(tr("区间半宽", "Half-width"), val(payload.radius)) :
      cuqNumber(tr("平均区间宽度", "Mean width"), val(payload.mean_width)));
  $("cuqProgressNote").textContent = real ? coverageNote(payload) :
    tr(payload.repetitions + " 次模拟的 " + payload.observation_count + " 个新观测中，" + payload.covered_count +
       " 个落在预测区间内。下表显示首次模拟。", payload.covered_count + " of " + payload.observation_count +
       " new outcomes fell inside their intervals across " + payload.repetitions + " simulated samples. The table shows the first sample.");
  $("cuqDetailTitle").textContent = level + tr(" 预测区间"," prediction intervals");
  const source = real ? studies.sourceName(inferenceResult.source) : "";
  const target = payload.target?.toLowerCase() === source?.toLowerCase() ? null : payload.target;
  $("cuqSummary").textContent = [source, target, name, deviceLabel,
    tr("训练 ", "Training ") + payload.context_size, tr("校准 ", "Calibration ") + payload.calibration_size,
    real && (payload.query_rows ? tr("指定行号", "Selected rows") : tr("随机留出", "Random holdout"))].filter(Boolean).join(" · ");
  $("cuqTableTitle").textContent = tr("逐行区间 · 共 " + payload.curve.length + " 行","Intervals by row · " + payload.curve.length);
  $("observedKey").hidden = $("missKey").hidden = real && !inferenceResult.observed_by_row;
  const missed = payload.outside_rows || [];
  if (missed.length) {
    $("cuqProgressNote").append(el("strong", tr(" 未覆盖的原始行号为 ", " Missed source rows ") +
      missed.slice(0,10).join(", ") + (missed.length > 10 ? "…" : ""), "pi-outside"));
    const jump = action(tr("定位未覆盖行", "Go to missed row"), () => {
      const current = payload.curve[Number($("cuqRow").value)]?.row;
      const next = missed[(missed.indexOf(current) + 1) % missed.length];
      const i = payload.curve.findIndex(point => point.row === next);
      $("cuqDetails").open = true;
      $("cuqRow").value = String(i);
      updateCuqMatrix(i);
      $("cuqTable").querySelectorAll("tbody tr")[i]?.scrollIntoView({block:"nearest"});
    }, "link pi-jump");
    $("cuqProgressNote").append(jump);
  }
  download.textContent = tr("导出预测区间", "Export intervals") + " ↓";
  conformalTable(payload);
  updateCuqMatrix(Number($("cuqRow").value));
}

function showCuqDetails(payload) {
  const download = $("inferenceWorkspace").querySelector('[data-export="curve"]');
  download.hidden = !payload?.curve?.length;
  $("cuqEmpty").hidden = Boolean(payload);
  $("cuqOutput").hidden = !payload;
  if (!payload) return;
  const pct = n => val(100 * n) + "%";
  const name = cuqModelName(payload.model);
  const deviceLabel = payload.fallback ? tr("GPU 失败，已改用 CPU", "GPU failed, retried on CPU") :
    (payload.device || "cpu").toUpperCase();
  const real = payload.scenario === "real";
  const split = isConformal(payload);
  $("cuqOutput").classList.toggle("real-intervals",real || split);
  $("cuqOutput").classList.toggle("prediction-intervals",split);
  if ($("conformalLegend")) $("conformalLegend").hidden = !split;
  if (split) return showConformal(payload, name, deviceLabel, download);
  $("cuqDemoPlot").hidden = $("cuqStats").hidden = $("cuqProgressNote").hidden = real;
  $("cuqTableTitle").textContent = real ? tr("逐行区间 · 共 " + payload.curve.length + " 行", "Intervals by row · " + payload.curve.length) :
    tr("查看所有查询点", "View all query points");
  $("cuqDetailTitle").textContent = real ? pct(payload.nominal) + tr(" 逐行置信区间", " confidence intervals by row") :
    tr("首次抽样的估计结果","Estimates from the first sample");
  download.textContent = (real ? tr("导出区间", "Export intervals") : tr("导出曲线和覆盖率","Export curve and coverage")) + " ↓";
  if (real) {
    $("cuqPoint").textContent = "";
    const count = payload.curve.length;
    const method = payload.query_rows ? tr("指定行号", "Selected rows") : tr("随机留出", "Random holdout");
    $("cuqSummary").textContent = [studies.sourceName(inferenceResult.source), payload.target, name, deviceLabel,
      "n = " + payload.context_size, "B = " + payload.bootstrap, method + " (" + count + ")"].filter(Boolean).join(" · ");
    realIntervalTable(payload);
    updateCuqMatrix(Number($("cuqRow").value));
    return;
  }
  $("cuqStats").replaceChildren(
    cuqNumber(tr("设定的置信水平","Confidence level"), pct(payload.nominal)),
    cuqNumber(metricLabel("mean_pointwise_coverage"), pct(payload.mean_pointwise_coverage)),
    cuqNumber(metricLabel("mean_width"), val(payload.mean_width)));
  $("cuqProgressNote").textContent = tr(
    "上方为 " + payload.repetitions + " 次独立抽样在全部查询点上的汇总。图中只显示第一次抽样。",
    "Summary across all query points and " + payload.repetitions + (payload.repetitions === 1 ? " independent sample." : " independent samples.") + " The chart shows the first sample.") +
    (payload.repetitions < 20 ? tr(" 抽样次数较少，覆盖率波动可能较大。"," With few samples, observed coverage can fluctuate substantially.") : "");
  $("cuqSummary").textContent = name + " · " + deviceLabel +
    " · n = " + payload.context_size + " · B = " + payload.bootstrap + " · R = " + payload.repetitions;
  $("cuqLevel").textContent = pct(payload.nominal) + tr(" 逐点区间", " pointwise interval");
  if (Number($("cuqQuery").max) !== payload.curve.length - 1) {
    $("cuqQuery").max = payload.curve.length - 1;
    $("cuqQuery").value = Math.floor(payload.curve.length / 2);
  }
  table("cuqTable", ["x", tr("真实均值", "True mean"), tr("估计均值", "Estimated mean"), tr("下限", "Lower"),
    tr("上限", "Upper"), tr("覆盖次数 / R", "Coverage count / R"), metricLabel("coverage")],
    payload.curve.map(r => [val(r.x), val(r.truth), val(r.estimate), val(r.lower), val(r.upper),
      r.covered_contexts + " / " + payload.repetitions, pct(r.coverage)]));
  drawCuq(payload);
}

function drawCuq(payload) {
  payload = selectedCuq(payload);
  if (!payload || isConformal(payload) || payload.scenario === "real" || $("inferenceWorkspace").hidden || !$("cuqPlot").clientWidth) return;
  const canvas = $("cuqPlot"), w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const rows = payload.curve, selected = rows[Number($("cuqQuery").value)];
  updateCuqMatrix(Number($("cuqQuery").value), selected.x);
  const xmin = rows[0].x, xmax = rows.at(-1).x;
  const context = payload.first_context.filter(p => p.x >= xmin && p.x <= xmax);
  const ymin = Math.min(...rows.map(r => Math.min(r.lower, r.truth)), ...context.map(p => p.y)) - .1;
  const ymax = Math.max(...rows.map(r => Math.max(r.upper, r.truth)), ...context.map(p => p.y)) + .1;
  const left = 43, right = w - 13, top = 15, bottom = h - 28;
  const X = x => left + (x - xmin) / (xmax - xmin) * (right - left);
  const Y = y => bottom - (y - ymin) / (ymax - ymin) * (bottom - top);
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#455659";
  ctx.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const v = ymin + i * (ymax - ymin) / 4;
    ctx.fillText(v.toFixed(1), left - 7, Y(v) + 4);
    ctx.beginPath(); ctx.moveTo(left, Y(v)); ctx.lineTo(right, Y(v)); ctx.strokeStyle = "#e1e8e5"; ctx.stroke();
  }
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const x = xmin + i * (xmax - xmin) / 4;
    ctx.fillText(String(x), X(x), bottom + 18);
  }
  ctx.beginPath();
  rows.forEach((r, i) => i ? ctx.lineTo(X(r.x), Y(r.upper)) : ctx.moveTo(X(r.x), Y(r.upper)));
  [...rows].reverse().forEach(r => ctx.lineTo(X(r.x), Y(r.lower)));
  ctx.closePath(); ctx.fillStyle = "#cee9e4"; ctx.fill();
  ctx.fillStyle = "#84969a99";
  for (const p of context) {
    ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), 2, 0, 2 * Math.PI); ctx.fill();
  }
  for (const [field, color, dash] of [["truth", "#9a512e", [5, 3]], ["estimate", "#007a71", []]]) {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.beginPath();
    rows.forEach((r, i) => {
      if (field === "truth" && payload.scenario === "U7" && i && rows[i - 1].x < 0 && r.x >= 0) {
        ctx.lineTo(X(0), Y(-1)); ctx.moveTo(X(0), Y(1));
      }
      if (i) ctx.lineTo(X(r.x), Y(r[field]));
      else ctx.moveTo(X(r.x), Y(r[field]));
    });
    ctx.stroke();
  }
  ctx.lineWidth = 1; ctx.strokeStyle = "#52656a"; ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(X(selected.x), top); ctx.lineTo(X(selected.x), bottom); ctx.stroke();
  ctx.setLineDash([]);
  for (const [value,color] of [[selected.truth,"#9a512e"], [selected.estimate,"#007a71"]]) {
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(X(selected.x),Y(value),4,0,Math.PI*2); ctx.fill();
    ctx.strokeStyle = "white"; ctx.lineWidth = 1.5; ctx.stroke();
  }
  $("cuqX").textContent = "x = " + val(selected.x);
  const point = "x = " + val(selected.x) + " · " + tr("真实均值 ", "True mean ") + val(selected.truth) +
    " · " + tr("估计值 ", "Estimate ") + val(selected.estimate) + " · " + Math.round(100 * payload.nominal) + tr("% 置信区间 [", "% CI [") + val(selected.lower) + ", " +
    val(selected.upper) + "] · " + tr("覆盖 ", "Coverage ") + selected.covered_contexts + "/" +
    payload.repetitions + " (" + val(100 * selected.coverage) + "%)";
  $("cuqPoint").replaceChildren(
    cuqNumber(tr("真实均值", "True mean"), val(selected.truth)),
    cuqNumber(tr("估计均值", "Estimate"), val(selected.estimate)),
    cuqNumber(Math.round(100 * payload.nominal) + tr("% 置信区间","% CI"), "[" + val(selected.lower) + ", " + val(selected.upper) + "]"),
    cuqNumber(tr("覆盖次数 / 抽样次数", "Covered / samples"), selected.covered_contexts + " / " +
      payload.repetitions + " (" + val(100 * selected.coverage) + "%)"));
  $("cuqQuery").setAttribute("aria-valuetext", point);
  canvas.setAttribute("aria-label", tr("真实均值、估计曲线和逐点置信区间。", "True mean, estimates and pointwise intervals. ") + point);
}
