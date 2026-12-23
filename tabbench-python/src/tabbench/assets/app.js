"use strict";
const $ = (id) => document.getElementById(id);
const form = $("config");
const catalog = JSON.parse($("catalogJson").textContent);
const references = JSON.parse($("modelLibraryJson").textContent);
const quantileModels = new Set(JSON.parse($("quantileModels").textContent));
const libraryExtras = new Set(["extra_trees", "kernel_svm", "knn"]);
let importEntry = null;
const quantileMetrics = ["crps", "pinball_loss", "pinball_p10", "pinball_p50", "pinball_p90", "quantile_calibration_error"];
let lastExample = "iris";
// A fresh launch is English. A language switch belongs to this URL, so
// refreshing or sharing a Chinese view preserves it without changing new launches.
let lang = new URLSearchParams(location.search).get("lang") === "zh" ? "zh" : "en";
const tr = (zh, en) => (lang === "en" ? en : zh);
const local = (row, field) => (lang === "en" ? row[field + "_en"] : row[field]) || row[field] || "";
const baselines = [
  { id: "xgboost", labels: ["XGBoost", "XGBoost"],
    info: ["直方图梯度提升树，在 CPU 上训练。支持自动选择树深度。", "Histogram gradient boosting on CPU. Supports tree-depth tuning."] },
  { id: "catboost", labels: ["CatBoost", "CatBoost"],
    info: ["使用已编码的特征在 CPU 上训练提升树。支持自动选择树深度。", "CPU boosting on the shared encoded features. Supports tree-depth tuning."] },
  {
    id: "tabm",
    labels: ["TabM", "TabM"],
    info: [
      "使用 TabM 官方实现，在训练集上拟合共享参数的 MLP 集成。首次使用时按需安装 TabM 和 PyTorch。",
      "The official TabM implementation trains a parameter-sharing MLP ensemble. Install TabM and PyTorch on demand.",
    ],
  },
  {
    id: "mlp",
    labels: ["表格 ResNet", "Tabular ResNet"],
    info: [
      "用残差连接训练的表格神经网络。两个残差块，每层宽度为 64。",
      "A locally trained tabular neural network with two residual blocks of width 64.",
    ],
  },
  {
    id: "linear",
    labels: ["线性模型", "Linear model"],
    info: [
      "回归使用线性回归，分类使用逻辑回归。",
      "Linear regression for continuous targets and logistic regression for class labels.",
    ],
  },
  {
    id: "tree",
    labels: ["决策树", "Decision tree"],
    info: [
      "使用单棵 CART 决策树按特征逐层划分样本。",
      "One CART tree learns feature splits and supplies a single-tree baseline.",
    ],
  },
  {
    id: "random_forest",
    labels: ["随机森林", "Random forest"],
    info: ["聚合多棵随机化决策树的预测。", "Aggregates predictions from randomized decision trees."],
  },
  {
    id: "boosting",
    labels: ["梯度提升树", "Gradient boosting"],
    info: ["按阶段拟合新的树，逐步修正先前预测。", "Fits trees sequentially to improve earlier predictions."],
  },
  {
    id: "custom_mlp",
    labels: ["自定义 MLP / 线性模型", "Custom MLP / linear"],
    info: [
      "导入已拟合的 scikit-learn 模型，使用原始数值列名匹配输入。评估数据需独立于该模型之前的训练数据。",
      "Import a fitted scikit-learn model. Inputs match the original numeric column names. Use observations independent of the model’s prior training data.",
    ],
  },
];
const fineTunes = JSON.parse($("fineTuneJson")?.textContent || "{}");
const knownFM = ["tabicl", "tabdpt", "kumo", "custom_tabdpt", "custom_fm", ...Object.keys(fineTunes)];
const catalogAdapters = new Map(references.filter(m => m.adapter).map(m => [m.workbench_id, m]));
for (const model of references.filter(m => m.adapter || libraryExtras.has(m.workbench_id))) {
  baselines.push({id: model.workbench_id, labels: [model.name, model.name],
    info: [model.description, model.description_en]});
}
const categories = {
  foundation: ["基础模型（FM）", "Foundation models (FM)"],
  neural: ["神经网络", "Neural networks"],
  traditional: ["传统方法", "Classical methods"],
};
function categoryOf(id) {
  if (catalogAdapters.has(id)) return catalogAdapters.get(id).category;
  if (knownFM.includes(id)) return "foundation";
  if (id === "custom_mlp") return weights[id]?.category || "neural";
  return ["tabm", "mlp"].includes(id) ? "neural" : "traditional";
}
let available = { cards: [], statuses: {}, devices: [] };
const weights = {};
let profile = null,
  result = null,
  inferenceResult = null,
  busy = false,
  loading = false,
  checkingModels = false;
let selectedSection = "workbench",
  selectedView = "data",
  modelRequest = 0,
  previewRequest = 0;
let alertText = null,
  errorDetail = "";
let progressState = null;
const defaultModels = ["linear", "tree", "knn"];
const modelList = createModelList(defaultModels, new Set([...knownFM, ...baselines.map(b => b.id), "kernel"]));
const tasks = () => $("task").value;
const forPrediction = () => libraryOrigin === "predict";
const forInference = () => libraryOrigin === "inference";
const destinationTask = () => forPrediction() ? predictionPage.task() : forInference() ? "regression" : tasks();
const destinationDevice = () => $(forPrediction() ? "predictDevice" : forInference() ? "inferenceDevice" : "device").value || "auto";
// Supported-task filtering never changes the experiment's target or task.
const browseTask = destinationTask;
const browseDevice = () => $("libraryDevice").value || destinationDevice();
let libraryState = null;
let libraryRequest = 0;
const taskName = (task) =>
  task === "classification" ? tr("分类", "Classification") : tr("回归", "Regression");
const val = (n) => {
  if (n == null || !Number.isFinite(Number(n))) return "—";
  if (n !== 0 && (Math.abs(n) < 1e-4 || Math.abs(n) >= 1e8)) return Number(n).toExponential(3);
  return new Intl.NumberFormat(lang, { maximumSignificantDigits: 5 }).format(n);
};
const byModel = id => modelName(id, tasks());
function modelName(id, task) {
  if (fineTunes[id]) return fineTunes[id].name + tr(" · 微调", " · Fine-tuned");
  if (id === "kernel") return cuqModelName(id);
  if (id === "logistic_ridge") return task === "classification" ? tr("逻辑回归", "Logistic regression") : tr("岭回归", "Ridge regression");
  if (id === "ensemble") return tr("等权集成", "Equal-weight ensemble");
  if (id.startsWith("stack_") && stackLabels[id.slice(6)]) return stackName(id.slice(6));
  if (id === "knn") return tr("K 近邻", "K-nearest neighbors");
  if (id === "custom_fm") return tr("自训 FM（ONNX）", "Your trained FM (ONNX)");
  if (id === "linear")
    return task === "classification"
      ? tr("逻辑回归", "Logistic regression")
      : tr("线性回归", "Linear regression");
  return (
    available.cards.find((c) => c.id === id)?.name ||
    baselines.find((c) => c.id === id)?.labels[lang === "en" ? 1 : 0] ||
    { tabicl: "TabICLv2", tabdpt: "TabDPT", custom_tabdpt: tr("自定义 TabDPT", "Custom TabDPT") }[id] ||
    id
  );
}
function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function appendLink(box, text, url) {
  if (!url) return;
  let safe;
  try {
    safe = new URL(url);
  } catch {
    return;
  }
  if (!["http:", "https:"].includes(safe.protocol)) return;
  const link = el("a", text);
  link.href = safe.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  box.append(link);
}
function action(text, fn, style = "link") {
  const button = el("button", text, style);
  button.type = "button";
  button.onclick = fn;
  return button;
}
function table(id, headers, rows) {
  const t = el("table");
  const head = t.createTHead().insertRow();
  headers.forEach((value) => {
    const th = el("th");
    th.append(value);
    th.scope = "col";
    head.append(th);
  });
  const body = t.createTBody();
  rows.forEach((values) => {
    const row = body.insertRow();
    values.forEach((value) => {
      row.insertCell().textContent = value ?? "—";
    });
  });
  $(id).replaceChildren(t);
}
function message(zh = "", en = "", detail = "") {
  alertText = zh ? [zh, en] : null;
  errorDetail = detail;
  renderAlert();
}
function diagnostic(detail) {
  if (!detail) return detail;
  detail = String(detail);
  if (lang === "zh") {
    const limit = String(detail).match(/^(.+) supports up to ([\d,]+) (training rows|encoded features|training classes|training rows on CPU)\. This fit has ([\d,]+)\.$/);
    if (limit) {
      const label = {"training rows":"训练行数", "training rows on CPU":"CPU 训练行数",
        "encoded features":"编码后特征数", "training classes":"训练类别数"}[limit[3]];
      return limit[1] + " 的" + label + "上限为 " + limit[2] + "，本次为 " + limit[4] + "。";
    }
    detail = detail.replaceAll("GPU failed. Retried on CPU.", "GPU 运行失败，已使用 CPU 重试。");
    const errors = {
      "Not enough free memory to encode the data. Use fewer rows or features.":"可用内存不足，无法编码数据。请减少行数或特征。",
      "Windows ran out of virtual memory. Close unused sessions and retry one model at a time.":"Windows 可用虚拟内存不足。请关闭闲置会话，再逐个运行模型。",
      "GPU memory is insufficient. Close other GPU jobs, use fewer rows or switch to CPU.":"显存不足。请结束其他 GPU 任务、减少数据行数或切换到 CPU。",
      "Try one model at a time or switch to CPU.":"请逐个运行模型，或切换到 CPU。",
      "CUDA error:":"CUDA 错误 ·",
      "The cutoff must leave at least two training rows and one test row.":"边界两侧需要至少两条训练记录和一条测试记录，请调整边界。",
      "The split column must contain numeric values or valid dates.":"请换一个只含数值或有效日期的划分列。",
      "Choose a numeric or datetime split column.":"请选择数值或日期列来划分数据。",
      "The number of distinct groups must be at least the fold count.":"分组数少于折数。请减少折数或更换分组列。",
      "Too few distinct times for this number of rolling windows.":"可用时间点太少。请减少滚动次数或更换时间列。",
      "Choose at least one feature column.":"请保留至少一列作为特征。",
      "Choose 2–20 splits.":"折数或重复次数应为 2 到 20。",
      "Ensemble members changed across folds.":"各轮的成员模型不同，此组合不参与排名。",
      "Cannot form non-overlapping training and test ranges on this column.":"该列无法划分出互不重叠的训练区间和测试区间。请更换划分列。",
      "A cutoff is available only for extrapolation.":"仅外推评估支持指定测试边界。",
      "The cutoff must be finite.":"请输入有限数值作为测试边界。",
      "Enter a valid date as the cutoff.":"请输入有效日期作为测试边界。",
      "Select a split column other than the target.":"请选择目标列以外的列用于数据划分。",
      "Classification requires 2–50 classes.":"分类目标需要 2 至 50 个类别。",
      "Select a primary metric available for this task and evaluation type.":"请选择适用于当前任务和评估目标的主指标。",
      "Ensembling requires at least two selected models.":"请至少选择两个模型进行等权集成。",
      "Ensembling requires at least two successful models with compatible predictions.":"等权集成需要至少两个运行成功且预测结果兼容的模型。",
      "Stacking requires at least four training rows.":"堆叠至少需要 4 条训练记录。请增加训练集样本量。",
      "Stacking needs at least two training examples per class or two disjoint validation folds.":"训练数据不足。请检查每类是否至少有 2 条训练记录，以及能否划分出两个互不重叠的验证集。",
      "Not enough observations for disjoint inner training and validation sets.":"训练记录不足，无法在训练集内划分互不重叠的训练集和验证集。",
      "An inner training fold lacks a class. Stacking was skipped without moving the split.":"部分内部训练折缺少类别。系统保留原划分并跳过堆叠。",
      "Incomplete cross-validation predictions.":"交叉验证预测结果不完整，无法参与堆叠。",
      "Stacking requires two distinct models in the selected group.":"堆叠要求所选组中至少有两个不同的模型。",
      "Stacking requires two distinct models with complete out-of-fold predictions.":"堆叠至少需要两个具有完整折外预测的不同模型。",
      "Classification stacking requires class probabilities.":"分类堆叠要求成员模型提供类别概率。",
      "This model does not provide class probabilities.":"该模型未提供类别概率。",
      "No compatible predictions.":"无适用的预测结果。",
      "The inner training split lacks a class.":"内部训练集缺少类别。",
      "Automatic tuning skipped.":"已跳过自动调参。",
      "Cannot form an inner validation split:":"无法在训练集内划分验证集。",
      "This adapter provides point predictions only.":"该模型仅提供点预测。",
      "Brier score requires class probabilities.":"计算 Brier 分数需要类别概率。",
      "CRPS requires predictive quantiles.":"计算 CRPS 需要预测分位数。",
      "The cross-entropy stacking optimizer did not converge.":"分类堆叠的交叉熵优化未收敛。",
      "The quantile stacking optimizer did not converge.":"回归堆叠的分位数损失优化未收敛。",
      "Could not verify the quantile stacking fit:":"无法验证回归堆叠的拟合结果。",
      "Stacking needs two or more rows and members with finite out-of-fold predictions.":"堆叠需要至少两条记录和两个成员模型，且折外预测值均应为有限数值。",
      "True-class probabilities must be between zero and one.":"真实类别的预测概率必须在 0 到 1 之间。",
      "Stacking requires finite regression targets.":"回归堆叠的目标值必须为有限数值。",
      "Rescale the regression values before fitting a stack.":"请先调整回归目标的数值尺度，再拟合堆叠模型。",
      "Invalid stacking task or fitted layer.":"堆叠任务或已拟合的权重无效。",
      "The stacking objective does not match the prediction task.":"堆叠的优化目标与当前预测任务不一致。",
      "Stacking weights must be nonnegative and sum to one.":"各模型的堆叠权重必须非负且总和为 1。",
      "A stacking weight is below the fitted minimum.":"堆叠权重低于训练时的下限。",
      "Expected a finite prediction column for each stacking member.":"各成员模型的预测值必须为有限数值。",
      "Expected aligned class probabilities from all stacking members.":"各成员模型必须提供类别对应一致的预测概率。",
      "Expected point predictions and ordered regression intercepts.":"回归堆叠需要有效的点预测和按分位点升序排列的截距。",
      "Rescale the regression values before combining predictions.":"请先调整回归目标的数值尺度，再组合各模型的预测结果。",
      "All original members must succeed to reproduce the ensemble.":"复用集成或堆叠方案时，所有原成员模型均需运行成功。",
      "The saved stacking weights do not match this fold's members.":"已保存的堆叠权重与所选轮次的成员模型不匹配。",
    };
    if (Object.hasOwn(errors, detail)) return errors[detail];
    // One message may contain separate warnings from multiple members and folds.
    for (const [message, translated] of Object.entries(errors)) {
      if (detail.includes(message)) detail = detail.replaceAll(message, translated);
    }
    return detail
      .replace(/(\S+) does not support (classification|regression)\./g, (_, id, task) =>
        modelName(id, task) + " 不支持" + (task === "classification" ? "分类" : "回归") + "任务。")
      .replace(/Split (\d+) has only one training class\. Choose a different training range\./g,"第 $1 轮训练集只有一个类别。请核对数据划分。")
      .replace(/Split (\d+) requires at least two training rows and one test row\./g,"第 $1 轮至少需要两条训练记录和一条测试记录。")
      .replace(/Out-of-fold fitting exceeded ([\d.e+-]+) seconds\./g, "生成折外预测超过 $1 秒时限。")
      .replace(/([a-z0-9_]+) is undefined on the validation split\./g, (_, key) =>
        "验证集无法计算 " + (metricInfo[key] ? tr(...metricInfo[key].name) : key) + "。")
      .replace(/Excluded from stacking: ([a-z0-9_]+(?:, [a-z0-9_]+)*)/g, (_, ids) =>
        "未参与堆叠的模型 · " + ids.split(", ").map(id => modelName(id, tasks())).join("、"))
      .replace(/\b([a-z0-9_]+): (?=[\u4e00-\u9fff])/g, (text, id) =>
        knownFM.includes(id) || baselines.some(row => row.id === id) ? modelName(id, tasks()) + " · " : text)
      .replace(/Model exceeded its ([\d.e+-]+) second time limit\./g, "该模型已超过 $1 秒时限。")
      .replace(/Stochastic Optimizer: Maximum iterations \((\d+)\) reached and the optimization hasn't converged yet\./g,
        "优化器已达到 $1 次迭代上限，尚未收敛。");
  }
  const messages = {
    "分类任务需要 2–50 个类别，且每类至少有两条记录。":
      "Classification needs 2–50 classes with at least two observations per class.",
    "分类任务需要 2–50 个类别。": "Classification needs 2–50 classes.",
    "训练集中没有取值变化的预测变量。": "No predictors vary across the training rows.",
    "特征缩放后出现非有限值，请检查数值单位。":
      "Scaling produced non-finite values. Check the numeric units.",
    "无法沿此列切出互不重叠的训练和测试范围。分类时两侧都须覆盖每个类别。":
      "This predictor cannot form disjoint train/test ranges. For classification, both ranges must contain every class.",
    "模型返回的预测行数与测试集不一致。": "The prediction count does not match the test set.",
    "回归预测包含缺失值或无穷值。": "The regressor returned missing or infinite predictions.",
    "模型返回了未在训练集中出现的类别。": "The model predicted a class absent from training.",
    "模型概率列与训练类别不匹配。": "Probability columns do not match the training classes.",
    "类别概率无效。": "The returned class probabilities are invalid.",
    "请选择数据中存在的目标列，所有列名必须唯一。": "Select an existing target and use unique column names.",
    "请选择分类或回归任务。": "Choose classification or regression.",
    "请选择有效的划分模式和外推方向。": "Choose a supported split mode and tail.",
    "外推划分需要一个数值预测列。": "Select a numeric predictor for extrapolation.",
    "每个模型的时限必须为大于 0 的有限秒数。": "The per-model time limit must be positive and finite.",
    "设备必须是 auto、cpu、cuda 或 mps。": "Select auto, CPU, CUDA or MPS.",
    "随机种子应为 0 至 2147483647 的整数。": "Use an integer seed between 0 and 2147483647.",
    "训练比例必须位于 0 和 1 之间。": "The training fraction must be between 0 and 1.",
    "请至少选择一种支持的模型。": "Select at least one supported model.",
    "至少需要四条目标值完整的记录。": "At least four rows must have an observed target.",
    "回归目标必须是有限的数值。": "Regression requires a finite numeric target.",
    "请提高训练集占比，至少保留两条训练记录。":
      "Increase the training fraction to retain at least two training rows.",
    "当前 PyTorch 运行环境无法使用 CUDA。": "CUDA is unavailable in the current PyTorch runtime.",
  };
  if (Object.hasOwn(messages, detail)) return messages[detail];
  for (const [message, translated] of Object.entries(messages)) {
    if (detail.includes(message)) detail = detail.replaceAll(message, translated);
  }
  return detail
    .replace(
      /已达到 ([\d.e+-]+) 秒时限并终止该模型进程。/gu,
      "Stopped the model process at the $1-second limit.",
    )
    .replace(
      /(.+) 有超过 100 个训练类别，请先移除标识符或高基数文本列。/gu,
      "$1 has more than 100 training categories. Remove identifiers or high-cardinality text columns.",
    );
}
function renderAlert() {
  $("globalAlert").hidden = !alertText;
  $("alertContent").textContent = alertText
    ? tr(...alertText) + (errorDetail ? " · " + diagnostic(errorDetail) : "")
    : "";
}
async function api(url, body) {
  const options = { headers: { "X-TabBench-Language": lang, ...fileLimits.headers(body) } };
  if (body !== undefined) {
    options.method = "POST";
    options.body = body;
    options.headers["X-TabBench"] = "1";
    if (window.workbenchPage) options.headers["X-TabBench-Page"] = window.workbenchPage.id;
  }
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok)
    throw Error(
      payload.error || tr("请求失败，请查看本地终端。", "Request failed. Check the local terminal."),
    );
  return payload;
}
function showSection(name) {
  const inLibrary = key => key === "datasets" || key === "models";
  if (name === "library") name = inLibrary(selectedSection) ? selectedSection : "datasets";
  const screen = inLibrary(name) ? "library" : name;
  const top = ["experiments", "interpretation"].includes(name) ? "workbench" : screen;
  if (screen === "library" && !inLibrary(selectedSection)) enterModelLibrary(selectedSection);
  if (name === "guide" && selectedSection !== "guide")
    guideLibrarySource = inLibrary(selectedSection) ? libraryOrigin : selectedSection;
  const changed = name !== selectedSection;
  if (changed) leaveJobView();
  if (changed && selectedSection === "workbench" && progressState &&
      ["result","error"].includes(progressState.phase)) $("evaluationProgress").hidden = true;
  if (changed) window.scrollTo(0,0);
  selectedSection = name;
  if (progressState) renderProgress();
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  document.querySelectorAll(".screen").forEach((e) => (e.hidden = e.id !== screen));
  document.querySelectorAll("[data-library]").forEach((button) => {
    const active = button.dataset.library === name;
    $(button.dataset.library).hidden = !active;
    button.classList.toggle("active", active);
    button.setAttribute("aria-current", active ? "page" : "false");
  });
  document.querySelectorAll("[data-section]").forEach((e) => {
    e.classList.toggle("selected", e.dataset.section === top);
    e.setAttribute("aria-current", e.dataset.section === top ? "page" : "false");
  });
  if (changed && name === "predict") predictionPage.refreshModels();
  if (changed && name === "models") {
    refreshRemovalActions();
    refreshLibrary();
  }
  if (changed && name === "datasets") window.dispatchEvent(new Event("tabbench:datasets"));
  if (changed && name === "workbench" && $("evaluation").value === "inference") {
    if (inferenceAvailability?.failed) inferenceAvailability = null;
    runEnabled();
  }
  if (changed && modelSetups.size) renderSetupStatus();
  if (name === "experiments") studies.refresh();
  if (name === "interpretation") {
    $("backFromInterpretation").hidden = !result;
    interpretationPage.render();
  }
}
function showView(name) {
  selectedView = name;
  // Keep the same view selection on both result tabs.
  const destination = name === "plots" ? $("plotHeading") : document.querySelector("#scores .ranking-heading");
  if ($("resultAnalysis").parentElement !== destination) destination.append($("resultAnalysis"));
  document.querySelectorAll(".pane").forEach((e) => (e.hidden = e.id !== name));
  document.querySelectorAll("[data-view]").forEach((e) => {
    e.classList.toggle("active", e.dataset.view === name);
    e.setAttribute("aria-current", e.dataset.view === name ? "page" : "false");
  });
  if (name === "plots") showDiagnostics();
}
$("openInterpretation").onclick = () => {
  if ($("resultModel")) interpretationPage.select($("resultModel").value, Number($("resultFold")?.value || 1));
  showSection("interpretation");
};
function defaultRegressionDataset() {
  const options = catalog.filter(d => d.available && d.task === "regression");
  return options.find(d => d.id === "uci_165")?.id || options[0]?.id || "upload";
}
function renderDatasetSelector() {
  const select = $("dataset");
  const uq = realCuq();
  let id = select.value || "iris";
  if (uq && id !== "upload" && !catalog.some(d => d.id === id && d.task === "regression" && d.available)) {
    select.dataset.beforeUq = id;
    id = defaultRegressionDataset();
  } else if (!uq && select.dataset.beforeUq) {
    id = select.dataset.beforeUq;
    delete select.dataset.beforeUq;
  }
  select.dataset.mode = $("evaluation").value;
  select.replaceChildren();
  for (const type of uq ? ["regression"] : ["classification", "regression"]) {
    const group = el("optgroup");
    group.label = taskName(type);
    catalog
      .filter((d) => d.task === type && d.available)
      .forEach((d) => group.append(new Option(local(d, "title"), d.id)));
    $("dataset").append(group);
  }
  $("dataset").add(new Option(tr("上传文件…", "Upload a file…"), "upload"));
  $("dataset").value = id;
}
function sampleGuide() {
  const panel = el("details", undefined, "sample-guide");
  panel.append(el("summary", tr("可选 · 导入前缩小 CSV", "Optional · Reduce CSV size before upload")));
  panel.append(el("p", tr("可在选择文件前勾选「随机抽样」。如果文件超过上限，可先在本地抽样。以下示例最多保留 10,000 行，保留所有列。", "You can select Random sample before choosing a file. If the file exceeds the upload limit, these local examples keep up to 10,000 rows and all columns.")));
  const py = [
    "import pandas as pd", "sample = pd.read_csv('source.csv')",
    "if len(sample) > 10000:", "    sample = sample.sample(10000, random_state=42).sort_index()",
    "sample.to_csv('tabbench_sample.csv', index=False)"
  ];
  const r = [
    'd <- read.csv("source.csv", check.names = FALSE)', "set.seed(42)",
    "rows <- if (nrow(d) > 10000) sort(sample.int(nrow(d), 10000)) else seq_len(nrow(d))",
    'write.csv(d[rows, , drop = FALSE], "tabbench_sample.csv", row.names = FALSE)'
  ];
  for (const [name, lines] of [["Python", py], ["R", r]]) panel.append(el("strong", name), el("pre", lines.join("\n")));
  return panel;
}
function uploadDescription() {
  if (!profile) return "";
  const target = $("target").value,
    used = new Set(studies.features()), n = used.size;
  const nx = profile.numeric.filter((c) => used.has(c)).length;
  if (!target) return tr("未能匹配目录中的目标列，请手动选择。", "The catalog target could not be matched. Select a target column.");
  const notes = {
    uci_22: tr("已补全第 37 列的列名 class（白方能否获胜）。", "Added the missing header for column 37, class (whether White wins)."),
    uci_63: tr("已移除表头中多余的重复列名，保留全部数据列。", "Removed one extra header label. All data columns are preserved."),
    uci_174: tr("已为重名列添加后缀 _2。建议按受试者划分训练集和测试集。", "Added _2 to duplicate headings. Split by participant to prevent overlap."),
    uci_336: tr("已将 NaN 视为缺失值，并清除标签两端的空白。", "Read NaN as missing and trimmed whitespace from class labels."),
    uci_235: tr("已将问号视为缺失值。缺少目标值的记录不参与评估。", "Read ? as missing. Rows without an observed target are excluded from evaluation."),
    uci_90: tr("已将问号和 NaN 视为缺失值。", "Read ? and NaN as missing."),
    uci_149: tr("已按 UCI 原始文件 xai.dat 修正第 753 条记录的列错位，类别为 bus。", "Corrected the shifted fields in record 753 using UCI xai.dat. The class is bus."),
  };
  const source = profile.catalog_source;
  const note = notes[source] || (["uci_365", "uci_571", "uci_597"].includes(source)
    ? tr("已将 NaN 视为缺失值。", "Read NaN as missing.") : "");
  const rare = tasks() === "classification" && profile.targets?.[target]?.singleton != null
    && ["random","repeated"].includes($("splitMode").value);
  const omitted = (profile.importExclusions || []).filter(c => c !== target && !used.has(c));
  return tr(
    "目标列 " + target + "；" + nx + " 个数值特征，" + (n - nx) + " 个其他特征。请核对任务类型与目标列。",
    "Target: " +
      target +
      ". " +
      nx +
      " numeric and " +
      (n - nx) +
      " other predictors. Check the task and target before running.",
  ) + (note ? " " + note : "") + (rare ? tr(
    " 仅有一条记录的类别只参与训练，测试结果不涵盖这些类别。", " Single-row classes are kept in training only and are not evaluated."
  ) : "") + (omitted.length ? tr(" 已按数据集说明排除 ", " Columns excluded by the dataset guidance · ") + omitted.join(", ") : "");
}
function renderProfile({keepInputs = false} = {}) {
  studies.renderRoles(keepInputs);
  evaluationSample.render();
  if (profile && !evaluationSample.pending()) $("sampleInfo").textContent = sampleSummary(profile);
  const d = catalog.find((r) => r.id === $("dataset").value);
  $("dataTitle").textContent = d
    ? local(d, "title")
    : $("file").files[0]?.name || tr("上传数据", "Upload a dataset");
  $("domain").textContent = d ? local(d, "domain") + " / " + taskName(tasks()) : tr("本地文件", "Local file");
  $("detail").textContent = d ? local(d, "description") : [sampleSummary(profile), uploadDescription()].filter(Boolean).join(" · ");
  $("stats").replaceChildren();
  $("previewTable").replaceChildren();
  $("previewCount").textContent = "";
  if (!profile) return;
  for (const [label, num] of [
    [tr("样本数", "Rows"), profile.n],
    [tr("预测特征", "Predictors"), studies.features().length],
    [tr("缺失单元格", "Missing cells"), profile.missing],
  ]) {
    const item = el("div");
    item.append(el("small", label), el("strong", val(num)));
    $("stats").append(item);
  }
  const shown = profile.columns.slice(0, 60);
  if ($("target").value && !shown.includes($("target").value)) shown.push($("target").value);
  $("previewCount").textContent = tr(
    "前 " + profile.rows.length + " 行",
    "First " + profile.rows.length + " rows",
  ) + (shown.length < profile.columns.length ? " · " + shown.length + " / " + profile.columns.length + tr(" 列", " columns") : "");
  table(
    "previewTable",
    shown.map((n) => (n === $("target").value ? n + " · " + tr("目标", "target") : n)),
    profile.rows.map((r) => shown.map((c) => r[c])),
  );
}
function renderSplitControls() {
  studies.split();
}
function renderDevices() {
  const old = $("device").value || "auto";
  const devices = available.devices.length
    ? available.devices
    : [
        { id: "auto", available: true },
        { id: "cpu", available: true },
        { id: "cuda", available: false },
      ];
  for (const id of ["device", "libraryDevice", "inferenceDevice", "predictDevice"]) {
    const current = $(id).value;
    $(id).replaceChildren(
      ...devices.map((d) => {
        const label = d.id === "auto" ? tr("自动检测", "Auto-detect") : d.id === "cuda" ? "CUDA GPU" : d.id === "mps" ? "Apple GPU (MPS)" : "CPU";
        const option = new Option(label + (d.available ? "" : tr("（不可用）", " (unavailable)")), d.id);
        option.disabled = !d.available;
        return option;
      }),
    );
    if (id === "libraryDevice") {
      $(id).prepend(new Option(tr("沿用原设置", "Original device"), ""));
      $(id).value = devices.some(d => d.id === current && d.available) ? current : "";
    } else {
      const wanted = id === "device" ? old : current;
      $(id).value = devices.some((d) => d.id === wanted && d.available) ? wanted : "auto";
    }
  }
  const metal = devices.find(d => d.id === "mps");
  if (metal) {
    $("deviceDetail").textContent = metal.available
      ? tr("支持的模型可使用 Apple GPU（MPS），其他模型使用 CPU。", "Compatible models can use the Apple GPU (MPS). Others use the CPU.")
      : tr("检测到 Apple Silicon。准备 PyTorch 环境并通过 MPS 检查后可启用 GPU。", "Apple Silicon detected. GPU use requires PyTorch and a successful MPS check.");
    $("deviceDetail").title = "";
    return;
  }
  const gpu = devices.find((d) => d.id === "cuda");
  $("deviceDetail").textContent = gpu?.available
    ? gpu.hardware_name || gpu.detail || "CUDA GPU"
    : gpu?.hardware_detected
      ? (gpu.hardware_name || "NVIDIA GPU") + tr(" · 需准备 CUDA", " · CUDA setup needed")
      : tr("可用设备：CPU。", "Available device: CPU.");
  $("deviceDetail").title = gpu?.detail || "";

}
function setupReason(id, task, state) {
  if (id === "logistic_ridge" && task === "classification") return tr("另见逻辑回归", "See logistic regression");
  const entry = catalogAdapters.get(id);
  if (entry && !entry.tasks.includes(task)) return tr("不支持此任务", "Other task");
  if (entry?.adapter === "optional" && !state?.statuses[id]?.ready)
    return tr("待准备", "Setup needed");
  if (["xgboost", "catboost", "custom_fm"].includes(id) && !state?.statuses?.[id]?.ready)
    return tr("需安装", "Setup needed");
  const imported = weights[id];
  if (id.startsWith("custom_") && !imported) return tr("待导入", "Import weights");
  if (imported?.task && imported.task !== task) return tr("任务不匹配", "Other task");
  if (fineTunes[id]) return setupReason(fineTunes[id].base, task, state);
  if (["tabicl", "tabdpt", "custom_tabdpt", "kumo", "mlp", "tabm"].includes(id) && !state?.statuses[id]?.ready)
    return tr("待准备", "Setup needed");
  return "";
}
function modelAvailability(id) {
  return setupReason(id, tasks(), available);
}
// A stable name across tasks, even when the fitted estimator changes.
function modelOptionName(id) {
  return id === "linear" ? tr("线性模型", "Linear model") : modelName(id, "regression");
}
function runLimit(id, task, state, device, shape) {
  const reason = id === "kernel" ? tr("仅用于区间估计", "Intervals only") :
    id === "logistic_ridge" && task === "classification" ? tr("仅支持回归", "Regression only") :
    setupReason(id, task, state);
  if (reason) return {blocked:true, reason};
  return sizeLimit(id, state, device, shape);
}
function renderModelOptions(scope, container, fold, task, limit) {
  const ids = modelList.ids();
  const focused = container.contains(document.activeElement) && document.activeElement.value;
  const scroll = container.scrollTop;
  const inputs = [];
  container.classList.add("modelChoices");
  container.replaceChildren(...ids.map(id => {
    const label = el("label", undefined, "check");
    const input = el("input");
    const {blocked, reason} = limit(id);
    input.type = "checkbox";
    if (scope !== "predict") input.name = scope === "inference" ? "inference_model" : "model";
    input.value = id;
    input.disabled = !!blocked;
    input.checked = !blocked && modelList.checked(scope, id);
    inputs.push(input);
    label.append(input, el("span", modelOptionName(id)));
    if (id === "linear") label.title = modelName(id, task);
    if (reason) label.append(el("small", reason));
    return label;
  }));
  if (!ids.length) container.append(el("small", tr("请从模型库添加模型。", "Add models from the library.")));
  compactSelection(fold, ids.length, inputs.filter(input => input.checked).length);
  container.scrollTop = scroll;
  if (focused) inputs.find(input => input.value === focused)?.focus({preventScroll:true});
}
function refreshModelChoices() {
  updateCuqChoices();
  renderChoices();
  predictionPage.render();
}
// Only long lists need disclosure. Visibility never changes selected models.
function compactSelection(buttonId, size, selected) {
  const button = $(buttonId), list = $(button.getAttribute("aria-controls"));
  button.hidden = size <= 6;
  const refresh = () => {
    list.hidden = !button.hidden && button.dataset.fold === "closed";
    button.setAttribute("aria-expanded", String(!list.hidden));
    button.textContent = (list.hidden ? tr("展开列表","Show list") : tr("收起列表","Hide list")) +
      tr(" · 已选 " + selected + " 个", " · " + selected + " selected");
  };
  button.onclick = () => { button.dataset.fold = list.hidden ? "open" : "closed"; refresh(); };
  refresh();
}
// Mouse, keyboard and touch share one tooltip. Read current localized help
// on demand so changing models or language cannot leave stale descriptions.
function bindSettingHelp() {
  const tip = $("settingTip");
  let active, pinned;
  const hide = () => { active = pinned = null; tip.hidden = true; };
  function show(button) {
    const ids = button.dataset.hint.split(" ");
    const contents = ids.map(id => $(id)).filter(n => !n.classList.contains("storage-note") || !n.hidden);
    tip.textContent = contents.map(n => n.textContent.trim()).filter(Boolean).join(" · ");
    if (!tip.textContent) return hide();
    active = button;
    tip.hidden = false;
    const rect = button.getBoundingClientRect();
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 12, rect.left + rect.width / 2 - w / 2)) + "px";
    tip.style.top = (rect.bottom + h + 12 < innerHeight ? rect.bottom + 7 : Math.max(6, rect.top - h - 7)) + "px";
  }
  for (const button of form.querySelectorAll("[data-hint]")) {
    button.addEventListener("pointerenter", e => {
      if (e.pointerType !== "touch" && !pinned) show(button);
    });
    button.addEventListener("pointerleave", () => { if (active === button && !pinned) hide(); });
    button.addEventListener("focus", () => { if (button.matches(":focus-visible")) show(button); });
    button.addEventListener("blur", () => { if (active === button) hide(); });
    if (!button.dataset.taskChoice) button.onclick = () => {
      if (pinned === button) return hide();
      show(button);
      pinned = button;
    };
  }
  document.addEventListener("pointerdown", e => { if (active && !active.contains(e.target)) hide(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") hide(); });
  window.addEventListener("scroll", hide, true);
  window.addEventListener("resize", hide);
}
bindSettingHelp();

function renderChoices() {
  syncTaskButtons();
  const shape = evaluationShape();
  renderModelOptions("workbench", $("modelChoices"), "foldEvaluationModels", tasks(),
    id => runLimit(id, tasks(), available, $("device").value, shape));
  runEnabled();
}
function localizeFilePicker(input) {
  let picker = input.parentElement;
  if (!picker.classList.contains("file-picker")) {
    picker = el("div", undefined, "file-picker");
    const button = el("span", undefined, "small-button file-picker-button");
    button.setAttribute("aria-hidden", "true");
    const filename = el("span", undefined, "file-picker-name");
    filename.id = input.id + "-filename";
    input.setAttribute("aria-describedby", [input.getAttribute("aria-describedby"), filename.id].filter(Boolean).join(" "));
    input.before(picker);
    picker.append(button, filename, input);
    input.addEventListener("change", () => localizeFilePicker(input));
  }
  const action = tr("选择文件", "Choose file");
  const filename = input.files[0]?.name || tr("尚未选择文件", "No file selected");
  picker.querySelector(".file-picker-button").textContent = action;
  picker.querySelector(".file-picker-name").textContent = filename;
  input.title = action + " · " + filename;
}
async function refreshLibrary() {
  const request = ++libraryRequest;
  const task = browseTask(), device = browseDevice();
  const section = $("models");
  section.setAttribute("aria-busy", "true");
  section.querySelectorAll(".selection-toggle,.pick-remove,.prepare-box button").forEach(button => { button.disabled = true; });
  try {
    const state = available.cards.length && task === tasks() && device === $("device").value ? available :
      await api("/models?" + new URLSearchParams({task, device}));
    if (request === libraryRequest) libraryState = state;
  } catch (e) {
    if (request !== libraryRequest) return;
    libraryState = null;
    message("无法读取所选任务和设备的状态。", "Could not load model availability for these filters.", e.message);
  } finally {
    if (request === libraryRequest) {
      section.setAttribute("aria-busy", String(checkingModels));
      renderModelCards();
      renderSetupStatus();
    }
  }
}
async function refreshModels() {
  const version = ++modelRequest;
  checkingModels = true;
  $("models").setAttribute("aria-busy", "true");
  $("models").querySelectorAll(".selection-toggle").forEach(button => { button.disabled = true; });
  runEnabled();
  try {
    const payload = await api(
      "/models?" + new URLSearchParams({ task: tasks(), device: $("device").value || "auto" }),
    );
    if (version !== modelRequest) return;
    available = payload;
    updateCuqChoices();
  } catch (e) {
    if (version !== modelRequest) return;
    available = { cards: [], statuses: {}, devices: [] };
    message("无法读取基础模型状态。", "Could not read foundation model status.", e.message);
  }
  checkingModels = false;
  renderDevices();
  renderChoices();
  await refreshLibrary();
  runEnabled();
}
function targetReason() {
  if (!profile) return "";
  const name = $("target").value;
  const target = profile.targets?.[name];
  if (!target) return tr("请选择目标列。", "Choose a target column.");
  if (!studies.features().length) return tr("请在数据预览中至少勾选一列用于预测。", "Select at least one input column in Data preview.");
  if (target.rows < 4) return tr(name + " 的有效目标少于 4 行。", name + " needs at least four observed targets.");
  if (tasks() === "regression" && !target.finite_numeric)
    return tr(name + " 含非数值目标，请选择分类或更换目标列。", name + " contains nonnumeric targets. Choose classification or another target.");
  if (tasks() === "classification" && (target.classes < 2 || target.classes > 50))
    return tr(name + " 需要 2–50 个类别。请核对任务和目标列。", name + " needs 2–50 classes. Check the task and target.");
  if (tasks() === "classification" && ["random","repeated"].includes($("splitMode").value) &&
      target.class_counts?.filter(n => n >= 2).length < 2)
    return tr("分层划分要求至少两个类别各有两条记录。请核对标签或增加样本。",
      "At least two classes need two or more rows each. Check the labels or add observations.");
  return "";
}
function runEnabled() {
  if ($("evaluation").value === "inference") {
    $("reusePanel").hidden = true;
    $("run").disabled = busy || pendingSubmission || !checkCuqSelection();
    return;
  }
  const targetIssue = targetReason();
  const tuningIssue = renderTuning();
  const reuse = comparisonReuse.render();
  const issue = ($("dataset").value === "upload" && fileLimits.issue($("file").files[0])) || targetIssue || tuningIssue;
  // Optional native runtimes can take a few seconds to probe. The shipped
  // baselines are independent, but never silently drop a saved model choice.
  const waiting = checkingModels && modelList.ids().some(id => modelList.checked("workbench", id) && !defaultModels.includes(id));
  const empty = profile && !waiting && !loading && !form.querySelector("input[name=model]:checked");
  $("runHint").textContent = issue || (waiting ? tr("正在检查所选模型的运行环境…", "Checking the selected models…") :
    empty ? tr("请至少勾选一个可用模型。", "Select at least one available model.") : "");
  $("target").setAttribute("aria-invalid", String(Boolean(targetIssue && studies.features().length)));
  $("run").disabled = Boolean(busy || loading || waiting || !profile || issue || empty || reuse.blocked ||
    evaluationSample.pending());
}
// Mark individual mutating actions, including controls created by a filter
// while a run is in progress. Keep pre-existing disabled states intact.
function setIdleAvailability(control, disabled) {
  delete control.dataset.lockedForRun;
  control.disabled = Boolean(disabled);
  return whenIdle(control);
}
function whenIdle(control) {
  control.dataset.idleOnly = "";
  if (busy && !control.disabled) {
    control.disabled = true;
    control.dataset.lockedForRun = "";
  } else if (!busy && control.hasAttribute("data-locked-for-run")) {
    control.disabled = false;
    delete control.dataset.lockedForRun;
  }
  return control;
}
function lock(value, owner = "comparison") {
  busy = value;
  form.inert = value && owner === "comparison";
  $("objectiveSwitch").inert = value;
  $("roleEditor").inert = form.inert;
  $("predictForm").inert = value && owner === "prediction";
  document.querySelectorAll("[data-idle-only]").forEach(whenIdle);
  $("libraryDevice").disabled = value || destinationLocked();
  $("cudaSetup").disabled = value || pendingSetup("mlp");
  $("clearHistory").disabled = value || !$("historyRows").querySelector(".study-row");
  if (selectedSection === "experiments" && !value) studies.refresh();
  predictionPage.renderControls();
  interpretationPage.render();
  renderJobs();
  if (modelSetups.size) renderSetupStatus();
  runEnabled();
  if (!value) syncPreparedModels();
}
function dataForm() {
  const body = new FormData(form);
  studies.fill(body);
  if ($("evaluation").value === "performance") {
    body.set("primary_metric", tasks() === "classification" ? "accuracy" : "rmse");
    writeStacking(body);
  }
  if ($("dataset").value !== "upload") body.delete("file");
  writeSample(body, evaluationSample.value());
  Object.entries(weights).forEach(([id, checkpoint]) => body.set("weight_" + id, checkpoint.token));
  return body;
}
async function preview(uploadSettings = {}) {
  localizeFilePicker($("file"));
  const version = ++previewRequest;
  const previousTable = profile?.fingerprint;
  const previousQuery = $("cuqQueryRows").value;
  loading = true;
  profile = null;
  if (!uploadSettings.retry) {
    $("cuqQueryRows").value = "";
    $("cuqRowPreview").replaceChildren();
    $("cuqRowPicker").open = true;
    cuqPreviewKey = null;
    studies.reset();
    if (uploadSettings.newFile) evaluationSample.newFile();
    else if (!uploadSettings.firstSheet) {
      const selected = catalog.find(d=>d.id===$("dataset").value);
      const initial = selected?.cached && selected.n > 100000 ? {sample_rows:10000,sample_seed:42} : null;
      evaluationSample.reset(uploadSettings.sample ?? initial);
    }
  }
  message();
  runEnabled();
  const upload = $("dataset").value === "upload";
  if (!upload) lastExample = $("dataset").value;
  $("examplePicker").hidden = upload;
  $("useExampleData").setAttribute("aria-pressed", String(!upload));
  $("useFile").setAttribute("aria-pressed", String(upload));
  $("uploadWrap").hidden = !upload;
  $("evaluationSampling").hidden = !upload && !catalog.some(d=>d.id===$("dataset").value && d.cached);
  $("fileLimitMiB").disabled = !upload;
  $("sheetWrap").hidden = !$("sheet").options.length || !upload;
  $("target").replaceChildren();
  renderProfile();
  renderChoices();
  renderDatasetCards();
  if (upload && (!$("file").files.length || evaluationSample.pending())) {
    loading = false;
    runEnabled();
    return;
  }
  try {
    const p = await api("/preview", dataForm());
    if (version !== previewRequest) return;
    if (p.choose_sheet) {
      $("sheetWrap").hidden=false;
      $("sheet").replaceChildren(new Option(tr("请选择工作表…","Select a worksheet…"),""),...p.sheets.map(s=>new Option(s,s)));
      $("sheet").focus();
      return;
    }
    // Applying another random sample is a preview retry. Row selections
    // are valid for the original sample only, even when the file is unchanged.
    // Non-retries already cleared the field before the request. Preserve
    // any selection the user typed while the new preview was loading.
    if (uploadSettings.retry && previousTable !== p.fingerprint && $("cuqQueryRows").value === previousQuery)
      $("cuqQueryRows").value = "";
    profile = p;
    const d = catalog.find((row) => row.id === $("dataset").value);
    $("target").replaceChildren(...p.columns.map((c) => new Option(c, c)));
    const original = p.catalog_source && catalog.find(row => row.id === p.catalog_source);
    const entry = upload ? (original || importEntry) : (d?.cached ? d : null);
    const suggested = d || entry;
    const plan = entry ? datasetImportPlan(entry, p.columns) : null;
    const wanted = uploadSettings.target || (plan ? plan.target : suggested?.target);
    if (plan) {
      profile.importExclusions = plan.excluded;
      studies.exclude(plan.excluded);
      if (!p.columns.includes(wanted)) {
        $("target").prepend(new Option(tr("请选择目标列…", "Select a target column…"), ""));
        $("target").options[0].disabled = true;
      }
    }
    $("target").value = p.columns.includes(wanted) ? wanted : plan ? "" : p.columns.at(-1);
    const idx = p.columns.indexOf($("target").value);
    $("task").value = uploadSettings.task || (suggested
      ? suggested.task
      : p.numeric.includes($("target").value) && p.distinct[idx] > 10
        ? "regression"
        : "classification");
    $("sheetWrap").hidden = !p.sheets?.length;
    $("sheet").replaceChildren(...(p.sheets || []).map((s) => new Option(s, s)));
    if (p.sheet) $("sheet").value = p.sheet;
    renderSplitControls();
    if (d?.id === "uci_560") {
      $("splitMode").value = "extrapolation";
      $("tail").value = "high";
      renderSplitControls();
      $("splitColumn").value = "hour_index";
    }
    renderProfile();
    renderDatasetCards();
    loading = false;
    renderChoices();
    await refreshModels();
  } catch (e) {
    if (version === previewRequest) message("无法读取数据。", "Could not load data.", e.message);
  } finally {
    if (version === previewRequest) {
      loading = false;
      runEnabled();
    }
  }
}
async function prepare(card, device = browseDevice(), selection = null) {
  if (busy || pendingSetup(card.id)) return;
  const task = browseTask();
  if (!selection && !card.id.startsWith("custom_")) return showModelPlan(card, device, task);
  const shared = selection && libraryState?.statuses[card.id]?.shared_release;
  const confirmText = shared
    ? tr("使用所选文件在本机验证 " + card.name + " 的分类和回归任务？共用权重只需导入一次。首次安装可能联网下载依赖和辅助文件。",
         "Verify both tasks for " + card.name + " with these shared files? Import once. First use may download dependencies and support files.")
    : selection
    ? tr("使用所选文件在本机验证 " + card.name + "（" + taskName(task) + "）？首次使用可能需要联网下载依赖和辅助文件。",
         "Set up " + card.name + " for " + task + " using the selected files on this computer? First use may require downloading dependencies and supporting files.")
    : ["xgboost", "catboost", "custom_fm"].includes(card.id)
    ? tr("在本机安装并验证 " + card.name + " 的 CPU 依赖？安装需要联网。",
         "Install and verify CPU dependencies for " + card.name + " locally? Internet access is required.")
    : ["tabm", "mlp"].includes(card.id)
    ? tr(
        "安装 " +
          (card.id === "tabm" ? "TabM + " : "") +
          device.toUpperCase() +
          " PyTorch 运行环境？请预留数 GB 磁盘空间。",
        "Install the " +
          (card.id === "tabm" ? "TabM + " : "") +
          device.toUpperCase() +
          " PyTorch runtime? Allow several GB of disk space.",
      )
    : tr(
        "准备 " + card.name + " 的" + taskName(task) + "环境和权重？首次下载依赖可能需要数 GB 空间。",
        "Prepare " +
          card.name +
          " for " +
          task +
          "? First-time dependencies may need several GB of disk space.",
      );
  const policy = libraryState?.statuses[card.id]?.access;
  const notice = selection && policy && ["manual","gated","restricted"].includes(policy.mode)
    ? tr(policy.zh,policy.en) + "\n\n" : "";
  if (!window.confirm(notice + confirmText)) return;
  const body = new FormData();
  body.set("model", card.id);
  body.set("device", device);
  if (selection) {
    for (const [name, file] of selection) body.append("weights", file, name);
  }
  const url = "/prepare/" + task + (selection ? "?model=" + encodeURIComponent(card.id) : "");
  return queueSetup(card, task, device, async job => {
    if (selection) setupUpdate(job,{type:"setup", task, phase:"importing"});
    const state = await streamResult(url, body, event => setupUpdate(job, event));
    if (state.ready) chosenWeights.delete(card.id + "-" + task);
    return state;
  }, shared ? ["classification","regression"] : [task]);
}
async function importWeights(file, model) {
  if (busy || pendingSetup(model)) return;
  const limit = fineTunes[model] ? 1536 * 1024 ** 2 : { custom_tabdpt: 270000000, custom_fm: 512 * 1024 ** 2, custom_mlp: 32 * 1024 ** 2 }[model];
  if (file.size > limit) {
    message("权重超过此架构的文件限制。", "The file exceeds this architecture’s weight limit.");
    $("importFeedback").textContent = $("alertContent").textContent + tr(" 文件上限为 ", " File limit: ") + Math.floor(limit / 1024 ** 2) + " MiB.";
    return;
  }
  const task = browseTask(), device = browseDevice();
  return queueSetup({id:model, name:file.name, importing:true}, task, device, async () => {
    const body = new FormData();
    body.set("weights", file);
    if (fineTunes[model]) {
      body.set("task", task);
      body.set("device", device);
    }
    weights[model] = await api("/weights?model=" + model, body);
    if (activeImport === model && $("modelFile").files[0] === file) clearImportFile();
  });
}
async function useExample() {
  if (busy || pendingSetup("custom_tabdpt")) return;
  const task = browseTask(), device = browseDevice();
  const body = new FormData();
  body.set("task", task);
  body.set("device", device);
  return queueSetup({id:"custom_tabdpt", name:"TabDPT 1.3"}, task, device, async () => {
    weights.custom_tabdpt = await api("/weights/example", body);
  });
}
function renderResult() {
  const payload = result;
  const intro = $("evalIntro");
  intro.querySelector("h1").textContent = payload
    ? tr("模型评估", "Model evaluation") : tr("欢迎使用 TabBench", "Welcome to TabBench");
  intro.querySelector("p").textContent = payload
    ? tr("比较模型表现，查看每条记录的预测结果。", "Compare models and inspect predictions for individual rows.")
    : tr("用示例或自己的数据，比较表格基础模型、神经网络和传统方法的预测效果。",
         "Compare tabular foundation models, neural networks and classical methods on your data or a sample.");
  $("rankingSection").hidden = !payload;
  // A comparison can finish while the user is browsing the history panel.
  if (progressState?.phase === "result" && progressState.report !== evaluationOutcomes.summary(payload)) {
    progressState = null;
    $("evaluationProgress").hidden = true;
  }
  evaluationOutcomes.sync(progressState, payload);
  $("rankingSection").classList.toggle("classification", payload?.task === "classification");
  if (payload !== scorePayload) {
    $("metricDetails").open = false;
  }
  studies.actions(payload);
  hideMetricHelp();
  $("resultAnalysis").hidden = !payload || payload.task === "classification";
  resetDiagnostics();
  $("plotSummary").textContent = tr("完成模型评估后可查看测试集上的预测表现。", "Run a comparison to see how models performed on held-out rows.");
  for (const id of ["compactRanks", "scoreTable", "predTable", "chart", "recommend", "notices"]) $(id).replaceChildren();
  $("predictionWorkspace").querySelectorAll(".dl").forEach((b) => (b.hidden = !payload?.[b.dataset.export]?.length));
  $("summary").textContent = tr("请选择模型并运行评估。", "Choose models and run a comparison.");
  $("predInfo").textContent = tr(
    "运行后查看每条测试样本的真实值与预测。",
    "Run a comparison to inspect predictions for each test case.",
  );
  if (!payload) {
    scorePayload = null;
    return;
  }
  const cls = payload.task === "classification";
  const distributionKey = cls ? "brier" : "crps";
  const withDistribution = !cls && payload.evaluation !== "prediction";
  const distPrimary = !cls && quantileMetrics.includes(payload.primary_metric);
  if (payload !== scorePayload) $(distPrimary ? "distributionView" : "pointView").checked=true;
  $("distributionView").disabled = !withDistribution;
  if (!withDistribution) $("pointView").checked = true;
  const view = $("distributionView").checked ? "distribution" : "point";
  const probabilistic = view === "distribution";
  const fields = metricGroups(payload.task)[view];
  const mainView=distPrimary===probabilistic;
  const rec = payload.recommendation;
  const key = mainView ? payload.primary_metric : fields[0];
  const multi=payload.n_splits>1;
  const rows = payload.scores;
  const displayName = id => modelName(id, payload.task);
  $("summary").textContent =
    (payload.source ? studies.sourceName(payload.source) + " · " : "") +
    taskName(payload.task) + " · " +
    tr("目标列 ", "Target ") +
    payload.target +
    " · " +
    (multi ? payload.n_splits+tr(" 轮均值 · 首轮训练 "," splits averaged · First split train ") : tr("训练 ", "Train ")) +
    payload.n_train +
    " · " +
    tr("测试 ", "Test ") +
    payload.n_test +
    " · " +
    tr("种子 ", "Seed ") +
    payload.seed +
    (payload.omitted ? " · " + tr("已跳过缺少目标或划分值的行 ", "Skipped missing targets or split values ") + payload.omitted : "");
  const split = payload.split;
  if (split?.training_only_classes?.length)
    $("summary").append(el("br"), tr("以下类别仅参与训练，没有测试样本。", "Training only, no test rows for these classes. "),
      split.training_only_classes.join(", "));
  if (split?.mode === "extrapolation") {
    const range = (a) => (Array.isArray(a) ? a.map(v=>typeof v==="string"?v:val(v)).join(" – ") : "—");
    $("summary").append(
      el("br"),
      document.createTextNode(
        tr("外推变量 ", "Extrapolation feature ") +
          split.column +
          " · " +
          tr("训练区间 ", "Train range ") +
          range(split.train_range) +
          " · " +
          tr("测试区间 ", "Test range ") +
          range(split.test_range),
      ),
    );
  }
  if (payload.recomputed_primary)
    $("summary").append(el("br"), tr("已用历史预测重新计算 Pearson r² 排名。模型未重新训练或调参。",
      "Pearson r² ranks were recomputed from saved predictions. Models were not retrained or retuned."));
  if (rows.some(r => r.model.startsWith("custom_") && r.status === "ok")) {
    $("summary").append(el("p", tr("请确认导入模型在原始训练时也未使用测试记录。工作台无法核实权重的训练来源。",
      "Check that the original training data for imported weights excluded these test rows. TabBench cannot verify their training history."), "notice"));
  }
  comparisonReuse.report(payload);
  const leader = renderScoreRanking(payload, fields, key);
  renderDiagnostics(payload, view, leader || (mainView ? rec?.model : payload.recommendations?.[view]?.model));
  $("plotSummary").textContent = rows.some(r => r.status === "ok")
    ? [payload.source ? studies.sourceName(payload.source) : "", taskName(payload.task), payload.target,
       multi ? payload.n_splits + tr(" 轮划分", " splits") : payload.n_test + tr(" 条测试记录", " test rows")].filter(Boolean).join(" · ")
    : tr("本次评估没有成功的预测。请在模型比较中查看原因。", "No successful predictions. Check Model comparison for details.");
  if ((cls || probabilistic) && rows.some(r => r.status === "ok" && !Number.isFinite(r[distributionKey]))) {
    const note = el("p", undefined, "meta");
    if (cls) note.append(metricLabel(distributionKey),
      tr(" 需要类别概率。未返回概率的模型在该列显示为 —。", " requires class probabilities. Models that return labels alone show — in this column."));
    else note.textContent = tr(
      "仅输出点预测的模型不参与分位数排名，相应指标显示为 —。这些模型仍可参与线性堆叠。",
      "Models with point predictions only are excluded from quantile rankings and show — for these metrics. They can still contribute to a linear stack.");
    $("notices").append(note);
  }
  rows
    .filter((r) => r.status === "ok" && r.message)
    .forEach((r) => $("notices").append(el("p", displayName(r.model) + " · " + diagnostic(r.message), "notice")));
  renderFittedModels(payload);
  const combined = rows.find(r => r.model === "ensemble" && r.members);
  if (combined) $("notices").append(el("p", tr("集成成员：", "Ensemble members: ") +
    combined.members.split(", ").map(displayName).join(" / ") +
    tr("。耗时包括成员模型的训练时间。", ". Time includes member training."), "notice"));
  if (rows.some((r) => r.fit_mode === "pretrained")) {
    $("notices").append(el("p", tr(
      "请确保评估数据未参与导入模型的原始训练。",
      "Use evaluation data that the imported model has never trained on."
    ), "meta"));
  }
  const preds = payload.predictions;
  const quantileColumns = !cls && probabilistic && preds.some(row => Number.isFinite(row.quantile_p50))
    ? [10, 50, 90] : [];
  $("predInfo").textContent = tr(
    "共 " + preds.length + " 条预测，预览前 " + Math.min(100, preds.length) + " 条。",
    "Showing the first " + Math.min(100, preds.length) + " of " + preds.length + " predictions.",
  );
  table(
    "predTable",
    [...(multi?[tr("轮次","Split")]:[]),tr("原始行号", "Source row"), tr("模型", "Model"), tr("真实值", "Observed"), tr("预测值", "Predicted"),
     ...quantileColumns.map(n => tr("预测 P" + n, "Predicted P" + n)),
     ...(withDistribution ? [metricLabel(distributionKey)] : [])],
    predictionPreview(preds)
      .map((r) => [
        ...(multi?[r.fold]:[]),r.row_id,
        displayName(r.model),
        r.actual,
        typeof r.predicted === "number" ? val(r.predicted) : r.predicted,
        ...quantileColumns.map(n => val(r["quantile_p" + n])),
        ...(withDistribution ? [val(r[distributionKey])] : []),
      ]),
  );
}
// Retain only the first 100 rows by original row number, without copying and
// sorting every prediction when switching views or languages.
function predictionPreview(rows) {
  const first = rows.slice(0, 100).sort((a, b) => a.row_id - b.row_id);
  for (let i = 100; i < rows.length; i++) {
    const row = rows[i];
    if (row.row_id >= first[99].row_id) continue;
    const at = first.findIndex(item => row.row_id < item.row_id);
    first.splice(at, 0, row);
    first.pop();
  }
  return first;
}
$("resultAnalysis").addEventListener("change", renderResult);
function exportTable(key) {
  let rows = key === "curve" ? selectedCuq(inferenceResult)?.curve : result?.[key];
  if (!rows?.length) return;
  if (key === "curve" && isConformal(inferenceResult)) {
    const entry = selectedCuq(inferenceResult);
    return downloadConformal([entry]);
  }
  if (key === "scores" && rankMetric && scorePayload === result) {
    const view = scoreRanking(rows, rankMetric);
    rows = view.rows.map((row, i) => ({...row, primary_metric: result.primary_metric,
      display_metric: rankMetric, display_rank: view.ranks[i]}));
  }
  const columns = new Set();
  for (const row of rows) for (const key of Object.keys(row)) columns.add(key);
  downloadCsv("tabbench-" + key + ".csv", [...columns], rows);
}
function downloadCsv(filename, cols, rows) {
  const quote = (value) => '"' + String(value ?? "").replaceAll('"', '""') + '"';
  const parts = ["\ufeff" + cols.map(quote).join(",")];
  for (let start = 0; start < rows.length; start += 1000) {
    const lines = rows.slice(start, start + 1000).map(r => cols.map(k => quote(r[k])).join(","));
    parts.push("\r\n" + lines.join("\r\n"));
  }
  saveBlob(filename, new Blob(parts, {type: "text/csv;charset=utf-8"}));
}
function saveBlob(filename, blob) {
  const url = URL.createObjectURL(blob);
  const a = el("a");
  a.download = filename;
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
function refreshLanguage() {
  document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
  document.title = tr("TabBench · 表格模型评估", "TabBench · Tabular model evaluation");
  $("language").value = lang;
  document.querySelectorAll("[data-zh][data-en]").forEach((n) => (n.textContent = n.dataset[lang]));
  document.querySelectorAll('input[type="file"]:not(.weight-input)').forEach(localizeFilePicker);
  renderDatasetSelector();
  renderSplitControls();
  renderDatasetCards();
  renderProfile();
  renderResult();
  renderDevices();
  syncInferenceMode();
  renderCuq(inferenceResult);
  renderJobs();
  renderChoices();
  renderModelCards();
  renderSetupStatus();
  renderAlert();
  for (const id of ["closeAlert", "closeEvaluation"]) {
    const label = tr("关闭通知", "Dismiss notification");
    $(id).title = label;
    $(id).setAttribute("aria-label", label);
  }
  predictionPage.render();
  interpretationPage.render();
  if (selectedSection === "experiments") studies.refresh();
  if (progressState) renderProgress();
}
$("language").onchange = async () => {
  lang = $("language").value;
  if ($("target").options[0]?.value === "") $("target").options[0].text = tr("请选择目标列…", "Select a target column…");
  const url = new URL(location.href);
  if (lang === "zh") url.searchParams.set("lang", "zh");
  else url.searchParams.delete("lang");
  history.replaceState(history.state, "", url);
  refreshLanguage();
  await refreshModels();
  renderResult();
};
document
  .querySelectorAll("[data-section],[data-goto],[data-library]")
  .forEach((b) => b.addEventListener("click", () => showSection(b.dataset.section || b.dataset.goto || b.dataset.library)));
$("backFromInterpretation").onclick = () => {
  usePredictionSettings();
  showSection("workbench");
  showView(result ? "scores" : "data");
};
$("advancedSettings").addEventListener("invalid", () => { $("advancedSettings").open = true; }, true);
$("dataSearch").oninput = renderDatasetCards;
for (const id of ["dataAccess", "dataTask", "dataSize", "dataDomain"]) $(id).onchange = renderDatasetCards;
bindModelLibrary();
$("modelSearch").oninput = filterModels;
$("modelCategory").onchange = filterModels;
$("libraryTask").onchange = filterModels;
$("closeAlert").onclick = () => message();
// Older open workbenches may still serve the previous cached HTML.
if (!$("viewEvaluation")) {
  const view = el("button", "", "small-button");
  view.type = "button";
  view.id = "viewEvaluation";
  view.hidden = true;
  $("closeEvaluation").before(view);
}
$("viewEvaluation").addEventListener("click", () => {
  if (progressState?.phase !== "result" || !result) return;
  showSection("workbench");
  showView("scores");
  $("rankingSection").scrollIntoView({block: "nearest"});
});
$("closeEvaluation").onclick = () => {
  progressState = null;
  $("evaluationProgress").hidden = true;
  evaluationOutcomes.sync(null, result);
};
bindJobNotifications();
const evaluationSample = samplingControls("sample", "file", () =>
  preview({target: $("target").value, task: profile ? $("task").value : undefined, retry: true}), runEnabled,
  () => $("dataset").value !== "upload" || !!$("file").files.length);
fileLimits.bind();
predictionPage.bind();
interpretationPage.bind();
studies.bind();
$("useFile").onclick = () => {
  if ($("dataset").value !== "upload") {
    importEntry = null;
    delete $("dataset").dataset.beforeUq;
    $("dataset").value = "upload";
    preview();
  }
  $("file").focus();
};
$("useExampleData").onclick = () => {
  if ($("dataset").value === "upload") {
    importEntry = null;
    $("dataset").value = lastExample;
    if (!$("dataset").value) $("dataset").value = defaultRegressionDataset();
    preview();
  }
};
function sectionFromUrl() {
  const name = location.hash.slice(1);
  return ["library", "datasets", "models", "guide", "predict","interpretation","experiments"].includes(name) ? name : "workbench";
}
window.addEventListener("hashchange", () => showSection(sectionFromUrl()));
document
  .querySelectorAll("[data-view]")
  .forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
document.querySelectorAll(".dl").forEach((b) => (b.onclick = () => exportTable(b.dataset.export)));
function syncTaskButtons() {
  for (const button of document.querySelectorAll("[data-task-choice]"))
    button.setAttribute("aria-pressed", String(button.dataset.taskChoice === tasks()));
}
for (const button of document.querySelectorAll("[data-task-choice]")) {
  button.onclick = () => {
    if ($("task").disabled || tasks() === button.dataset.taskChoice) return;
    $("task").value = button.dataset.taskChoice;
    $("task").dispatchEvent(new Event("change", {bubbles:true}));
  };
}
function editTask() {
  syncTaskButtons();
  renderProfile();
  renderDatasetCards();
  refreshModels();
}
$("libraryDevice").onchange = updateLibraryDevice;
$("cudaSetup").onclick = () => {
  const device = $("cudaSetup").dataset.device || "cuda";
  prepare({id:"mlp",name:"PyTorch · " + device.toUpperCase()},device);
};
$("reuseIndividual").onclick = () => {
  restoreStacking(false);
  $("ensemble").checked = false;
  renderChoices();
  runEnabled();
};
for (const id of ["seed","timeout","cutoff","foldCount"]) $(id).addEventListener("input", runEnabled);
form.addEventListener("input", leaveJobView);
form.addEventListener("change", (event) => {
  const { id, name, value, checked } = event.target;
  leaveJobView();
  if (id === "tune") $("tune").value = "auto";
  if (id === "stackMode" || event.target.classList.contains("stack-scope")) {
    renderChoices();
    renderModelCards();
    return;
  }
  if (id === "dataset") {
    delete $("dataset").dataset.beforeUq;
    importEntry = null;
  }
  message();
  // A catalog import suggests roles for the selected file only.
  if (id === "file" && profile) importEntry = null;
  if (id==="dataset"||id==="file") $("sheet").replaceChildren();
  if (id === "dataset" || id === "file" || id === "sheet") {
    return void preview({newFile: id === "file", firstSheet: id === "sheet" && !profile});
  }
  if (name === "model") {
    modelList.setChecked("workbench", value, checked);
    renderChoices();
  }
  if (id === "intervalMethod") {
    inferenceResult = null;
    renderCuq(null);
  }
  if (name === "inference_model") modelList.setChecked("inference", value, checked);
  if (name === "inference_model" || ["evaluation", "intervalMethod"].includes(id)) syncInferenceMode();
  if (id === "evaluation") {
    if (progressState && ["result","error"].includes(progressState.phase)) $("evaluationProgress").hidden=true;
    evaluationOutcomes.sync(progressState, result);
    renderChoices(); renderModelCards();
  }
  if (id === "task") return editTask();
  if (id === "target" && profile?.targets[value] && $("dataset").value === "upload" && !realCuq()) {
    const spec=profile.targets[value];
    const suggested=spec.finite_numeric && spec.classes>10 ? "regression" : "classification";
    if (tasks()!==suggested) {
      $("task").value=suggested;
      renderSplitControls();
      editTask();
      message("已更新建议的任务类型。请核对目标列与任务类型后运行。","Check the suggested task for your new target before running.");
      return;
    }
  }
  if (id === "device") refreshModels();
  if (["target","splitMode","splitColumn"].includes(id)) {
    renderSplitControls();
    renderProfile();
    renderDatasetCards();
  }
  if (["target","splitMode","splitColumn","fraction","foldCount"].includes(id)) renderChoices();
  else runEnabled();
});
function renderProgress() {
  const p = progressState;
  const view = $("viewEvaluation");
  view.hidden = p.phase !== "result" || selectedSection === "workbench";
  view.textContent = tr("查看评估结果", "View results");
  $("evaluationProgress").classList.toggle("finished", Boolean(p.report));
  $("closeEvaluation").hidden = !["result", "error"].includes(p.phase);
  const labels = {
    preparing: tr("正在准备数据", "Preparing data"),
    running: (p.hit ? tr("正在复用 ", "Reusing ") : p.crossfit ? tr("堆叠 · 正在生成折外预测 ", "Stacking · Out-of-fold predictions for ") :
      tr("正在评估 ", "Evaluating ")) + (p.model ? byModel(p.model) : ""),
    result: tr("评估完成", "Evaluation finished"),
    error: tr("评估已中断", "Evaluation interrupted"),
  };
  const done = p.phase === "result" || p.phase === "error";
  const noSuccess = p.report && !p.report.scores.some(row => row.status === "ok");
  $("evaluationProgress").classList.toggle("has-issues", p.phase === "error" ||
    Boolean(p.report?.scores.some(row => row.status !== "ok")));
  $("progressLabel").textContent = p.phase === "running" && p.completed >= p.total
    ? tr("正在整理评估结果", "Finalizing results") : noSuccess
    ? tr("没有模型成功完成评估", "No model completed successfully") : labels[p.phase];
  progressMotion.update($("progressBar"), $("progressPercent"), p.clock, p.completed, p.total,
    !done, p.phase === "preparing");
  $("progressPercent").hidden = done;
  const split = !done && p.fold && p.splits > 1 ?
    tr("第 " + p.fold + " / " + p.splits + " 轮 · ", "Split " + p.fold + " of " + p.splits + " · ") : "";
  $("progressCounts").textContent = split + tr("已完成步骤 ", "Steps completed ") + p.completed + " / " + p.total +
    (p.reused ? tr(" · 已复用步骤 ", " · Steps reused ") + p.reused : "");
  evaluationOutcomes.sync(p, result);
  runClock.show($("progressClock"), p.clock);
}

async function streamResult(url, body, update) {
  const tab = window.workbenchPage?.id;
  const headers = {"X-TabBench": "1", "X-TabBench-Language": lang, "X-TabBench-Page": tab || ""};
  let timer, sequence = 0, lastEvent = performance.now();
  const fallback = new AbortController();
  function receive(event) {
    // The original stream can catch up after a buffered response. Never
    // move the bar backward or count the same model twice.
    if (event.sequence && event.sequence <= sequence) return;
    sequence = event.sequence || sequence;
    lastEvent = performance.now();
    update(event);
  }
  async function checkProgress() {
    if (fallback.signal.aborted) return;
    if (performance.now() - lastEvent >= 1400) {
      try {
        const response = await fetch("/_workspace?action=progress", {
          method: "POST", headers, signal: fallback.signal, cache: "no-store",
        });
        if (!response.ok) return;
        const latest = await response.json();
        if (latest && !fallback.signal.aborted) receive(latest);
      } catch {
        // A missing snapshot must never interrupt the actual result.
      }
    }
    if (!fallback.signal.aborted) timer = setTimeout(checkProgress, 1500);
  }
  if (tab) {
    headers["X-TabBench-Progress"] = Array.from(crypto.getRandomValues(new Uint8Array(16)),
      b => b.toString(16).padStart(2, "0")).join("");
    timer = setTimeout(checkProgress, 1500);
  }
  try {
    const response = await fetch(url, {method: "POST", body, headers: {...headers, ...fileLimits.headers(body)}});
    if (!response.ok) throw Error((await response.json()).error || response.statusText);
    // Multipart preparation uses a normal JSON response and the same
    // progress token for polling, avoiding a second upload of the files.
    if (url.startsWith("/prepare/")) return await response.json();
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", payload = null;
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.type === "error") throw Error(event.error);
        if (event.type === "result") { payload = event.result; continue; }
        receive(event);
      }
    }
    if (!payload) throw Error(tr("与本地服务的连接中断。", "Connection to the local service was interrupted."));
    return payload;
  } finally {
    clearTimeout(timer);
    fallback.abort();
  }
}

form.onsubmit = async (event) => {
  event.preventDefault();
  if ($("run").disabled) return;
  if ($("evaluation").value === "inference") return submitInference();
  if (targetReason()) return;
  if (!form.querySelector("input[name=model]:checked"))
    return message("请至少选择一个可运行的模型。", "Select at least one available model.");
  if ($("splitMode").value === "extrapolation" && !$("splitColumn").value)
    return message("外推评估需要指定时间、日期或数值列。", "For extrapolation, choose a time, date or numeric column.");
  const body = dataForm(), selected = body.getAll("model");
  if (renderTuning()) return runEnabled();
  const reuse = comparisonReuse.render(body);
  if (reuse.blocked) return runEnabled();
  if (reuse.id) {
    body.set("reuse_experiment",reuse.id);
    for (const id of reuse.models) body.append("reuse_model",id);
  }
  if ($("ensemble").checked && selected.length < 2)
    return message("集成需要勾选至少两个模型。", "Select at least two models for ensembling.");
  const entry = catalog.find(d => d.id === body.get("dataset"));
  const fileLabel = [$("file").files[0]?.name, body.get("sheet")].filter(Boolean).join(" / ");
  const sourceLabel = entry ? [entry.title, entry.title_en || entry.title] : [fileLabel, fileLabel];
  lock(true);
  message();
  $("evaluationProgress").hidden = false;
  progressState = {phase: "preparing", reused: 0, total: selected.length + Number($("ensemble").checked),
    completed: 0, clock: runClock.start(),
    splits: $("foldSettings").hidden ? 1 : Number($("foldCount").value)};
  renderProgress();
  $("evaluationProgress").focus();
  try {
    const next = await streamResult("/run/stream", body, event => {
      if (event.sequence) {
        progressState.reused = event.reused_steps;
      } else if (event.type === "finished") {
        if (event.reused) progressState.reused++;
      }
      Object.assign(progressState, {completed: event.completed, total: event.total, fold:event.fold});
      if (event.type === "running") Object.assign(progressState, {phase: "running", model: event.model, crossfit:event.phase==="crossfit", hit:event.reused});
      renderProgress();
    });
    progressState.report = evaluationOutcomes.summary(next);
    if (!next.scores.some(row => row.status === "ok") && result?.scores.some(row => row.status === "ok")) {
      progressState.phase = "error";
      message("本次评估没有成功的模型。下方仍显示上一次的结果。",
              "No model succeeded in this run. The previous comparison is still shown.");
      return;
    }
    result = {...next, sourceLabel, _settings:comparisonReuse.settings(body)};
    studies.activate(result,body.get("file"));
    progressState.phase = next.scores.some(s => s.status === "ok") ? "result" : "error";
    renderResult();
    // Update the hidden result pane without navigating away from a
    // catalogue, prediction form, guide or history the user is reading.
    showView("scores");
    if (selectedSection === "workbench") message();
  } catch (e) {
    progressState.phase = "error";
    message(
      "评估未完成，请检查设置。",
      "Could not complete this comparison. Check your settings.",
      e.message,
    );
  } finally {
    runClock.stop(progressState.clock);
    renderProgress();
    lock(false);
  }
};
for (const id of ["contextSize", "wildBoot", "inferenceSeed", "inferenceLimit"])
  $(id).oninput = () => runEnabled();
$("cuqAddModels").onclick = () => $("inferenceSetup").click();
$("calibrationSize")?.addEventListener("input", () => runEnabled());
$("cuqQuerySize").oninput = () => runEnabled();
$("cuqQueryMode").onchange = () => { syncQueryControls(); runEnabled(); };
$("cuqQueryRows").oninput = () => runEnabled();
$("cuqClearRows").onclick = () => { setCuqRows([]); $("cuqQueryRows").focus(); };
$("cuqRow").onchange = () => {
  if (isConformal(inferenceResult)) $("cuqDetails").open = true;
  updateCuqMatrix(Number($("cuqRow").value));
};
$("cuqSizes").onclick = toggleCuqSize;
$("cuqDownload").onclick = exportCuqComparison;
$("cuqQuery").oninput = () => drawCuq(inferenceResult);
new ResizeObserver(() => drawCuq(inferenceResult)).observe($("cuqPlot"));
$("inferenceSetup").onclick = () => {
  showSection("models");
  if (cuqModelSelection().some(id => id !== "kernel" && !inferenceAvailability?.statuses?.[id]?.ready)) setModelAccess("all");
};
// The original form field remains the single value used by saved runs, guide
// links, model selection and form submissions. Both choices are visible up front.
function setupObjectives() {
  const select = $("evaluation");
  const group = el("div");
  group.id = "objectiveSwitch";
  group.setAttribute("role", "group");
  const label = select.labels[0];
  label.id = "objectiveLabel";
  group.setAttribute("aria-labelledby", label.id);
  for (const option of select.options) {
    const infer = option.value === "inference";
    const button = el("button");
    button.type = "button";
    button.dataset.objective = option.value;
    button.setAttribute("aria-controls", infer ? "inferenceWorkspace" : "predictionWorkspace");
    button.innerHTML = infer
      ? '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="band" d="M2 11 8 4l8 3 6-5v10l-6 6-8-3-6 7Z"/><path d="m2 16 6-7 8 3 6-6"/></svg>'
      : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h11M4 12h16M4 18h7" stroke-width="3.2"/></svg>';
    const name = el("span");
    name.dataset.zh = infer ? "不确定性量化 · UQ" : option.dataset.zh;
    name.dataset.en = infer ? "Uncertainty quantification" : option.dataset.en;
    button.append(name);
    button.onclick = () => {
      if (busy || select.value === option.value) return;
      select.value = option.value;
      select.dispatchEvent(new Event("change", {bubbles: true}));
    };
    group.append(button);
  }
  label.hidden = select.hidden = true;
  $("historyButton").before(group);
}
setupObjectives();
if (new URLSearchParams(location.search).get("evaluation") === "inference") $("evaluation").value = "inference";
syncInferenceMode();
refreshLanguage();
showSection(sectionFromUrl());
showView("data");
preview();
pollJobs();
