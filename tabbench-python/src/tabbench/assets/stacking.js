"use strict";

// These controls select base learners only. The server constructs the folds,
// decides which fits succeeded, and learns one set of weights per outer split.
const tunableTrees = new Set(["tree", "extra_trees", "random_forest", "boosting", "xgboost", "catboost"]);
const stackLabels = {
  traditional: ["传统方法", "Classical methods"],
  foundation: ["基础模型", "Foundation models"],
  all: ["全部模型", "All models"],
};

function stackName(scope) {
  return tr("线性堆叠", "Linear stack") + " · " + tr(...stackLabels[scope]);
}

function restoreStacking(cfg) {
  const auto = cfg === true || cfg === "auto";
  const groups = Array.isArray(cfg) ? cfg : typeof cfg === "string" && !auto ? [cfg] : [];
  $("stackMode").value = auto ? "auto" : groups.length ? "custom" : "off";
  for (const check of document.querySelectorAll(".stack-scope"))
    check.checked = !groups.length || groups.includes(check.value);
}

const stackReview = new Set(JSON.parse(document.getElementById("stackMode").dataset.review));
function needsStackReview(id) {
  return stackReview.has(fineTunes[id]?.base || id);
}

function stackCandidates(ids) {
  return $("stackMode").value === "auto" ? ids.filter(id => !needsStackReview(id)) : ids;
}

function selectedStacks(ids) {
  ids = stackCandidates(ids);
  const mode = $("stackMode").value;
  const result = [], seen = new Set();
  for (const check of document.querySelectorAll(".stack-scope")) {
    const scope = check.value;
    const members = ids.filter(id => scope === "all" || categoryOf(id) === scope);
    const key = members.join(",");
    const n = members.length;
    const note = $("stackCount-" + scope);
    note.textContent = n < 2 ? tr("已选 "+n+" 种，至少 2 种", n+" of 2 required") : tr(n+" 种模型", n+" models");
    check.disabled = n < 2;
    check.parentElement.classList.toggle("unavailable", n < 2);
    if (n < 2 || mode === "off" || (mode === "custom" ? !check.checked : seen.has(key))) continue;
    seen.add(key);
    result.push(scope);
  }
  return result;
}

function renderTuning() {
  const ids = [...form.querySelectorAll("input[name=model]:checked:not(:disabled)")].map(i => i.value);
  const stacks = selectedStacks(ids);
  const mode = $("stackMode").value;
  const notice = $("stackPolicy");
  const flagged = ids.filter(needsStackReview);
  const review = mode === "auto" || stacks.includes("all") || stacks.includes("foundation");
  notice.hidden = !review || !flagged.length;
  if (!notice.hidden) {
    const names = flagged.map(id => fineTunes[id] ? modelName(id, tasks()) :
      catalogAdapters.get(id)?.name || modelName(id, tasks())).join(tr("、", ", "));
    notice.textContent = mode === "auto"
      ? tr(names + " 仍会单独评估。因权重或输出使用限制，自动堆叠将跳过这些模型。",
           names + " will be evaluated individually. Automatic stacking skips these models due to weight or output terms.")
      : tr("所选模型组包含 " + names + "。仅在已确认允许使用其输出训练组合模型时继续，详见模型库。",
           "This stack includes " + names + ". Proceed only if training on their outputs is permitted. Check the terms in the model library.");
  }
  const trees = ids.some(id => tunableTrees.has(id));
  $("stackGroups").hidden = mode !== "custom";
  $("tune").disabled = !trees;
  $("tuneHelp").textContent = !trees ? tr("当前未选择支持调参的树模型。", "No supported tree models selected.") :
    tr("在训练集内验证深度 2、4、6。分类按准确率最高、回归按 RMSE 最低选择深度并重新拟合。",
       "Compare depths 2, 4 and 6 on held-out training rows. Refit at the highest accuracy for classification or lowest RMSE for regression.");
  const active = [];
  if (trees && $("tune").checked) active.push(tr("调参", "Tuning"));
  if (stacks.length) active.push(tr(stacks.length+" 组",stacks.length + (stacks.length === 1 ? " stack" : " stacks")));
  if ($("ensemble").checked) active.push(tr("等权集成", "Equal weights"));
  $("tuningSummary").textContent = active.join(" · ") || tr("未启用", "Off");
  const names = stacks.map(s => tr(...stackLabels[s])).join(tr("、", ", "));
  $("stackHelp").textContent = mode === "off" ?
    tr("不训练堆叠模型。", "No stacks will be fitted.") :
    !stacks.length ? tr("每组至少需要两种不同的模型。", "Each group needs at least two different models.") :
    tr("参与堆叠的模型组为"+names+"。每组学习一套权重，所有记录共用，训练需要额外时间。",
       "Groups · " + names + ". Each group learns one set of weights for all rows. This adds to runtime.");
  $("ensembleHelp").textContent = tasks() === "classification" ?
    tr("每个模型权重相同。先平均各类别的预测概率，再选择概率最高的类别。", "Average each class’s probabilities across models, then select the most probable class. Each model has the same weight.") :
    tr("直接平均各模型的预测值。例如，4 个模型各占 25%，无需训练组合权重。", "Take the mean of the predictions. With four models each contributes 25%, with no extra training.");
  if (mode === "custom" && !stacks.length)
    return tr("请在调参与堆叠中选择可用的模型组，或关闭堆叠。", "Choose an eligible group in Tuning and stacking, or turn stacking off.");
  return "";
}

function writeStacking(body) {
  const mode = $("stackMode").value;
  if (mode === "auto") body.set("stacking", "auto");
  if (mode === "custom") for (const group of selectedStacks(body.getAll("model"))) body.append("stacking", group);
}

function renderFittedModels(payload) {
  const box = $("fitSummary"), panel = $("fitDetails");
  box.replaceChildren();
  const folds = payload.folds || [];
  const layers = folds.flatMap(f => Object.entries(f.stacking || {}).map(([model, fit]) => ({model, fit, fold:f.fold})));
  const tuned = folds.flatMap(f => f.scores.filter(row => row.tuned_depth != null).map(row => ({...row, fold:f.fold})));
  const multi = folds.length > 1;
  const splitHeader = multi ? [tr("轮次", "Split")] : [];
  panel.hidden = !layers.length && !tuned.length;
  if (panel.hidden) return;
  if (layers.length) {
    const regression = payload.task === "regression";
    if (layers.every(({fit}) => fit.min_weight > 0)) {
      const floor = Math.min(...layers.map(({fit}) => fit.min_weight));
      const pct = Number((floor * 100).toPrecision(6)) + "%";
      box.append(el("p", tr("每组权重之和为 100%，每个成员至少占 " + pct + "。同一轮的所有测试行共用这些权重。",
        "Weights in each group sum to 100%. Each member has at least " + pct + ". The weights are the same for every test row in a split.")));
    }
    box.append(el("p", regression ?
      tr("回归堆叠用折外点预测拟合 199 个分位点，共享模型权重。点预测取中位数。同一轮、同一名义覆盖率下的预测区间等宽，可能无法反映个体间的误差差异。",
         "Regression stacks share weights across 199 quantiles fitted to out-of-fold point predictions. The point estimate is the median. Intervals have constant width within a split at a given level and may miss differences in individual variability.") :
      tr("分类堆叠使用折外类别概率，以交叉熵为目标学习权重。",
         "Classification stacks learn weights by minimizing cross-entropy on out-of-fold class probabilities.")));
    const grid = el("div", undefined, "scroll");
    grid.id = "stackWeights";
    box.append(grid);
    table(grid.id, [...splitHeader, tr("模型组", "Group"), tr("折外样本数", "Out-of-fold rows"),
      tr("成员模型及权重", "Members and weights")], layers.map(({model, fit, fold}) => [
        ...(multi ? [fold] : []), tr(...stackLabels[model.slice(6)]), fit.n_rows,
        fit.members.map((name,i) => {
          const pct = 100 * fit.weights[i];
          const formatted = pct > 0 && (pct < .01 || pct > 99.99) ?
            (pct < .0001 ? "<0.0001" : String(Number(pct.toFixed(4)))) : val(Math.round(100*pct)/100);
          return modelName(name,payload.task) + " " + formatted + "%";
        }).join(" · ")
      ]));
    for (const {model,fit,fold} of layers)
      for (const [name,reason] of Object.entries(fit.excluded || {}))
        box.append(el("small", (multi ? "#" + fold + " · " : "") + modelName(model,payload.task) +
          " · " + modelName(name,payload.task) + " · " + diagnostic(reason)));
    box.append(el("small", tr("堆叠耗时包含各成员的拟合与折外预测。多组共享训练结果，总耗时以运行计时为准。",
      "Stack times include member fits and out-of-fold predictions. Groups share work, so the run timer shows total elapsed time.")));
  }
  if (tuned.length) {
    const grid = el("div",undefined,"scroll");
    grid.id = "depthResults";
    box.append(grid);
    table(grid.id, [...splitHeader, tr("树模型","Tree model"), tr("选定深度","Depth"), tr("训练集内验证","Inner validation")],
      tuned.map(row => [...(multi?[row.fold]:[]), modelName(row.model,payload.task), row.tuned_depth,
        metricName(row.validation_metric) + " " + val(row.validation_score)]));
  }
}
