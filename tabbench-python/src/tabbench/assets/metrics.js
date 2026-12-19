"use strict";

// Labels and help describe the scores actually computed by the evaluation engine.
const metricInfo = {
  accuracy: {
    name: ["准确率", "Accuracy"], better: "max",
    help: ["预测类别正确的测试样本比例。1 表示全部正确，越高越好。", "Fraction of test labels predicted correctly. One means every label was correct. Higher is better."],
  },
  balanced_accuracy: {
    name: ["平衡准确率", "Balanced accuracy"], better: "max",
    help: ["先计算各类别中预测正确的比例，再对类别等权平均。少数类与多数类权重相同，越高越好。", "Recall averaged equally across classes. Rare and common classes have equal weight. Higher is better."],
  },
  macro_f1: {
    name: ["宏 F1", "Macro F1"], better: "max",
    help: ["分别计算每个类别的精确率与召回率的调和平均，再对类别等权平均。1 为最佳。", "The harmonic mean of precision and recall for each class, averaged equally across classes. One is best."],
  },
  roc_auc: {
    name: ["ROC AUC", "ROC AUC"], better: "max",
    help: ["衡量模型按概率区分类别的能力。二分类随机排序的期望为 0.5，完美排序为 1。多分类对各类的一对其余 AUC 取平均。越高越好。", "How well predicted probabilities rank classes. For binary classification, chance ranking averages 0.5 and perfect ranking scores 1. Multiclass averages one-vs-rest AUCs. Higher is better."],
  },
  log_loss: {
    name: ["对数损失", "Log loss"], better: "min",
    help: ["真实类别预测概率的负对数在测试集上的平均值。高置信度的错误会受到更大惩罚。越低越好。", "Mean negative log probability assigned to the true class. A confidently wrong prediction incurs a larger penalty. Lower is better."],
  },
  brier: {
    name: ["Brier 分数", "Brier score"], better: "min",
    help: ["每行将所有类别的预测概率与真实类别指示值之差平方求和，模型得分再对测试行取平均。本实现二分类也使用两列概率，范围为 0–2，越低越好。", "Sum of squared differences between class probabilities and observed class indicators for each row, averaged for the model score. Both probability columns count for binary outcomes. Range 0–2, lower is better."],
  },
  rmse: {
    name: ["RMSE", "RMSE"], better: "min",
    help: ["均方根误差。预测误差平方取平均后开方，单位与目标相同，对较大误差更敏感。越低越好。", "Root mean squared error, in the target’s units. Squaring gives larger errors more weight. Lower is better."],
  },
  mae: {
    name: ["MAE", "MAE"], better: "min",
    help: ["平均绝对误差。每条预测与真实值的绝对差取平均，单位与目标相同。越低越好。", "Mean absolute error. Average absolute difference between predictions and observations, in the target’s units. Lower is better."],
  },
  pearson_r2: {
    name: ["Pearson r²", "Pearson r²"], better: "max",
    help: ["真实值与预测值的 Pearson 相关系数平方，范围为 0–1。越高表示线性关系越强，即使方向相反也可能为 1。请结合 RMSE 判断误差。任一组数值恒定时无法计算。", "Squared Pearson correlation between observed and predicted values, from 0 to 1. A stronger linear relationship scores higher, even in the opposite direction. Check RMSE for errors. Undefined if either series is constant."],
  },
  crps: {
    name: ["CRPS", "CRPS"], better: "min",
    help: ["连续秩概率评分同时衡量回归预测分布的位置和离散程度。这里用 199 个预测分位数近似积分，单位与目标相同。越低越好。", "Continuous ranked probability score assesses the location and spread of a regression distribution. Here it is approximated with 199 predictive quantiles. The units match the target. Lower is better."],
  },
  pinball_loss: {
    name: ["平均分位数损失", "Mean pinball loss"], better: "min",
    help: ["衡量预测分位数与真实值的偏差。对每条记录的 199 个分位数（0.5% 至 99.5%，间隔 0.5 个百分点）等权计算平均损失，再对测试记录取平均。单位与目标相同，越低越好。", "Averages pinball loss equally across 199 predicted quantiles from 0.5% to 99.5% in 0.5 percentage point steps, then across test rows. Measured in the target’s units. Lower is better."],
  },
  pinball_p10: {
    name: ["P10 分位数损失", "P10 pinball loss"], better: "min",
    help: ["评估第 10 百分位数，即预测分布的下端。高估时将误差绝对值乘以 0.9，低估时乘以 0.1，再对测试记录取平均。越低越好。", "Evaluates the predicted 10th percentile, in the lower tail. Multiply the absolute error by 0.9 for overestimates and 0.1 for underestimates, then average over test rows. Lower is better."],
  },
  pinball_p50: {
    name: ["P50 分位数损失", "P50 pinball loss"], better: "min",
    help: ["评估预测中位数。高估与低估的权重相同，损失等于预测中位数与真实值之间的平均绝对误差的一半。越低越好。", "Evaluates the predicted median. Overestimates and underestimates have equal weight. The loss is half the mean absolute error of the predicted median. Lower is better."],
  },
  pinball_p90: {
    name: ["P90 分位数损失", "P90 pinball loss"], better: "min",
    help: ["评估第 90 百分位数，即预测分布的上端。低估时将误差绝对值乘以 0.9，高估时乘以 0.1，再对测试记录取平均。越低越好。", "Evaluates the predicted 90th percentile, in the upper tail. Multiply the absolute error by 0.9 for underestimates and 0.1 for overestimates, then average over test rows. Lower is better."],
  },
  quantile_calibration_error: {
    name: ["分位数校准误差", "Quantile calibration error"], better: "min",
    help: ["对每个分位数，比较真实值不超过预测分位数的比例与标称比例，再对 199 个绝对差取平均。0.03 表示平均相差 3 个百分点。越低越好。相等时计入该比例，离散型目标需谨慎解读。", "Mean absolute gap between the fraction of outcomes at or below each predicted quantile and its nominal level across 199 levels. A value of 0.03 means a 3 percentage point gap on average. Lower is better. Ties count as covered, so interpret discrete outcomes with care."],
  },
  coverage: {
    name: ["逐点覆盖率", "Pointwise coverage"],
    help: ["在同一查询点，区间包含真实条件均值的独立上下文数除以上下文总数 R。与设定的置信水平比较，重复次数少时波动较大。", "At a given query, the fraction of independent contexts whose interval contains the true conditional mean. Compare with the nominal confidence level. Few repetitions give a noisy estimate."],
  },
  mean_pointwise_coverage: {
    name: ["网格平均逐点覆盖率", "Grid-average pointwise coverage"],
    help: ["各查询点逐点覆盖率的平均值。可与设定的置信水平比较。各点同时覆盖整条曲线的概率是另一个量。", "Pointwise coverage averaged across the query grid. Compare it with the nominal confidence level. Simultaneous coverage of the entire curve is a different quantity."],
  },
  mean_width: {
    name: ["平均区间宽度", "Mean interval width"],
    help: ["将区间上限减去下限，再在所有查询点和独立上下文中取平均。覆盖率相近时，较窄的区间给出更精确的估计。", "Average upper minus lower bound across queries and contexts, in target units. At comparable coverage, narrower intervals give more precise estimates."],
  },
};

function metricName(key) {
  const metric = metricInfo[key];
  return metric ? tr(...metric.name) + ({min: " ↓", max: " ↑"}[metric.better] || "") : key;
}

let activeMetricLabel = null;
let hideMetricTimer;

function hideMetricHelp() {
  clearTimeout(hideMetricTimer);
  if (!activeMetricLabel) return;
  document.getElementById(activeMetricLabel.getAttribute("aria-describedby")).hidden = true;
  activeMetricLabel = null;
}

function showMetricHelp(label) {
  hideMetricHelp();
  const popup = document.getElementById(label.getAttribute("aria-describedby"));
  activeMetricLabel = label;
  popup.hidden = false;
  const rect = label.getBoundingClientRect();
  const left = Math.max(8, Math.min(rect.left, document.documentElement.clientWidth - popup.offsetWidth - 8));
  const fitsBelow = rect.bottom + 6 + popup.offsetHeight <= window.innerHeight - 8;
  popup.style.left = left + "px";
  popup.style.top = (fitsBelow ? rect.bottom + 6 : Math.max(8, rect.top - popup.offsetHeight - 6)) + "px";
}

function metricLabel(key, caption = metricName(key)) {
  const metric = metricInfo[key];
  if (!metric) return document.createTextNode(caption);
  const id = "metric-help-" + key;
  let popup = document.getElementById(id);
  if (!popup) {
    popup = el("div", undefined, "metric-tooltip");
    popup.id = id;
    popup.setAttribute("role", "tooltip");
    popup.hidden = true;
    popup.onmouseenter = () => clearTimeout(hideMetricTimer);
    popup.onmouseleave = () => { if (activeMetricLabel !== document.activeElement) hideMetricHelp(); };
    document.body.append(popup);
  }
  popup.textContent = tr(...metric.help);
  const label = el("button", caption.replace(/ ([↑↓])$/, "\u00a0$1"), "metric-label");
  label.type = "button";
  label.setAttribute("aria-describedby", id);
  label.onfocus = label.onmouseenter = label.onclick = () => showMetricHelp(label);
  label.onblur = hideMetricHelp;
  label.onmouseleave = () => {
    if (document.activeElement !== label) hideMetricTimer = setTimeout(hideMetricHelp, 180);
  };
  return label;
}

document.addEventListener("keydown", event => { if (event.key === "Escape") hideMetricHelp(); });
document.addEventListener("pointerdown", event => {
  if (activeMetricLabel && !event.target.closest(".metric-label, .metric-tooltip")) hideMetricHelp();
});
document.addEventListener("scroll", hideMetricHelp, true);
window.addEventListener("resize", hideMetricHelp);

let scorePayload = null;
let rankMetric = "";
let customMetrics = null;

function metricGroups(task) {
  return task === "classification"
    ? {point:["accuracy","balanced_accuracy","macro_f1","brier","log_loss","roc_auc"]}
    : {point:["rmse","mae","pearson_r2"], distribution:quantileMetrics};
}

function comparisonMetrics(task) {
  return Object.values(metricGroups(task)).flat();
}

// The table and ranking selector always use the same set of metrics.
function metricColumns(payload, all, redraw) {
  const checks = $("metricChecks");
  const measured = key => payload.scores.some(r => r.status === "ok" && Number.isFinite(r[key]));
  const inputs = new Map();
  checks.replaceChildren();
  const columns = () => [rankMetric, ...all.filter(k => k !== rankMetric && (customMetrics ?? all).includes(k))];
  const box = el("fieldset");
  box.setAttribute("aria-label", tr("对比指标", "Comparison metrics"));
  for (const key of all) {
    const label = el("label"), cb = el("input");
    cb.type = "checkbox";
    cb.value = key;
    cb.onchange = () => {
      const pick = new Set(customMetrics ?? all);
      if (cb.checked) pick.add(key); else pick.delete(key);
      customMetrics = [...pick];
      redraw();
    };
    inputs.set(key, cb);
    label.title = tr(...metricInfo[key].help);
    label.append(cb, el("span",metricName(key)));
    if (!measured(key)) label.append(el("small", "—"));
    box.append(label);
  }
  checks.append(box);
  $("selectAllMetrics").onclick = () => { customMetrics = null; redraw(); };
  const onlyRank = $("resetMetrics");
  onlyRank.textContent = tr("仅保留排名指标", "Ranking metric only");
  onlyRank.onclick = () => { customMetrics = []; redraw(); };
  return () => {
    const chosen = columns();
    for (const [key,cb] of inputs) {
      cb.checked = chosen.includes(key);
      cb.disabled = key === rankMetric;
    }
    $("metricCount").textContent = chosen.length + " / " + all.length;
    $("selectAllMetrics").disabled = chosen.length === all.length;
    onlyRank.disabled = chosen.length === 1;
    const gaps = $("metricGaps");
    gaps.hidden = !payload.scores.some(r => chosen.some(k => !Number.isFinite(r[k])));
    gaps.textContent = tr("— 表示没有可计算的结果。部分模型不输出概率或分位数，缺失值不计为零。",
      "A dash means the result is unavailable. Some models lack probabilities or quantiles. Missing values are never counted as zero.");
    return chosen;
  };
}

// Keep the table and the diagnostic plots in the same model order.
function rankedScores(scores, key) {
  const lower = metricInfo[key].better === "min";
  const measured = row => row.status === "ok" && Number.isFinite(row[key]);
  return [...scores].sort((a, b) => {
    if (measured(a) !== measured(b)) return measured(a) ? -1 : 1;
    if (measured(a)) return lower ? a[key] - b[key] : b[key] - a[key];
    return Number(b.status === "ok") - Number(a.status === "ok");
  });
}

// The compact view, detail table and CSV use identical ranks, including ties.
function scoreRanking(scores, key) {
  const rows = rankedScores(scores, key);
  let rank = 0, groupValue;
  const ranks = rows.map((row, i) => {
    const value = row[key];
    if (row.status !== "ok" || !Number.isFinite(value)) return null;
    if (!rank || Math.abs(value - groupValue) > 1e-12 + 1e-12 * Math.abs(groupValue)) {
      rank = i + 1;
      groupValue = value;
    }
    return rank;
  });
  return {rows, ranks};
}

function rankingSummary(payload, key, leaders, format) {
  const summary = $("recommend");
  summary.replaceChildren();
  summary.setAttribute("aria-live", "polite");
  if (!leaders.length) {
    summary.append(el("p", metricName(key) + tr(" 缺少可比较的结果，本项不排名。",
      " has no comparable results. No model is ranked."), "notice"));
    return false;
  }
  const value = leaders[0][key], reference = payload.baseline?.[key];
  const tiedWithReference = Number.isFinite(reference) &&
    Math.abs(value - reference) <= 1e-12 + 1e-12 * Math.abs(reference);
  const improves = Number.isFinite(reference) && !tiedWithReference &&
    (metricInfo[key].better === "min" ? value < reference : value > reference);
  const caution = Number.isFinite(reference) && !improves;
  const panel = el("div", undefined, "rec" + (caution ? " rec-caution" : ""));
  const names = leaders.map(r => modelName(r.model, payload.task)).join(" / ");
  const label = tr("当前指标排名第一", "First on this metric");
  panel.append(el("small",label),el("h3",names),metricLabel(key)," " + format(key,value));
  if (Number.isFinite(reference)) {
    const by = key === "accuracy" ? tr("训练集多数类", "Training majority class") :
      key === "mae" ? tr("训练集中位数", "Training median") : tr("训练集均值", "Training mean");
    const line = el("p", undefined, "result-context");
    line.append(by + tr("基线 ", " baseline "), metricLabel(key), " " + format(key,reference));
    if (key === "rmse" || key === "mae") {
      if (reference > 0 && !tiedWithReference) {
        const change = (100 * Math.abs(reference - value) / reference).toFixed(1);
        line.append(improves ? tr("，模型误差降低 " + change + "%", " · " + change + "% lower error") :
          tr("，模型误差增加 " + change + "%", " · " + change + "% higher error"));
      }
    }
    if (!improves) line.append(tr("。本次第一名未优于简单基线。", ". The top result did not beat this baseline."));
    panel.append(line);
  }
  if (key === "pearson_r2") {
    const context = el("p", undefined, "result-context");
    if (leaders.length === 1 && Number.isFinite(leaders[0].rmse))
      context.append(metricLabel("rmse"), " " + format("rmse",leaders[0].rmse) + " · ");
    context.append(tr("r² 衡量线性关系的强弱。方向相反或整体偏高、偏低时也可能接近 1。",
      "r² measures the strength of a linear relationship. It can approach 1 even for reversed or biased predictions."));
    panel.append(context);
  }
  summary.append(panel);
  return caution;
}

function renderScoreRanking(payload, fields, primary) {
  if (payload !== scorePayload || !fields.includes(rankMetric)) {
    customMetrics = null;
    const has = key => payload.scores.some(row => row.status === "ok" && Number.isFinite(row[key]));
    rankMetric = fields.includes(primary) && has(primary) ? primary : fields.find(has) || fields[0];
  }
  scorePayload = payload;
  const select = el("select");
  select.id = "rankMetric";
  for (const key of fields) {
    const missing = !payload.scores.some(row => row.status === "ok" && Number.isFinite(row[key]));
    const option = new Option(metricName(key) + (missing ? tr("（暂无结果）", " (unavailable)") : ""), key);
    option.disabled = missing;
    option.title = tr(...metricInfo[key].help);
    select.append(option);
  }
  select.value = rankMetric;
  select.disabled = !Array.from(select.options).some(o => !o.disabled);
  const label = el("label", tr("排名依据", "Rank by"));
  label.htmlFor = select.id;
  const direction = el("small");
  direction.setAttribute("aria-live", "polite");
  $("chart").append(label, select, direction);
  const chosenColumns = metricColumns(payload, fields, updateTable);

  function updateTable() {
    const lower = metricInfo[rankMetric].better === "min";
    select.title = tr(...metricInfo[rankMetric].help);
    const hasScore = row => row.status === "ok" && Number.isFinite(row[rankMetric]);
    const {rows, ranks} = scoreRanking(payload.scores, rankMetric);
    direction.textContent = lower ? tr("得分越低，排名越靠前。", "Lower scores rank first.")
      : tr("得分越高，排名越靠前。", "Higher scores rank first.");
    if (rankMetric!==payload.primary_metric) direction.textContent+=tr(" 仅更新结果展示，不重新训练。"," Ranking changes do not retrain models.");
    const labels = {ok: tr("完成", "OK"), unsupported: tr("不支持", "Unsupported"),
      timeout: tr("超时", "Timed out"), error: tr("失败", "Failed")};
    const columns = chosenColumns();
    const multi=payload.n_splits>1;
    const format=(key,n)=>n!=null && ["accuracy","balanced_accuracy"].includes(key)?val(100*n)+"%":val(n);
    const caution = rankingSummary(payload,rankMetric,rows.filter((_,i) => ranks[i] === 1),format);
    // A user's explicit selection wins over a subsequent sort.
    const reuse = $("resultModel");
    if (reuse && !reuse.dataset.picked && ranks[0] === 1) reuse.value = rows[0].model;
    const positions = ranks.map(rank => rank === null ? "—" : String(rank));
    // Both layouts use the same measured values, tie rule and sort order.
    const compact = $("compactRanks");
    compact.setAttribute("aria-label", metricName(rankMetric));
    compact.classList.toggle("caution",caution);
    compact.replaceChildren(...rows.map((row, i) => {
      const item = el("li", undefined, ranks[i] === 1 ? "ranking-best" : "");
      const value = hasScore(row) ? format(rankMetric, row[rankMetric]) :
        row.status === "ok" ? "—" : labels[row.status] || labels.error;
      item.append(el("span", positions[i], "rank-number"), el("span", modelName(row.model, payload.task)),
        el("strong", value));
      return item;
    }));
    if (rankMetric === "pearson_r2" && rows.some(row => row.status === "ok" && !hasScore(row)))
      direction.textContent += tr(" “—” 表示某轮真实值或预测值恒定，无法计算相关系数，该模型不参与本项排名。",
        " A dash means observations or predictions were constant on a split. The model is unranked for this metric.");
    if(multi) direction.textContent+=tr(" 排名按各轮均值计算。"," Ranks use averages across splits.");
    $("metricNote").hidden = !multi;
    table("scoreTable", [tr("名次", "Rank"), tr("模型", "Model"), ...columns.map(key => metricLabel(key)),
      ...(multi?[metricName(payload.primary_metric) + tr(" 胜率"," wins"),tr("已完成","Completed")]:[]),
      tr("耗时（秒）", "Time (s)"), tr("设备", "Device"), tr("状态", "Status")],
      rows.map((row, i) => {
        return [positions[i], modelName(row.model, payload.task), ...columns.map(key => !Number.isFinite(row[key]) ? "—" : format(key,row[key])+
          (multi && row[key+"_std"]!=null?" ± "+format(key,row[key+"_std"]):"")),
          ...(multi?[row.win_rate==null?"—":val(100*row.win_rate)+"%",row.successful_folds+"/"+row.n_folds]:[]),
          val(row.seconds), row.device, row.reused ? tr("已复用","Reused") :
            (row.reused_folds ? tr("部分复用","Partly reused") : labels[row.status] || labels.error)];
      }));
    const grid = $("scoreTable").querySelector("table");
    grid.className = "ranking-table" + (caution ? " caution" : "");
    grid.setAttribute("aria-label", tr("模型排名和原始指标值", "Model ranks and measured scores"));
    Array.from(grid.tBodies[0].rows).forEach((row, i) => row.classList.toggle("ranking-best", ranks[i] === 1));
  }
  const leader = () => rankedScores(payload.scores, rankMetric).find(
    r => r.status === "ok" && Number.isFinite(r[rankMetric]))?.model;
  select.onchange = () => {
    rankMetric = select.value;
    hideMetricHelp();
    updateTable();
    renderDiagnostics(payload, $("distributionView").checked ? "distribution" : "point", leader());
  };
  updateTable();
  return leader();
}
