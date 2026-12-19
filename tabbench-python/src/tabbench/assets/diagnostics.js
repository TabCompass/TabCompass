"use strict";

let diagnosticPayload, selectedDiagnostics = {}, plotResize, previewResize;

function confusionMatrix(box, rows) {
  const unique = new Set();
  for (const row of rows) unique.add(String(row.actual)).add(String(row.predicted));
  const labels = [...unique].sort();
  const index = new Map(labels.map((label, i) => [label, i]));
  const counts = labels.map(() => Array(labels.length).fill(0));
  for (const row of rows) counts[index.get(String(row.actual))][index.get(String(row.predicted))]++;
  const wrapper = el("div", undefined, "scroll confusion-matrix");
  const grid = el("table");
  grid.setAttribute("aria-label", tr("混淆矩阵，单元格为测试样本数", "Confusion matrix of test sample counts"));
  const header = grid.createTHead().insertRow();
  for (const name of [tr("真实 ↓ / 预测 →", "Observed ↓ / Predicted →"), ...labels]) {
    const th = el("th", name);
    th.scope = "col"; header.append(th);
  }
  const body = grid.createTBody();
  for (const [i, label] of labels.entries()) {
    const row = body.insertRow(), th = el("th", label);
    th.scope = "row"; row.append(th);
    const total = counts[i].reduce((a, b) => a + b, 0);
    counts[i].forEach((n, j) => {
      const cell = row.insertCell();
      cell.textContent = String(n);
      if (n) cell.style.backgroundColor = "rgba(" + (i === j ? "31, 142, 113" : "197, 113, 49") +
        ", " + (0.08 + 0.38 * n / total) + ")";
    });
  }
  wrapper.append(grid); box.append(wrapper);
}

function diagnosticTable(box, headers, values, summary, note) {
  const details = el("details", undefined, "diagnostic-details");
  details.append(el("summary", summary || tr("查看图中数值", "View chart data")));
  if (note) details.append(el("p", note, "meta"));
  const area = el("div", undefined, "scroll");
  const grid = el("table");
  const head = grid.createTHead().insertRow();
  headers.forEach(h => { const th = el("th", h); th.scope = "col"; head.append(th); });
  const body = grid.createTBody();
  values.forEach(cells => {
    const row = body.insertRow();
    cells.forEach(value => row.insertCell().textContent = value);
  });
  area.append(grid); details.append(area); box.append(details);
}

// Linear interpolation at (n - 1) * p, as in R quantile(type = 7) and NumPy.
function lossBoxStats(values) {
  values.sort((a, b) => a - b);
  const n = values.length;
  const quantile = p => {
    const pos = (n - 1) * p, left = Math.floor(pos);
    return values[left] + (pos - left) * (values[Math.ceil(pos)] - values[left]);
  };
  const q1 = quantile(.25), q3 = quantile(.75), fence = 1.5 * (q3 - q1);
  let lo = 0, hi = n - 1;
  while (values[lo] < q1 - fence) lo++;
  while (values[hi] > q3 + fence) hi--;
  return {n, min: values[0], low: values[lo], q1, median: quantile(.5), q3, high: values[hi],
    max: values[n - 1], outliers: values.slice(0, lo).concat(values.slice(hi + 1))};
}

function lossBoxGraphic(stats, position) {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  const x = value => position(value) * 100 + "%";
  function mark(tag, attrs) {
    const node = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    svg.append(node);
  }
  for (const tick of [0, 25, 50, 75, 100]) {
    mark("line", {x1: tick + "%", x2: tick + "%", y1: 0, y2: "100%", class: "loss-grid"});
  }
  // Keep the centre clear: whiskers end at the box, and only the median
  // crosses it. All x coordinates use the original (unrounded) statistics.
  const segment = (a, b, y1, y2, cls) =>
    mark("line", {x1:x(a), x2:x(b), y1, y2, class:cls});
  if (stats.low < stats.q1) {
    segment(stats.low, stats.q1, 20, 20, "loss-whisker");
    segment(stats.low, stats.low, 14, 26, "loss-cap");
  }
  if (stats.high > stats.q3) {
    segment(stats.q3, stats.high, 20, 20, "loss-whisker");
    segment(stats.high, stats.high, 14, 26, "loss-cap");
  }
  if (stats.q3 > stats.q1) {
    mark("rect", {x:x(stats.q1), y:10, width:(position(stats.q3) - position(stats.q1)) * 100 + "%", height:20,
      rx:3, class:"loss-box"});
  }
  // Coalesce overlapping dots without changing the number in the data table.
  let previous = -1;
  for (const value of stats.outliers) {
    const column = Math.round(position(value) * 1200);
    if (column !== previous) mark("circle", {cx:x(value), cy:20, r:3, class:"loss-outlier"});
    previous = column;
  }
  segment(stats.median, stats.median, 9, 31, "loss-median");
  return svg;
}

function lossBoxes(box, payload, view) {
  const rank = $("rankMetric");
  const section = el("section", undefined, "loss-boxes");
  const cls = payload.task === "classification", dist = !cls && view === "distribution";
  box.append(section);
  let rendered;
  function paint() {
    if (!section.isConnected || rendered === rank.value) return;
    rendered = rank.value;
    section.replaceChildren();
    // Calibration is defined on a whole test split. Its row-level companion is mean pinball loss.
    const key = cls ? "brier" : !dist ? "absolute_error" :
      rank.value === "quantile_calibration_error" ? "pinball_loss" : rank.value;
    const scores = rankedScores(payload.scores, rank.value).filter(s => s.status === "ok");
    const byModel = new Map(scores.filter(s => key === "absolute_error" || Number.isFinite(s[key]))
      .map(s => [s.model, []]));
    for (const row of payload.predictions) {
      const values = byModel.get(row.model);
      if (!values) continue;
      const value = key === "absolute_error" && Number.isFinite(row.actual) && Number.isFinite(row.predicted)
        ? Math.abs(row.actual - row.predicted) : row[key];
      if (Number.isFinite(value)) values.push(value);
      else byModel.delete(row.model);
    }
    const boxes = [];
    for (const [model, values] of byModel) {
      if (values.length) boxes.push({name: modelName(model, payload.task), ...lossBoxStats(values)});
    }
    if (!boxes.length) return;
    const heading = el("h3");
    if (key === "absolute_error") heading.textContent = tr("绝对误差箱线图", "Absolute error box plot");
    else heading.append(metricLabel(key, tr(...metricInfo[key].name)), tr("箱线图", " box plot"));
    const top = el("div", undefined, "loss-heading"), figure = el("figure");
    const sameN = boxes.every(s => s.n === boxes[0].n);
    const count = n => n.toLocaleString(lang);
    top.append(heading);
    if (sameN) {
      const n = boxes[0].n;
      top.append(el("small", tr("每个模型 " + count(n) + " 条预测",
        count(n) + (n === 1 ? " prediction" : " predictions") + " per model")));
    }
    const legend = el("div", undefined, "loss-legend");
    for (const [cls, label] of [
      ["iqr", tr("中间 50%", "Middle 50%")], ["middle", tr("中位数", "Median")],
      ["range", tr("非离群范围", "Whiskers")], ["unusual", tr("离群值", "Outliers")]
    ]) {
      const key = el("span");
      key.append(el("i", undefined, cls), label);
      legend.append(key);
    }
    section.append(top, legend, figure);
    // Compute statistics on original values. Transform only the shared axis when
    // far outliers would squeeze every box into the first quarter of the plot.
    const maximum = Math.max(...boxes.map(s => s.max));
    const upper = Math.max(...boxes.map(s => s.q3));
    const root = maximum > 4 * upper && upper > 0;
    const position = v => maximum === 0 ? 0 : root ? Math.sqrt(v / maximum) : v / maximum;
    if (root) legend.append(el("span", tr("横轴为平方根刻度，标签为原值", "Square-root axis · labels show original values")));
    const head = el("div", undefined, "loss-row loss-head"), axis = el("div", undefined, "loss-axis");
    for (const pos of maximum === 0 ? [0] : [0, .25, .5, .75, 1]) {
      const tick = el("span", val(maximum * (root ? pos * pos : pos)));
      tick.style.left = (pos * 100) + "%";
      axis.append(tick);
    }
    head.append(el("span", tr("模型", "Model")), axis, el("span", tr("中位数", "Median")));
    figure.append(head);
    for (const s of boxes) {
      const row = el("div", undefined, "loss-row loss-observations");
      const name = el("span", s.name, "loss-name");
      if (!sameN) name.append(el("small", "n = " + count(s.n)));
      const info = [
        tr("下须 ", "Lower whisker ") + val(s.low), "Q1  " + val(s.q1),
        tr("中位数 ", "Median ") + val(s.median), "Q3  " + val(s.q3),
        tr("上须 ", "Upper whisker ") + val(s.high),
        tr("离群值 ", "Outliers ") + count(s.outliers.length)
      ];
      row.tabIndex = 0;
      row.setAttribute("role", "img");
      row.setAttribute("aria-label", s.name + ", n = " + s.n + ", " + info.join(", "));
      const tip = el("span", undefined, "loss-tip");
      tip.setAttribute("aria-hidden", "true");
      info.forEach(part => tip.append(el("span", part)));
      row.append(name, lossBoxGraphic(s, position), el("strong", val(s.median)), tip);
      figure.append(row);
    }
    const notes = [tr("数值越小越好。各模型使用相同刻度。将鼠标悬停在一行上或用 Tab 键查看分位数。",
      "Lower is better. All models share one scale. Hover over a row or focus it with Tab to inspect the quartiles.")];
    if (dist && rank.value === "quantile_calibration_error") notes.push(tr(
      "校准误差按整个测试集计算，图中展示逐行平均分位数损失。",
      "Calibration error uses the entire test split. The plot shows each row’s mean pinball loss."));
    else if (dist && payload.scores.some(s => Number.isFinite(s.pinball_loss))) notes.push(tr(
      "可在“排名依据”中切换分位数损失。", "Use “Rank by” to compare losses at different quantiles."));
    if (boxes.length < scores.length) notes.push(cls
      ? tr("仅显示提供完整类别概率的模型。", "Only models with complete class probabilities are shown.")
      : tr("仅显示具有完整逐行结果的模型。", "Only models with complete row results are shown."));
    if (payload.n_splits > 1) notes.push(tr("合并各轮测试预测，同一记录可能重复计入。",
      "All test predictions are pooled across splits. A record may appear more than once."));
    figure.append(el("figcaption", notes.join(tr("", " "))));
    diagnosticTable(figure, [tr("模型", "Model"), "n", tr("最小值", "Min"), tr("下须", "Lower whisker"),
      "Q1", tr("中位数", "Median"), "Q3", tr("上须", "Upper whisker"), tr("最大值", "Max"), tr("离群数", "Outliers")],
      boxes.map(s => [s.name, s.n, ...[s.min, s.low, s.q1, s.median, s.q3, s.high, s.max].map(val), s.outliers.length]),
      tr("查看箱线图数据与计算方法", "View box plot data and method"),
      tr("Q1、Q3 为第 25 和第 75 百分位数，采用线性插值。四分位距 IQR = Q3 − Q1。须线延伸至 [Q1 − 1.5 × IQR, Q3 + 1.5 × IQR] 内最小和最大的观测值。区间外的观测为离群值，重合的点只显示一次。",
        "Q1 and Q3 are the linearly interpolated 25th and 75th percentiles. The interquartile range (IQR) equals Q3 − Q1. Whiskers reach the lowest and highest values within [Q1 − 1.5 × IQR, Q3 + 1.5 × IQR]. Values outside are outliers. Overlapping dots appear as one."));
  }
  paint();
}

function pairedPlot(box, points, xLabel, yLabel, unitInterval, description, mode = "detail") {
  const canvas = el("canvas", undefined, "diagnostic-plot");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", description);
  const preview = mode === "preview", residual = mode === "errors";
  canvas.setAttribute("aria-describedby", preview ? "previewCaption" : "diagnosticCaption");
  box.append(canvas);
  let low = 0, high = 1, radius = 0;
  if (!unitInterval) {
    low = Infinity; high = -Infinity;
    for (const [x, y] of points) {
      low = Math.min(low, x, residual ? x : y);
      high = Math.max(high, x, residual ? x : y);
      if (residual) radius = Math.max(radius, Math.abs(y));
    }
    radius = radius ? radius * 1.08 : 1;
    const pad = low === high ? Math.max(1, Math.abs(low) * 0.05) : (high - low) * .045;
    low -= pad; high += pad;
  }
  const bottom = residual ? -radius : low, upper = residual ? radius : high;
  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const ticks = w < 380 ? 2 : 4;
    const format = unitInterval ? n => val(n * 100) + "%" :
      n => new Intl.NumberFormat(lang, {maximumSignificantDigits: 3}).format(n);
    ctx.font = "12px system-ui, sans-serif";
    const tickLabels = Array.from({length: ticks + 1}, (_, i) => {
      const v = low + (high - low) * (i / ticks);
      if (!unitInterval && v !== 0 && (Math.abs(v) >= 1e6 || Math.abs(v) < .001)) return v.toExponential(1);
      return format(v);
    });
    const yTicks = residual ? Array.from({length:ticks+1}, (_, i) => format(bottom + (upper-bottom)*i/ticks)) : tickLabels;
    const labelWidth = Math.max(...yTicks.concat(tickLabels).map(s => ctx.measureText(s).width));
    const l = 29 + labelWidth, r = w - Math.max(16, labelWidth / 2 + 3), top = 16, b = h - 49;
    const X = v => l + ((v - low) / (high - low)) * (r - l);
    const Y = v => b - ((v - bottom) / (upper - bottom)) * (b - top);
    for (let i = 0; i <= ticks; i++) {
      const x = l + (r - l) * i / ticks, y = b - (b - top) * i / ticks;
      ctx.strokeStyle = "#dce6e1"; ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo(l, y); ctx.lineTo(r, y); ctx.moveTo(x, top); ctx.lineTo(x, b); ctx.stroke();
      ctx.fillStyle = "#405b53"; ctx.textAlign = "right"; ctx.fillText(yTicks[i], l - 5, y + 4);
      ctx.textAlign = "center"; ctx.fillText(tickLabels[i], x, b + 17);
    }
    ctx.fillText(xLabel, (l + r) / 2, h - 8);
    ctx.save(); ctx.translate(13, (top + b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0); ctx.restore();
    ctx.strokeStyle = "#485f5c"; ctx.setLineDash([5, 4]); ctx.beginPath();
    ctx.moveTo(l, residual ? Y(0) : b); ctx.lineTo(r, residual ? Y(0) : top); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = unitInterval ? "#08765e" : "rgba(11, 105, 82, 0.44)";
    if (unitInterval && points.length > 1) {
      ctx.beginPath(); points.forEach(([x, y], i) => i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)));
      ctx.strokeStyle = "#158569"; ctx.lineWidth = 1.5; ctx.stroke();
    }
    for (const [x, y] of points) {
      ctx.beginPath(); ctx.arc(X(x), Y(y), unitInterval ? 4.5 : preview ? 2.2 : 3, 0, 2 * Math.PI); ctx.fill();
    }
  }
  const resize = new ResizeObserver(draw);
  if (preview) previewResize = resize;
  else plotResize = resize;
  resize.observe(canvas);
  draw();
}

function previewRegression(payload, view, model) {
  const box = $("regressionPreview");
  if (payload.task !== "regression" || !model) return;
  const dist = view === "distribution";
  const points = dist ? (payload.interval_coverage?.[model] || []).map(r => [r.nominal, r.coverage]) :
    payload.predictions.filter(r => r.model === model).map(r => [r.actual, r.predicted]);
  const finite = points.filter(([x,y]) => Number.isFinite(x) && Number.isFinite(y));
  if (!finite.length) return;
  const title = dist ? tr("区间覆盖率","Interval coverage") : tr("真实值与预测值","Observed vs. predicted");
  const description = title + " · " + modelName(model, "regression");
  const link = action(title + " ↗", () => {
    showView("plots");
    const select = $("diagnosticModel");
    if (select) {
      select.value = model;
      select.dispatchEvent(new Event("change"));
      select.focus({preventScroll:true});
      select.scrollIntoView({block:"center"});
    }
  });
  link.setAttribute("aria-label", description + tr(" · 打开诊断图"," · Open diagnostic plots"));
  box.hidden = false;
  box.append(link);
  // Keep the preview responsive on repeated large holdouts. Full plots and
  // every score continue to use all test predictions.
  const stride = Math.ceil(finite.length / 3000);
  const sample = stride === 1 ? finite : finite.filter((_,i) => i % stride === 0);
  pairedPlot(box, sample, dist ? tr("目标覆盖率","Target coverage") : tr("真实值","Observed"),
    dist ? tr("实测覆盖率","Observed coverage") : tr("预测值","Predicted"), dist, description, "preview");
  const caption = el("figcaption", modelName(model, "regression") + " · " +
    (dist ? tr("虚线下方表示覆盖不足。","Below the line means lower coverage than intended.") :
     tr("越接近虚线，预测越准确。","Closer to the line means smaller errors.")) +
    (stride > 1 ? tr(" 展示部分测试点。"," Sample of test points.") : ""));
  caption.id = "previewCaption";
  box.append(caption);
}

// Defer sorting prediction rows and drawing canvases until the pane is visible.
let pendingPlots = null;
function resetDiagnostics() {
  previewResize?.disconnect();
  previewResize = null;
  $("regressionPreview").hidden = true;
  $("regressionPreview").replaceChildren();
  plotResize?.disconnect();
  plotResize = null;
  pendingPlots = null;
  $("diagnostics").replaceChildren();
}
function renderDiagnostics(payload, view, recommended) {
  resetDiagnostics();
  previewRegression(payload, view, recommended);
  pendingPlots = {payload, view, recommended};
  showDiagnostics();
}
function showDiagnostics() {
  if ($("plots").hidden || !pendingPlots) return;
  const {payload, view, recommended} = pendingPlots;
  pendingPlots = null;
  const box = $("diagnostics");
  const successful = payload.scores.filter(r => r.status === "ok").map(r => r.model);
  if (!successful.length) return;
  if (payload !== diagnosticPayload) selectedDiagnostics = {};
  diagnosticPayload = payload;
  const distribution = view === "distribution", cls = payload.task === "classification";
  lossBoxes(box, payload, view);
  const title = cls
    ? tr("分类结果与置信度", "Classification results and confidence")
    : (distribution ? tr("预测区间覆盖率", "Predictive interval coverage") : tr("真实值与预测值", "Observed versus predicted"));
  const heading = el("h3",title);
  box.append(heading);
  const tools = el("div", undefined, "diagnostic-tools");
  const label = el("label", tr("图中模型", "Model to plot")), select = el("select");
  select.id = "diagnosticModel"; label.htmlFor = select.id;
  for (const id of successful) select.add(new Option(modelName(id, payload.task), id));
  select.value = successful.includes(selectedDiagnostics[view]) ? selectedDiagnostics[view] :
    successful.includes(recommended) ? recommended : successful[0];
  tools.append(label, select);
  const graph = el("select");
  if (!cls && !distribution) {
    graph.id = "regressionGraph";
    const typeLabel = el("label",tr("图形","Plot"));
    typeLabel.htmlFor = graph.id;
    graph.add(new Option(title, "point"));
    graph.add(new Option(tr("残差图","Residual plot"), "errors"));
    graph.onchange = () => { heading.textContent = graph.selectedOptions[0].text; plot(); };
    tools.append(typeLabel, graph);
  }
  box.append(tools);
  const figure = el("figure");
  box.append(figure);
  function plot() {
    plotResize?.disconnect();
    figure.replaceChildren();
    const model = select.value;
    const rowData = payload.predictions.filter(row => row.model === model);
    const caption = el("figcaption");
    caption.id = "diagnosticCaption";
    const description = heading.textContent + " · " + modelName(model, payload.task);
    const pct = n => val(n * 100) + "%";
    if (cls) {
      if (rowData.length) {
        figure.append(el("h4", tr("混淆矩阵", "Confusion matrix")));
        confusionMatrix(figure, rowData);
        figure.append(el("p", tr("行表示真实类别，列表示预测类别，对角线为正确分类。",
          "Rows show observed classes and columns show predictions. The diagonal counts correct predictions.")));
      }
      figure.append(el("h4", tr("置信度校准", "Confidence calibration")));
      const bins = payload.calibration?.[model] || [];
      if (!bins.length) {
        figure.append(el("p", tr("该模型没有可用于校准图的类别概率。", "No class probabilities are available for this model’s calibration plot.")));
        return;
      }
      pairedPlot(figure, bins.map(b => [b.confidence, b.accuracy]), tr("平均预测置信度", "Mean confidence"),
        tr("实际正确率", "Observed accuracy"), true, description);
      caption.textContent = tr("按最高类别概率分成十个等宽组，仅绘制有样本的组。低于虚线表示该组预测偏自信。", "Rows are grouped into ten equal-width bins by their highest class probability. Only occupied bins are plotted. Points below the dashed line indicate overconfidence.");
      figure.append(caption);
      diagnosticTable(figure, [tr("置信度组", "Confidence bin"), tr("平均置信度", "Mean confidence"),
        tr("正确率", "Accuracy"), tr("样本数", "Test rows")], bins.map(b =>
        [pct(b.lower) + "–" + pct(b.upper), pct(b.confidence), pct(b.accuracy), b.count]));
    } else if (distribution) {
      const levels = payload.interval_coverage?.[model] || [];
      if (!levels.length) {
        figure.append(el("p", tr("该模型没有可用于构造预测区间的分位数。", "No predictive quantiles are available to construct intervals for this model.")));
        return;
      }
      pairedPlot(figure, levels.map(v => [v.nominal, v.coverage]), tr("名义覆盖率", "Nominal coverage"),
        tr("实际覆盖率", "Observed coverage"), true, description);
      caption.textContent = tr("每个点表示预测区间包含测试集真实观测值的比例。低于虚线表示实际覆盖率低于名义水平。", "Each point shows the fraction of held-out outcomes inside a central predictive interval. Points below the dashed line indicate lower coverage than the nominal level.");
      figure.append(caption);
      diagnosticTable(figure, [tr("名义覆盖率", "Nominal coverage"), tr("实际覆盖率", "Observed coverage"),
        tr("平均区间宽度", "Mean width"), tr("样本数", "Test rows")], levels.map(v =>
        [pct(v.nominal), pct(v.coverage), val(v.mean_width), v.count]));
    } else if (!rowData.length) {
      figure.append(el("p", tr("该模型没有逐行预测结果。", "No row predictions are available for this model.")));
    } else {
      if (graph.value === "errors") {
        pairedPlot(figure, rowData.map(r => [r.predicted, r.actual - r.predicted]), tr("预测值","Predicted"),
          tr("残差","Residual"), false, description, "errors");
        caption.textContent = tr("残差等于真实值减去预测值。零线上方表示低估，下方表示高估。",
          "Residuals are observed minus predicted. Points above zero indicate underprediction, points below indicate overprediction.");
        figure.append(caption);
        return;
      }
      pairedPlot(figure, rowData.map(r => [r.actual, r.predicted]), tr("真实值", "Observed"),
        tr("预测值", "Predicted"), false, description);
      caption.textContent = tr("每个点对应一条测试记录。虚线处预测与真实值相等，线上方为高估，下方为低估。", "Each dot is a test row. The dashed line marks exact predictions. Points above it are overestimates and points below it are underestimates.");
      figure.append(caption);
    }
  }
  select.onchange = () => { selectedDiagnostics[view] = select.value; plot(); };
  plot();
}
