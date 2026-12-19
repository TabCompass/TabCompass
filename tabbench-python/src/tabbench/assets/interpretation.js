"use strict";

const interpretationPage = (() => {
  let source, buildBody, output, clock, pending = false, error = "", version = 0;
  let resultSettings;
  const method = () => $("interpretMethod").value;
  const fold = () => source?.folds.find(item => item.fold === Number($("interpretFold").value));
  const successful = item => item.scores.filter(row => row.status === "ok");
  function setOptions(id, items, value) {
    const selector = $(id);
    selector.replaceChildren(...items.map(([label, key]) => new Option(label, key)));
    if (value != null && [...selector.options].some(o => o.value === String(value))) selector.value = value;
  }
  function setExperiment(result, callback) {
    version++;
    source = result?.folds?.some(item => successful(item).length) ? result : null;
    buildBody = callback;
    output = null; error = ""; pending = false; clock = null;
    runClock.show($("interpretClock"), null);
    $("interpretClass").replaceChildren();
    if (source) {
      setOptions("interpretFold", source.folds.filter(item => successful(item).length).map(item => [item.fold, item.fold]));
      setOptions("interpretFeature", source.feature_columns.map(c => [c, c]));
    }
    render();
  }
  function select(model, foldId = 1) {
    if (!source) return;
    if (Number($("interpretFold").value) !== Number(foldId)) $("interpretClass").replaceChildren();
    $("interpretFold").value = foldId;
    render(model);
  }
  function render(preferred) {
    const current = fold();
    $("interpretEmpty").hidden = Boolean(current);
    $("interpretContent").hidden = !current;
    if (!current) return;
    $("interpretSource").textContent = (source.source ? studies.sourceName(source.source) + " · " : "") +
      tr("目标列 ", "Target ") + source.target + " · " +
      (source.task === "classification" ? tr("分类", "Classification") : tr("回归", "Regression"));
    $("interpretFoldWrap").hidden = source.folds.length < 2;
    setOptions("interpretModel", successful(current).map(row => [modelName(row.model, source.task), row.model]),
               typeof preferred === "string" ? preferred : $("interpretModel").value);
    const hasShap = $("interpretModel").value === "xgboost";
    if (!hasShap && method() === "shap") $("interpretMethod").value = "permutation";
    $("interpretMethod").querySelector('[value="shap"]').disabled = !hasShap;
    const perm = method() === "permutation", dep = method() === "dependence";
    $("interpretFeatureWrap").hidden = $("interpretGridWrap").hidden = !dep;
    $("interpretGrid").disabled = !dep;
    $("interpretRepeatsWrap").hidden = !perm;
    $("interpretRepeats").disabled = !perm;
    $("interpretN").min = perm ? 2 : 1;
    if (source.task === "classification" && current.class_labels?.length && !$("interpretClass").options.length)
      setOptions("interpretClass", current.class_labels.map(c => [c,c]), current.class_labels.at(-1));
    $("interpretClassWrap").hidden = perm || source.task !== "classification" || !$("interpretClass").options.length;
    const cls = source.task === "classification";
    const loss = cls ? tr("分类错误率","classification error rate") : "RMSE";
    let note = perm ? tr("置换特征重要性 · 依次打乱一列，比较" + loss + "的变化。", "Permutation importance · Shuffle one column at a time and compare " + loss + ".") :
      dep ? tr("部分依赖（PDP）与个体曲线（ICE）· 将同一列设为不同值，其他列保持不变。", "Partial dependence (PDP) and ICE · Vary one feature while keeping the other inputs fixed.") :
      tr("Tree SHAP · 查看每个特征对 XGBoost 预测的贡献。", "Tree SHAP · Break an XGBoost prediction into feature contributions.");
    if (!perm && cls && !$("interpretClass").options.length)
      note += tr(" 此历史记录未保存类别列表。首次运行按标签排序取最后一类。", " This older result lacks the class list. The first run uses the last label in sorted order.");
    $("interpretMethodNote").textContent = note;
    $("interpretIntro").hidden = Boolean(output) || pending;
    $("interpretQuestion").textContent = $("interpretMethod").selectedOptions[0].textContent;
    $("interpretExample").textContent = perm
      ? (cls ? tr("例如，打乱某一列后错误率从 10% 升至 16%，该列的重要性为 6 个百分点。数值越大，说明模型在这些样本上越依赖这一列。",
        "For example, if shuffling a column raises the error rate from 10% to 16%, its importance is 6 percentage points. Larger increases indicate more reliance on that input in this sample.") :
        tr("例如，打乱某一列后 RMSE 从 8 升至 11，该列的重要性为 3，单位与目标列相同。不同特征的结果可直接比较。",
        "For example, if shuffling a column increases RMSE from 8 to 11, its importance is 3 in the target’s units. Compare the increase across features."))
      : dep ? tr("绿线或绿点表示平均预测，浅色线或点表示单条记录的预测。它们可以帮助检查平均值是否掩盖了不同样本的差异。",
        "Green shows the average. Lighter lines or points show each row. Compare them to see differences that an average can hide.")
        : tr("先看全体样本中贡献幅度较大的特征，再选择一条记录。将该行各特征的带符号贡献加到基准值上，可得到模型的原始输出。",
        "Start with features that contribute most across the sample, then choose a row. Add that row’s signed contributions to the base value to obtain the raw model output.");
    previewSettings();
    $("interpretForm").inert = pending;
    $("interpretProgress").hidden = !pending;
    runClock.show($("interpretClock"), clock);
    $("interpretRun").disabled = busy || pending || !$("interpretModel").value;
    $("interpretStatus").textContent = pending ? tr("正在拟合模型并计算解释结果…", "Refitting and computing explanations…") :
      error ? diagnostic(error) : output ? "" :
      tr("请选择模型和解释方法，然后点击「运行解释」。", "Select a model and method, then choose Run interpretation.");
    $("interpretStatus").classList.toggle("notice", Boolean(error));
    $("interpretResults").hidden = !output;
    if (output) renderOutput(output);
  }

  function settingsKey() {
    return JSON.stringify(["interpretFold","interpretModel","interpretMethod","interpretN",
      ...(method() === "permutation" ? ["interpretRepeats"] : method() === "dependence"
        ? ["interpretFeature","interpretGrid"] : []),
      ...(method() === "permutation" || source.task !== "classification" ? [] : ["interpretClass"])].map(id => $(id).value));
  }

  function previewSettings() {
    const current = fold();
    if (!current) return;
    const blocks = method() === "permutation" ? 1 + Number($("interpretRepeats").value) * source.feature_columns.length : 1;
    const n = Math.min(current.test_rows.length, Number($("interpretN").value), Math.floor(10000 / blocks));
    const train = current.train_rows.length, test = current.test_rows.length;
    $("interpretEstimate").textContent = tr("训练 " + train + " 行 · 从 " + test + " 条测试记录中抽取 " + n + " 条",
      train + " training rows · Sample " + n + " of " + test + " test rows");
    $("interpretPast").hidden = !output || (!pending && settingsKey() === resultSettings);
  }

  function bars(parent, rows, format = val) {
    const low = Math.min(0, ...rows.map(r => r.value)), high = Math.max(0, ...rows.map(r => r.value));
    const scale = 100 / (high - low || 1);
    for (const row of rows) {
      const line = el("div", undefined, "impact-row");
      const track = el("div", undefined, "impact-track");
      track.setAttribute("aria-hidden", "true");
      track.style.setProperty("--axis", (-low * scale) + "%");
      const bar = el("span", undefined, row.value < 0 ? "negative" : "");
      bar.style.left = ((Math.min(row.value, 0) - low) * scale) + "%";
      bar.style.width = (Math.abs(row.value) * scale) + "%";
      track.append(bar);
      line.append(el("span", row.feature), track, el("span", format(row.value)));
      parent.append(line);
    }
  }

  function curves(data) {
    const parent = $("interpretPlot"), width = parent.clientWidth;
    if (!width) return;
    const height = 282, left = 76, right = width - 32, bottom = height - 42;
    function svg(tag, attrs, text) {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      if (text != null) node.textContent = text;
      return node;
    }
    const plot = svg("svg", {viewBox:"0 0 " + width + " " + height, role:"img",
      "aria-label": tr("部分依赖与个体曲线", "Partial dependence and ICE") + " · " + data.feature});
    const values = data.ice.flat(), min = Math.min(...values), max = Math.max(...values);
    const pad = (max - min) * .04 || Math.max(Math.abs(min) * .04, .01);
    const probability = data.class_label != null;
    const low = probability ? 0 : min - pad, high = probability ? 1 : max + pad;
    const xs = data.numeric ? data.grid : data.grid.map((_, i) => i);
    const x = i => left + (right - left) * (xs[i] - xs[0]) / (xs.at(-1) - xs[0]);
    const y = v => bottom - (v - low) / (high - low) * (bottom - 12);
    const label = {"font-size":12, fill:"#47605b"};
    for (let tick = 0; tick <= 4; tick++) {
      const v = low + tick * (high - low) / 4;
      plot.append(svg("line", {x1:left, x2:right, y1:y(v), y2:y(v), stroke:"#dbe6e3"}),
                  svg("text", {...label, x:left - 7, y:y(v) + 4, "text-anchor":"end"}, probability ? val(100*v) + "%" : val(v)));
    }
    let previous = -Infinity;
    data.grid.forEach((value, i) => {
      if (i !== xs.length-1 && (x(i) - previous < 70 || (i && x(i) > right - 70))) return;
      const name = data.numeric ? val(value) : String(value);
      plot.append(svg("text", {...label, x:x(i), y:bottom + 21, "text-anchor":"middle"},
        name.length > 8 ? name.slice(0, 7) + "…" : name));
      previous = x(i);
    });
    function draw(series, mean, row) {
      const color = mean ? "#116b57" : "#657e9a", opacity = mean ? 1 : .24;
      const what = mean ? tr("平均预测", "Mean") : tr("原始行号 ", "Source row ") + data.sample_rows[row];
      if (data.numeric) {
        const line = svg("polyline", {points:series.map((v,i) => x(i) + "," + y(v)).join(" "),
          fill:"none", stroke:color, opacity, "stroke-width":mean ? 2.8 : 1});
        line.append(svg("title", {}, what));
        plot.append(line);
      }
      if (mean || !data.numeric) series.forEach((v,i) => {
        const point = svg("circle", {cx:x(i), cy:y(v), r:mean ? 4.5 : 2.6, fill:color, opacity});
        point.append(svg("title", {}, what + " · " + data.grid[i] + " · " + val(v)));
        plot.append(point);
      });
    }
    data.ice.forEach((row, i) => draw(row, false, i));
    draw(data.pdp, true);
    const legend = tr("绿色为平均预测（PDP），灰蓝色为单行预测（ICE）。","Green shows the average (PDP). Blue-gray shows individual predictions (ICE).");
    parent.replaceChildren(plot, el("p", legend, "explain-legend"));
  }

  function renderOutput(data) {
    const dep = data.method === "dependence", shap = data.method === "shap";
    const plot = $("interpretPlot"), details = $("interpretDetails");
    plot.replaceChildren(); details.replaceChildren();
    const name = modelName(data.model, data.task);
    const meta = [name, data.target, tr("第 " + data.fold + " 轮", "Split " + data.fold),
      data.sample_rows.length + " / " + data.n_test + tr(" 条测试记录"," held-out rows")];
    meta.push(tr("训练 ", "Train ") + data.n_train, tr("种子 ", "Seed ") + data.seed);
    if (data.class_label != null) meta.push(tr("类别 ", "Class ") + data.class_label);
    $("interpretMeta").textContent = meta.join(" · ");
    const full = el("details");
    full.append(el("summary", tr("查看数值", "Show values")));
    const holder = el("div", undefined, "scroll");
    holder.id = "interpretTable"; full.append(holder); details.append(full);
    const sample = el("details");
    sample.append(el("summary", tr("样本与计算说明", "Sample and calculation")),
      el("p", tr("沿用本轮模型设置，在本轮训练集上重新拟合或加载模型。抽样结果可能与全测试集指标不同。",
        "The model is refitted or loaded using this split’s training rows and settings. Sample results can differ from full test metrics.")),
      el("p", tr("测试样本原始行号（从 1 开始） · ", "Test sample source rows (one-based) · ") + data.sample_rows.join(", ")));
    details.append(sample);
    const insight = $("interpretTakeaway");
    if (dep) {
      const range = [Math.min(...data.pdp), Math.max(...data.pdp)].map(v => data.class_label == null ? val(v) : val(100*v) + "%");
      insight.textContent = tr("在选取的 " + data.grid.length + " 个特征值上，", "Across " + data.grid.length + " feature values, ") +
        (data.class_label == null ? tr("平均预测值范围为 ", "mean predictions range from ") : tr("所选类别的平均预测概率范围为 ", "mean probabilities for this class range from ")) +
        range.join(tr(" 至 ", " to ")) + tr("。", ".");
      $("interpretTitle").textContent = tr("部分依赖与个体曲线", "Partial dependence & ICE") + " · " + data.feature;
      $("interpretHelp").textContent = tr("横轴为所选特征，纵轴为", "The horizontal axis varies the selected feature. The vertical axis shows ") +
        (data.class_label == null ? tr("预测值。","predictions. ") : tr("类别概率。","class probabilities. ")) +
        tr("若特征高度相关，部分组合在实际数据中可能很少出现。","Some combinations can be rare when predictors are highly correlated.");
      curves(data);
      table(holder.id, [data.feature, tr("平均预测", "Mean prediction")],
        data.grid.map((value,i) => [value, val(data.pdp[i])]));
      return;
    }
    const unit = data.metric === "margin" ? tr("原始分类分数", "raw classification margin") : tr("预测值","prediction");
    const errorRate = data.metric === "error_rate";
    const display = v => v == null ? "—" : errorRate ? val(100*v) + tr(" 个百分点"," pp") : val(v);
    const metric = errorRate ? tr("分类错误率","classification error rate") : "RMSE";
    const baseline = errorRate ? val(100*data.baseline) + "%" : val(data.baseline);
    const first = data.importance[0];
    const top = data.importance.filter(r => Math.abs(r.value - first.value) < 1e-12);
    const nameList = top.slice(0,3).map(r => r.feature).join(" / ") + (top.length > 3 ? " …" : "");
    $("interpretTitle").textContent = shap ? tr("SHAP 绝对值均值", "Mean absolute SHAP values") :
      tr("置换特征重要性", "Permutation importance");
    insight.textContent = shap ?
      tr("平均绝对贡献最大的是 " + nameList + "（" + display(first.value) + "）。下方可选择具体记录查看贡献方向。",
        "Largest mean absolute contribution · " + nameList + " (" + display(first.value) + "). Select a row below to see the direction.") :
      first.value > 1e-12 ?
        tr("打乱 " + nameList + " 后，" + metric + " 的平均增幅最大，为 " + display(first.value) + "。",
          "Largest average increase in " + metric + " after shuffling · " + nameList + " (+" + display(first.value) + ").") :
        tr("本次抽样中，逐列打乱后平均误差均未上升。建议在更多样本或其他轮次上复核。",
          "No shuffle increased average error in this sample. Check more rows or another split.");
    $("interpretHelp").textContent = shap ?
      tr("贡献以" + unit + "表示。绝对值只表示幅度，单条记录的正负值表示方向。",
         "Contributions use the " + unit + " scale. Absolute values show magnitude. Signed values on each row show direction.") +
        (data.metric === "margin" ? tr(" 原始分数不能直接当作概率。"," Raw margins are not probabilities.") : "") :
      tr("原始样本的" + metric + "为 " + baseline + "，每列置换 " + data.repeats + " 次。正值表示误差增大，负值可能来自抽样波动。相关特征可能分摊重要性。",
        "Before shuffling, " + metric + " was " + baseline + ". Shuffles per feature · " + data.repeats +
        ". Positive values mean higher error. Negative values can reflect sampling noise. Correlated features can share importance.");
    bars(plot, data.importance.slice(0,12), display);
    if (data.importance.length > 12) plot.append(el("small", tr("图中显示前 12 个特征。完整结果见下表。","Top 12 features shown. See all values below.")));
    const headers = [tr("特征","Feature"), shap ? "Mean |SHAP|" : tr("误差增量","Error increase")];
    if (!shap) headers.push(tr("置换标准差","Shuffle SD"));
    table(holder.id, headers, data.importance.map(row => [row.feature, display(row.value), ...(!shap ? [display(row.sd)] : [])]));
    if (shap) {
      const picker = el("select"); picker.id = "interpretRow";
      const label = el("label", tr("查看单条记录的特征贡献","Inspect contributions for one row"));
      label.htmlFor = picker.id;
      const local = el("div");
      details.append(label, picker, local);
      setOptions(picker.id, data.sample_rows.map((row,i) => [tr("原始行号 ", "Source row ") + row, i]));
      picker.onchange = () => {
        const i = Number(picker.value), values = data.contributions[i], base = data.base_values[i];
        const total = base + values.reduce((a,b) => a+b, 0);
        local.replaceChildren(el("p", tr("基准值 ", "Base value ") + val(base) + " · " + unit + " " + val(total)));
        bars(local, values.map((value,j) => ({feature:data.feature_columns[j], value})).sort((a,b) => Math.abs(b.value) - Math.abs(a.value)));
      };
      picker.onchange();
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (busy || pending || !source) return;
    const requestId = ++version;
    clock = runClock.start();
    pending = true; error = ""; render();
    try {
      const body = buildBody();
      body.set("model", $("interpretModel").value);
      body.set("recipe_model", $("interpretModel").value);
      body.set("fold", $("interpretFold").value);
      body.set("method", method());
      body.set("sample_size", $("interpretN").value);
      if (method() === "permutation") body.set("repeats", $("interpretRepeats").value);
      if (method() === "dependence") {
        body.set("feature", $("interpretFeature").value);
        body.set("grid_size", $("interpretGrid").value);
      }
      if (!$("interpretClassWrap").hidden) body.set("class_label", $("interpretClass").value);
      const response = await api("/api/interpret", body);
      if (requestId !== version) return;
      output = response;
      if (output.classes.length) setOptions("interpretClass", output.classes.map(c => [c,c]),
        output.class_label ?? ($("interpretClass").value || output.classes.at(-1)));
      resultSettings = settingsKey();
    } catch (e) {
      if (requestId === version) error = e.message;
    } finally {
      if (requestId === version) { runClock.stop(clock); pending = false; render(); }
    }
  }

  function bind() {
    $("interpretStart").onclick = () => showSection("workbench");
    $("interpretFold").onchange = () => { $("interpretClass").replaceChildren(); render(); };
    $("interpretModel").onchange = $("interpretMethod").onchange = () => render();
    $("interpretForm").onsubmit = submit;
    $("interpretForm").addEventListener("input", previewSettings);
    $("interpretForm").addEventListener("invalid", e => {
      const parent = e.target.closest("details");
      if (parent) parent.open = true;
    },true);
    $("interpretDownload").onclick = () => {
      if (!output) return;
      const href = URL.createObjectURL(new Blob([JSON.stringify(output, null, 2)], {type:"application/json"}));
      const link = el("a"); link.href = href; link.download = "tabbench-" + output.method + ".json"; link.click();
      setTimeout(() => URL.revokeObjectURL(href), 1000);
    };
    let width;
    new ResizeObserver(entries => {
      const next = entries[0].contentRect.width;
      if (width !== next && output?.method === "dependence") curves(output);
      width = next;
    }).observe($("interpretPlot"));
    render();
  }
  return {bind, render, setExperiment, select};
})();
