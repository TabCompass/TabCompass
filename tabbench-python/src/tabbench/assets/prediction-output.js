"use strict";
const predictionOutputs = (() => {
  const uq = new Set(JSON.parse(document.getElementById("predictUqModels").textContent));
  const pct = n => Number.isFinite(n) ? n.toLocaleString(lang,{style:"percent",maximumFractionDigits:1}) : "—";
  const display = value => typeof value === "number" ? val(value) : value;
  const checked = id => !$(id).disabled && $(id).checked;
  function fields(id, enabled) {
    $(id).hidden = !enabled;
    $(id).querySelectorAll("input,select").forEach(input => input.disabled = !enabled);
  }
  function controls(task, ids, profile, plan) {
    const cls = task === "classification";
    fields("classificationOutputs", cls);
    fields("regressionOutputs", !cls);
    $("predictRecipeHint").hidden = !plan;
    $("wantPI").disabled = cls || !!plan;
    $("wantSet").disabled = !cls || !!plan;
    const labels = (plan ? plan.payload.folds[plan.fold-1].class_labels : profile?.binary_labels) || [];
    const binary = cls && labels.length === 2;
    fields("thresholdOption",binary);
    fields("binarySettings",binary && checked("wantThreshold"));
    const positive = $("positiveClass");
    if (binary && JSON.stringify([...positive.options].map(o=>o.value)) !== JSON.stringify(labels.map(String))) {
      positive.replaceChildren(...labels.map(label => new Option(label,label)));
      positive.selectedIndex = 1;
    }
    for (const [id,note,support] of [["wantQuantiles","quantileSupport",quantileModels],["wantCI","ciSupport",uq]]) {
      const compatible = ids.filter(m=>support.has(m) && !(plan && id==="wantCI"));
      $(id).disabled = cls || !compatible.length;
      $(note).textContent = compatible.length === ids.length || (plan && id==="wantCI") ? "" :
        compatible.length ? tr("可用模型","Available for") + " · " + compatible.map(m=>modelName(m,task)).join(", ") :
        tr("所选模型不支持此输出。","Unavailable for the selected models.");
    }
    const conformal = checked("wantPI") || checked("wantSet"), ci = checked("wantCI");
    const quantiles = checked("wantQuantiles");
    fields("outputLevel", conformal || ci || quantiles);
    const percent = Math.round(100 * Number($("predictConfidence").value));
    $("predictQuantileLevels").textContent = "· P"+((100-percent)/2)+"–P"+((100+percent)/2);
    $("outputLevelLabel").textContent = quantiles || (conformal && ci) ? tr("区间水平","Interval level") :
      ci ? tr("逐点置信水平","Pointwise confidence level") : tr("目标边际覆盖率","Target marginal coverage");
    fields("outputCalibration",conformal);
    const count = profile?.rows || 0, minimum = {"0.90":9,"0.95":19,"0.99":99}[$("predictConfidence").value];
    const size = Math.max(minimum, Math.ceil(count/5));
    const cal = $("predictCalibration");
    cal.placeholder = tr("自动","Auto") + " · " + size;
    cal.min = minimum;
    $("calibrationNote").textContent = tr("从训练集随机留出，至少 "+minimum+" 行。其余行用于拟合。",
      "Randomly held out from training. At least "+minimum+" rows are needed. The rest are used for fitting.");
    fields("outputMean", ci);
    const fit = count - (conformal ? Number(cal.value || size) : 0);
    $("predictContext").placeholder = tr("自动","Auto") + " · " + Math.max(0,Math.min(100,fit));
    if (!plan && count) {
      if (conformal && (fit < 2 || count < minimum+2))
        return tr("校准后须至少保留 2 行训练数据。请降低覆盖率或增加数据。","Leave at least two rows for fitting. Lower coverage or add data.");
      if (ci && (fit < 5 || Number($("predictContext").value)>fit))
        return tr("TabCUQ 上下文至少需要 5 行，且不能超过拟合行数。","TabCUQ needs at least five context rows and cannot exceed the fitting sample.");
    }
    return "";
  }

  const messages = {
    no_quantiles:["未提供原生分位数。","Native quantiles unavailable."],
    no_probabilities:["模型仅返回类别，无法生成概率、预测集合或应用阈值。","Only class labels are available. Probabilities, sets and thresholds require class probabilities."],
    no_tabcuq:["该模型不支持 TabCUQ。","TabCUQ unavailable for this model."],
  };
  function stats(data, info) {
    const box = $("predictStats"), scope = $("predictScope"), notes = [];
    box.replaceChildren();
    const stat = (label, value) => {
      const node = el("div");
      node.append(el("small",label),el("strong",value));
      box.append(node);
    };
    if (data.calibration_size) stat(tr("独立校准行数","Calibration rows"), data.calibration_size);
    if (info) {
      if (Number.isFinite(info.mae)) stat(tr("平均绝对误差","Mean absolute error"), val(info.mae));
      if (Number.isFinite(info.accuracy)) stat(tr("准确率","Accuracy"),pct(info.accuracy));
      if (Number.isFinite(info.coverage)) stat(info.set_column ? tr("预测集合覆盖率","Set coverage") : tr("预测区间覆盖率","PI coverage"),pct(info.coverage)+" · "+info.covered_count+"/"+info.known_count);
      if (Number.isFinite(info.radius)) stat(tr("预测区间宽度","Interval width"),val(2*info.radius));
      if (Number.isFinite(info.mean_set_size)) stat(tr("平均集合大小","Mean set size"),val(info.mean_set_size));
      if (info.known_count > 0) notes.push(tr("按 "+info.known_count+" 行已知真实值计算。","Based on "+info.known_count+" known test outcomes."));
      if (info.lower_column || info.set_column) notes.push(tr("目标边际覆盖率 ","Target marginal coverage ")+pct(data.confidence)+ " · Split Conformal");
      if (info.quantile_interval) notes.push(tr("分位数区间未经独立校准，所选水平不代表实测覆盖率。","Model quantiles are uncalibrated. The selected level does not measure observed coverage."));
      if (info.ci_lower_column) notes.push("TabCUQ · "+tr("条件均值置信区间，不能用单行真实值验证覆盖率。","Confidence intervals for the mean. Individual outcomes cannot measure their coverage.") +
        " "+tr("上下文 ","Context ")+data.context_size+" · "+tr("抽样次数 ","Bootstrap draws ")+data.bootstrap+" · "+tr("查询行数 ","Rows ")+data.query_rows.length);
      if (data.threshold != null && info.probability_columns) notes.push(tr("正类 ","Positive class ")+data.positive_class+" ≥ "+pct(data.threshold));
      for (const code of info.output_notes || []) notes.push(tr(...messages[code]));
      if (info.ci_error) notes.push("TabCUQ · "+diagnostic(info.ci_error));
      if (info.quantile_error) notes.push(tr("分位数","Quantiles")+" · "+diagnostic(info.quantile_error));
    }
    if (data.query_rows.length && data.n_test>100)
      notes.push(tr("预览优先显示指定行，完整数据请导出。","Selected rows take priority in the preview. Export for all rows."));
    scope.replaceChildren(...notes.map(note=>el("span",note)));
    scope.hidden = !notes.length;
  }

  function rowNumber(data,i) { return data.preview_rows?.[i] ?? i+1; }
  function predictionTable(data, info, models, rows) {
    const fields = [];
    const col = (name,key,formatter=display) => {
      if (key) fields.push([name,r=>formatter(r[key])]);
    };
    fields.push([tr("行号","Row"),(_,i)=>rowNumber(data,i)]);
    for (const m of info ? [info] : models) col(info ? tr("预测值","Prediction") : modelName(m.model,data.task),m.prediction_column);
    if (data.columns.includes(data.target)) col(tr("实际值","Actual"),data.target);
    const flag = v=>v == null ? "—" : v ? tr("是","Yes") : tr("否","No");
    if (info) {
      col(tr("绝对误差","Abs. error"),info.error_column);
      col(tr("预测正确","Correct"),info.correct_column,flag);
      const level = pct(data.confidence);
      col(level+tr(" 预测下限"," PI lower"),info.lower_column);
      col(level+tr(" 预测上限"," PI upper"),info.upper_column);
      col(level+tr(" 预测集合"," prediction set"),info.set_column,v=>v ? "{"+JSON.parse(v).join(", ")+"}" : "—");
      col(tr("是否覆盖","Covered"),info.covered_column,flag);
      for(const [q,key] of Object.entries(info.quantile_columns || {}).sort(([a],[b])=>Number(a)-Number(b)))
        col((info.quantile_interval.includes(q) ? level+" · " : "")+"P"+q,key);
      col(level+tr(" 均值下限"," mean CI lower"),info.ci_lower_column);
      col(level+tr(" 均值上限"," mean CI upper"),info.ci_upper_column);
      if (data.outputs.includes("probabilities"))
        for(const [name,key] of Object.entries(info.probability_columns || {})) col("P("+name+")",key,pct);
    }
    for(const name of data.input_columns || []) if(name!==data.target && fields.length<60) col(name,name);
    table("predictTable",fields.map(f=>f[0]), rows.map((r,i)=>fields.map(f=>f[1](r,i))));
    $("predictTable").querySelectorAll("tbody tr").forEach((line,i)=>{
      line.cells[1].classList.add("predicted-value");
      if(info?.covered_column && rows[i][info.covered_column]===false) line.classList.add("uncovered");
    });
  }

  function line(box, label, text) {
    const row = el("div",undefined,"forecast-line"), track = el("div",undefined,"forecast-track");
    row.append(el("span",label), track, el("span",text));
    box.append(row);
    return track;
  }
  function probabilityPlot(box, data, m, rows) {
    const probabilities = Object.entries(m.probability_columns || {});
    if (!probabilities.length || !data.outputs.includes("probabilities")) {
      box.append(el("h3",tr("预览行的预测类别","Predicted classes in preview")));
      const counts = new Map();
      rows.forEach(r=>counts.set(r[m.prediction_column],(counts.get(r[m.prediction_column])||0)+1));
      for (const [name,n] of counts) {
        const bar = el("i");
        bar.style.width = 100*n/rows.length+"%";
        line(box,name,n+" · "+pct(n/rows.length)).append(bar);
      }
      return;
    }
    const chooser = el("select");
    chooser.setAttribute("aria-label",tr("查看类别概率","Show probability for class"));
    for(const [label,key] of probabilities) chooser.add(new Option("P("+label+")",key,false,label===data.positive_class));
    const graph = el("div");
    box.append(chooser,graph);
    chooser.onchange = () => {
      graph.replaceChildren();
      rows.forEach((r,i)=>{
        const value = r[chooser.value], bar = el("i");
        bar.style.width = value*100+"%";
        const track = line(graph,rowNumber(data,i),pct(value)+" · "+r[m.prediction_column]);
        track.append(bar);
        if(data.threshold!=null && chooser.value===m.probability_columns[data.positive_class]) {
          const tick=el("b");tick.style.left=100*data.threshold+"%";track.append(tick);
        }
      });
    };
    chooser.onchange();
  }

  function numericPlot(box, data, m, rows) {
    const intervals = [];
    const level = pct(data.confidence);
    if (m.lower_column) intervals.push([level+tr(" 预测区间"," prediction interval")+" · Split Conformal",m.lower_column,m.upper_column,"pi"]);
    if (m.quantile_interval) {
      const [lo, hi] = m.quantile_interval;
      intervals.push([level+" · P"+lo+"–P"+hi,m.quantile_columns[lo],m.quantile_columns[hi],"quantiles"]);
    }
    if (m.ci_lower_column) intervals.push([level+tr(" 条件均值置信区间"," mean CI")+" · TabCUQ",m.ci_lower_column,m.ci_upper_column,"ci"]);
    const readY = r => data.input_columns.includes(data.target) && r[data.target]!=null && String(r[data.target]).trim() ? Number(r[data.target]) : NaN;
    const values = rows.flatMap(r=>[r[m.prediction_column],readY(r),...intervals.flatMap(([,lo,hi])=>[r[lo],r[hi]])]).filter(Number.isFinite);
    const min = Math.min(...values), max = Math.max(...values);
    const pos = x=>max===min ? 50 : 100*(x-min)/(max-min);
    const legend = el("div",undefined,"forecast-key");
    legend.append(el("span",tr("● 点预测","● Prediction")));
    if (rows.some(r=>Number.isFinite(readY(r)))) legend.append(el("span",tr("○ 实际值","○ Actual")));
    for (const [title,,,type] of intervals) legend.append(el("span","━ "+title,type));
    box.append(legend);
    const axis = line(box,tr("行号","Row"),tr("预测值","Prediction"));
    axis.classList.add("forecast-axis");
    axis.append(el("span",val(min)),el("span",val(max)));
    rows.forEach((r,i)=>{
      const predicted = r[m.prediction_column], actual=readY(r);
      const track = line(box,rowNumber(data,i),val(predicted));
      track.classList.add("numeric");
      for (const [title,lo,hi,type] of intervals) {
        if (!Number.isFinite(r[lo]) || !Number.isFinite(r[hi])) continue;
        const lane = el("div",undefined,"forecast-lane "+type), range = el("i");
        range.style.left=pos(r[lo])+"%";
        range.style.width=pos(r[hi])-pos(r[lo])+"%";
        lane.title=title+" ["+val(r[lo])+", "+val(r[hi])+"]";
        lane.append(range);
        track.append(lane);
      }
      for(const [value,cls] of [[predicted,"forecast-point"],[actual,"forecast-actual"]]) {
        if(!Number.isFinite(value)) continue;
        const marker=el("b",undefined,cls);
        marker.title=val(value);
        marker.style.left=pos(value)+"%";
        track.append(marker);
      }
      if(m.covered_column && r[m.covered_column]===false) track.parentElement.classList.add("uncovered");
    });
  }

  let last = null, plot = false;
  function render(data) {
    $("predictResults").hidden = !data;
    if (!data) {
      last = null;
      $("predictResultModel").onchange = $("predictRowsView").onclick = $("predictVisualView").onclick = null;
      $("predictTable").replaceChildren();
      $("predictPlot").replaceChildren();
      return;
    }
    const select=$("predictResultModel"), valid=data.models.filter(m=>m.status==="ok");
    const fresh=data!==last;
    const choice = fresh ? data.recipe_model || valid[0].model : select.value;
    if (fresh) plot=false;
    last=data;
    select.replaceChildren(...valid.map(m=>new Option(modelName(m.model,data.task),m.model)));
    if(valid.length>1)select.add(new Option(tr("全部模型 · 点预测","All models · point predictions"),"all"));
    if([...select.options].some(o=>o.value===choice))select.value=choice;
    const info=valid.find(m=>m.model===select.value);
    if (!info) plot=false;
    $("predictVisualView").disabled=!info;
    const rows=data.predictions.slice(0,100);
    stats(data,info);
    $("predictRowsView").setAttribute("aria-pressed",String(!plot));
    $("predictVisualView").setAttribute("aria-pressed",String(plot));
    $("predictTable").hidden=plot;
    const box=$("predictPlot");
    box.hidden=!plot;
    box.replaceChildren();
    if (!plot) predictionTable(data,info,valid,rows);
    else if (data.task==="classification") probabilityPlot(box,data,info,rows);
    else numericPlot(box,data,info,rows);
    select.onchange=()=>render(data);
    $("predictRowsView").onclick=()=>{plot=false;render(data);};
    $("predictVisualView").onclick=()=>{plot=true;render(data);};
  }
  return {controls, render};
})();
