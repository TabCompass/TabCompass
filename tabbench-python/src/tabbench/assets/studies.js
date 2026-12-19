"use strict";
const studies = (() => {
  let active = null, records = [], requestVersion = 0, compareVersion = 0;
  const excluded = new Set();
  const pageSize = 200;
  let roleStart = 0;
  const splitChoices = new Map();
  const fileCache = new Map(), picked = new Set();
  const target = () => $("target").value;
  const pct = ratio => (ratio * 100).toFixed(1) + "%";
  const mode = () => $("splitMode").value;
  // A split can temporarily reserve a column without changing the user's checkboxes.
  function reservedRole(c) {
    if (c === target()) return "target";
    if (realCuq()) return null;
    if (c !== $("splitColumn").value) return null;
    if (mode() === "group_kfold") return "group";
    if (mode() === "rolling" || (mode() === "extrapolation" && !profile.targets[c].finite_numeric)) return "time";
    return null;
  }
  const roleOf = c => reservedRole(c) || (excluded.has(c) ? "ignore" : "feature");
  const features = () => (profile?.columns || []).filter(c => roleOf(c) === "feature");
  const splitLabel = name => [...$("splitMode").options].find(opt => opt.value === name)?.textContent || name;
  const fitStatus = status => ({
    ok: tr("完成", "Completed"), unsupported: tr("不支持", "Unsupported"),
    timeout: tr("超时", "Timed out"), error: tr("失败", "Failed")
  })[status] || status;
  function split() {
    const m = mode(), col = $("splitColumn"), old = col.value, group = m === "group_kfold";
    const repeated = ["repeated", "kfold", "group_kfold", "rolling"].includes(m);
    const ordered = ["extrapolation","rolling"].includes(m);
    const columns = (profile?.columns || []).filter(c => c !== target());
    if (col.dataset.mode && old) splitChoices.set(col.dataset.mode, old);
    const previous = splitChoices.get(m);
    col.replaceChildren(...columns.map(c => new Option(c, c)));
    col.value = columns.includes(previous) ? previous :
      columns.find(c => group || profile.numeric.includes(c)) || columns[0] || "";
    col.dataset.mode = m;
    $("foldSettings").hidden = $("foldCount").disabled = !repeated;
    $("extrapolation").hidden = col.disabled = !group && !ordered;
    col.required = !col.disabled;
    $("splitColumnLabel").textContent = group ? tr("分组列（仅用于划分）","Group column (split only)") :
      m === "rolling" ? tr("时间列（仅用于划分）","Time column (split only)") :
      tr("时间、日期或数值列","Time, date or numeric column");
    $("tailFields").hidden = $("tail").disabled = $("cutoff").disabled = m !== "extrapolation";
    $("fraction").parentElement.hidden = group || m === "kfold" || (m === "extrapolation" && !!$("cutoff").value.trim());
    const tips = {
      random:["随机留出部分数据用于测试。","Keep a random subset for testing."],
      extrapolation:["相同取值留在同一侧。日期列仅用于划分，数值列可在数据预览中勾选用于预测。","Ties stay together. Dates only define the split. For numeric columns, choose whether to use them for prediction in Data preview."],
      repeated:["使用不同的随机划分重复评估。","Repeat with different random splits."],
      kfold:["每条记录恰好参与一次测试。","Test each row once across the folds."],
      group_kfold:["同一组的记录只出现在训练集或测试集的一侧。","Keep all records from each group together in each split."],
      rolling:["使用早期数据训练，逐轮扩大训练集并预测下一时段。","Expand training over time and test the next period."],
    };
    $("splitHint").textContent = tr(...tips[m]);
  }
  function reset() {
    excluded.clear();
    roleStart = 0;
    splitChoices.clear();
    $("cutoff").value = "";
    $("splitMode").value = "random";
    $("roleEditor").open = false;
    $("roleTable").scrollTop = 0;
    $("splitColumn").replaceChildren();
    delete $("splitColumn").dataset.mode;
  }
  function fill(body) {
    if (!profile) return;
    // Retain manual exclusions in the saved settings even when also used for splitting.
    body.set("column_roles",JSON.stringify(Object.fromEntries(profile.columns.map(c =>
      [c, c !== target() && excluded.has(c) ? "ignore" : roleOf(c)]))));
    if (body.has("cutoff")) body.set("cutoff",body.get("cutoff").trim());
  }
  function list(box, title, notes) {
    const details = el("details"), ul = el("ul");
    details.append(el("summary",title));
    for (const note of notes) ul.append(el("li",note));
    details.append(ul);
    box.append(details);
    return details;
  }
  function health(p, y, task, box, selectedFeatures, trainingOnly = false) {
    box.replaceChildren();
    if (!p?.checks) return;
    const {n, duplicates, columns} = p.checks, notes = [], warnings = [], spec = p.targets[y];
    const selected = new Set(selectedFeatures);
    const used = columns.filter(c => selected.has(c.name));
    if (p.missing) notes.push(tr("缺失单元格占 ","Missing cells account for ") + pct(p.missing/(n*columns.length)));
    if (duplicates) notes.push(tr("有 " + duplicates + " 行与之前的记录完全相同。",
      duplicates === 1 ? "1 row duplicates an earlier record." : duplicates + " rows duplicate earlier records."));
    if (y && spec?.rows < n) {
      const count = n - spec.rows;
      warnings.push(tr(count + " 行缺少目标值，不参与训练。",
        count + (count === 1 ? " row has" : " rows have") + " no target value and cannot be used for training."));
    }
    if (task === "classification" && spec?.rows && columns.find(c=> c.name === y)?.largest / spec.rows >= .8)
      notes.push(tr("最大类别占 ","Most common class · ") + pct(columns.find(c=>c.name === y).largest/spec.rows) +
        tr("。可用平衡准确率比较。",". Consider balanced accuracy."));
    const flags = [
      [c => c.same_as.includes(y), trainingOnly ? "与目标列相同，请检查是否应从输入中移除" : "与目标列相同，可能造成目标泄漏，建议取消勾选",
        trainingOnly ? "Identical to target. Check whether to remove this input" : "Identical to target. Consider unchecking to avoid leakage", warnings],
      [c => c.possible_id, trainingOnly ? "可能是编号，请确认是否适合用于预测" : "可能是编号，如仅用于识别记录，请取消勾选",
        trainingOnly ? "Possible identifier. Check whether to use this input" : "Possible identifier. Uncheck if it only identifies a record"],
      [c => c.high_cardinality, "超过 100 个类别，部分模型无法使用","Over 100 categories. Some models cannot use these columns"],
      [c => c.constant, "只有一种取值或全为空","Constant or entirely missing"]
    ];
    for (const [predicate,zh,en,destination = notes] of flags) {
      const names = used.filter(predicate).map(c=>c.name);
      if (names.length) destination.push(tr(zh,en) + " · " + names.slice(0, 20).join(", ") +
        (names.length > 20 ? tr(" 等 " + names.length + " 列", " … " + names.length + " columns") : ""));
    }
    // Show consequential warnings even with the feature editor closed.
    if (warnings.length) {
      const visible = el("ul", undefined, "input-warnings");
      visible.setAttribute("role", "status");
      for (const warning of warnings) visible.append(el("li", warning));
      box.append(visible);
    }
    if (!notes.length) return;
    const count = tr(notes.length + " 项提醒", notes.length + (notes.length === 1 ? " note" : " notes"));
    if (trainingOnly) {
      list(box, tr("训练文件", "Training file") + " · " + count, notes);
    } else {
      $("featureNoteCount").textContent = count;
      for (const note of notes) $("featureNotes").append(el("li", note));
    }
  }
  function renderRoles(keepInputs = false) {
    const editor = $("roleEditor");
    editor.hidden = $("editRoles").hidden = !profile;
    $("dataHealth").replaceChildren();
    $("featureNotes").replaceChildren();
    $("featureNoteCount").textContent = "";
    const box = $("roleTable");
    if (!profile) { box.replaceChildren(); return; }
    const selected = features();
    health(profile, target(), realCuq() ? "regression" : tasks(), $("dataHealth"), selected);
    $("emptyFeatures").hidden = selected.length > 0;
    if (keepInputs) return;
    const n = profile.columns.length;
    $("rolePages").hidden = n <= pageSize;
    $("rolePrevious").disabled = roleStart === 0;
    $("roleNext").disabled = roleStart + pageSize >= n;
    $("rolePage").textContent = (roleStart + 1) + "–" + Math.min(roleStart + pageSize, n) + " / " + n;
    const tags = {target:tr("预测目标","Target"), time:tr("时间列","Time column"), group:tr("分组列","Group column")};
    table("roleTable", [tr("使用","Use"),tr("列名","Column"),tr("缺失率","Missing"),tr("不同取值","Unique")],
      profile.checks.columns.slice(roleStart, roleStart + pageSize).map(c => ["","",pct(c.missing/profile.n),c.unique]));
    box.querySelectorAll("tbody tr").forEach((row,i)=>{
      const idx = roleStart + i;
      const c = profile.columns[idx], role = reservedRole(c);
      const check = el("input"), label = el("label", c);
      check.type = "checkbox";
      check.id = "predictor-" + idx;
      check.checked = roleOf(c) === "feature";
      check.disabled = !!role;
      label.htmlFor = check.id;
      check.setAttribute("aria-label", role ? c + " · " + tags[role] : tr("使用 " + c + " 预测","Use " + c + " for prediction"));
      check.onchange = () => {
        if (realCuq()) leaveJobView();
        if (check.checked) excluded.delete(c);
        else excluded.add(c);
        renderProfile({keepInputs: true});
        renderChoices();
      };
      row.cells[0].append(check);
      row.cells[1].append(label);
      if (role) row.cells[1].append(el("span", tags[role], "column-lock"));
    });
  }
  function drift(box, checks, first=false) {
    box.replaceChildren();
    if (!checks) return;
    const notes = checks.changes.map(row => row.column + " · " +
      (row.kind === "mean" ? tr("均值差（训练标准差倍数） ","Mean gap in training SDs ") : tr("类别分布差异 ","Category TV distance ")) +
      (row.value == null ? tr("无法标准化","cannot be standardized") : val(row.value)) +
      tr(" · 缺失率变化 "," · Missing rate change ") + pct(row.missing_change));
    const prefix = first ? tr("首轮 · ","First split · ") : "";
    if (checks.overlap) {
      const alert = el("p", prefix + checks.overlap + " / " + checks.n_test +
        tr(" 条测试记录的全部特征与训练记录相同。请核对是否重复使用了同一条记录。若同一对象有多条记录，可按对象分组评估。",
           " test rows match training features exactly. Check for duplicate records. For repeated observations, consider splitting by group."), "notice");
      alert.setAttribute("role", "status");
      box.append(alert);
    }
    if (!notes.length) return;
    const title = prefix + tr("训练集与测试集对比","Train and test comparison");
    notes.push(tr("当均值差达到训练集标准差的 0.5 倍、类别总变差距离达到 0.2 或缺失率变化达到 10 个百分点时，系统提示核查。这些阈值仅用于初筛。","Review mean differences of at least 0.5 training SDs, category total variation of 0.2 or more, or missing-rate changes of 10 percentage points. These are screening flags."));
    list(box,title + " · " + (notes.length-1) + tr(" 项提醒",notes.length === 2 ? " flag" : " flags"),notes);
  }
  function sourceName(src) {
    const d = catalog.find(x => x.id === src?.dataset);
    return d ? local(d,"title") : [src?.name,src?.sheet,sampleSummary(src)].filter(Boolean).join(" / ");
  }
  function inputs(payload) {
    const body = new FormData();
    body.set("experiment_id",payload.experiment_id);
    if (payload.source.dataset === "upload") {
      const file = fileCache.get(payload.source.fingerprint);
      if (!file) throw Error(tr("请在历史实验中恢复设置并重新选择原文件。","Use Restore settings in Experiment history to reconnect your file."));
      fileLimits.restore(payload.source);
      body.set("file",file);
    }
    for (const [k,v] of Object.entries(weights)) body.set("weight_"+k,v.token);
    return body;
  }
  function activate(payload, file) {
    if(file && payload.source.dataset === "upload") fileCache.set(payload.source.fingerprint,file);
    active = payload;
    interpretationPage.setExperiment(payload,()=>inputs(payload));
  }
  function actions(p) {
    const box = $("resultActions");
    const sameResult = p && p === scorePayload;
    const chosenModel = sameResult && $("resultModel")?.dataset.picked && $("resultModel").value;
    const chosenFold = sameResult && $("resultFold")?.value;
    box.replaceChildren(); $("foldResults").replaceChildren(); $("drift").replaceChildren();
    if(!p) return;
    const multiple=p.n_splits>1;
    drift($("drift"),p.checks,multiple);
    if(multiple){
      const details=el("details");
      details.append(el("summary",tr("查看每轮结果及实际划分","Inspect individual results and splits")));
      const sc=el("div",undefined,"scroll");sc.id="foldTable";details.append(sc);
      $("foldResults").append(details);
      const bounds=(r,n)=>r ? r.join(" – ") : String(n);
      table(sc.id,[tr("轮次","Split"),tr("模型","Model"),metricLabel(p.primary_metric),tr("训练行数或区间","Training size / range"),tr("测试行数或区间","Test size / range"),tr("树深度","Depth"),tr("状态","Status")],
        p.folds.flatMap(f=> f.scores.map(s=>[f.fold,modelName(s.model,p.task),val(s[p.primary_metric]),bounds(f.split.train_range,f.train_rows.length),bounds(f.split.test_range,f.test_rows.length),s.tuned_depth,fitStatus(s.status)])));
      details.append(action(tr("导出分轮结果","Export splits"),()=>{
        const rows=p.folds.flatMap(f=>f.scores.map(s=>({...s,fold:f.fold,train_rows:f.train_rows.join(" "),test_rows:f.test_rows.join(" ")})));
        downloadCsv("tabbench-splits.csv",[...new Set(rows.flatMap(r=>Object.keys(r)))],rows);
      }));
    }
    if(!p.experiment_id){
      box.append(el("small",tr("本机实验记录暂不可用，请导出本次结果。","Local history unavailable. Please export these results.")));
      return;
    }
    if(!p.scores.some(r=>r.status==="ok"))return;
    const model = el("select"), fold = el("select");
    model.id = "resultModel"; fold.id = "resultFold";
    model.setAttribute("aria-label",tr("选择要复用的模型","Model to use"));
    fold.setAttribute("aria-label",tr("选择要复用的轮次","Split to reuse"));
    for(const s of p.scores.filter(r=>r.status==="ok")) model.add(new Option(modelName(s.model,p.task),s.model));
    if(chosenModel || p.recommendation) model.value=chosenModel || p.recommendation.model;
    if(chosenModel) model.dataset.picked="true";
    model.onchange = () => { model.dataset.picked="true"; };
    for(const f of p.folds)fold.add(new Option(tr("第 "+f.fold+" 轮","Split "+f.fold),f.fold));
    if (chosenFold) fold.value = chosenFold;
    const predict = action(tr("用此方案预测","Use this model for prediction"),()=>{
      try{
        if(!busy) predictionPage.useExperiment(p,model.value,Number(fold.value),()=>inputs(p));
      }catch(e){message("无法关联原数据。","Could not reconnect data.",e.message);}
    },"small-button");
    box.append(model);
    if(multiple) box.append(fold);
    box.append(whenIdle(predict));
    if (p.experiment_id) {
      const ready = () => !p._viewOnly && profile?.fingerprint === p.source?.fingerprint &&
        tasks() === p.task && $("target").value === p.target;
      const more = action(ready() ? tr("＋ 添加模型","＋ Add models") :
        tr("恢复设置并添加模型", "Restore and add models"), async () => {
        if (busy) return;
        if (ready()) return showSection("models");
        try { await restore(await read(p.experiment_id), null, true); }
        catch(e) { error(e); }
      });
      more.id = "addComparisonModel";
      box.append(whenIdle(more));
    }
    if(multiple)box.append(el("small",tr("保留所选轮次的模型参数、集成成员和堆叠权重，使用所有目标值已知的记录重新拟合。","Refit on all labeled rows while retaining the selected split’s settings, ensemble members and any stacking weights.")));
  }

  function error(e) {message("无法完成实验操作。","Could not complete the experiment action.",e.message);}
  const read=id=>api("/experiments/"+id,new FormData());
  async function download(id,language) {
    try {
      const form = new FormData();form.set("language",language);
      const data = await api("/experiments/"+id+"/code",form);
      const a=el("a"), url=URL.createObjectURL(new Blob([data.code],{type:"text/plain;charset=utf-8"}));
      a.download="tabbench-"+id.slice(0,8)+(language==="R"?".R":".py");
      a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
    }catch(e){error(e);}
  }
  function openResult(rec,restored=false) {
    if(busy)return;
    message();
    if(rec.result.evaluation==="inference"){
      restoreInference(rec.settings,{...rec.result,source:rec.source,experiment_id:rec.id,_savedVersion:rec.version});
      return;
    }
    usePredictionSettings();
    result={...rec.result,source:rec.source,experiment_id:rec.id,_settings:rec.settings,_savedVersion:rec.version,_viewOnly:!restored};
    activate(result);renderResult();showSection("workbench");showView("scores");runEnabled();
    if(rec.source.dataset==="upload" && !fileCache.has(rec.source.fingerprint))
      message("当前可查看结果。要预测或解释，请在历史实验中恢复设置并重新选择原文件。",
        "Viewing saved results. Restore settings in Experiment history to reconnect the original file for prediction or interpretation.");
  }
  async function restore(rec,file,addModels=false) {
    if(busy)return;
    if(rec.result.evaluation==="inference" && rec.settings.scenario!=="real"){openResult(rec);return;}
    const cfg=rec.settings, src=rec.source;
    if (catalog.some(d=>d.id===src.dataset && !d.available))
      throw Error(tr("请先在资源库重新下载此数据集，再恢复实验。","Download this dataset again in Library before restoring the experiment."));
    if(src.dataset==="upload"){
      file=file||fileCache.get(src.fingerprint);
      if(!file){
        if (selectedSection !== "experiments") showSection("experiments");
        const pick=$("reconnectFile");
        pick.value="";localizeFilePicker(pick);
        $("reconnectLabel").textContent=tr("请重新选择 ","Reconnect ")+sourceName(src);
        $("reconnect").hidden=false;
        pick.onchange=()=>{if(pick.files[0])restore(rec,pick.files[0],addModels).catch(error);};
        pick.focus();return;
      }
    }
    const body=new FormData();body.set("dataset",src.dataset);
    if(file){
      fileLimits.restore(src);
      body.set("file",file);
    }
    writeSample(body,src);
    if(src.sheet)body.set("sheet",src.sheet);
    const test=await api("/preview",body);
    if(test.fingerprint!==src.fingerprint)throw Error(tr("数据与原实验不同，请核对文件和行顺序。","The data or row order differs from the original experiment."));
    $("reconnect").hidden=true;
    usePredictionSettings();importEntry=null;
    $("dataset").value=src.dataset;
    if(file){
      const bag = new DataTransfer();bag.items.add(file);$("file").files=bag.files;
      fileCache.set(src.fingerprint,file);
      $("sheet").replaceChildren(...(src.sheet ? [new Option(src.sheet,src.sheet)] : []));
    }
    await preview({target:cfg.target,task:cfg.task,sample:src});
    if(profile?.fingerprint!==src.fingerprint)return;
    if (cfg.scenario === "real") {
      for (const c of profile.columns) if (c !== cfg.target && !cfg.features.includes(c)) excluded.add(c);
      openResult(rec);
      renderProfile();
      return;
    }
    // Older experiments may also contain explicit ID, Time and Group roles.
    for (const [column,role] of Object.entries(cfg.column_roles||{})) {
      const splitOnly = column === cfg.split_column &&
        ((role === "group" && cfg.split_mode === "group_kfold") ||
         (role === "time" && (cfg.split_mode === "rolling" ||
          (cfg.split_mode === "extrapolation" && !profile.targets[column].finite_numeric))));
      if (!splitOnly && !["feature","target"].includes(role)) excluded.add(column);
    }
    $("device").value=cfg.device;
    const unavailable=!$("device").value;
    if(unavailable)$("device").value="auto";
    // Older classification records can use either name for the same logistic model.
    const restoredModels = [...new Set(cfg.models.map(id =>
      cfg.task === "classification" && id === "logistic_ridge" ? "linear" : id))];
    modelList.restore("workbench", restoredModels);
    $("seed").value=cfg.seed;$("timeout").value=cfg.timeout_seconds;
    $("fraction").value=Number(cfg.train_fraction).toString().replace(/^0/,"");
    $("splitMode").value=cfg.split_mode;$("tail").value=cfg.tail;
    $("cutoff").value=cfg.cutoff??"";$("foldCount").value=cfg.n_splits;
    $("tune").checked=Boolean(cfg.tune);$("ensemble").checked=cfg.ensemble;
    $("tune").value=cfg.tune===true?"on":"auto";
    restoreStacking(cfg.stacking);
    if(cfg.split_column) splitChoices.set(cfg.split_mode,cfg.split_column);
    delete $("splitColumn").dataset.mode;
    split();
    renderProfile();await refreshModels();openResult(rec,true);
    const missing=restoredModels.filter(m=>modelAvailability(m) || (src.weights[m] && weights[m]?.sha256!==src.weights[m]));
    if(missing.length||unavailable){
      missing.forEach(id=>modelList.setChecked("workbench",id,false));renderChoices();renderModelCards();
      message("原设备或模型尚未就绪，请先检查模型库。","Some models or the original device are unavailable. Check Models first.",missing.join(", "));
    }else if (addModels) showSection("models");
    else message("已恢复实验设置和结果。","Settings and results restored.");
  }
  function description(item){
    const time=new Date(item.created).toLocaleString(lang==="zh"?"zh-CN":"en-GB");
    const models=[].concat(item.models).map(m=>item.task==="inference"?cuqModelName(m):modelName(m,item.task)).join(" / ");
    return [time,item.task==="inference" ? intervalName(item.settings)+" · n = "+[].concat(item.contexts).join(", ") :
      taskName(item.task)+" · "+splitLabel(item.split_mode)+(item.n_splits>1?" × "+item.n_splits:""),models].join(" · ");
  }
  async function compare(){
    const box=$("historyCompare"),version=++compareVersion;
    box.replaceChildren();
    if(!picked.size)return;
    const header=el("div",undefined,"sub");
    header.append(el("h3",picked.size===1 ? tr("请选择另一项实验进行比较","Select one more run to compare") : tr("实验比较","Compare experiments")),
      action(tr("清除选择","Clear selection"),()=>{picked.clear();renderHistory();}));
    box.append(header);
    if(picked.size<2)return;
    try {
      const [a,b]=await Promise.all([...picked].map(read));
      if(version!==compareVersion)return;
      const ra=a.result,rb=b.result,uq=ra.evaluation==="inference";
      if(uq && rb.evaluation === "inference" && isConformal(ra) !== isConformal(rb)){
        box.append(el("p",tr("均值置信区间与个体预测区间的目标不同。请选择两次使用同一种区间方法的实验。",
          "Mean confidence intervals and individual prediction intervals have different targets. Select two runs using the same method.")));
        return;
      }
      if(ra.evaluation!==rb.evaluation||ra.task!==rb.task||(ra.scenario==="real")!==(rb.scenario==="real")){
        box.append(el("p",tr("请选择相同任务的两次实验。","Choose two experiments of the same task.")));return;
      }
      const sc=el("div",undefined,"scroll");sc.id="compareTable";
      box.append(el("small","A · "+sourceName(a.source)+" · "+description(records.find(r=>r.id===a.id))),
        el("small","B · "+sourceName(b.source)+" · "+description(records.find(r=>r.id===b.id))),sc);
      if(uq){
        const split = isConformal(ra);
        const level = split ? tr("目标覆盖率","Target coverage") : tr("置信水平","Confidence");
        if (ra.scenario === "real") {
          const rows = [a,b].flatMap((rec,i) => (rec.result.results || [rec.result]).flatMap(r =>
            (r.curve || []).map(q => [i ? "B" : "A", rec.settings.target, cuqModelName(r.model),
              r.context_size, pct(r.nominal), q.row, ...(split ? [val(q.prediction)] : []), val(q.lower), val(q.upper)])));
          table(sc.id,[tr("实验","Run"),tr("目标","Target"),tr("模型","Model"),"n",level,
            tr("行号","Row"),...(split ? [tr("预测值","Prediction")] : []),tr("下限","Lower"),tr("上限","Upper")],rows);
          return;
        }
        const rows=[a,b].flatMap((item,i)=>{
          const out=item.result;
          const parts=out.results ? Object.values(out.results) : [out];
          return parts.map(r=>[i?"B":"A",r.scenario||out.scenario,cuqModelName(r.model),r.context_size,
            r.nominal==null?"—":pct(r.nominal),r.curve?.length?pct(split ? r.empirical_coverage : r.curve.reduce((s,c)=>s+c.coverage,0)/r.curve.length):"—"]);
        });
        table(sc.id,[tr("实验","Run"),tr("设定","Scenario"),tr("模型","Model"),"n",level,split ? tr("实际覆盖率","Observed coverage") : tr("平均覆盖率","Mean coverage")],rows);
        return;
      }
      const same=ra.target===rb.target && a.source.fingerprint===b.source.fingerprint &&
        JSON.stringify(ra.folds.map(f=>[f.train_rows,f.test_rows]))===JSON.stringify(rb.folds.map(f=>[f.train_rows,f.test_rows]));
      if(!same)sc.before(el("p",tr("数据、目标或划分不同，不能据此判断哪个模型更优。","The datasets, targets or splits differ. Avoid ranking across these runs."),"notice"));
      const metrics=comparisonMetrics(ra.task);
      const rows=[ra,rb].flatMap((out,i)=>out.scores.map(row=>[i?"B":"A",out.target,modelName(row.model,out.task),
        ...metrics.map(k=>val(row[k])),val(row.seconds),fitStatus(row.status)]));
      table(sc.id,[tr("实验","Run"),tr("目标","Target"),tr("模型","Model"),...metrics.map(k=>metricLabel(k)),tr("秒","Seconds"),tr("状态","Status")],rows);
    }catch(e){error(e);}
  }
  let deleting = false;
  async function deleteRecords(items, all = false) {
    if (busy || deleting || !items.length) return;
    const n = items.length;
    const prompt = all ? tr(
      "确定清空全部 " + n + " 条历史实验记录？\nR 和 Python 共用这些记录，删除后无法恢复。原始文件、模型和已导出的结果会保留。",
      "Clear all local experiment history (" + n + ")?\nR and Python share these records. This cannot be undone. Original files, models and exports are kept."
    ) : tr("删除这次实验的本机历史记录？","Delete this local experiment record?");
    if (!confirm(prompt)) return;
    const removed = new Set();
    deleting = true;
    $("clearHistory").disabled = true;
    $("historyRows").inert = true;
    try {
      if (all && $("clearHistory").hasAttribute("data-bulk")) {
        const body = new FormData();
        body.set("ids", JSON.stringify(items.map(item => item.id)));
        await api("/experiments/clear", body);
        for (const item of items) removed.add(item.id);
      } else {
        // A workbench already running during an update still has the single-record API.
        for (const item of items) {
          await api("/experiments/" + item.id + "/delete", new FormData());
          removed.add(item.id);
        }
      }
    } catch (e) {
      error(e);
    } finally {
      deleting = false;
      $("historyRows").inert = false;
      records = records.filter(item => !removed.has(item.id));
      const retained = new Set(records.map(r => r.source.fingerprint));
      for (const item of items) {
        if (!removed.has(item.id)) continue;
        picked.delete(item.id);
        if (item.source.dataset === "upload" && !retained.has(item.source.fingerprint))
          fileCache.delete(item.source.fingerprint);
        predictionPage.forgetExperiment(item.id);
      }
      if (removed.has(inferenceResult?.experiment_id)) {inferenceResult=null;renderCuq(null);}
      if (removed.has(active?.experiment_id)) {result=null;active=null;renderResult();interpretationPage.setExperiment(null,null);}
      $("reconnectFile").onchange = null;
      $("reconnectFile").value = "";
      $("reconnect").hidden = true;
      renderHistory();
      await refresh();
    }
  }
  function renderHistory(){
    const box=$("historyRows");box.replaceChildren();
    $("clearHistory").disabled = busy || deleting || !records.length;
    $("experimentCount").textContent=tr(records.length+" 次实验",records.length+(records.length===1?" experiment":" experiments"));
    if(!records.length)box.append(el("p",tr("运行模型评估或区间估计后，结果会显示在这里。","Run a comparison or estimate intervals to see your results here.")));
    for(const item of records){
      const row=el("div",undefined,"study-row"), label=el("label"), info=el("div"), cb=el("input");
      cb.type="checkbox";cb.checked=picked.has(item.id);cb.disabled=picked.size>=2&&!cb.checked;
      cb.onchange=()=>{if(cb.checked)picked.add(item.id);else picked.delete(item.id);renderHistory();};
      const title=sourceName(item.source)+(item.source.dataset==="simulation"?"":" · "+item.target);
      info.append(el("strong",title),el("small",description(item)));
      if(item.recomputed_primary)info.append(el("small",tr("打开后按历史预测重算 Pearson r²。","Open to calculate Pearson r² from saved predictions.")));
      if(item.best)info.append(el("small",tr("推荐 ","Recommended ")+modelName(item.best.model,item.task)+" · "+metricName(item.best.metric)+" "+val(item.best.value)));
      label.append(cb,info);
      const buttons=el("div",undefined,"study-actions");
      const load=fn=>()=>read(item.id).then(r=>fn(r)).catch(error);
      buttons.append(whenIdle(action(tr("查看结果","View results"),load(openResult),"small-button")),
        whenIdle(action(tr("恢复设置","Restore settings"),load(restore))),action("R ↓",()=>download(item.id,"R")),
        action("Python ↓",()=>download(item.id,"Python")),
        whenIdle(action(tr("删除","Delete"),()=>deleteRecords([item]),"link remove")));
      row.append(label,buttons);box.append(row);
    }
    compare();
  }
  async function refresh(){
    const v=++requestVersion;
    $("reconnect").hidden=true;
    try{const data=await api("/experiments",new FormData());if(v!==requestVersion)return;
      records=data;for(const id of picked)if(!data.some(r=>r.id===id))picked.delete(id);
      renderHistory();
    }catch(e){error(e);}
  }
  function bind(){
    const summary = $("roleEditor").querySelector("summary");
    const count = el("small"), notes = el("ul");
    count.id = "featureNoteCount";
    notes.id = "featureNotes";
    summary.append(count);
    summary.after(notes);
    const link = $("editRoles").querySelector("span");
    link.dataset.zh = "选择预测特征";
    link.dataset.en = "Choose input columns";
    for (const [id, step] of [["rolePrevious",-1],["roleNext",1]]) $(id).onclick = () => {
      roleStart += step * pageSize;
      $("roleTable").scrollTop = 0;
      renderRoles();
    };
    $("editRoles").onclick=()=>{showView("data");$("roleEditor").open=true;$("roleEditor").scrollIntoView({block:"nearest"});};
    // Older live sessions may still have the previous header template cached.
    if (!$("clearHistory")) {
      const group = el("div", undefined, "study-actions");
      const button = el("button", undefined, "link remove");
      button.dataset.zh = "清空全部历史";
      button.dataset.en = "Clear all history";
      button.textContent = button.dataset[lang];
      button.id = "clearHistory";
      button.type = "button";
      button.disabled = true;
      $("refreshHistory").before(group);
      group.append($("refreshHistory"), button);
    }
    $("clearHistory").onclick=()=>deleteRecords(records.slice(), true);
    $("refreshHistory").onclick=refresh;$("cutoff").oninput=split;
  }
  function exclude(columns) { for (const name of columns) excluded.add(name); }
  return {split,reset,fill,renderRoles,features,health,drift,activate,actions,sourceName,refresh,bind,exclude};
})();
