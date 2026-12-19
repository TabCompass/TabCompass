"use strict";

const predictionPage = (() => {
  const files = {
    train: {version: 0, profile: null},
    test: {version: 0, profile: null},
  };
  let modelState, modelVersion = 0, checking = false;
  let output, progress, clock, failure = "";
  let plan=null, checkVersion=0, checkOutput=null, trainingSample;
  const task = () => plan?.payload.task || $("predictTask").value;
  function shape(forTask = task()) {
    const train = files.train.profile, target = $("predictTarget").value;
    return train && dataShape(train, train.columns.filter(c => c !== target), target, forTask);
  }
  function checkedModels() {
    return Array.from($("predictSelected").querySelectorAll("input:checked:not(:disabled)"), input => input.value);
  }

  function clearOutput() {
    output = null;
    failure = "";
    progress = null;
    clock = null;
  }
  function fileSummary(role) {
    const {profile, loading, error} = files[role];
    const info = $("predict-" + role + "-info");
    $("predict-" + role + "-block").classList.toggle("file-ready", Boolean(profile) && !loading && !error);
    info.textContent = loading ? tr("正在读取…", "Reading…") : error ? diagnostic(error) : profile
      ? (sampleSummary(profile) || profile.n + tr(" 行", " rows")) + " · " + profile.columns.length + tr(" 列", " columns") : "";
  }
  function modelPicker() {
    const picker = $("predictModel");
    picker.replaceChildren(new Option(checking ? tr("正在读取模型…", "Loading models…") :
      tr("添加可用模型…", "Add an available model…"), ""));
    picker.disabled = checking || !modelState;
    const current = shape();
    const limit = id => modelState ? runLimit(id, task(), modelState, $("predictDevice").value, current)
      : {blocked:true, reason:checking ? tr("检查中", "Checking") : tr("状态未知", "Unknown")};
    const ids = [...knownFM, ...baselines.map(m => m.id)];
    for (const [category, labels] of Object.entries(categories)) {
      const group = el("optgroup");
      group.label = tr(...labels);
      for (const id of ids) {
        if (categoryOf(id) !== category || modelList.has(id) || !modelState || setupReason(id, task(), modelState)) continue;
        const {blocked, reason} = limit(id);
        const option = new Option([modelOptionName(id), reason].filter(Boolean).join(" · "), id);
        option.disabled = !!blocked;
        if (reason) option.title = reason;
        group.append(option);
      }
      if (group.children.length) picker.append(group);
    }
    renderModelOptions("predict", $("predictSelected"), "foldPredictModels", task(), limit);
  }
  function problem() {
    const sizeIssue = fileLimits.issue($("predict-test").files[0]) ||
      (!plan && fileLimits.issue($("predict-train").files[0]));
    if (sizeIssue) return sizeIssue;
    if(plan){
      const p = plan.payload, score = p.folds[plan.fold - 1].scores.find(r => r.model === plan.model);
      const ids = score.members?.split(", ") || [plan.model];
      for (const id of ids) {
        const {blocked, reason} = sizeLimit(id, modelState, p.device, {
          rows: p.source.refit_rows, classes: p.source.refit_classes,
        });
        if (blocked) return modelName(id, p.task) + " · " + reason;
      }
      if(!files.test.profile)return "";
      const columns = new Set(files.test.profile.columns);
      const missing=plan.payload.feature_columns.filter(c=>!columns.has(c));
      return missing.length ? tr("测试集缺少 ","Test file is missing ") + missing.join(", ") : "";
    }
    const train = files.train.profile, test = files.test.profile, target = $("predictTarget").value;
    if (trainingSample.pending()) return tr("请应用抽样或取消勾选「随机抽样」。", "Apply the sample or clear Random sample.");
    if (!train || !test) return "";
    const columns = new Set(test.columns);
    const missing = train.columns.filter(c => c !== target && !columns.has(c));
    if (missing.length) return tr("测试集缺少以下特征列 ", "Test file is missing training features: ") + missing.join(", ");
    const spec = train.targets[target];
    if (!spec) return tr("请选择训练集的目标列。", "Choose the training target.");
    if (task() === "regression" && !spec.finite_numeric)
      return tr("回归需要数值目标。", "Regression needs a numeric training target.");
    if (task() === "classification" && (spec.classes < 2 || spec.classes > 50))
      return tr("分类目标需要 2–50 个类别。", "Classification needs 2–50 training classes.");
    if (!checking && modelState && !checkedModels().length)
      return tr("请选择至少一个可用模型。", "Select at least one available model.");
    return "";
  }
  function renderControls() {
    const outputIssue = predictionOutputs.controls(task(), plan ? [plan.model] : checkedModels(),
      files.train.profile?.targets[$("predictTarget").value], plan);
    const issue = problem() || outputIssue;
    $("predictWarning").textContent = issue;
    $("predictHandoff").hidden = $("manualPrediction").hidden = $("predict-train-block").hidden = !!plan;
    for(const id of ["manualPrediction","predict-train-block"])
      $(id).querySelectorAll("input,select").forEach(n=>{ if(n.id!=="predictModel" && !n.closest("#predictSelected")) n.disabled=!!plan; });
    if (!plan) trainingSample.render();
    $("recipeBox").hidden=!plan;
    if(plan){
      const p=plan.payload, current=p.folds[plan.fold-1].scores.find(r=>r.model===plan.model);
      $("recipeDetails").textContent=[studies.sourceName(p.source),p.target,modelName(plan.model,p.task),
        tr("第 "+plan.fold+" 轮","Split "+plan.fold),current.tuned_depth?tr("树深度 ","Depth ")+current.tuned_depth:"",
        current.members?.split(", ").map(id=>modelName(id,p.task)).join(" / ")].filter(Boolean).join(" · ");
    }
    $("predictHandoff").disabled = busy || !files.train.profile || trainingSample.pending() || !!fileLimits.issue($("predict-train").files[0]);
    $("predictRun").disabled = busy || checking || !files.test.profile || Boolean(issue) ||
      (!plan && (!modelState || !files.train.profile || !checkedModels().length));
    const train=files.train.profile;
    $("predictHealth").replaceChildren();
    if (!plan && train) studies.health(train, $("predictTarget").value, task(), $("predictHealth"),
      train.columns.filter(c => c !== $("predictTarget").value), true);
    studies.drift($("predictChecks"),checkOutput);
  }
  function renderOutput() {
    const valid = output?.models.some(m => m.status === "ok");
    const count = Math.min(100, output?.n_test || 0);
    $("predictDownload").hidden = !valid;
    const summary = $("predictSummary");
    const bar = $("predictProgress");
    runClock.show($("predictClock"), clock);
    bar.hidden = $("predictPercent").hidden = !progress;
    if (!progress) progressMotion.forget(bar);
    if (progress) {
      const partial = progress.phase === "tabcuq" && progress.call_total ?
        0.1 + 0.85 * progress.calls / progress.call_total : 0;
      progressMotion.update(bar, $("predictPercent"), clock, progress.completed + partial, progress.total, true);
      summary.textContent = tr("正在生成预测", "Generating predictions") +
        (progress.model ? " · " + modelName(progress.model, task()) : "") +
        " · " + progress.completed + " / " + progress.total +
        (progress.phase==="tabcuq" ? " · TabCUQ " + progress.calls + " / " + progress.call_total : "");
    } else if (failure) summary.textContent = tr("预测失败。", "Prediction failed. ") + diagnostic(failure);
    else if (!output) summary.textContent = plan ? tr("请上传包含相同特征列的测试集。","Upload a test file with matching features.") : tr("请上传训练集和测试集，选择模型后生成预测。", "Upload your training and test files, select models, and generate predictions.");
    else if (!valid) summary.textContent = tr("所选模型均未生成预测。", "None of the selected models produced predictions.");
    else summary.textContent = (output.original_n > output.n ?
      tr("抽样 " + output.n + " / " + output.original_n + " 行 · ", "Sampled " + output.n + " of " + output.original_n + " rows · ") : "") +
      tr("用于训练 ", "Training rows: ") + output.n_train + tr(" 行，展示 ", " · Showing ") +
      count + " / " + output.n_test + tr(" 行测试结果。导出包含全部测试行。", " test rows. Exports include all test rows.");
    const notes = $("predictOutcomes");
    notes.replaceChildren();
    if (output?.omitted) notes.append(el("p", tr("跳过目标缺失的训练行 ", "Training rows omitted for missing targets: ") + output.omitted, "notice"));
    for (const info of output?.models || []) {
      if (info.status !== "ok") notes.append(el("p", modelName(info.model, task()) + " · " + diagnostic(info.message || info.status), "notice"));
    }
    predictionOutputs.render(valid ? output : null);
  }
  function render() {
    fileSummary("train"); fileSummary("test");
    modelPicker(); renderControls(); renderOutput();
  }
  async function refreshModels(quiet = false) {
    if (quiet && checking) return;
    const version = ++modelVersion;
    const params = {task: task(), device: plan?.payload.device || $("predictDevice").value || "auto"};
    if (!quiet) { checking = true; modelState = null; render(); }
    try {
      const state = await api("/models?" + new URLSearchParams(params));
      if (version === modelVersion) modelState = state;
    } catch (e) {
      if (!quiet && version === modelVersion) message("无法读取预测模型。", "Could not load prediction models.", e.message);
    } finally {
      if (version === modelVersion) { checking = false; render(); }
    }
  }
  async function readFile(role, changeSheet = false, retry = false) {
    ++checkVersion;checkOutput=null;
    const state = files[role], version = ++state.version;
    const file = $("predict-" + role).files[0], sheet = $("predict-" + role + "-sheet");
    const wrap = $("predict-" + role + "-sheets");
    const previous = retry ? $("predictTarget").value : "";
    if (role === "train" && !retry) {
      if (!changeSheet) trainingSample.newFile();
      else if (state.profile) trainingSample.reset();
    }
    clearOutput();
    state.profile = null; state.error = "";
    state.loading = Boolean(file && !(role === "train" && trainingSample.pending()));
    if (!changeSheet) { sheet.replaceChildren(); wrap.hidden = true; }
    if (role === "train") $("predictTarget").replaceChildren();
    render();
    if (!state.loading) return;
    try {
      const body = new FormData();
      body.set("file", file); body.set("role", role);
      if (role === "train") writeSample(body, trainingSample.value());
      if (sheet.value) body.set("sheet", sheet.value);
      const p = await api("/predict/preview", body);
      if (version !== state.version) return;
      if(p.choose_sheet){
        sheet.replaceChildren(new Option(tr("请选择工作表…","Select a worksheet…"),""),...p.sheets.map(s=>new Option(s,s)));
        wrap.hidden=false;sheet.focus();return;
      }
      state.profile = p;
      sheet.replaceChildren(...(p.sheets || []).map(s => new Option(s, s)));
      if (p.sheet) sheet.value = p.sheet;
      wrap.hidden = !p.sheets?.length;
      if (role === "train") {
        const target = $("predictTarget");
        target.replaceChildren(...p.columns.map(c => new Option(c, c)));
        target.value = previous && p.columns.includes(previous) ? previous : p.columns.at(-1);
        const guess = p.numeric.includes(target.value) && p.distinct.at(-1) > 10 ? "regression" : "classification";
        if (!previous && guess !== task()) { $("predictTask").value = guess; refreshModels(); }
      }
    } catch (e) {
      if (version === state.version) state.error = e.message;
    } finally {
      if (version === state.version) { state.loading = false; render(); checkFiles(); }
    }
  }
  async function handoff() {
    if (busy || !files.train.profile) return;
    const file = $("predict-train").files[0], sheet = $("predict-train-sheet").value;
    const chosen = {target: $("predictTarget").value, task: task(), sample: trainingSample.value()};
    usePredictionSettings();
    importEntry = null;
    $("dataset").value = "upload";
    const transfer = new DataTransfer();
    transfer.items.add(file);
    $("file").files = transfer.files;
    // The shared upload reader uses the posted sheet name before populating its own options.
    $("sheet").replaceChildren(...(sheet ? [new Option(sheet, sheet)] : []));
    showSection("workbench");
    await preview(chosen);
    if (profile) $("target").focus({preventScroll: true});
  }
  function buildBody(){
    const body=new FormData($("predictForm"));
    if(plan){
      for(const [key,value] of plan.inputs())body.set(key,value);
      body.set("recipe_model",plan.model);body.set("fold",plan.fold);
    } else writeSample(body, trainingSample.value());
    return body;
  }
  async function checkFiles(){
    const v=++checkVersion;
    checkOutput=null;$("predictChecks").replaceChildren();
    if(!files.test.profile||(!plan&&!files.train.profile)||problem())return;
    try{
      const checks=await api("/predict/checks",buildBody());
      if(v===checkVersion){checkOutput=checks;studies.drift($("predictChecks"),checks);}
    }catch(e){if(v===checkVersion)$("predictChecks").textContent=diagnostic(e.message);}
  }
  function useExperiment(payload,model,fold,inputs){
    inputs();
    plan={payload,model,fold,inputs};
    clearOutput();showSection("predict");render();checkFiles();
  }
  async function submit(e) {
    e.preventDefault();
    if (busy || $("predictRun").disabled) return;
    const ids = plan ? [] : checkedModels();
    let body;
    try {body=buildBody();}catch(err){message("请重新关联原数据。","Reconnect original data.",err.message);return;}
    for (const id of ids) {
      body.append("model", id);
      if (weights[id]) body.set("weight_" + id, weights[id].token);
    }
    body.set("preview_only", "1");
    body.set("excel_export", "1");
    clearOutput(); clock = runClock.start();
    progress = {completed: 0, total: ids.length||1};
    lock(true, "prediction"); renderOutput();
    const panel = $("predictSummary");
    if (panel.getBoundingClientRect().top < 0 || panel.getBoundingClientRect().bottom > window.innerHeight)
      panel.closest(".predict-workspace").scrollIntoView({block:"start"});
    try {
      output = await streamResult("/predict/stream", body, event => {
        progress = {...event,
                    model: event.type === "running" ? event.model : ""};
        renderOutput();
      });
    } catch (error) {
      failure = error.message;
    } finally {
      runClock.stop(clock);
      progress = null; lock(false); render();
    }
  }
  function updateLimits(becameValid) {
    for (const role of ["train", "test"]) {
      if (plan && role === "train") continue;
      if (!files[role].profile && becameValid($("predict-" + role).files[0])) readFile(role, true, true);
    }
    renderControls();
  }
  function bind() {
    trainingSample = samplingControls("predictSample", "predict-train", () => readFile("train", true, true), renderControls);
    for (const role of ["train", "test"]) {
      $("predict-" + role).onchange = () => readFile(role);
      $("predict-" + role + "-sheet").onchange = () => readFile(role, true);
    }
    for (const id of ["predictTask", "predictDevice"]) $(id).onchange = () => { clearOutput(); refreshModels(); };
    for (const id of ["predictTarget", "predictLimit"]) $(id).onchange = () => { clearOutput(); render();checkFiles(); };
    $("exitRecipe").onclick=()=>{plan=null;clearOutput();refreshModels();checkFiles();};
    $("predictModel").onchange = e => {
      if (e.target.value) {
        modelList.setChecked("predict", e.target.value, true);
        refreshModelChoices();
      }
    };
    $("predictSelected").onchange = e => {
      modelList.setChecked("predict", e.target.value, e.target.checked);
      render();
    };
    $("predictLibrary").onclick = () => showSection("models");
    $("predictHandoff").onclick = handoff;
    $("predictForm").onsubmit = submit;
    $("predictOptions").addEventListener("change",renderControls);
    for (const id of ["predictCalibration","predictContext"]) $(id).oninput=renderControls;
    $("predictExport").onclick = async () => {
      if (!output) return;
      const format = $("predictFormat").value;
      const filename = "tabbench-test-predictions."+format;
      if (!output.download_token) return downloadCsv(filename, output.columns, output.predictions);
      $("predictExport").disabled = true;
      try {
        const response = await fetch("/predict/export/" + encodeURIComponent(output.download_token) + "?format="+format, {
          method: "POST", headers: {"X-TabBench": "1", "X-TabBench-Language": lang}
        });
        if (!response.ok) throw Error((await response.json().catch(() => ({}))).error || response.statusText);
        saveBlob(filename, await response.blob());
      } catch (error) {
        message("无法导出全部预测。若缓存已过期，请重新预测。", "Export failed. If the result expired, run prediction again.", error.message);
      } finally { $("predictExport").disabled = false; }
    };
  }
  function forgetExperiment(id) {
    if(plan?.payload.experiment_id===id) {plan=null;clearOutput();checkOutput=null;render();}
  }
  return {bind, render, renderControls, refreshModels, useExperiment, forgetExperiment, shape, updateLimits,
    task, usingRecipe: () => Boolean(plan)};
})();
