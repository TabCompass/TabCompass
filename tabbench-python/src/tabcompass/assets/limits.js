"use strict";

// A single per-file limit covers uploads on both pages. Do not apply it to
// model weights, which have their own separate validation.
const fileLimits = (() => {
  let mib = 200;
  function sync(value) {
    mib = value;
    for (const id of ["fileLimitMiB", "predictFileLimitMiB"]) $(id).value = mib;
  }
  function issue(file) {
    return file?.size > mib * 1024 * 1024 ? tr(
      file.name + " 超过 " + mib + " MiB。请提高每个文件上限，或先在本地缩小文件。",
      file.name + " exceeds " + mib + " MiB. Raise the limit per file or reduce the file size locally.") : "";
  }
  function bind() {
    for (const id of ["fileLimitMiB", "predictFileLimitMiB"]) {
      $(id).onchange = event => {
        event.stopPropagation();
        const control = event.target;
        if (!control.checkValidity()) { control.reportValidity(); return; }
        const old = mib;
        sync(control.valueAsNumber);
        const becameValid = file => file?.size > old * 1024 * 1024 && !issue(file);
        if ($("dataset").value === "upload" && !profile && becameValid($("file").files[0])) {
          preview({retry: true});
        } else runEnabled();
        predictionPage.updateLimits(becameValid);
      };
    }
  }
  function headers(body) {
    for (const key of ["file", "train_file", "test_file"]) {
      const error = issue(body?.get?.(key));
      if (error) throw Error(error);
    }
    return {"X-TabCompass-File-MiB": String(mib)};
  }
  function restore(source) {
    if (source.file_limit_mib > mib) sync(source.file_limit_mib);
  }
  return {bind, issue, headers, restore};
})();

function writeSample(body, setting) {
  if (setting?.sample_rows) {
    body.set("sample_rows", setting.sample_rows);
    body.set("sample_seed", setting.sample_seed);
  }
}
function sampleSummary(source) {
  if (!source?.sample_rows) return "";
  const n = source.original_n, used = Math.min(n, source.sample_rows);
  if (used === n) return tr("共 " + n + " 行，全部保留", "All " + n + " rows retained");
  return tr("抽样 " + used + " / " + n + " 行，种子 " + source.sample_seed,
    "Sample " + used + " of " + n + " rows, seed " + source.sample_seed);
}

// Edits stay local until Apply. This keeps preview, checks, and execution in
// sync even when an expensive preview is still loading.
function samplingControls(key, fileId, reload, refresh, present = () => !!$(fileId).files.length) {
  const enabled = $(key + "Enabled"), rows = $(key + "Rows"), seed = $(key + "Seed");
  const apply = $(key + "Apply"), info = $(key + "Info");
  let active = null, waitingForFirstRead = false;
  function pending() {
    return enabled.checked && (!active || rows.valueAsNumber !== active.sample_rows || seed.valueAsNumber !== active.sample_seed);
  }
  function render() {
    const hasFile = present();
    $(key + "Options").hidden = false;
    $(key + "Fields").hidden = rows.disabled = seed.disabled = !enabled.checked;
    apply.disabled = !hasFile || !pending();
    info.textContent = !pending() ? "" : hasFile
      ? tr("点击“应用抽样”后才会更新数据。", "Select Apply sample to update the data.")
      : tr("选好文件后点击“应用抽样”，仅预览抽中的记录。", "Choose a file, then click Apply sample to preview just the sampled rows.");
  }
  function reset(setting) {
    waitingForFirstRead = false;
    active = setting?.sample_rows ? {sample_rows: setting.sample_rows, sample_seed: setting.sample_seed} : null;
    enabled.checked = !!active;
    rows.value = active?.sample_rows ?? rows.defaultValue;
    seed.value = active?.sample_seed ?? seed.defaultValue;
    render();
  }
  enabled.onchange = event => {
    event.stopPropagation();
    if (!enabled.checked && (active || waitingForFirstRead)) {
      reset();
      if (present()) reload();
    } else {
      waitingForFirstRead = enabled.checked && !present();
      render(); refresh();
    }
  };
  for (const field of [rows, seed]) field.oninput = () => { render(); refresh(); };
  apply.onclick = () => {
    if (!rows.reportValidity() || !seed.reportValidity()) return;
    waitingForFirstRead = false;
    active = {sample_rows: rows.valueAsNumber, sample_seed: seed.valueAsNumber};
    render();
    reload();
  };
  function newFile() {
    if (!waitingForFirstRead) reset();
    else render();
  }
  return {reset, render, pending, newFile, value: () => active};
}

// The browser can size random splits exactly. For ordered/group splits the
// training size depends on the data, so leave that check to the model runner.
function dataShape(data, features, target, task, split = false) {
  const spec = data?.targets?.[target];
  if (!spec) return null;
  let rows = spec.rows, classes = task === "classification" ? spec.classes : 0;
  if (split) {
    const mode = $("splitMode").value, fraction = Number($("fraction").value);
    if (mode === "random" || mode === "repeated") {
      const size = n => Math.max(1, Math.min(n - 1, Math.floor(n * fraction)));
      rows = task !== "classification" ? size(rows) :
        spec.class_counts?.reduce((n, count) => n + size(count), 0);
    } else if (mode === "kfold" && $("foldCount").valueAsNumber >= 2) {
      rows -= Math.floor(rows / $("foldCount").valueAsNumber);
      if (spec.min_class < 2) classes = null;
    } else rows = classes = null;
  }
  const used = new Set(features), numeric = new Set(data.numeric);
  let width = 0, minimum = 0;
  for (const col of data.checks.columns) {
    if (!used.has(col.name) || col.constant) continue;
    const count = numeric.has(col.name) ? 1 : col.unique - 1;
    width += count;
    // At most "largest" observations can belong to any one category. A
    // lower bound avoids disabling models for levels seen only in held-out rows.
    if (rows && col.largest) minimum += Math.min(count, Math.max(0,
      Math.ceil((rows - col.missing) / col.largest) - 1, col.unique - (data.n - rows) - 1));
  }
  return {rows, width, minimum, classes, total: spec.rows, features};
}
function evaluationShape(task = tasks()) {
  return dataShape(profile, studies.features(), $("target").value, task, true);
}
function sizeLimit(id, state, device, shape) {
  // Fixed-input imports require the training names. Dynamic ONNX models have no fixed list.
  const expected = weights[id]?.features;
  if (Array.isArray(expected) && expected.length && shape?.features) {
    const actual = new Set(shape.features);
    if (actual.size !== expected.length || expected.some(c => !actual.has(c)))
      return {blocked:true, schema:true, reason:tr("请核对预测列，需要 " + expected.slice(0, 4).join("、") +
        (expected.length > 4 ? " 等 " + expected.length + " 列。" : "。"),
        "Check the inputs. Expected " + expected.slice(0, 4).join(", ") +
        (expected.length > 4 ? " and " + (expected.length - 4) + " more." : "."))};
  }
  const limits = state?.limits?.[id];
  if (!limits || !shape) return {};
  const active = state.statuses[fineTunes[id]?.base || id]?.device;
  const cpu = device === "cpu" || active === "cpu" || (device === "auto" && !["cuda","mps"].includes(active)
    && !state.devices.some(d => ["cuda","mps"].includes(d.id) && d.available));
  const {rows, width, minimum, classes, total} = shape;
  if (classes > limits.max_classes) return {blocked: true, reason: tr(
    "目标有 " + classes + " 类，最多支持 " + limits.max_classes + " 类。",
    classes + " classes, maximum " + limits.max_classes + ".")};
  const onCpu = cpu && limits.max_cpu_rows && (!limits.max_rows || limits.max_cpu_rows < limits.max_rows);
  const cap = onCpu ? limits.max_cpu_rows : limits.max_rows;
  if (rows > cap) return {blocked: true, reason: tr(
    "训练 " + rows + " 行，" + (onCpu ? "CPU " : "") + "上限 " + cap + " 行。请抽样或换模型。",
    rows + " training rows, " + (onCpu ? "CPU " : "") + "maximum " + cap + ". Sample or switch models.")};
  if (minimum > limits.max_features) return {blocked: true, reason: tr(
    "编码后至少 " + minimum + " 个特征，上限 " + limits.max_features + "。请减少特征。",
    "At least " + minimum + " encoded features, maximum " + limits.max_features + ". Select fewer features.")};
  if (width > limits.max_features) return {reason: tr(
    "全表编码约 " + width + " 个特征，训练上限 " + limits.max_features + "。划分后复核。",
    "About " + width + " features across all rows. Limit " + limits.max_features + ", checked after splitting.")};
  if (rows == null && total > cap) return {reason: tr(
    "训练上限 " + cap + " 行，划分后复核。",
    "Limit " + cap + " training rows, checked after splitting.")};
  return {};
}
