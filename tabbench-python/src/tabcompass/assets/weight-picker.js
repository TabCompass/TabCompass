"use strict";

// File objects live only in this tab. Changes to language, filters or task
// redraw the library but never mix up different model releases or tasks.
const chosenWeights = new Map();

function matchReleaseFiles(specs, files, folder, previous) {
  const selected = new Map(folder ? [] : previous);
  const duplicates = [];
  let matched = false;
  for (const spec of specs) {
    const name = spec.name.split("/").pop();
    let candidates = specs.length === 1 ? files : files.filter(f => f.name === name);
    if (folder && spec.name.includes("/")) {
      // An upstream repository may include both classifier/ and regressor/.
      const exact = candidates.filter(f => f.webkitRelativePath.endsWith("/" + spec.name));
      candidates = exact.length ? exact : candidates.filter(f =>
        !/(^|\/)(classifier|classification|regressor|regression)\//i.test(f.webkitRelativePath));
    }
    if (!candidates.length) continue;
    matched = true;
    if (candidates.length > 1) {
      duplicates.push(name);
      selected.delete(name);
    } else {
      selected.set(name, candidates[0]);
    }
  }
  return {selected: matched ? selected : new Map(), duplicates};
}

function appendReleaseLinks(box, specs, open = false) {
  const links = el("div", undefined, "actions");
  for (const file of specs || []) {
    if (!file.url) continue;
    const size = file.size ? " · " + (file.size < 1048576 ? Math.ceil(file.size / 1024) + " KiB" : Math.ceil(file.size / 1048576) + " MiB") : "";
    appendLink(links, file.name + size + " ↓", file.url);
  }
  if (!links.childElementCount) return;
  const details = el("details", undefined, "release-links");
  details.append(el("summary", tr("手动下载官方文件", "Download files manually")), links);
  details.open = open;
  box.append(details);
}

function setupAction() {
  return tr("安装模型", "Set up model");
}

function appendWeightPicker(box, card, specs, cached = false, access = null) {
  const key = card.id + "-" + browseTask();
  const many = specs.length > 1, approved = !!access?.manual || card.id === "sap_rpt_1_oss";
  const busyNow = pendingSetup(card.id);
  const picker = el("div", undefined, "weight-picker");
  const controls = el("div", undefined, "weight-actions");
  const status = el("small", undefined, "weight-status");
  status.setAttribute("role", "status");
  let auto;
  if (!approved) {
    auto = setupButton(card.id, setupAction(), () => prepare(card));
    auto.classList.add("prepare-auto");
    controls.append(auto);
    if (specs.length) controls.append(el("span", tr("或", "or"), "weight-or"));
  }
  if (!specs.length) {
    box.append(controls);
    return;
  }
  const clear = action(tr("清除选择", "Clear selection"), () => {
    chosenWeights.delete(key);
    update();
    controls.querySelector(".choose-weights").focus();
  }, "link clear-weights");
  const submit = setupButton(card.id, tr("导入并验证", "Import and test"),
    () => prepare(card, browseDevice(), chosenWeights.get(key).selected));
  submit.classList.add("prepare-local");

  function addPicker(folder) {
    const input = el("input", undefined, "weight-input");
    if (folder && !("webkitdirectory" in input)) return;
    input.id = (folder ? "local-folder-" : "local-weights-") + card.id;
    input.type = "file";
    input.hidden = true;
    input.multiple = many;
    if (folder) input.webkitdirectory = true;
    const label = folder ? tr("选择文件夹", "Choose folder") :
      many ? tr("选择多个文件", "Choose files") : tr("选择文件", "Choose file");
    const trigger = action(label, () => input.click(), "small-button " + (folder ? "choose-folder" : "choose-weights"));
    trigger.disabled = input.disabled = busyNow;
    input.onchange = () => {
      if (!input.files.length) return;
      const previous = chosenWeights.get(key)?.selected;
      chosenWeights.set(key, matchReleaseFiles(specs, Array.from(input.files), folder, previous));
      input.value = "";
      update();
    };
    controls.append(input, trigger);
  }

  function update() {
    const choice = chosenWeights.get(key);
    const issues = [], names = [];
    if (choice) {
      for (const spec of specs) {
        const name = spec.name.split("/").pop();
        const file = choice.selected.get(name);
        if (choice.duplicates.includes(name)) {
          issues.push(tr("同名文件有多个，请单独选择 ", "Multiple matches. Choose just one ") + name);
        } else if (!file) {
          issues.push(tr("还缺 ", "Missing ") + spec.name);
        } else if (!file.size || (spec.size && file.size !== spec.size)) {
          issues.push(tr("文件大小不符，请重新下载 ", "Unexpected file size. Download again → ") + spec.name);
        } else {
          names.push(file.name);
        }
      }
    }
    const ready = choice && !issues.length;
    if (auto) {
      auto.hidden = !!choice;
      controls.querySelector(".weight-or").hidden = !!choice;
    }
    clear.hidden = !choice;
    clear.disabled = busyNow;
    submit.hidden = !ready;
    setIdleAvailability(submit, busyNow || !ready);
    status.classList.toggle("weight-warning", !!issues.length);
    status.textContent = choice ? (names.length ? tr("已选 ", "Selected ") + names.join(" · ") : "") +
        (issues.length && names.length ? " · " : "") + issues.join(" · ") :
        many ? tr("已下载的文件可一次选取，也可选择所在文件夹。仅导入本任务所需的文件。",
                  "Select the downloaded files or their folder. Only files for this task are imported.") :
        approved ? tr("选择您已获准使用的本机文件。", "Select a local file you are authorized to use.") : cached ? tr("已找到本机权重，可直接安装所需依赖。", "Weights found locally. Only the runtime is needed.") :
          tr("已有权重文件时，可直接从本机导入。", "Already have the file? Select it on this computer.");
  }

  addPicker(false);
  if (many) addPicker(true);
  controls.append(clear);
  if (approved) picker.append(el("small", tr(
    "导入后，TabCompass 会检查文件、安装缺少的依赖并在本机试跑。不会自动下载或补齐该模型的权重。",
    "TabCompass checks the files, installs missing dependencies and runs a local test. It will not fetch missing model checkpoints.")));
  picker.append(controls, status, submit);
  box.append(picker);
  if (!approved) appendReleaseLinks(box, specs);
  update();
}
