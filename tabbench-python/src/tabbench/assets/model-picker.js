"use strict";

// Library membership is shared. Only run choices are local to a workflow.
// Restoring a run extends the list without rewriting the other workflows.
function createModelList(defaults, known) {
  const key = "tabbench-model-list-v1";
  const scopes = ["workbench", "predict", "inference"];
  const members = new Set(defaults);
  const checks = Object.fromEntries(scopes.map(scope => [scope, new Set(defaults)]));
  const portable = id => known.has(id) && !id.startsWith("custom_");
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) || "null");
    if (Array.isArray(saved?.members) && scopes.every(scope => Array.isArray(saved[scope]))) {
      members.clear();
      for (const id of saved.members.filter(portable)) members.add(id);
      for (const scope of scopes) checks[scope] = new Set(saved[scope].filter(id => members.has(id)));
    } else {
      // Earlier versions persisted only the evaluation checkboxes.
      for (const [id, on] of JSON.parse(sessionStorage.getItem("tabbench-model-selection") || "[]")) {
        if (!portable(id)) continue;
        if (on === true) { members.add(id); checks.workbench.add(id); }
        if (on === false) checks.workbench.delete(id);
      }
    }
  } catch { /* A private window may disallow session storage. */ }
  function save() {
    const saved = {members: [...members].filter(portable)};
    for (const scope of scopes) saved[scope] = [...checks[scope]].filter(portable);
    try { sessionStorage.setItem(key, JSON.stringify(saved)); } catch {}
  }
  function setChecked(scope, id, on) {
    if (!known.has(id)) return;
    if (on) { members.add(id); checks[scope].add(id); }
    else checks[scope].delete(id);
    save();
  }
  function remove(id) {
    members.delete(id);
    for (const scope of scopes) checks[scope].delete(id);
    save();
  }
  function restore(scope, ids) {
    checks[scope] = new Set(ids.filter(id => known.has(id) && (!id.startsWith("custom_") || weights[id])));
    for (const id of checks[scope]) members.add(id);
    save();
  }
  return {ids: () => [...members], has: id => members.has(id),
    checked: (scope, id) => checks[scope].has(id), setChecked, remove, restore};
}

// The entry point determines the return link and which run to check on add.
let libraryOrigin = "workbench", guideLibrarySource = "workbench", entryDevice = "auto";
let modelAccess = "all";

function enterModelLibrary(previous) {
  const from = previous === "guide" ? guideLibrarySource : previous;
  const resume = previous === "guide" && from === libraryOrigin;
  libraryOrigin = from === "predict" ? "predict" :
    (from === "inference" || from === "workbench") && $("evaluation").value === "inference" ? "inference" : "workbench";
  $("leaveLibrary").dataset.goto = forPrediction() ? "predict" : "workbench";
  $("leaveLibrary").querySelectorAll("span").forEach((span, i) => {
    span.hidden = i !== Number(forPrediction());
  });
  if (!resume) {
    entryDevice = destinationDevice();
    $("libraryDevice").value = "";
    $("moreModelFilters").open = false;
    clearModelFilters(false);
    showModelImport(false);
    expandedModels.clear();
  }
  $("openModelImport").hidden = forInference();
  if (forInference()) showModelImport(false);
  $("libraryTask").disabled = forInference();
  $("libraryDevice").disabled = busy || destinationLocked();
}

function bindModelPicker() {
  for (const tab of $("modelAccess").querySelectorAll("button"))
    tab.onclick = () => setModelAccess(tab.dataset.access);
  $("moreModelFilters").ontoggle = () => {
    const open = $("moreModelFilters").open;
    $("filterFields").hidden = !open;
  };
  $("moreModelFilters").querySelector("summary").setAttribute("aria-controls", "filterFields");
  $("resetModelFilters").onclick = () => clearModelFilters(true);
  $("showAllModels").onclick = () => {
    if (modelAccess === "all" || !$("models").querySelector('.model-row[data-match="true"]'))
      clearModelFilters(true);
    setModelAccess("all");
    $("modelSearch").focus({preventScroll: true});
  };
  $("applyModels").onclick = () => {
    showSection(forPrediction() ? "predict" : "workbench");
    if (forInference()) $("inferenceModel").querySelector("input:checked")?.focus({preventScroll:true});
  };
}
function clearModelFilters(refresh) {
  $("modelSearch").value = "";
  $("modelCategory").value = $("libraryTask").value = "all";
  modelAccess = "all";
  if (!refresh) return;
  if ($("libraryDevice").value) {
    $("libraryDevice").value = "";
    updateLibraryDevice();
  } else filterModels();
}
function setModelAccess(access) {
  modelAccess = access;
  filterModels();
}
function updateLibraryDevice() {
  if (destinationLocked() || busy) return;
  const next = $("libraryDevice").value || entryDevice;
  const device = $(forPrediction() ? "predictDevice" : forInference() ? "inferenceDevice" : "device");
  if (device.value !== next) {
    device.value = next;
    if (!forPrediction() && !forInference()) {
      refreshModels();
      return;
    }
    if (forPrediction() || forInference()) device.dispatchEvent(new Event("change", {bubbles:true}));
  }
  refreshLibrary();
}

function modelLimit(id, state, shape = libraryShape()) {
  if (forInference()) return {};
  return sizeLimit(id, state, browseDevice(), shape);
}

function toggleLibraryModel(id, add) {
  if (busy || libraryBusy() || destinationLocked() || !libraryState) return;
  if (add && (libraryStatus(id, libraryState)[0] !== "ready" || modelLimit(id, libraryState).blocked)) return;
  if (add) modelList.setChecked(libraryOrigin, id, true);
  else modelList.remove(id);
  refreshModelChoices();
  renderModelCards();
  renderSetupStatus();
}

function selectButton(id, limit) {
  const selected = modelList.has(id);
  const label = tr("加入清单", "Add to list");
  const text = selected ? tr("已加入", "Added") : limit.blocked ? (
    limit.schema ? tr("预测列不匹配","Check inputs") : tr("超出上限", "Over limit"))
    : label;
  const button = action(text, () => {
    const container = button.closest("#modelImport") ? "card-" : "model-";
    toggleLibraryModel(id, !selected);
    $(container + id)?.querySelector(".selection-toggle")?.focus({preventScroll:true});
  }, "small-button selection-toggle");
  button.setAttribute("aria-pressed", String(selected));
  button.setAttribute("aria-label", [selected ? tr("从共享清单移除","Remove from shared list") : text, modelOptionName(id),limit.reason].filter(Boolean).join(" · "));
  button.title = selected ? tr("从三个页面移除，保留本机文件", "Remove from all three pages, keeping local files") : limit.reason || label;
  button.disabled = !libraryState || libraryBusy() || destinationLocked() || (!selected && !!limit.blocked);
  return whenIdle(button);
}

function addSelectionActions(box, id, limit = modelLimit(id, libraryState)) {
  box.append(selectButton(id, limit));
  if (limit.reason) box.append(el("small", limit.reason, "limit-reason"));
}

function renderModelSelection() {
  const box = $("modelSelection");
  const ids = modelList.ids();
  $("selectedCount").textContent = tr("共享清单 · " + ids.length, "Shared list · " + ids.length);
  const back = forInference() ? tr("返回统计推断", "Back to inference") : forPrediction()
    ? tr("返回独立预测", "Back to prediction") : tr("返回模型评估", "Back to evaluation");
  $("applyModels").textContent = back + "  →";
  if (destinationLocked()) {
    box.textContent = tr("正在复用评估方案，请先在独立预测切换为手动选择。",
      "Switch to manual selection in Prediction to edit a saved plan.");
    return;
  }
  box.replaceChildren(...ids.map(id => {
    const name = modelOptionName(id);
    const button = action("", () => {
      toggleLibraryModel(id, false);
      $("applyModels").focus({preventScroll:true});
    }, "pick-remove");
    button.append(el("span", name), el("span", "×"));
    button.title = tr("从共享清单移除 ", "Remove from shared list · ") + name;
    button.setAttribute("aria-label",button.title);
    button.disabled = libraryBusy();
    return whenIdle(button);
  }));
  if (!ids.length) box.textContent = tr("从列表选择要使用的模型。", "Choose a model from the list.");
}

function addSetupShortcut(row, id, job) {
  if (job.origin !== libraryOrigin || !(job.tasks || [job.task]).includes(browseTask()) || busy || libraryBusy() ||
      destinationLocked() || !libraryState || setupReason(id, browseTask(), libraryState) ||
      (forInference() && !cuqSupports(id))) return;
  const limit = modelLimit(id, libraryState);
  if (limit.blocked) return;
  const destination = forPrediction() ? "predict" : "workbench";
  if (selectedSection !== "models" && selectedSection !== destination) return;
  if (selectedSection === "workbench" && forInference() !== ($("evaluation").value === "inference")) return;
  if (modelList.has(id)) row.append(el("strong",tr("已加入","Added")));
  else {
    const button = selectButton(id, limit);
    button.onclick = () => {
      toggleLibraryModel(id, true);
      if (selectedSection === "predict") predictionPage.refreshModels(true);
    };
    row.append(button);
  }
}
