"use strict";

// The server constructs a fresh plan from registry IDs. This view never sends file paths.
let storageRequest = 0, removingFiles = false;
function bindStorage() {
  $("openModelStorage").onclick = () => showStorage();
  $("closeStorage").onclick = () => $("storageDialog").close();
  $("storageDialog").oncancel = event => { if (removingFiles) event.preventDefault(); };
  $("storageDialog").onclose = () => { storageRequest++; };
}
function storageBytes(value) {
  return value >= 1e9 ? (value / 1e9).toFixed(2) + " GB" :
    value >= 1e6 ? (value / 1e6).toFixed(1) + " MB" :
    value >= 1e3 ? (value / 1e3).toFixed(1) + " KB" : value + " B";
}
function storageLabel(id) {
  if (id.startsWith("old-") && id.includes(":")) id = id.split(":")[1];
  if (/^runtime-(cpu|cuda)-previous$/.test(id))
    return tr("旧版 PyTorch 环境 · ", "Previous PyTorch runtime · ") + id.split("-")[1].toUpperCase();
  if (id === "runtime-cpu" || id === "runtime-cuda")
    return "PyTorch · " + id.slice(8).toUpperCase();
  if (id.startsWith("runtime-")) return tr("运行环境 · ","Runtime · ") + id.slice(8);
  if (id.startsWith("unused-")) return tr("未使用的依赖 · ","Unused packages · ") + id.slice(7);
  return references.find(entry => entry.workbench_id === id)?.name || modelName(id, "regression") || id;
}
function storageCall(operation, id = "", token = "") {
  const body = new FormData();
  body.set("action", operation);
  body.set("id", id);
  if (token) { body.set("token", token); body.set("confirm", "remove"); }
  return api("/models/storage", body);
}
async function showStorage(focusId = "", notice = "") {
  if (removingFiles) return;
  const request = ++storageRequest, box = $("storageBody");
  if (!$("storageDialog").open) $("storageDialog").showModal();
  box.replaceChildren();
  $("storageNotice").textContent = tr("正在统计本机文件…","Checking local files…");
  try {
    const data = await storageCall("list");
    if (request !== storageRequest) return;
    const summary = el("div", undefined, "storage-total");
    summary.append(el("span",tr("模型与依赖占用","Models and dependencies")), el("strong",storageBytes(data.bytes)));
    box.append(summary);
    const directory = el("div", undefined, "storage-location");
    directory.append(el("strong",tr("新模型下载位置","New model downloads")), el("code",data.cache));
    for (const location of data.locations || []) {
      if (!location.previous) continue;
      directory.append(el("small", tr("继续使用原目录", "Also using") + " · " + storageBytes(location.bytes)),
        el("code",location.cache));
    }
    box.append(directory);
    if (data.shared_bytes)
      box.append(el("p",tr("其中共享依赖占 ", "Shared dependencies account for ") + storageBytes(data.shared_bytes)));
    box.append(el("p", tr(
      "下方数值是单独移除该项预计能释放的空间。其他模型仍在使用的依赖会保留。",
      "Each estimate shows what removing that entry would free. Packages needed by other models stay installed.")));
    if (!data.models.length) box.append(el("p", tr("没有可移除的本机模型文件。内置方法和外部环境由各自的安装程序管理。",
      "No removable model files. Built-in methods and external environments are managed separately.")));
    for (const kind of ["model","runtime","unused"]) {
      const rows = data.models.filter(row => row.kind === kind);
      if (!rows.length) continue;
      const heading = kind === "model" ? tr("模型文件","Model files") :
        kind === "runtime" ? tr("运行环境","Runtimes") : tr("未使用的依赖","Unused packages");
      box.append(el("h3",heading));
      for (const row of rows) {
        const item = el("div", undefined, "storage-row");
        const name = storageLabel(row.id);
        const label = el("div");
        label.append(el("strong", name));
        if (row.previous) label.append(el("small", tr("原目录", "Previous location")));
        if (/runtime-(cpu|cuda)$/.test(row.id))
          label.append(el("small", tr("MLP 和旧版模型环境", "MLP and legacy adapters")));
        else if (row.shared.length)
          label.append(el("small",tr("与其他模型共享依赖","Shares dependencies with other models")));
        const elsewhere = data.models.some(other => other.id !== row.id &&
          other.id.split(":").pop() === row.id.split(":").pop());
        const button = action(tr("移除","Remove"), () => previewRemoval(row.id, elsewhere), "link storage-remove");
        button.setAttribute("aria-label",tr("移除 ","Remove ") + name);
        button.dataset.entry = row.id;
        item.append(label, el("span",storageBytes(row.bytes)), button);
        box.append(item);
        if (row.id === focusId) button.focus();
      }
    }
    $("storageNotice").textContent = notice;
  } catch (error) {
    if (request === storageRequest) $("storageNotice").textContent = error.message;
  }
}
async function previewRemoval(id, elsewhere = false) {
  const request = ++storageRequest;
  const box = $("storageBody"), message = $("storageNotice");
  message.textContent = tr("正在检查共享依赖…","Checking shared dependencies…");
  try {
    const plan = await storageCall("preview", id);
    if (request !== storageRequest) return;
    const summary = el("div",undefined,"storage-total");
    summary.append(el("span",tr("预计可释放","Estimated space freed")),el("strong",storageBytes(plan.bytes)));
    box.replaceChildren(summary,el("h3",tr("确认移除 ","Remove ") + storageLabel(id) + tr("？","?")));
    if (/runtime-(cpu|cuda)$/.test(id)) {
      box.append(el("p",tr(
        "MLP 和部分旧版模型可能需要重新安装此环境。模型权重会保留。",
        "MLP and legacy adapters may need to reinstall this runtime. Weights stay on disk.")));
    } else if (plan.kind === "model") {
      box.append(el("p",tr(
        "将移除该模型在下方目录中的分类和回归文件，以及仅供它使用的依赖。再次使用时可能需要重新下载。",
        "Removes this model’s classification and regression files in the directory below and any dependencies used only by it. You may need to download them again.")));
    }
    if (plan.runtimes.length)
      box.append(el("p",tr("以下运行环境将保留。","The following runtimes will be kept. ") +
        plan.runtimes.map(storageLabel).join(tr("、",", "))));
    if (plan.shared.length)
      box.append(el("p",tr("以下模型仍需使用的依赖将保留。","Dependencies will be kept for ") +
        plan.shared.map(storageLabel).join(tr("、",", "))));
    box.append(el("p",tr("上传的原始文件、自定义权重和实验记录会保留。",
      "Your original files, custom weights and experiment history stay on disk.")));
    if (plan.cache) box.append(el("code",plan.cache));
    const paths = el("details");
    paths.append(el("summary",tr("查看移除范围","Review files and directories")));
    for (const path of plan.paths) paths.append(el("code",path));
    const actions = el("div",undefined,"local-model-tools");
    const cancel = action(tr("取消","Cancel"),() => showStorage(id),"small-button");
    const remove = action(tr("确认移除","Confirm removal"),async () => {
      if (busy || removingFiles) return;
      removingFiles = true;
      remove.disabled = cancel.disabled = $("closeStorage").disabled = true;
      message.textContent = tr("正在移除…","Removing…");
      let notice;
      try {
        await storageCall("remove", id, plan.token);
        modelSetups.delete(id.split(":").pop());
        inferenceAvailability = null;
        setupRevision++;
        if (plan.kind === "model" && !elsewhere) modelList.remove(id.split(":").pop());
        refreshModelChoices();
        await syncPreparedModels();
        runEnabled();
        notice = tr("已移除 ","Removed ") + storageLabel(id);
      } catch (err) {
        notice = err.message;
      } finally {
        removingFiles = false;
        $("closeStorage").disabled = false;
      }
      await showStorage("", notice);
    }, "small-button storage-confirm");
    whenIdle(remove);
    remove.id = "confirmStorageRemoval";
    cancel.id = "cancelStorageRemoval";
    actions.append(cancel,remove);
    box.append(paths,actions);
    message.textContent = "";
    cancel.focus();
  } catch (error) {
    if (request === storageRequest) message.textContent = error.message;
  }
}
