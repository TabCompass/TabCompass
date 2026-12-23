"use strict";

// Only installers share a queue. Evaluations and predictions own the foreground lock.
const modelSetups = new Map();
let setupQueue = Promise.resolve();
let setupRevision = 0, appliedSetup = 0, syncingSetup = false;

function pendingSetup(id) {
  const phase = modelSetups.get(id)?.phase;
  return phase === "running" || phase === "queued";
}
function setupLabel(id) {
  const job = modelSetups.get(id);
  if (job?.importing) return tr("正在导入", "Importing");
  return job?.phase === "queued" ? tr("排队中", "Queued") : tr("准备中", "Preparing");
}
function setupButton(id, label, start) {
  const pending = pendingSetup(id);
  const button = action(pending ? setupLabel(id) : label, start, "small-button");
  button.disabled = pending;
  return whenIdle(button);
}
function setupUpdate(job, event) {
  if (job.phase !== "running") return;
  const now = performance.now(), before = job.step;
  // Buffered events can arrive in the same browser tick. Compute throughput
  // from the worker's elapsed time, but track a silent connection locally.
  const sampled = Number.isFinite(event.setup_time) ? event.setup_time * 1000 : now;
  const sameFile = before && before.phase === event.phase && before.task === event.task &&
    before.artifact === event.artifact && before.attempt === event.attempt &&
    Number.isFinite(event.received) && event.received >= before.received;
  if (!sameFile) {
    job.rate = 0;
    job.sample = [sampled, event.received || 0];
  } else if (sampled - job.sample[0] >= 750 && event.received > job.sample[1]) {
    const rate = (event.received - job.sample[1]) * 1000 / (sampled - job.sample[0]);
    job.rate = job.rate ? .35 * rate + .65 * job.rate : rate;
    job.sample = [sampled, event.received];
  }
  if (!before || before.phase !== event.phase || before.task !== event.task ||
      before.artifact !== event.artifact || before.attempt !== event.attempt) {
    job.stageStarted = now;
    job.stageKey = (job.stageKey || 0) + 1;
  }
  if (!sameFile || event.received !== before.received) job.changedAt = now;
  job.step = event;
  paintSetup(job);
}

function paintSetup(job) {
  if (!job.ui) return;
  const {stage, file, amount, hint, box} = job.ui, e = job.step || {};
  const phase = e.phase || (e.type === "prepared" ? "completed" : job.importing ? "importing" : "checking");
  const stages = {
    checking: tr("检查本机环境和已有文件", "Checking environment and local files"),
    environment: tr("准备运行环境", "Preparing the environment"),
    dependencies: tr("检查并准备依赖", "Resolving dependencies"),
    package: tr("下载依赖包", "Downloading dependency"),
    weights: tr("下载模型文件", "Downloading model file"),
    assets: tr("准备模型文件", "Preparing model files"),
    installing: tr("安装依赖", "Installing dependencies"),
    importing: tr("导入本地文件", "Importing local files"),
    verifying: tr("验证文件和模型", "Verifying files and model"),
    retry: tr("重新连接", "Reconnecting"),
    completed: tr("汇总准备结果", "Finalizing setup")
  };
  const step = e.total > 1 ? Math.min(e.total,e.completed + (e.type === "prepared" ? 0 : 1)) +
    "/" + e.total + " · " + taskName(e.task) + " · " : "";
  const attempt = e.attempt > 1 ? tr(" · 第 " + e.attempt + " 次尝试", " · Attempt " + e.attempt) : "";
  stage.textContent = step + (stages[phase] || setupLabel(job.id)) + attempt;
  // A new transfer or phase has its own meter. Never carry a finished file's
  // percentage over to the next package or the other task.
  if (job.ui.key !== job.stageKey) {
    job.ui.key = job.stageKey;
    const fresh = el("progress");
    job.ui.bar.replaceWith(fresh);
    job.ui.bar = fresh;
  }
  const bar = job.ui.bar;
  bar.setAttribute("aria-label", job.name + " · " + stage.textContent);
  box.dataset.phase = phase;
  const creating = phase === "environment" && Number.isInteger(e.env_step);
  const milestones = [
    tr("创建环境目录", "Creating environment folders"),
    tr("配置 Python 解释器", "Setting up Python"),
    tr("安装 pip", "Setting up pip"),
    tr("完成环境配置", "Finishing environment setup"),
    tr("环境已创建", "Environment created")
  ];
  file.textContent = creating ? milestones[e.env_step] : e.artifact || "";
  file.title = file.textContent;
  file.hidden = !file.textContent;
  const bytes = Number.isFinite(e.received), known = bytes && e.expected > 0;
  const idle = (performance.now() - job.changedAt) / 1000;
  const pieces = [];
  if (creating && e.env_step > 0) {
    bar.max = 4;
    bar.value = e.env_step;
    pieces.push(tr("已完成 " + e.env_step + "/4 步", e.env_step + "/4 steps complete"));
  } else if (known) {
    bar.max = e.expected;
    bar.value = Math.min(e.received,e.expected);
    pieces.push(Math.floor(bar.value * 100 / bar.max) + "%", storageBytes(e.received) + " / " + storageBytes(e.expected));
  } else {
    bar.removeAttribute("value");
    if (bytes && e.received > 0) pieces.push(storageBytes(e.received));
  }
  if (bytes && job.rate && idle < 8 && (!known || e.received < e.expected)) {
    pieces.push(storageBytes(job.rate) + "/s");
    if (known && job.rate > 0) {
      const left = Math.ceil((e.expected - e.received) / job.rate);
      if (left > 0 && left < 86400) pieces.push(tr("本文件约剩\u00a0", "File ETA\u00a0") + runClock.duration(left, false));
    }
  }
  if (!known) {
    const elapsed = runClock.duration((performance.now() - job.stageStarted) / 1000, false);
    pieces.push(tr("本阶段 ", "Step time ") + elapsed);
  }
  amount.textContent = pieces.join(" · ");
  const background = ["environment", "checking", "installing", "dependencies", "verifying", "assets"].includes(phase);
  hint.hidden = !background;
  hint.textContent = background ? tr("首次安装可能需要几分钟。可以继续浏览资源库，请保持此页面打开。",
    "First-time setup can take several minutes. You can browse the library while this page stays open.") : "";
}

function setupMeter(row, job) {
  const box = el("div", undefined, "setup-meter");
  const stage = el("strong"), file = el("small"), amount = el("b"), bar = el("progress"), hint = el("small");
  amount.setAttribute("aria-live", "off");
  file.className = "setup-file";
  hint.className = "setup-note";
  box.append(stage, file, amount, bar, hint);
  row.append(box);
  job.ui = {stage, file, amount, bar, hint, box, key:job.stageKey};
  paintSetup(job);
}

function renderSetupStatus() {
  const panel = $("modelSetupStatus");
  panel.hidden = !modelSetups.size;
  panel.replaceChildren();
  for (const [id, job] of modelSetups) {
    const row = el("div", undefined, "setup-" + job.phase);
    const preparedFor = job.tasks?.length > 1 ? tr("分类和回归","Classification + regression") : taskName(job.task);
    const prefix = job.name + (job.importing ? "" : " · " + preparedFor + " · " +
      (job.device === "auto" ? tr("自动", "Auto") : job.device.toUpperCase())) + "　";
    if (pendingSetup(id)) {
      row.append(el("span", job.phase === "running" ? prefix.trim() : prefix + setupLabel(id)));
      if (job.phase === "queued") {
        const cancel = action(tr("取消排队", "Cancel"), () => {
          job.cancelled = true;
          modelSetups.delete(id);
          renderSetupStatus();
          renderModelCards();
        }, "link");
        row.append(cancel);
      }
      if (job.phase === "running") setupMeter(row, job);
    } else {
      if (job.phase === "failed") {
        const details = el("details");
        const reason = String(job.error || "")
          .replaceAll("Dependency download timed out. Check package access or select CPU and retry.",
            tr("依赖包下载超时。请检查软件包下载连接，或切换到 CPU 后重试。无需重新下载已有权重。",
               "Dependency download timed out. Check package access or select CPU and retry. Keep your existing weights."))
          .replaceAll("Model file download timed out. Retry or import the official files.",
            tr("模型文件下载超时。请重试或从发布方获取文件后导入。", "Model file download timed out. Retry or import the official files."));
        details.append(el("summary", prefix + tr("准备失败，查看原因", "Setup failed. Show details")),
                       el("pre", diagnostic(reason)));
        if (id in cpuSetupPages) {
          details.open = true;
          const links = el("div", undefined, "actions");
          appendLink(links, tr("官方安装指南 ↗", "Installation guide ↗"), cpuSetupPages[id]);
          if (id === "xgboost" && /libomp/i.test(job.error))
            appendLink(links, "Homebrew · libomp ↗", "https://formulae.brew.sh/formula/libomp");
          if (/Visual C\+\+/i.test(job.error))
            appendLink(links, "Microsoft Visual C++ ↗", "https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist");
          details.append(links);
        }
        row.append(details);
      } else if (job.importing) {
        const wrongTask = weights[id]?.task && weights[id].task !== browseTask();
        const hint = wrongTask ? importMismatch(id) : id === "custom_tabdpt" && !libraryState?.statuses[id]?.ready
          ? tr("已导入，请继续准备自定义模型环境。", "Imported. Select Prepare custom runtime to continue.")
          : modelLimit(id, libraryState).reason || tr("已导入。", "Imported.");
        row.append(el("span", prefix + hint));
      } else {
        row.append(el("span", prefix + tr("已就绪", "Ready")));
      }
      if (job.phase === "ready") addSetupShortcut(row, id, job);
      const close = action("×", () => { modelSetups.delete(id); renderSetupStatus(); }, "notice-close");
      close.setAttribute("aria-label", tr("关闭通知", "Dismiss notification") + " · " + job.name);
      row.append(close);
    }
    const elapsed = el("small");
    runClock.show(elapsed, job.clock);
    row.insertBefore(elapsed, row.querySelector(".notice-close"));
    panel.append(row);
  }
}

function queueSetup(card, task, device, start, tasks = [task]) {
  const job = {id:card.id, name:card.name, task, tasks, device, phase:"queued", importing:card.importing, origin:libraryOrigin,
    clock:runClock.start(0, true)};
  $("modelRemovalNotice").hidden = true;
  modelSetups.set(card.id, job);
  async function execute() {
    if (job.cancelled) return;
    job.phase = "running";
    job.clock = runClock.start();
    job.stageStarted = job.changedAt = performance.now();
    const repaint = setInterval(() => paintSetup(job), 1000);
    renderSetupStatus();
    renderModelCards();
    try {
      const state = await start(job);
      if (state?.ready_tasks?.length) {
        if (!state.ready) job.partial = state.ready_tasks;
        else job.tasks = state.ready_tasks;
        if (state.ready_tasks.length === 1) job.task = state.ready_tasks[0];
        setupRevision++;
      }
      if (job.importing && weights[card.id]?.task) {
        job.task = weights[card.id].task;
        job.tasks = [job.task];
      }
      if (state?.ready === false) throw Error(state.message || tr("模型尚未就绪。", "Model is not ready."));
      job.phase = "ready";
      job.device = state?.device || device;
      if (!state?.ready_tasks?.length) setupRevision++;
    } catch (e) {
      job.phase = "failed";
      job.error = (job.partial ? job.partial.map(taskName).join(" / ") + tr("已就绪。其余任务失败。\n", " ready. Other tasks failed.\n") : "") + e.message;
    }
    clearInterval(repaint);
    job.ui = null;
    runClock.stop(job.clock);
    renderSetupStatus();
    if (!job.importing) refreshRemovalActions();
    if (job.phase === "failed") renderModelCards();
    syncPreparedModels();
  }
  // Validating a user file does not write to any Python environment.
  if (job.importing) return execute();
  renderSetupStatus();
  renderModelCards();
  setupQueue = setupQueue.then(execute, execute);
  return setupQueue;
}

// Never clear the current choices, alter filters or interrupt a foreground run.
// A response for an old task/device must not overwrite the new selection.
async function syncPreparedModels() {
  if (busy || syncingSetup || appliedSetup === setupRevision) return;
  if (libraryBusy()) {
    setTimeout(syncPreparedModels, 250);
    return;
  }
  const revision = setupRevision, version = modelRequest, libraryVersion = libraryRequest;
  const lookup = (task, device) => api("/models?" + new URLSearchParams({task, device}));
  syncingSetup = true;
  try {
    const main = lookup(tasks(), $("device").value || "auto");
    const library = browseTask() === tasks() && browseDevice() === $("device").value
      ? main : lookup(browseTask(), browseDevice());
    const [state, other] = await Promise.all([main, library]);
    if (busy || version !== modelRequest || libraryVersion !== libraryRequest || libraryBusy()) return;
    available = state;
    libraryState = other;
    appliedSetup = revision;
    renderDevices();
    renderChoices();
    renderModelCards();
    if (selectedSection === "predict") predictionPage.refreshModels(true);
    renderSetupStatus();
  } catch (e) {
    // Retain usable models when a status request fails. A normal refresh retries.
    appliedSetup = revision;
    renderModelCards();
    console.warn("Model availability refresh failed", e);
  } finally {
    syncingSetup = false;
    if (!busy && appliedSetup !== setupRevision) setTimeout(syncPreparedModels, 250);
  }
}

// File extensions do not identify the architecture or its runtime.
let activeImport = "";
function clearImportFile() {
  const input = $("modelFile");
  input.value = "";
  localizeFilePicker(input);
  $("importFeedback").textContent = "";
}
function chooseImport() {
  const input = $("modelFile"), file = input.files[0];
  localizeFilePicker(input);
  $("importFeedback").textContent = "";
  if (file && !file.name.toLowerCase().endsWith(input.accept)) {
    clearImportFile();
    $("importFeedback").textContent = tr("请选择 " + input.accept + " 文件。", "Choose a " + input.accept + " file.");
  }
  renderUploads(libraryState || available);
}

function catalogSetup(box, entry, state) {
  const id = entry.workbench_id;
  const status = state.statuses[id] || {};
  if (status.separate_weights) return;
  if (!entry.tasks.includes(browseTask())) return;
  if (entry.category === "foundation" && !status.access) return;
  if (status.requires_platform) return;
  const opts = el("div", undefined, "prepare-box");
  box.append(opts);
  if (status.ready) {
    opts.append(el("strong", tr("已通过本机离线验证 · ", "Verified offline · ") + status.device.toUpperCase()));
    if (!status.access?.manual) appendReleaseLinks(opts, status.files);
    return;
  }
  if (status.requires_cuda && status.device !== "cuda") {
    opts.append(el("p", tr("需要支持 CUDA 的显卡和运行环境，可在「更多筛选」中查看设备。", "Requires a CUDA-capable GPU and runtime. Check available devices under More filters.")));
    return;
  }
  const card = {id, name: entry.name};
  if (status.weighted) {
    appendWeightPicker(opts, card, status.files || [], false, status.access);
    return;
  }
  opts.append(el("p", tr("安装后使用所选数据的训练集拟合，无需下载权重。", "Installs the estimator and fits it on your training split.")));
  opts.append(setupButton(id, setupAction(), () => prepare(card)));
}

const expandedModels = new Set();

// Keep the catalogue IDs intact. A version switch only changes which row
// and its paired detail row are visible, never the user's model list.
const librarySeries = [
  {name: "TabPFN", variants: {tabpfn_3_5: "v3.5", tabpfn_3_5_fast: "v3.5 Fast",
    tabpfn_3: "v3", tabpfn_2_6: "v2.6", tabpfn_2_5: "v2.5", tabpfn_v2: "v2"}},
  {name: "TabICL", variants: {tabicl: "v2"}},
  {name: "TabDPT", variants: {tabdpt: "v1.3"}},
  {name: "Kumo", variants: {kumo_large: "Large", kumo_medium: "Medium", kumo: "Small"}},
];
const seriesById = new Map(librarySeries.flatMap(series =>
  Object.keys(series.variants).map(id => [id, series])));
const chosenVariant = new Map();
// Publisher links are separate from runnable checkpoints.
const publisherHistory = {
  tabicl: {repo: "jingang/TabICL", releases: {
    "v1.1": "tabicl-classifier-v1.1-20250506.ckpt", "v1": "tabicl-classifier-v1-20250208.ckpt"}},
  tabdpt: {repo: "Layer6/TabDPT", releases: {
    "v1.2": "tabdpt1_2.safetensors", "v1.1": "tabdpt1_1.safetensors"}},
};

function bindLibraryCategories() {
  const select = $("modelCategory");
  const tabs = el("div");
  tabs.id = "categoryChoices";
  tabs.setAttribute("role", "group");
  for (const option of select.options) {
    const button = action("", () => {
      select.value = option.value;
      filterModels();
    }, "category-choice");
    button.dataset.category = option.value;
    tabs.append(button);
  }
  select.closest("label").hidden = true;
  $("modelAccess").before(tabs);
  const all = $("modelAccess").querySelector('[data-access="all"] [data-zh]');
  all.dataset.zh = "全部状态";
  all.dataset.en = "All statuses";
  all.textContent = tr(all.dataset.zh, all.dataset.en);
}

function showSeriesRows(rows) {
  const series = seriesById.get(rows[0].dataset.model);
  const active = rows.find(row => row.dataset.model === chosenVariant.get(series)) || rows[0];
  for (const row of rows) {
    row.hidden = row !== active;
    row.nextElementSibling.hidden = row.hidden || !row.classList.contains("expanded");
    row.querySelector(".variant-choices")?.remove();
  }
  if (!series || rows.length < 2) return;
  const choices = el("div", undefined, "variant-choices");
  choices.setAttribute("role", "group");
  choices.setAttribute("aria-label", series.name + (series.name === "Kumo"
    ? tr(" 规格", " size") : tr(" 版本", " version")));
  for (const row of rows) {
    const id = row.dataset.model;
    const label = series.variants[id];
    const button = action(label, () => {
      chosenVariant.set(series, id);
      if (row === active) return;
      const open = active.classList.contains("expanded");
      if (open) active.querySelector(".model-name").click();
      showSeriesRows(rows);
      if (open && !row.classList.contains("expanded")) row.querySelector(".model-name").click();
      row.querySelector('.variant-choices [aria-pressed="true"]').focus({preventScroll:true});
    }, "variant-choice");
    const status = row.querySelector(".availability").textContent;
    button.title = series.name + " " + label + " · " + status;
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", String(row === active));
    button.dataset.variant = id;
    if (row.dataset.access === "ready") button.classList.add("variant-ready");
    choices.append(button);
  }
  active.cells[0].append(choices);
}

function showModelImport(visible, format) {
  $("modelImport").hidden = !visible;
  $("openModelImport").setAttribute("aria-expanded", String(visible));
  if (format) {
    $("importArchitecture").value = activeImport = format;
    clearImportFile();
  }
  if (visible) renderUploads(libraryState || available);
}

// Search temporarily opens matches. Preserve a user's folds outside search,
// including when a setup job updates the library or the language changes.
const foldedGroups = new Set();
let filteredFolds = new Set(), groupFilter = "";

function syncModelGroups() {
  const closed = groupFilter ? filteredFolds : foldedGroups;
  const visible = [];
  for (const key of Object.keys(categories)) {
    const toggle = $(key + "Title"), list = $(key + "List");
    if (!toggle.closest(".model-group").hidden) visible.push(key);
    list.hidden = closed.has(key);
    toggle.setAttribute("aria-expanded", String(!list.hidden));
    toggle.querySelector(".group-action").textContent = list.hidden ? tr("展开", "Expand") : tr("收起", "Collapse");
  }
  const all = $("toggleModelGroups"), collapse = visible.some(key => !closed.has(key));
  all.hidden = visible.length < 2;
  all.textContent = collapse ? tr("全部收起","Collapse all") : tr("全部展开","Expand all");
  all.onclick = () => {
    for (const key of visible) collapse ? closed.add(key) : closed.delete(key);
    syncModelGroups();
  };
}

function bindModelLibrary() {
  bindLibraryCategories();
  for (const key of Object.keys(categories)) {
    $(key + "Title").onclick = () => {
      const closed = groupFilter ? filteredFolds : foldedGroups;
      if (!closed.delete(key)) closed.add(key);
      syncModelGroups();
    };
  }
  bindStorage();
  bindModelPicker();
  // A running 1.0 server may still have the previous template in memory.
  if (!$("importArchitecture")) {
    $("openModelImport").onclick = () => message("请重启 TabBench 以使用新版模型导入。", "Restart TabBench to use the updated importer.");
    return;
  }
  $("openModelImport").onclick = () => {
    showModelImport($("modelImport").hidden);
    if (!$("modelImport").hidden) $("importArchitecture").focus({preventScroll: true});
  };
  $("importArchitecture").onchange = () => {
    activeImport = $("importArchitecture").value;
    clearImportFile();
    renderUploads(libraryState || available);
  };
  $("modelFile").onchange = chooseImport;
  $("importFormatGuide").onclick = () => {
    showSection("guide");
    const guide = $("onnxGuide");
    guide.open = true;
    guide.querySelector(".guide-code").open = true;
    guide.querySelector("summary").focus({preventScroll: true});
    guide.scrollIntoView({block: "start"});
  };
  $("closeModelImport").onclick = () => {
    showModelImport(false);
    $("openModelImport").focus();
  };
}

function libraryStatus(id, state) {
  const status = state.statuses[id] || {};
  if (forInference() && !cuqSupports(id)) return ["other", tr("暂不支持 UQ", "UQ unavailable")];
  if (!forInference() && id === "kernel") return ["other", tr("仅支持 UQ", "UQ only")];
  if (id === "logistic_ridge" && browseTask() === "classification") return ["other", tr("仅回归", "Regression only")];
  // The initial render can precede the server policy. Never offer setup in that gap.
  if (catalogAdapters.get(id)?.category === "foundation" && !status.access)
    return ["checking", tr("正在检查", "Checking")];
  const reason = setupReason(id, browseTask(), state);
  if (!reason) return ["ready", tr("本机可用", "Ready locally")];
  if (pendingSetup(id) && modelSetups.get(id).task === browseTask()) return ["preparing", setupLabel(id)];
  if (status.supported === false || (weights[id]?.task && weights[id].task !== browseTask()) ||
      (catalogAdapters.has(id) && !catalogAdapters.get(id).tasks.includes(browseTask())))
    return ["other", tr("任务不匹配", "Other task")];
  if (status.requires_platform) return ["other", tr("平台不兼容", "Incompatible platform")];
  if (status.requires_cuda && status.device !== "cuda") return ["gpu", tr("需要 GPU", "GPU required")];
  if (id.startsWith("custom_") && !weights[id]) return ["import", tr("待导入", "Import needed")];
  if (status.access?.manual) return ["access", id === "sap_rpt_1_oss"
    ? tr("需授权", "Access required") : tr("本机导入", "Local import")];
  if ((status.weighted || status.weights_ready === false) && !status.weights_ready) return ["download", tr("需下载", "Download needed")];
  return ["install", tr("需安装", "Install needed")];
}

function destinationLocked() {
  return forPrediction() && predictionPage.usingRecipe();
}

function libraryBusy() {
  return checkingModels || $("models").getAttribute("aria-busy") === "true";
}

function libraryShape() {
  if (destinationLocked() || forInference()) return null;
  return forPrediction() ? predictionPage.shape(browseTask()) : evaluationShape(browseTask());
}
function appendFoundationInfo(box, card, status) {
  box.append(el("p", card.description));
  if (!status.ready || card.id === "custom_tabdpt") box.append(el("p", card.instructions));
  const links = el("div", undefined, "actions");
  appendLink(links, tr("项目来源 ↗", "Project ↗"), card.source);
  appendLink(links, tr("许可证 · ", "License · ") + card.license, card.license_url);
  const url = card.downloads?.[browseTask()];
  if (url && (card.id === "custom_tabdpt" || !status.files?.length))
    appendLink(links, (card.id === "custom_tabdpt" ? tr("下载兼容示例", "Download compatible example") :
      tr("手动下载", "Manual download")) + " · " + url.split("/").pop() + " ↓", url);
  box.append(links);
  if (publisherHistory[card.id]) {
    const {repo, releases} = publisherHistory[card.id];
    const history = el("div", undefined, "release-links");
    history.append(tr("发布方旧版（未接入 TabBench）", "Earlier releases (external only)"));
    const pages = el("div", undefined, "actions");
    for (const [version, filename] of Object.entries(releases))
      appendLink(pages, version + " ↗", "https://huggingface.co/" + repo + "/blob/main/" + filename);
    history.append(pages);
    box.append(history);
  }
  if (status.requires_platform || status.separate_weights) return;
  if (status.ready) {
    if (card.id !== "custom_tabdpt") appendReleaseLinks(box, status.files);
  } else if (card.id === "custom_tabdpt") {
    box.append(setupButton(card.id, tr("准备自定义模型环境", "Prepare custom runtime"), () => prepare(card)));
  } else {
    appendWeightPicker(box, card, status.files || [], status.weights_ready);
  }
}

function importMismatch(id) {
  const task = taskName(weights[id].task);
  return tr("已导入" + task + "模型。请先返回工作区选择适合" + task + "的目标列。",
    "Imported a " + task.toLowerCase() + " model. Choose a matching target and task in your workspace first.");
}

function renderUploads(state) {
  if (!$("importArchitecture")) return;
  const input = $("modelFile"), id = activeImport, arch = fineTunes[id], task = browseTask();
  const base = arch?.base || id, status = state.statuses[base] || {};
  const pending = pendingSetup(id) || pendingSetup(base);
  const runtime = $("importRuntime"), help = $("importHelp");
  $("ownGroup").label = tr("自研模型", "Your own architecture");
  $("tunedGroup").label = tr("微调的基础模型", "Fine-tuned foundation models");
  $("importContext").textContent = id ? taskName(task) + " · " +
    (id === "custom_mlp" || id === "custom_fm" ? "CPU" : (status.device || browseDevice()).toUpperCase()) : "";
  $("importChoices").replaceChildren();
  runtime.replaceChildren();
  $("importFileArea").hidden = !id;
  setIdleAvailability($("importArchitecture"), !!pending);
  if (!id) {
    help.textContent = tr("微调模型请选择训练时使用的基础模型和版本。自研架构请选择 ONNX，文件扩展名无法确定模型结构。",
      "For fine-tunes, choose the exact base model and version used for training. For a new architecture, choose ONNX. A file extension cannot identify the architecture.");
    return;
  }
  const portable = id === "custom_mlp", onnx = id === "custom_fm";
  input.accept = portable ? ".npz" : onnx ? ".onnx" : ".safetensors";
  help.textContent = portable ? tr("请选择通过 export_custom_mlp 导出的 .npz 文件，最大 32 MiB。使用内置数值计算环境。",
    "Choose a .npz file exported with export_custom_mlp, up to 32 MiB. Uses the built-in numerical runtime.") :
    onnx ? tr("单个 .onnx 文件，最大 512 MiB。需包含推理图、权重、预处理及任务标记。请按下方示例设置输入输出名称。",
      "One .onnx file up to 512 MiB with the graph, weights, preprocessing and task metadata. Follow the input and output names in the example.") :
    arch ? tr("请选择与此版本及当前任务匹配的完整 .safetensors 权重，最大 1,536 MiB。沿用已验证的原版配置。切换任务请返回评估或预测页。",
      "Choose full .safetensors weights for this version and task, up to 1,536 MiB. The verified base configuration is reused. Change tasks in Evaluation or Prediction.") :
    tr("请选择完整的 float32 .safetensors 权重，最大 270 MB。此版本的网络配置已内置。",
       "Choose full float32 .safetensors weights, up to 270 MB. This version’s architecture is built in.");
  const box = el("div", undefined, "import-pane");
  box.id = "card-" + id;
  $("importChoices").append(box);
  const supported = !arch || arch.tasks.includes(task);
  const ready = supported && (portable || status.ready);
  setIdleAvailability(input, !!pending || !supported || !!status.requires_platform);
  if (pending) {
    runtime.append(el("strong", setupLabel(pendingSetup(id) ? id : base)));
    return;
  }
  if (!portable && !state.statuses[base]) {
    setIdleAvailability(input, true);
    runtime.append(el("span", tr("正在检查运行环境…", "Checking runtime…")));
    return;
  }
  if (!supported) {
    runtime.append(el("strong", tr("此模型仅支持分类。请在评估或预测页选择分类任务。", "Classification only. Select classification in Evaluation or Prediction.")));
    return;
  }
  if (status.requires_cuda && status.device !== "cuda") {
    setIdleAvailability(input, true);
    runtime.append(el("strong", tr("该模型需要 CUDA 设备。", "This model requires CUDA.")));
    return;
  }
  if (ready) {
    runtime.append(el("strong", arch ? tr("原版模型和依赖已就绪", "Base model and dependencies ready") :
      tr("运行环境已就绪", "Runtime ready"), "import-ok"));
  } else if (status.requires_platform) {
    runtime.append(el("strong", tr("运行环境要求 · ", "Requires · ") + status.requires_platform));
  } else if (arch) {
    runtime.append(el("span", status.backend_ready ? tr("已检测到依赖，仍需验证原版文件。", "Dependencies found. Verify the base files.") :
      tr("需准备原版模型和运行环境。", "Set up the base model and runtime first.")));
    runtime.append(setupButton(base, tr("检查并准备原版模型", "Check and set up base model"),
      () => showModelPlan({id:base, name:arch.name}, browseDevice(), task, true)));
    if (status.access?.manual) runtime.append(el("small", tr("请按发布方要求自行取得原版权重。此处仅导入你有权使用的微调权重。",
      "Obtain the original files from the publisher under their terms. Import only fine-tunes you are authorized to use.")));
  } else if (onnx) {
    appendCpuRequirements(runtime, id, state);
  } else {
    runtime.append(setupButton(id, tr("准备运行环境", "Prepare runtime"),
      () => prepare({id, name:"TabDPT 1.3"})));
  }
  const file = input.files[0], checkpoint = weights[id], job = modelSetups.get(id);
  if (id === "custom_tabdpt" && !file && !status.requires_platform && !checkpoint) {
    const local = state.statuses.tabdpt?.weights_ready;
    const example = setupButton(id, local ? tr("试用官方示例", "Try the official example") :
      tr("下载官方示例（252 MB）", "Download official example (252 MB)"), () => {
        if ((!local || !status.ready) && !window.confirm(tr("将下载所需的官方示例权重或依赖。是否继续？",
          "Download the required example weights or dependencies and continue?"))) return;
        useExample();
      });
    example.id = "tabdptExample";
    box.append(example);
  }
  if (job?.phase === "failed" && job.importing) box.append(el("small", job.error));
  if (file && ready) {
    const label = checkpoint ? tr("验证并替换当前权重", "Validate and replace current weights") :
      tr("验证并导入", "Validate and import");
    box.append(whenIdle(action(label, () => importWeights(file, id), "small-button")));
  }
  if (!checkpoint) return;
  const info = [checkpoint.name, checkpoint.task && taskName(checkpoint.task),
    storageBytes(checkpoint.size), "SHA-256 " + checkpoint.sha256.slice(0, 12)];
  box.append(el("strong", tr("当前模型 · ", "Current model · ") + info.filter(Boolean).join(" · ")));
  if (checkpoint.features?.length) box.append(el("small", checkpoint.features.join(", ")));
  const [kind, label] = libraryStatus(id, state);
  if (kind === "ready") addSelectionActions(box, id);
  else box.append(el("strong", checkpoint.task && checkpoint.task !== task ? importMismatch(id) : label));
}

function modelDetails(m, state) {
  const {id, card, entry, baseline, tasks: supported} = m;
  const status = state.statuses[id] || {};
  const box = el("div", undefined, "model-info");
  const capabilities = supported.map(task => task === "classification" ? tr("分类概率", "Class probabilities") :
    quantileModels.has(id) ? tr("回归点预测和分位数", "Regression points and quantiles") : tr("回归点预测", "Regression points"));
  if (status.ready && status.device) capabilities.push(status.device.toUpperCase());
  box.append(el("strong", capabilities.join(" · "), "model-note"));
  appendModelRequirements(box, id, state);
  if (status.access?.mode && status.access.mode !== "software") appendPolicy(box, status.access);
  if (id.startsWith("custom_")) {
    box.append(el("p", weights[id].name), action(tr("查看或替换权重", "View or replace weights"), () => {
      showModelImport(true, id);
      $("importArchitecture").focus();
    }));
  } else if (id === "kernel") {
    box.append(el("p", m.hint));
  } else if (card) {
    appendFoundationInfo(box, card, status);
  } else {
    if (id !== "logistic_ridge") box.append(el("p", baseline ? tr(...baseline.info) : local(entry, "description")));
    const links = el("div", undefined, "actions");
    if (entry) {
      const manual = status.access?.manual;
      if (manual && !status.separate_weights && !status.ready && status.files?.length) {
        if (status.publisher_page) {
          appendLink(links, tr("前往发布方获取文件 ↗", "Get files from publisher ↗"), status.publisher_page);
        }
        box.append(el("strong", tr("所需文件 · ", "Required files · ") + taskName(browseTask())));
        for (const file of status.files) {
          const size = file.size ? " · " + storageBytes(file.size) : "";
          box.append(el("small", file.name + size, "required-file"));
          if (file.sha256) box.append(el("small", "SHA-256 " + file.sha256, "required-file"));
        }
        box.append(el("p", status.shared_release
          ? tr("两个任务共用同一份文件，导入一次即可分别验证分类和回归。", "Import once to verify both classification and regression with the shared files.")
          : tr("请仅选择当前任务所需的文件。", "Select the files for the current task only.")));
      }
      if (!manual || !status.publisher_page) appendLink(links, tr("项目来源 ↗", "Project ↗"), entry.source);
      const terms = status.task_terms || entry.terms;
      const codeOnly = id === "tabflex";
      if (terms && terms !== entry.source) appendLink(links, codeOnly ? tr("代码许可 ↗","Code license ↗") : tr("使用条款 ↗", "Terms ↗"), terms);
    }
    if (links.childElementCount) box.append(links);
    if (id in cpuSetupPages) {
      appendCpuRequirements(box, id, state);
      if (!status.ready && !status.requires_platform)
        box.append(setupButton(id, setupAction(), () => prepare({id, name:m.name}, "cpu")));
    }
    if (entry?.adapter === "optional") catalogSetup(box, entry, state);
    if (id === "mlp" || id === "tabm") {
      if (id === "mlp") box.append(el("p", tr("该模型从头拟合，只需 PyTorch 运行环境。",
        "This model fits from scratch using PyTorch.")));
      if (!status.ready && !status.requires_platform) box.append(setupButton(id, setupAction(),
        () => prepare({id, name: m.name})));
    }
  }
  if (status.access && !id.startsWith("custom_") && supported.includes(browseTask()))
    appendNetworkCheck(box,id,browseDevice(),browseTask());
  if (status.separate_weights && !status.requires_platform)
    box.append(setupButton(id, setupAction(),
      () => prepare(card || {id,name:m.name})));
  else if (status.shared_release && status.access?.manual && !status.ready && !status.requires_platform)
    box.append(setupButton(id, tr("检查本地缓存", "Check local cache"), () => prepare(card || {id,name:m.name})));
  else if (!status.access?.manual && status.ready && status.other_ready === false && !pendingSetup(id))
    box.append(whenIdle(action(tr("补齐分类和回归", "Set up both tasks"), () => prepare(card || {id,name:m.name}), "small-button complete-tasks")));
  if (status.ready && !id.startsWith("custom_") && (card || entry?.adapter === "optional" ||
      id in cpuSetupPages || ["mlp","tabm"].includes(id))) {
    box.append(action(tr("管理本机文件", "Manage local files"), () => showStorage(id), "link manage-files"));
  }
  if (!supported.includes(browseTask()))
    box.append(el("p", tr("只适用于", "Only available for ") + supported.map(taskName).join(" / ") +
      tr("。请在工作区确认数据和任务。", ". Check the data and task in your workspace.")));
  return box;
}

function modelRows(m, state, shape) {
  const {id, name, hint, entry} = m;
  const [kind, status] = libraryStatus(id, state);
  const limit = modelLimit(id, state, shape);
  const row = el("tr", undefined, "model-row");
  row.id = "model-" + id;
  row.dataset.model = id;
  row.dataset.access = (limit.blocked || ["other", "gpu"].includes(kind)) ? "other" :
    kind === "ready" ? "ready" : "setup";
  row.dataset.tasks = m.tasks.join(" ");
  const series = seriesById.get(id);
  const alias = series ? series.name + " " + series.variants[id] : "";
  row.dataset.alias = alias.toLowerCase();
  row.dataset.search = [id, name, hint, entry?.id, entry?.name, entry?.description,
    entry?.description_en, alias, ...(modelHints[id] || []), weights[id]?.name].join(" ").toLowerCase();
  const detail = el("tr", undefined, "model-detail");
  detail.id = "detail-" + id;
  const cell = detail.insertCell();
  cell.colSpan = 4;
  const nameCell = row.insertCell();
  const nameButton = action("", () => setOpen(detail.hidden), "model-name");
  nameButton.setAttribute("aria-controls", detail.id);
  nameButton.append(el("span", name), el("small", hint));
  if (publisherHistory[id]) {
    const versions = Object.keys(publisherHistory[id].releases).join(" / ");
    nameButton.append(el("small", tr("旧版链接 · ", "Earlier releases · ") + versions, "history-hint"));
  }
  nameCell.append(nameButton);
  const taskCell = row.insertCell();
  const split = state.statuses[id]?.separate_weights;
  for (const task of m.tasks) {
    const ready = split && (task === browseTask() ? state.statuses[id].ready : state.statuses[id].other_ready);
    const tag = el("span", taskName(task) + (ready ? " ✓" : ""), "task-tag" + (ready ? " task-ready" : ""));
    if (split) tag.title = ready ? tr("已验证","Verified") : tr("待配置","Not set up");
    taskCell.append(tag);
  }
  if (cuqSupports(id)) {
    const tag = el("span", "UQ", "task-tag uq-tag");
    tag.title = $("intervalMethod") ? tr("支持 TabCUQ 和 Split Conformal", "Supports TabCUQ and Split Conformal") : "TabCUQ";
    taskCell.append(tag);
  }
  const unavailable = limit.blocked && kind === "ready";
  const badge = el("span", unavailable ? (
    limit.schema ? tr("列不匹配","Input mismatch") : tr("超出上限","Over limit")) : status,
    "availability " + (unavailable ? "other" : kind));
  row.insertCell().append(badge);
  const buttons = row.insertCell();
  if (forInference() && !cuqSupports(id)) {
    buttons.append(el("small", m.tasks.includes("regression")
      ? tr("不支持区间估计", "Intervals unavailable")
      : tr("仅支持分类", "Classification only"), "limit-reason"));
  } else if (!forInference() && id === "kernel") {
    buttons.append(el("small", tr("请在统计推断中选择", "Select in Inference"), "limit-reason"));
  } else if (kind === "ready") addSelectionActions(buttons, id, limit);
  else {
    if (!split && !fineTunes[id] && ["download", "install", "access"].includes(kind) && !limit.blocked) {
      const quick = setupButton(id, setupAction(), () => {
        // Manual releases must stay in the local file picker, never auto-download.
        if (kind === "access" || chosenWeights.has(id + "-" + browseTask())) return setOpen(true);
        prepare(m.card || {id,name}, id in cpuSetupPages ? "cpu" : browseDevice());
      });
      quick.classList.add("model-quick-setup");
      quick.setAttribute("aria-label", quick.textContent + " · " + name);
      buttons.append(quick);
    }
    const more = action(split || kind === "access" ? tr("详情","Details") :
      kind === "download" && !limit.blocked && state.statuses[id]?.files?.length ? tr("本地文件", "Local files") : tr("查看说明", "Details"),
      () => setOpen(detail.hidden), "link model-setup");
    more.setAttribute("aria-controls", detail.id);
    more.dataset.label = more.textContent;
    buttons.append(more);
    if (kind !== "other" && limit.reason) buttons.append(el("small", limit.reason, "limit-reason"));
  }
  if (split && !state.statuses[id].requires_platform &&
      (!state.statuses[id].ready || !state.statuses[id].other_ready)) {
    const setup = setupButton(id, setupAction(), () => prepare(m.card || {id,name}));
    setup.classList.add("model-quick-setup");
    setup.setAttribute("aria-label", setup.textContent + " · " + name);
    buttons.prepend(setup);
  }
  function setOpen(open) {
    if (open && !cell.childElementCount) cell.append(modelDetails(m, state));
    if (open) expandedModels.add(id);
    else expandedModels.delete(id);
    detail.hidden = !open;
    row.classList.toggle("expanded", open);
    nameButton.setAttribute("aria-expanded", String(open));
    const more = buttons.querySelector(".model-setup");
    if (more) {
      more.setAttribute("aria-expanded", String(open));
      more.textContent = open ? tr("收起说明", "Hide details") : more.dataset.label;
    }
  }
  attachRemovalAction(row);
  setOpen(expandedModels.has(id));
  return [row, detail];
}

function renderModelCards() {
  const state = libraryState || available;
  const shape = libraryShape();
  const entries = new Map(references.map(entry => [entry.workbench_id, entry]));
  const groups = {foundation: [], neural: [], traditional: []};
  const ids = new Set([...state.cards.map(c => c.id), "custom_fm", ...Object.keys(fineTunes), ...baselines.map(b => b.id), "kernel"]);
  const byName = id => entries.get(id)?.name || id;
  const remaining = [...ids].filter(id => !seriesById.has(id));
  const ordered = [...seriesById.keys(), ...remaining.sort((a, b) =>
    byName(a).localeCompare(byName(b), "en", {numeric:true}))];
  for (const id of ordered) {
    if (!ids.has(id)) continue;
    // Empty upload slots have their own controls and are not models in the catalogue.
    if (id.startsWith("custom_") && !weights[id]) continue;
    const entry = entries.get(id);
    const card = state.cards.find(c => c.id === id);
    const baseline = baselines.find(b => b.id === id);
    const name = id === "tabicl" ? "TabICL v2" : card?.name || modelOptionName(id);
    const supported = (id === "logistic_ridge" || id === "kernel") ? ["regression"] : catalogAdapters.get(id)?.tasks || card?.tasks ||
      (weights[id]?.task ? [weights[id].task] : ["classification", "regression"]);
    const hint = fineTunes[id] ? weights[id].name : id === "linear" ? tr(...baseline.info) : id === "kernel" ? tr("用附近的样本估计平均值，无需下载模型。","Estimate the mean from nearby samples. No download required.") :
      modelHints[id] ? tr(...modelHints[id]) : entry ? local(entry, "description") : "";
    groups[categoryOf(id)].push(...modelRows({id, card, entry, baseline, name, hint, tasks: supported}, state, shape));
  }
  for (const [key, rows] of Object.entries(groups)) $(key + "Cards").replaceChildren(...rows);
  const gpu = state.devices.find(d => ["cuda","mps"].includes(d.id));
  $("cudaSetup").dataset.device = gpu?.id || "";
  $("cudaSetup").textContent = gpu?.id === "mps" ? tr("准备 Apple GPU 环境", "Prepare Apple GPU runtime") :
    tr("准备 CUDA 运行环境", "Prepare CUDA runtime");
  $("cudaSetup").hidden = !!gpu?.available || !gpu?.hardware_detected;
  $("cudaSetup").disabled = busy || pendingSetup("mlp");
  renderModelPlatform(state);
  renderUploads(state);
  $("modelSearch").placeholder = tr("搜索模型或用途", "Search models");
  $("modelSearch").setAttribute("aria-label", tr("搜索模型", "Search models"));
  filterModels();
  renderModelSelection();
}

function filterModels() {
  const query = $("modelSearch").value.trim().toLowerCase();
  // "kumo" is both a family name and the Small checkpoint's ID.
  const family = librarySeries.find(series => series.name.toLowerCase() === query);
  const exact = query && !family && [...$("models").querySelectorAll(".model-row")].find(
    row => row.dataset.model === query || row.dataset.alias === query ||
      row.querySelector(".model-name span")?.textContent.toLowerCase() === query);
  const filter = $("modelCategory").value, task = $("libraryTask").value;
  $("categoryChoices").setAttribute("aria-label", tr("模型类别", "Model category"));
  for (const button of $("categoryChoices").children) {
    const key = button.dataset.category;
    button.textContent = key === "all" ? tr("全部模型", "All models") :
      key === "foundation" ? tr("基础模型", "Foundation models") : tr(...categories[key]);
    button.setAttribute("aria-pressed", String(filter === key));
  }
  const counts = {ready:0, setup:0, all:0};
  let visibleRows = 0;
  for (const category of Object.keys(categories)) {
    const body = $(category + "Cards"), group = body.closest(".model-group");
    const matches = new Map();
    for (const row of body.querySelectorAll(".model-row")) {
      const {tasks, search, access, model} = row.dataset;
      const series = seriesById.get(model);
      const found = family ? series === family : exact ? row === exact : search.includes(query);
      const match = (filter === "all" || filter === category) && found &&
        (task === "all" || tasks.split(" ").includes(task));
      row.dataset.match = String(match);
      if (match) {
        counts.all++;
        if (access !== "other") counts[access]++;
      }
      if (!match || (modelAccess !== "all" && modelAccess !== access)) {
        row.hidden = row.nextElementSibling.hidden = true;
        row.querySelector(".variant-choices")?.remove();
        continue;
      }
      const key = series || model;
      if (!matches.has(key)) matches.set(key, []);
      matches.get(key).push(row);
    }
    for (const rows of matches.values()) showSeriesRows(rows);
    group.querySelector(".group-count").textContent = matches.size;
    group.hidden = !matches.size;
    visibleRows += matches.size;
  }
  const context = query || filter !== "all" || task !== "all" || modelAccess !== "all"
    ? JSON.stringify([query,filter,task,modelAccess]) : "";
  if (groupFilter !== context) filteredFolds.clear();
  groupFilter = context;
  syncModelGroups();
  for (const tab of $("modelAccess").querySelectorAll("button")) {
    tab.setAttribute("aria-pressed", String(tab.dataset.access === modelAccess));
    tab.querySelector(".access-count").textContent = counts[tab.dataset.access];
  }
  const changed = Number(task !== "all") + Number(!!$("libraryDevice").value);
  $("filterNumber").textContent = changed ? " · " + changed : "";
  $("resetModelFilters").hidden = !query && filter === "all" && !changed && modelAccess === "all";
  $("modelCount").textContent = libraryState
    ? visibleRows === counts[modelAccess]
      ? tr("显示 " + visibleRows + " 个模型", visibleRows + (visibleRows === 1 ? " model" : " models"))
      : tr(visibleRows + " 个系列 · " + counts[modelAccess] + " 个可选项",
           visibleRows + (visibleRows === 1 ? " family · " : " families · ") + counts[modelAccess] + " options")
    : $("models").hasAttribute("aria-busy") && !libraryBusy()
      ? tr("无法读取状态，请重试。","Status unavailable. Try again.")
      : tr("正在检查模型状态…", "Checking model availability…");
  $("modelEmpty").hidden = counts[modelAccess] > 0;
  $("emptyModelText").textContent = counts.all > 0
    ? tr("当前状态没有匹配项。选择「全部状态」查看其他模型。","No matches in this view. Select All statuses to see other models.")
    : tr("没有匹配的模型，请检查搜索词和筛选条件。","No matches. Check your search and filters.");
  const destination = forPrediction() ? tr("独立预测","Prediction") : forInference() ? tr("不确定性量化","Uncertainty quantification") : tr("模型评估","Evaluation");
  const device = browseDevice() === "auto" ? tr("自动检测设备","Auto-detect device") : browseDevice().toUpperCase();
  $("modelContext").replaceChildren(el("strong", destination), "  ·  " +
    [forInference() ? tr("统计推断", "Inference") : taskName(browseTask()), device].filter(Boolean).join("  ·  "));
  $("modelContext").append(el("small", tr(
    "模型评估、独立预测和区间估计共用清单，各页分别勾选。移除模型会同步更新清单，保留本机文件。",
    "Evaluation, Prediction and uncertainty quantification share one list. Each page has its own checkboxes. Removing a model from the list keeps its files.")));
  if (forInference()) $("modelContext").append(el("small",
    tr("可选择带 UQ 标记的回归模型。选择「全部状态」查看其他模型的适用范围。",
       "Choose regressors marked UQ. Select All statuses to see compatibility for other models.")));
}

