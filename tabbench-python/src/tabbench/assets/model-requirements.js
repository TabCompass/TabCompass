"use strict";

const cpuSetupPages = {
  xgboost: "https://xgboost.readthedocs.io/en/stable/install.html",
  catboost: "https://catboost.ai/docs/en/installation/python-installation-method-pip-install",
  custom_fm: "https://onnxruntime.ai/docs/install/",
};

function renderModelPlatform(state) {
  const host = state.platform;
  $("modelPlatform").hidden = !host;
  if (!host) return;
  const gpu = state.devices.find(d => d.id === "cuda");
  const system = host.os + (host.system === "Linux" ? "" : " " + host.release);
  $("modelPlatformLabel").textContent = [
    tr("本机环境", "This computer"), system, host.arch + (host.translated ? " (Rosetta)" : ""),
    "Python " + host.python, host.glibc && "glibc " + host.glibc
  ].filter(Boolean).join(" · ");
  const info = $("modelPlatformInfo");
  const installation = tr(
    "选择模型名称查看来源、使用条件和本地文件导入选项。兼容模型共享数值库和 PyTorch，专用依赖独立安装。可在「管理与删除本机模型」中查看和移除。",
    "Select a model name for sources, requirements and local file options. Compatible models share numerical libraries and PyTorch. Model-specific dependencies stay separate. Open Manage local models to review or remove files.");
  const metal = state.devices.find(d => d.id === "mps");
  const hardware = gpu?.available ? tr("CUDA 已就绪", "CUDA ready") + " · " + gpu.detail :
    metal ? (metal.available ? tr("Apple GPU（MPS）已通过检查。","Apple GPU (MPS) check passed.") :
      tr("可在「更多筛选」中准备并检查 Apple GPU 环境。","Set up and check Apple GPU support under More filters.")) +
      tr(" TabICL 分类、TabM 和表格 ResNet 可试用 MPS。TabICL 回归和区间推断自动使用 CPU。TabPFN 还需通过本机分任务验证。XGBoost 使用 CPU。",
        " MPS is available for TabICL classification, TabM and Tabular ResNet. TabICL regression and intervals use CPU. TabPFN also requires a local check for each task. XGBoost uses CPU.") :
    host.system === "Darwin" ? tr("当前 Mac 环境使用 CPU。CUDA 专用模型需要其他设备。",
      "This Mac environment uses CPU. CUDA-only models require another device.") :
    gpu?.hardware_detected ? tr("已检测到 NVIDIA 显卡。可在「更多筛选」中准备 CUDA 环境。",
      "An NVIDIA GPU was detected. Set up CUDA under More filters.") :
      tr("未检测到可用的 NVIDIA 显卡。请使用 CPU 模型。", "No compatible NVIDIA GPU was detected. Choose a CPU model.");
  info.replaceChildren(el("p", installation), el("p", hardware));
  if (host.system === "Darwin") {
    info.append(el("p", tr("安装 XGBoost 时会自动查找并复用 OpenMP。仅在验证失败时才需要查看依赖提示。",
      "XGBoost setup looks for OpenMP automatically. Check the dependency details only if verification fails.")));
  }
  if (host.translated)
    info.append(el("p", tr("当前 Python 通过 Rosetta 运行。可改用原生 arm64 Python 安装 Apple Silicon 版本的依赖。",
      "Python is running under Rosetta. Use native arm64 Python to install Apple Silicon packages.")));
  const links = el("div", undefined, "actions");
  appendLink(links, "XGBoost ↗", cpuSetupPages.xgboost);
  appendLink(links, "CatBoost ↗", cpuSetupPages.catboost);
  appendLink(links, "PyTorch ↗", "https://pytorch.org/get-started/previous-versions/");
  appendLink(links, "ONNX Runtime ↗", cpuSetupPages.custom_fm);
  info.append(links);
}

function appendCpuRequirements(box, id, state) {
  const host = state.platform, status = state.statuses[id] || {};
  const labels = {xgboost:"XGBoost", catboost:"CatBoost", custom_fm:"ONNX Runtime"};
  const links = el("div", undefined, "actions");
  appendLink(links, tr("官方安装指南 ↗", "Installation guide ↗"), cpuSetupPages[id]);
  if (status.ready) {
    box.append(el("p", [labels[id], status.version, tr("CPU 验证通过", "CPU test passed")].filter(Boolean).join(" · "), "model-note"), links);
    return;
  }
  if (!status.requires_platform && status.install_spec) {
    const versions = status.install_spec.split(" ").map(spec => {
      const [pkg, version] = spec.split("==");
      const label = {xgboost:"XGBoost", "xgboost-cpu":"XGBoost", catboost:"CatBoost", onnx:"ONNX", onnxruntime:"ONNX Runtime"}[pkg];
      return label && version ? label + " " + version : spec;
    });
    box.append(el("small", tr("CPU 依赖 · ", "CPU packages · ") + versions.join(" · "), "meta"));
  }
  if (status.diagnostic) box.append(el("p", status.diagnostic, "weight-warning"));
  if (id === "xgboost" && host?.system === "Darwin") {
    if (!status.diagnostic) box.append(el("p", tr(
      "安装时自动查找 OpenMP，并试运行分类和回归。",
      "Setup checks for OpenMP and tests classification and regression automatically.")));
    if (status.diagnostic) appendLink(links, "Homebrew · libomp ↗", "https://formulae.brew.sh/formula/libomp");
  }
  if (host?.system === "Windows" && id !== "catboost")
    appendLink(links, "Microsoft Visual C++ ↗", "https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist");
  box.append(links);
  if (!status.requires_platform && id === "custom_fm") {
    box.append(setupButton(id, tr("安装并验证 ONNX 环境", "Install and test ONNX Runtime"),
      () => prepare({id, name:labels[id]}, "cpu")));
    box.append(el("small", tr("安装完成后请点击「验证并导入」。", "After setup, choose Validate and import.")));
  }
}

// These are the files for this task, not a disk-space or network estimate.
function appendModelRequirements(box, id, state) {
  const status = state.statuses[id];
  if (!status || status.supported === false) return;
  if (status.requires_platform) {
    box.append(el("p", tr("自动安装要求 ", "Automatic setup requires ") + status.requires_platform, "weight-warning"));
    return;
  }
  const parts = [];
  const files = status.files || [];
  if (!status.ready && (status.weighted || status.weights_ready === false) && !status.weights_ready) {
    if (id === "sap_rpt_1_oss") parts.push(tr("需先申请访问权限", "Request access first"));
    if (status.requires_cuda) parts.push(tr("需要 CUDA 显卡", "CUDA GPU required"));
    if (files.length && files.every(f => Number.isSafeInteger(f.size) && f.size > 0)) {
      const bytes = files.reduce((total, f) => total + f.size, 0);
      const size = bytes >= 1024 ** 3 ? (bytes / 1024 ** 3).toFixed(2) + " GiB" :
        bytes >= 1024 ** 2 ? Math.ceil(bytes / 1024 ** 2) + " MiB" : Math.ceil(bytes / 1024) + " KiB";
      const count = files.length;
      parts.push(tr((count === 1 ? "模型文件约 " : count + " 个模型文件共约 ") + size + "，不含额外依赖",
        (count === 1 ? "Model file" : count + " model files") + " ≈ " + size + " excluding dependencies"));
    } else {
      parts.push(tr("文件大小请查看来源页", "Check the source for file sizes"));
    }
  }
  const limits = state.limits?.[id];
  if (limits?.max_rows && !status.requires_platform) {
    const cpu = status.device === "cpu" && limits.max_cpu_rows < limits.max_rows;
    const n = (cpu ? limits.max_cpu_rows : limits.max_rows).toLocaleString("en-US");
    parts.push(tr((cpu ? "CPU " : "") + "训练上限 " + n + " 行",
      "Up to " + n + " training rows" + (cpu ? " on CPU" : "")));
  }
  if (parts.length) box.append(el("small", parts.join(" · "), "meta"));
}
