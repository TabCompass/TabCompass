# TabCompass 1.0.0 · 命令行安装 / Command-line installation

**TabCompass 原创代码采用 MIT 许可。** 请先阅读本目录的 LICENSE 和 authorizations.md。

**TabCompass code is available under MIT.** Read LICENSE and authorizations.md before use.

**双击启动**　启动器优先使用已有的兼容解释器。可在当前终端设置 `TABBENCH_PYTHON` 和 `TABBENCH_RSCRIPT`（均为可执行文件绝对路径）。缺少解释器时，按提示选择下载专用版本。已安装的系统解释器及个人库保持原样。两个入口共用 TabCompass 管理的虚拟环境，R 启动器另设按平台与 R 版本区分的包库。Linux 系统 R 可能需要编译工具和开发库。

**Double-click setup**　Compatible local interpreters are preferred. To select one, set `TABBENCH_PYTHON` or `TABBENCH_RSCRIPT` in this terminal to its absolute executable path. Both starters share a managed Python venv. R dependencies use a separate library per platform and R major/minor version. System R on Linux may need development libraries and a compiler.

**Linux 和 WSL**　如果共享盘不支持命名管道，R 启动器会为本次 R 会话自动选择可用的临时目录。模型和实验记录仍保存在原位置。若在独立 R 会话中遇到 `cannot create fifo`，请退出该会话，在终端运行 `TMPDIR=/tmp R` 后重试。

**Linux and WSL**　If a shared drive cannot create named pipes, the launcher selects a compatible temporary directory for the R session. Models and experiment history stay in place. If a separate R session reports `cannot create fifo`, close that session and start a new one with `TMPDIR=/tmp R`.

**自动下载 / Optional downloads**　未找到可用解释器时才会询问。离线或禁止自动下载时设置 `TABBENCH_INSTALL_MISSING=0`。仅在已明确同意下载时设置 `TABBENCH_INSTALL_MISSING=1`，便于无人值守启动。此设置仅控制解释器，首次安装其他依赖仍可能需要联网。

The platform shortcuts ask before downloading a missing interpreter. Set `TABBENCH_INSTALL_MISSING=0` to decline, or `1` to opt in for unattended setup. This controls interpreter downloads only. Private Python uses [Astral's standalone CPython](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215). Private R uses a checksum-verified [micromamba](https://github.com/mamba-org/micromamba-releases/releases/tag/2.10.0-0) installer with [conda-forge](https://conda-forge.org/). Windows x64, macOS Intel/Apple Silicon and glibc Linux x64/ARM64 are the target platforms. Windows needs PowerShell and tar for the Python download. Unix systems need curl or wget, tar and SHA-256 utilities. If downloads are unavailable, install locally and set the interpreter paths above. The manual commands below assume you already have Python.

解压后在本文件所在目录打开终端。使用常规 64 位 CPython 3.10–3.13，建议 3.12。首次安装需要联网。两个入口共用 Python 引擎，使用 R 时再安装 R 4.1 或更新版本。基础安装不会自动下载模型权重。第 5 节的可选安装命令会下载所选模型。

Extract the archive and open a terminal in the folder containing this file. Use standard 64-bit CPython 3.10–3.13 with pip and venv (3.12 recommended). Initial dependency installation needs internet access. R 4.1+ is only required for the R interface. The core installation does not download model weights. Optional installation commands in section 5 fetch the models you choose.

## 1. 本地安装或升级 / Local install or update

请先解压到新文件夹。此次 Python 包、R 包和命令已统一改名为 `tabcompass`。首次使用新名称时，启动器会为主程序准备独立环境。兼容的模型、权重和历史实验继续从原路径读取。保留原来的存储环境变量。旧版命令不随本包安装。现有旧版程序不会被自动卸载。

Extract into a new folder. The Python package, R package and command share the name `tabcompass`. On first launch under this name, the starter prepares a separate application environment. Compatible model files and history stay at their original paths. Keep any previously configured storage variables. This package installs no legacy command and does not remove earlier installations.

On macOS, preview XGBoost with tabcompass info xgboost. If libomp is missing, check the architecture and environment of the selected Python. With matching Homebrew, run brew install libomp and retry. For Conda, check OpenMP in the environment that provides this interpreter. A successful model test confirms readiness.

在 macOS 上可用 tabcompass info xgboost 检查 OpenMP。若缺少 libomp，请核对 Python 所在环境与架构。在同架构 Homebrew 环境中可运行 brew install libomp 后重试。若使用 Conda，请检查提供当前 Python 的环境。以模型试运行成功为准。

建议在解压后的 packages 目录运行。先保存临时预测结果，退出旧工作台。系统复用同一存储目录中兼容的 Python 环境。安装命令最后一行显示实际使用的 Python 路径。无需每次新建 .venv。

Run these commands in the extracted packages folder. Export temporary predictions and exit older workbenches first. The last line of setup prints the selected interpreter. Compatible managed environments are reused across folders.

Windows PowerShell

```powershell
py -3.12 -I start_tabcompass.py --setup
```

macOS / Linux

```sh
python3.12 -I start_tabcompass.py --setup
```

## 2. 启动或管理模型 / Start the workbench or manage models

Windows PowerShell

```powershell
function tabcompass { py -3.12 -I start_tabcompass.py @args }
tabcompass version
tabcompass run
```

macOS / Linux

```sh
tabcompass() { python3.12 -I start_tabcompass.py "$@"; }
tabcompass version
tabcompass run
```

以上函数仅在当前终端和当前目录有效。也可以直接用第 1 节的命令，将 `--setup` 换成 `run`、`models` 等。使用启动器运行 `run` 会重启空闲工作台。有任务运行时会拒绝重启。无法核实状态的旧版需先手动退出。

These functions apply to this shell in the packages folder. Alternatively replace `--setup` with `run` or `models` in section 1. The launcher restarts idle sessions and refuses to interrupt active work. Exit older versions that cannot report activity before upgrading.

### 命令行分析 / Command-line analysis

以下示例在当前终端运行，无需打开网页。如果已用 pip 安装并激活相应环境，可直接使用 `tabcompass` 或 `python -m tabcompass`。

These commands run without a browser. After pip installation, use `tabcompass` or `python -m tabcompass` in the activated environment.

```sh
tabcompass help evaluate
tabcompass datasets
tabcompass evaluate iris --models linear tree knn
tabcompass uq uci_9 --method split-conformal --rows 1,3,7
tabcompass uq uci_9 --method tabcuq --context-size 100 --bootstrap 20 --rows 1,3,7
tabcompass history --limit 5
```

`datasets` 只列出本地可用的数据集。`datasets --all` 显示完整目录。需要外部数据时先核对来源和使用条件，然后用 `tabcompass download ID` 下载支持直接获取的数据集。TabCUQ 估计条件均值的置信区间。Split conformal 给出单个观测的预测区间。行号从 1 开始。

`datasets` shows local data. Use `datasets --all` for the full catalog and `tabcompass download ID` for a supported external dataset after checking the source and terms. TabCUQ estimates confidence intervals for the conditional mean. Split conformal gives prediction intervals for individual outcomes. Rows are numbered from 1.

用自己的文件时替换下例中的文件名和列名。evaluate 从一个文件划分训练集和测试集。predict 需要两个独立的文件，输出行号对应测试文件中的数据顺序。排除编号和预测时未知的列。可重复指定 `--ignore`。若使用启动器临时命令，请在 packages 目录下运行，或指定数据文件的绝对路径。

Replace the file and column names with your own. Use evaluate for one file or predict for separate training and test files. Prediction rows follow the test file order. Repeat `--ignore` to exclude IDs and information unavailable at prediction time. When using the launcher function, run from the packages directory and use absolute paths for files elsewhere.

```sh
tabcompass inspect sales.csv
tabcompass evaluate --file sales.csv --target price --task regression --ignore order_id --output results.json
tabcompass predict --train train.csv --test test.csv --target price --task regression --output predictions.json
```

`--json` 将结果打印为 JSON。`--output` 只写入新文件。加 `--predictions` 会包含逐行测试结果，请留意隐私。评估默认随机划分训练集和测试集，训练占比为 75%。时间序列或分组数据请在工作台选择相应划分。单条命令不会自动写入工作台历史记录，`history` 仅查询已有记录。

Use `--json` for JSON on stdout or `--output` to save to a new file. With `--predictions`, JSON contains individual held-out results which may be sensitive. Evaluation uses a random holdout with a 75% training fraction by default. Use the workbench for time-ordered or grouped data. CLI analyses do not automatically save experiments. The `history` command reads existing records.

## 3. 可选 R 版 / Optional R interface

无需更改系统 PATH。非交互安装时，可以在当前终端设置 TABBENCH_RSCRIPT，指向实际的 Rscript 可执行文件。若自动识别失败，双击启动也可以手动选择。已安装 R 4.1 或更高版本时无需重复安装。

For unattended setup, set TABBENCH_RSCRIPT to the absolute path of the Rscript executable in this terminal. The interactive launcher also accepts a manual selection. No change to the system PATH is required.

```powershell
$env:TABBENCH_RSCRIPT = "D:\Apps\R\R-4.3.0\bin\Rscript.exe"
py -3.12 -I start_tabcompass.py --r --setup
```

在模型库中，百分比和预计时间只表示当前文件。依赖解析、安装和校验期间，进度条滚动表示暂时没有可用的字节总数。

In the model library, percentages and time estimates refer to the current file. An animated bar indicates that a total is unavailable during dependency resolution, installation or verification.

安装 R 4.1 以上版本，在第 2 节配置的终端中运行。首次安装可能需要连接 CRAN。

Install R 4.1 or later and run the following in the terminal from section 2. First setup may need CRAN.

```sh
tabcompass --r --setup
tabcompass --r
```

在已有 R 项目中也可用 `install.packages("tabcompass_1.0.0.tar.gz", repos = NULL, type = "source")` 安装，前提是已有 jsonlite、processx、shiny（至少 1.8）。重启 R 后运行 `tabcompass::setup_workbench()`。手动用 pip 或 R 安装到个人环境时，包管理器直接管理该环境，启动器的自动回退仅覆盖托管安装。

For a separate R project with jsonlite, processx and shiny (at least 1.8), install the local archive with `install.packages("tabcompass_1.0.0.tar.gz", repos = NULL, type = "source")`. Restart R, then run `tabcompass::setup_workbench()`. Manual pip or R installs into your own environment follow its package manager. Automatic rollback covers managed installations only.

## 4. 试用 / First checks

- 分类在同一张表比较六项指标。回归选择「点预测」或「分布预测」，各自按对应指标排序。可使用混凝土数据和 K 近邻查看分位数与 CRPS。
- 用「独立预测」上传训练表和待预测表，保持特征列名一致。选择模型后下载结果。
- 在「不确定性量化」中选择回归数据集或上传表格，指定数值目标和模型。TabCUQ 估计条件均值的置信区间，可从 20 次 wild bootstrap 开始。Split Conformal 用独立校准集为单个新观测计算预测区间，每个组合只需拟合一次。
- For classification, compare six metrics in one table. For regression, switch between Point prediction and Distribution prediction. Try KNN on Concrete for quantiles and CRPS. In Prediction, supply a training table and new rows with matching feature names. For uncertainty quantification, choose a regression dataset or upload a file. TabCUQ gives confidence intervals for the conditional mean. Split Conformal uses a separate calibration set for prediction intervals for individual outcomes.

分类 Brier 分数对所有类别的平方误差求和后取样本平均，二分类时是只计算正类误差的两倍。回归 CRPS 用 199 个分位点（0.005 至 0.995）近似积分。点预测模型没有分位数时，对应的分布指标留空。TabPFN 回归模型直接提供预测分位数。请区分单个新观测的预测区间和 TabCUQ 对条件均值的置信区间。

The Brier score averages the sum of squared errors across all classes. In binary classification this is twice the positive-class-only score. Regression CRPS uses a 199-quantile grid from 0.005 to 0.995. Point-only models leave these distribution metrics blank. TabPFN regressors supply native quantiles. A prediction interval concerns an individual outcome. A TabCUQ confidence interval concerns the conditional mean.

## 5. 按需安装模型 / Optional models

基础方法可以直接使用。以下命令是相互独立的示例，只执行需要的行。建议在启动工作台之前安装，或在新终端执行第 2 节对应的第一行后安装。命令默认覆盖所支持的任务，指定 `--task regression` 可仅安装回归及 UQ 所需文件，指定 `--task classification` 可仅安装分类文件。

Built-in methods are ready immediately. Pick only the commands you need. Run them before starting the workbench or in another terminal after repeating the first line in section 2. Installation covers supported tasks by default. Use `--task regression` for regression and UQ or `--task classification` for classification only.

```sh
tabcompass models --ready
tabcompass versions tabpfn
tabcompass info tabicl
tabcompass network tabicl
tabcompass update tabpfn --version 3.5 --dry-run
tabcompass install tabicl
tabcompass info tabpfn
tabcompass install tabdpt
tabcompass install lightgbm --task regression --device cpu
tabcompass install xgboost catboost
```

可先执行 `tabcompass network tabicl` 或 `tabcompass network xgboost`。此命令会联网检查官方来源的响应头，不下载模型。网络受限、账号授权和缺少系统依赖需要分别排查。详情见 [下载与许可](../../tabbench-python/docs/RESOURCE_ACCESS.md) 与 [设备要求](../../tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md)。

Use `tabcompass network tabicl` or `tabcompass network xgboost` to check publisher response headers without downloading a checkpoint. Check access rights and system requirements separately. See [access and licences](../../tabbench-python/docs/RESOURCE_ACCESS.md) and [device requirements](../../tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md).

TabPFN 默认使用 3.5 标准版。可选 2、2.5、2.6、3、3.5、3.5-fast。所有版本均须自行取得授权文件。使用 --dry-run 查看所需文件名、发布页和预计大小，再通过 --weights 导入。TabCompass 将准备依赖并验证预测，首次安装需要联网。

TabPFN defaults to 3.5. All versions require authorized local files. Use --dry-run to see the filenames, publisher pages and estimated sizes. Import with --weights to prepare dependencies and verify predictions. First setup may need internet access.

```sh
tabcompass install tabpfn --task regression --dry-run
tabcompass install tabpfn --version 2.6 --task regression --weights "/path/to/tabpfn-v2.6-regressor-v2.6_default.ckpt"
tabcompass install tabpfn --version 3.5 --weights "/path/to/tabpfn-v3.5-20260909.safetensors"
```

TabPFN 3.5、3.5 Fast 和 TabDPT 的分类与回归共用各自的一个文件。用 `--weights` 指定对应版本的单个官方文件即可同时准备两项任务。TabICL 和较早的 TabPFN 版本分别使用两个文件，导入单个文件时请指定 `--task`。

TabPFN 3.5, 3.5 Fast and TabDPT each use one file for both tasks. Pass the matching official file to `--weights` to prepare both. TabICL and earlier TabPFN releases use separate files. Specify `--task` when importing just one of those files.

R 与 Python 使用同一存储目录时可以复用相同的模型。在独立 R 项目中也可调用 `tabcompass::prepare_model("lightgbm", device = "cpu")`。

R and Python can use the same models in the same storage location. In a standalone R project, you may also run `tabcompass::prepare_model("lightgbm", device = "cpu")`.

命令行列出 43 个可用于 TabCUQ 的回归选项，另有 2 个仅支持分类。TabPFN 提供 v2、2.5、2.6、3、3.5 和 3.5 Fast。其他系列默认展示目录中的新版，Kumo 有多种规模。区间估计默认给每个模型与样本量组合 120 秒，部分大型模型仍可能超时。建议先试一个模型和一种样本量，必要时延长每个组合的时限。EBM 在推断时使用加性模型，外层抽样 2 次，最多 300 轮。常规预测仍使用原参数。

The CLI lists 43 regression options for TabCUQ and two classification-only entries. TabPFN includes v2, 2.5, 2.6, 3, 3.5 and 3.5 Fast. Other families default to the current catalog version. Kumo offers multiple sizes. Interval estimation allows 120 seconds per model and sample size by default. Large models can take longer. Start with a single model and training size and increase the time per combination as needed. EBM uses main effects, 2 outer bags and up to 300 rounds for TabCUQ. Ordinary prediction retains its original settings.

网页默认同时准备分类和回归，可取消一项。已就绪的任务会跳过，若一项失败可单独重试。更新和版本切换示例见同目录的 model-updates.md。

The browser also defaults to both supported tasks. Ready tasks are reused and a failed task can be retried separately. See model-updates.md for update and version instructions.

### macOS 上的 TabICL 和 TabDPT / TabICL and TabDPT on macOS

这两个模型共用一个本机 Python 环境。首次安装时，TabCompass 会核对该环境的 Python 版本、处理器架构和实际依赖目录。已有环境可以运行时会直接复用。若更新 Python 后旧解释器已失效，TabCompass 会保留旧目录，在同一缓存中创建一个可复用的替代环境。已通过校验的模型权重可以继续使用。

如果旧版显示 “Shared dependencies require a managed virtual environment”，请关闭旧工作台，从更新后的文件夹启动，在模型库重试安装。命令行用户请先在启动工作台所用的环境中更新本地 wheel，再运行以下命令。无需手动创建共享目录或删除缓存。

TabICL and TabDPT share a local Python environment. TabCompass checks the interpreter, architecture and library directory before setup. It reuses compatible installations. If a Python upgrade broke the old interpreter, TabCompass preserves the old directory and creates one replacement in the same cache. Verified checkpoints are reused.

If an earlier build reports “Shared dependencies require a managed virtual environment”, close the old workbench, start the updated copy and retry in the model library. For a CLI installation, run these commands from the directory containing the new wheel with the workbench environment activated. Keep the existing cache.

```sh
python -m pip install --no-deps --force-reinstall ./tabcompass-1.0.0-py3-none-any.whl
tabcompass doctor
tabcompass install tabicl tabdpt
```

## 6. 管理本机存储 / Manage local storage

```sh
tabcompass storage
tabcompass remove tabicl --dry-run
tabcompass remove tabicl
tabcompass remove tabpfn --version 2.6 --dry-run
```

`storage` 显示模型目录、占用、共享依赖以及每项单独移除预计释放的空间。也可打开「资源库 → 模型库 → 管理与删除本机模型」。移除模型包括同一版本本机已安装的分类与回归文件，保留原始上传、自定义权重、实验历史及其他模型依赖。命令会询问是否确认。仅在已核对范围的脚本中使用 `--yes`。需要清理运行环境时，按 `storage` 列出的完整 ID 预览。`runtime-cpu` 和 `runtime-cuda` 可能影响多个模型，模型权重另外保留。请先完成当前任务。

Use `storage` or Library → Models → Manage local models to inspect the cache, shared dependencies and estimated savings. Removing a model covers both tasks for that release. Originals, custom weights, experiments and files still needed by other models are kept. Confirm interactively or use `--yes` only in a reviewed script. Preview an entire runtime by the exact ID reported by `storage`. Removing `runtime-cpu` or `runtime-cuda` may affect several models and leaves their checkpoints in place. Finish active jobs first.

新安装优先共享相同 Python 版本与平台下的数值库。兼容的 PyTorch 版本和 CPU 或 CUDA 构建也可共享。模型专用依赖和版本冲突的包留在各自的环境中。AutoGluon 等特定运行环境单独管理。不会自动迁移或移除旧环境。R 与 Python 默认共用同一个模型目录。

New installations share numerical packages for matching Python and platform builds. Compatible Torch versions and CPU or CUDA builds can share files. Model-specific and conflicting packages stay private. AutoGluon has its own environment. Old installations are left in place. R and Python use the same model cache by default.

### 下载位置 / Download location

Windows 首次启动时优先使用可写、至少有 20 GiB 空闲的内置 NTFS 数据盘。D 盘优先，然后按剩余空间选择其他符合条件的非系统盘。找不到合适的盘或无法检查设备时，使用当前用户的默认缓存。macOS 和 Linux 默认沿用用户目录。在「模型库 → 管理与删除本机模型」中可查看新下载和旧文件的位置。

Windows first looks for a writable internal NTFS data drive with at least 20 GiB free. It prefers D, then the qualifying non-system volume with the most free space. If no suitable drive can be detected, the user cache is used. macOS and Linux retain their user directory defaults. See Library → Models → Manage local models for the download folder and previous locations.

如需指定其他位置，使用本人专用的绝对路径并重新启动 TabCompass。下方示例适用于 Windows PowerShell。在 macOS 或 Linux 上可改用 `"$HOME/TabCompass"`。

To choose your own location, use an absolute, private directory and restart TabCompass. The example uses Windows PowerShell. On macOS or Linux use `"$HOME/TabCompass"` instead.

```powershell
tabcompass storage --set-home "D:\MyTabCompass"
tabcompass storage
```

该设置用于新模型、依赖、启动器创建的环境和下载临时文件。已验证的旧模型可继续使用。已有环境、权重、实验历史和手动创建的 .venv 不会移动。直接使用 pip 安装的包仍进入所选 Python 环境。环境变量 `TABBENCH_HOME` 可指定单次运行的独立根目录，`TABBENCHR_CACHE_DIR` 可单独覆盖模型目录。显式设置时不会自动搜索其他模型目录。`TABBENCH_LAUNCH_HOME` 可单独指定启动器目录。

The saved location covers new models, dependencies, launcher-managed environments and download staging. Verified older models remain accessible. Existing environments, weights, experiment history and manual virtual environments stay in place. Packages you install with pip go into your chosen interpreter. For isolated sessions, `TABBENCH_HOME` overrides the base, and `TABBENCHR_CACHE_DIR` overrides just the model directory. Explicit overrides do not search previous model caches. Use `TABBENCH_LAUNCH_HOME` to override just the launcher directory.

请在使用期间保持终端开启。选择一个入口即可。关闭全部页面且任务完成后，默认空闲 5 分钟自动退出。下次请在原目录重新执行启动命令。端口可能变化，请使用终端显示的本地地址。实验记录和模型文件会保留在本机。

Keep the terminal open while working. Use either entry point. The workbench exits after five minutes without requests or running jobs. Run the launch command again to reopen it and use the printed local URL. Ports may change. Saved experiments and model files persist locally.
