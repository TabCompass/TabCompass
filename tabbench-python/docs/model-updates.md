# 模型安装与更新 · Model setup and updates

**内部试用 · Internal evaluation only**

先确认使用条款和本机条件。以下命令只读取配置，均不会安装模型。

Check terms and requirements first. These commands only inspect local configuration.

```sh
tabcompass help
tabcompass help install
tabcompass doctor
tabcompass version
tabcompass models
tabcompass versions tabpfn
tabcompass info tabicl
tabcompass update tabpfn --version 3.5 --dry-run
```

## 准备两个任务 · Set up both tasks

打开「资源库 → 模型库」，按所选版本查看许可和所需文件。点击「安装模型」，按提示选择任务。支持自动下载的模型会复用现有文件；其他模型请按发布方要求取得授权后导入本机文件。

Open Library → Models and review the terms for the selected version. Choose Set up model and select the tasks. Automatic setup reuses existing files. For manual imports, obtain authorized files from the publisher first.

| 模型 · Model | 两项任务需要的文件 · Files for both tasks |
|---|---|
| TabDPT 1.3, TabPFN 3.5, TabPFN 3.5 Fast | 每个版本共用一个文件 · One shared checkpoint per release |
| TabICL v2, Kumo Small | 分类和回归分文件，可一起获取 · Distinct checkpoints acquired in one setup |
| TabPFN 2 / 2.5 / 2.6 / 3 | 分类和回归分别导入 · Import separate task files |
| LightGBM | 安装运行环境，使用本地数据拟合 · Install the estimator and fit locally |

下列命令会联网。按需选择一行。默认安装时依次处理两个任务。已就绪的任务会跳过，单个分类文件不能替代回归权重。共享的依赖、权重和单独的离线验证是三件事。网络速度和首次安装 PyTorch 往往比第二次验证更影响耗时。

These examples can access the network. Choose only the command you need. Installation processes tasks in sequence and skips ready tasks. An independent classifier file cannot stand in for regression weights. Shared dependencies, weight files and separate offline checks have different costs. First-time runtime installation can require several GB beyond the weight estimate.

```sh
tabcompass install tabicl
tabcompass install tabdpt
tabcompass install tabpfn --version 3.5 --weights "/path/to/tabpfn-v3.5-20260909.safetensors"
tabcompass install tabicl --task regression --device cpu
```

```python
from tabcompass import model_plan, prepare_model
print(model_plan("tabicl"))
# After reviewing terms
print(prepare_model("tabicl"))
```

```r
tabcompass::tabcompass_help()
tabcompass::tabcompass_doctor()
tabcompass::model_plan("tabicl")
# After reviewing terms
tabcompass::prepare_model("tabicl")
```

手动导入时，共用权重只选一次。对于独立权重，网页每次验证当前任务的文件。命令行可用 `--weights` 指向含两份官方文件的文件夹，或配合 `--task` 指定单个任务。完整保留发布方文件夹结构。低层接口 `prepare_foundation` 和 `prepare_catalog_model` 保留单任务行为。

For manual imports, select shared files once. For distinct checkpoints the web uploader accepts the files listed for the current task. The CLI accepts the official folder structure for both tasks via `--weights` or one file with `--task`. The lower-level functions `prepare_foundation` and `prepare_catalog_model` still handle one task at a time.

## 获取新版 · Get an update

1. 记录 `tabcompass version`、`tabcompass info MODEL`、设备和实验种子。`tabcompass versions tabpfn` 只列出当前包登记的版本。
   Record the release, catalog hash, model plan, device and seed. The version list is local to this package.
2. 若新模型尚未列入目录，等待维护者核验来源、条款、依赖和权重摘要并发布匹配的 R 与 Python 包。先关闭工作台，使用原环境执行 `python -m pip install --upgrade --only-binary=:all: ./NEW_WHEEL.whl`，将示例文件名替换成新包文件名。使用 R 时同步更新 R 包并重启 R。  
   For a release missing from the catalog, obtain an approved package update first. Stop the workbench, replace the example filename above and update within your existing environment. Update the matching R package and restart R if applicable.
3. 先执行 `tabcompass update tabpfn --version 3.5 --dry-run`。确认版本后指定 --weights 和有权使用的本机文件。更新不会自动下载受限权重或删除旧权重。
   Preview the pinned plan. For a local-import release pass --weights with authorized local files. Updating never bypasses import requirements or removes earlier releases.
4. 用 `tabcompass models --ready` 核对任务，用 `tabcompass storage` 查看占用。若需要移除某一版本，可先查看 `tabcompass remove tabpfn --version 2.5 --dry-run`。切换版本请保留能复现实验的旧版本和环境。
   Check task readiness and storage. Preview any removal first. Preserve older engines and releases needed to reproduce previous work.
