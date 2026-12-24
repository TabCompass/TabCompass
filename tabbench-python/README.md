# TabCompass Python 1.0.0

[下载 / Downloads](https://github.com/TabCompass/TabCompass/releases/tag/v1.0.0) · MIT

[中文图文教程](https://tabcompass.github.io/zh/workbench.html) · [Illustrated guide](https://tabcompass.github.io/workbench.html) · [GitHub Issues](https://github.com/TabCompass/TabCompass/issues) · [联系维护者 / Email the maintainer](mailto:nofish@zju.edu.cn)

在本机评估表格数据、比较模型、预测新样本。与 R 版使用同一套评估引擎。建议使用常规 64 位 CPython 3.12，支持 3.10–3.13，需有 pip 和 venv。首次安装时联网获取基础依赖。已解压启动包的用户可直接使用相应平台的启动文件。

Run local comparisons and predict new rows from tabular data. Use a virtual environment with standard 64-bit CPython 3.10–3.13 and pip. Python 3.12 is recommended. From the folder containing the wheel, run the following commands. In a source checkout, use `python -m pip install .` in this directory.

```sh
python -m pip install --only-binary=:all: ./tabcompass-1.0.0-py3-none-any.whl
python -m tabcompass
```

## 命令行分析 / Command-line analysis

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

## 模型与磁盘空间 / Models and disk usage

在已激活、安装了 TabCompass 的 Python 环境中执行以下命令。默认安装该模型支持的任务，使用 `--task regression` 可只准备回归及 UQ。R 和 Python 共用本机模型目录。图形界面的「模型库 → 管理与删除本机模型」也可查看并移除本机文件。

Use these commands in the activated Python environment containing TabCompass. Install all supported tasks or specify `--task regression` for regression and UQ only. The R and Python workbenches share the model cache. Review and remove managed files under Models → Manage local models.

```sh
tabcompass help
tabcompass doctor
tabcompass version
tabcompass versions tabpfn
tabcompass models
tabcompass info tabicl
tabcompass install tabicl --dry-run
tabcompass update tabpfn --dry-run
tabcompass install tabpfn --version 3.5 --task regression --dry-run
tabcompass storage
tabcompass remove tabicl --dry-run
tabcompass run
```

`--dry-run` 只预览，去掉后执行。首次下载请先核对模型条款。移除命令会先询问确认。用户上传的原文件和实验历史会保留。

`--dry-run` previews an action. Omit it to proceed. Check publisher terms before downloading. Removal requires confirmation. User originals and experiment history are preserved.

## 从一次比较开始 · Your first comparison

在「模型评估」选择示例或上传带表头的文件，确认分类或回归和目标列。通过「检查数据与选择特征」排除编号和预测时无法获得的字段。保留默认模型，点击「运行评估」。结果中可以查看推荐依据、每条预测、误差分布和堆叠权重。在「独立预测」中上传训练集和测试集，自行选择目标列和模型。

In **Evaluation**, select an example or upload a table with column names. Check the task and target. Exclude IDs and information unavailable at prediction time. Run the default comparison. Inspect performance and row-level predictions. In **Prediction**, upload training and test files and choose the target and models.

- 首次使用可直接运行线性模型、决策树和 K 近邻。数据集库提供 73 条记录，其中 10 份 CSV 随包提供，63 份 UCI 数据支持「下载并使用」。R 和 Python 共用本机副本，可在资源库删除。模型库按任务检查本机依赖。安装包不含预训练权重。仅 11 个开放版本支持直接获取权重。其余预训练模型（包括 TabPFN）须自行获取有权使用的文件，在模型库点击「安装模型」后按提示导入。
- Linear models, a decision tree and nearest neighbors work with the core installation. The dataset table lists 10 included CSVs and 63 verified UCI datasets with **Download & use**. R and Python share these downloads. Choose **Delete** in Library to remove a local copy. In **Library → Models**, review access terms and install optional runtimes or select official files. No pretrained weights ship in this release. Only 11 approved releases support direct acquisition. For the others, including TabPFN, select **Set up model** and supply authorized local files.
- 界面默认在训练数据内为支持的树模型选择深度并自动拟合线性堆叠。至少需要两个不同的可用成员。自动模式下相同的模型组只训练一次。每轮单模型拟合及其折外预测分别计时，默认各限 120 秒。完整实验可能需要更长时间。
- The interface defaults to nested tree tuning and automatic stacking. With two or more eligible learners, classification minimizes cross-entropy and regression minimizes average pinball loss over 199 levels. Stacks are evaluated on held-out data alongside individual learners. In each outer split, a learner’s full fit and its batch of out-of-fold fits each have a 120-second default limit. The limit applies separately to each job.
- 运行后可在「模型排名」中选择排序指标。新训练的每个堆叠权重至少为 0.000001，权重之和为 1。所有测试行共用同组权重。等权集成直接平均预测值或类别概率。
- Choose a ranking metric under **Model ranking** after the run. Each new stack uses weights of at least 0.000001 that sum to one, shared across test rows. Equal-weight ensembles directly average predictions or class probabilities.
- 真实数据的 TabCUQ 支持指定行号。例如，在 `run_tabcuq` 中传入 `data`、`target` 和 `query_rows=[2, 5, 8, 9, 10]`。从 1 开始计数，表头不计。所选行不参与拟合，目标值可为空。
- With real data, pass `data`, `target` and `query_rows=[2, 5, 8, 9, 10]` to `run_tabcuq` to select specific rows. Count from 1 after the header. Selected rows are excluded from fitting and may have missing targets.
- 为兼容已有脚本，函数接口仍需显式启用 `tune` 和 `stacking`。堆叠只在外层训练集学习权重。回归堆叠使用共享斜率与分位点截距，同一折、同一名义水平的区间等宽。预测区间用于单次观测，TabCUQ 置信区间用于条件均值。
- Scripted calls opt in to tuning and stacking for backwards compatibility. Regression stacks use point predictions with shared weights and quantile-specific intercepts. Intervals have constant width for a given level within each split. Use TabCUQ for pointwise uncertainty about conditional means.
- 历史实验含目标值、预测和设置，默认保存在本机用户目录的 `.tabbench/experiments.sqlite3`。可在历史实验中删除，或在启动前设置 `TABBENCH_HISTORY` 指定目录。导出脚本需要相同的输入数据和模型环境。
- Experiment history stores targets, predictions and settings on the local machine. Delete sensitive entries in **Experiment history**. Set `TABBENCH_HISTORY` to change the storage directory before launching. Reproducing an export requires the same input data, software and weights.

回归可选 `primary_metric="pearson_r2"`，按真实值与预测值的 Pearson 相关系数平方（0–1）从高到低排名。方向相反或整体有偏时也可能接近 1。请结合 RMSE 或 MAE 判断误差。任一组数值恒定时该项无定义。

For regression, `primary_metric="pearson_r2"` ranks models by squared Pearson correlation (0–1), highest first. Reversed or biased predictions can also score close to 1. Use RMSE or MAE for the size of errors. A constant series makes this metric undefined.

## 区间估计 · Choosing an interval

在「不确定性量化」中选择 **Split Conformal** 可估计一条新记录的数值结果范围。需要估计给定特征下的平均值时，选择 **TabCUQ**。两种方法都支持线性演示、真实表格和多个回归模型。

Choose **Split Conformal** under **Uncertainty quantification** for an individual numeric outcome. Choose **TabCUQ** for a confidence interval for the conditional mean. Both support the linear demo, real tables and comparisons of regression models.

```python
from tabcompass import run_split_conformal, tab_dataset

df = tab_dataset("uci_165")
result = run_split_conformal("linear", context_size=100, calibration_size=50,
                             data=df, target="Concrete compressive strength",
                             query_rows=[2, 5, 8])
print(result["curve"])
```

训练样本量只计算拟合行。另留校准行（自动分配时最多 100 行）和预测行。行号从 1 开始，表头不计。Split Conformal 只在预测完成后用已知的目标值 Y 计算实测覆盖率。缺少 Y 的行仍有预测区间，但不计入分母。TabCUQ 估计的是条件均值，真实数据中该均值未知，因此不报告实测覆盖率。选择 90%、95%、99% 预测覆盖率时，分别至少需要 9、19、99 行校准数据。

The training size excludes calibration rows (up to 100 by default) and query rows. Query rows are numbered from 1, excluding the header. Split Conformal measures observed coverage after prediction using only held-out rows with known outcomes Y. Rows with missing Y still receive intervals. TabCUQ cannot report observed coverage on real data because the true conditional mean is unknown. The minimum calibration sizes for 90%, 95% and 99% prediction coverage are 9, 19 and 99.

对固定模型，将校准集的绝对误差升序排列。若校准行数为 m，目标覆盖率为 p，取第 ⌈(m+1)p⌉ 个误差作为区间半宽。同一模型在一次划分内等宽。校准数据与未来数据可交换时，覆盖率针对总体，不能保证每个子组都达到该水平。按结果挑选样本、分布变化或用同一校准集挑选模型均可能使这一保证失效。

For a fixed model, sort the m absolute calibration errors and take the error at one-based rank ⌈(m+1)p⌉ for target coverage p. Each prediction receives this same radius within a split. Coverage is marginal under exchangeability of calibration and future observations. It need not hold for each subgroup, after outcome-based selection, under distribution shift or after choosing a model using the same calibration outcomes. See [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511).

在结果区顶部选择「诊断图」，箱线图以相同刻度展示各模型的逐条误差。悬停或按 Tab 键查看四分位数，也可展开数据表核对数值。

Choose **Diagnostic plots** above the results to compare per-row losses on a shared box plot scale. Hover or focus a row with Tab for quartiles, or expand the table for the values and calculation details.

在结果区选择「模型解释」可查看单个模型的特征影响。逐行评估只使用该轮留出的测试行。用排名选模后，请用独立数据确认最终效果。独立预测使用上传的训练集，请确保待预测记录没有参与训练。导入权重时，还需要核对原模型的训练数据。

Choose **Interpret model** above the results to inspect feature effects. Evaluation predictions use each split’s held-out rows. After model selection, confirm performance on fresh data. Prediction uses the uploaded training file. Check that new records are independent of the training data, including any data used to train imported weights.

## 运行与资源管理 · Sessions and resources

使用期间请保留终端窗口。再次启动会重启空闲的工作台。训练、下载或写入文件时请等待任务完成。若无法检查旧版状态，请先保存临时预测并在旧版中选择「退出」。升级保留已下载的模型和历史实验。命令行直接启动时仍可复用同一版本的工作台。关闭所有页面后，独立工作台会等待后台任务结束，连续 5 分钟没有请求便自动退出。需要保留的新数据预测结果请及时下载，临时 CSV 最多保留最近 3 份，15 分钟后会清理。已保存的实验和模型文件会保留在本机。 如需持续运行，使用 `python -m tabcompass --idle-timeout 0`。

TabCUQ 与预测评估共用资源库。可用于区间估计的回归模型标有 UQ。设备选「自动」时，如出现显存不足等 GPU 错误，程序会先释放该任务的资源，再在剩余时限内用 CPU 重试一次。部分模型失败时，仍可查看成功的结果。

Keep the terminal open. Starting again restarts an idle workbench. Wait for training, downloads and file writes to finish. If an older version cannot report its status, export temporary predictions and select Exit before updating. Saved experiments and downloaded models are kept. Direct CLI sessions can still reuse an open instance of the same version. After you close all tabs, the standalone workbench waits for background jobs and exits after five minutes without requests. Download new predictions promptly. Only the three most recent temporary CSV files are kept and they expire after 15 minutes. Saved experiments and model files stay on your computer. To disable idle shutdown, use `python -m tabcompass --idle-timeout 0`.

TabCUQ shares the library with prediction evaluation. Look for the UQ label on compatible regression models. With Auto selected, a GPU memory or device error releases the worker and triggers one CPU retry within the remaining time. If some models fail, you can still open the successful results.

## 可复现实例 · Reproducible example

```python
from tabcompass import tab_dataset, run_benchmark, make_recipe, predict_new_data

data = tab_dataset("uci_165")
target = "Concrete compressive strength"
train, new = data.iloc[:-5], data.iloc[-5:].drop(columns=target)
result = run_benchmark(train, target, "regression", models=["linear", "tree", "knn"],
                       tune="auto", stacking="auto", seed=42, primary_metric="rmse")
print(result["scores"][["model", "status", "rmse", "pinball_p90"]])
plan = make_recipe(result, "stack_traditional", fold=1)
predictions = predict_new_data(train, new, target, "regression", recipe=plan)
```

- [使用与抽样说明 · User guide](docs/workbench.md)
- [堆叠方法与示例 · Stacking methods](docs/stacking.md)
- [依赖、平台与故障排除 · Supported runtimes](src/tabcompass/data/PLATFORM_SUPPORT.md)
- [自训模型 · Custom model export](docs/custom-models.md)
- [数据来源 · Dataset attribution](src/tabcompass/data/ATTRIBUTION.md)
- [模型来源 · Weight provenance](src/tabcompass/checkpoints/SOURCES.md)

## 开发验证 · Developer tests

```sh
python -m unittest discover -s tests -v
```

Use a fresh core environment to check the lightweight path. Tests that require optional runtimes may be skipped. Review each upstream license before sharing any data, models or dependencies. TabCompass’s original code is released under the MIT License. Third-party datasets, model weights, and dependencies retain their own terms.

## Extend a comparison · 追加模型

The starter ZIP opens with `Start Windows.cmd`, `Start macOS.command` or `Start Linux.sh`. For manual installation, use `packages/INSTALL-CLI.md`. The same engine serves both interfaces.

在结果页点击「添加模型」，保留已有选择，加入新模型后确认复用数量。重启后可从「历史实验」恢复设置。程序调用时，`models` 需包含全部待比较模型。

```python
from tabcompass import run_benchmark, tab_dataset
data = tab_dataset("iris")
first = run_benchmark(data, "Species", "classification", ["linear", "tree"], stacking="auto")
more = run_benchmark(data, "Species", "classification", ["linear", "tree", "knn"],
                     stacking="auto", previous_result=first)
print(more["reuse"]["models"])
```

TabCompass checks data, actual split membership, runtime, training options and model inputs. It reuses successful predictions, refits missing work, and computes new combinations and rankings. Omit `previous_result` to force a new run. Keep `reuse_state` private like other predictions. It contains no fitted estimators. Web history limits extra replay storage to 64 MiB of encoded records, removes unused records when experiments are deleted and never stores the uploaded feature table in this cache.

### 检查下载来源 · Check download access

运行 `tabcompass network tabicl` 可按需检查官方来源，只请求响应头。模型库中的「检查下载连接」提供相同功能。安装前请核对所选版本的许可。在 Apple 芯片 Mac 上，部分方法可使用已通过检查的 MPS 后端。本版 XGBoost 使用 CPU。

This optional check tests representative endpoints without downloading checkpoints. A redirect does not confirm access to the whole file. Review the version-specific terms before setup. Apple GPU (MPS) is available for selected models after local checks. XGBoost runs on CPU in this build.
