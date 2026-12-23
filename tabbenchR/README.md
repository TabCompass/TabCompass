# TabCompass R 1.0.0

**内部试用版 · Internal evaluation only**  尚未授予公开分发许可。No public distribution licence has been granted.

[中文图文教程](https://tabcompass.github.io/zh/workbench.html) · [Illustrated guide](https://tabcompass.github.io/workbench.html) · [GitHub Issues](https://github.com/TabCompass/TabCompass/issues) · [联系维护者 / Email the maintainer](mailto:nofish@zju.edu.cn)

在本机用 Shiny 运行评估、独立预测和统计推断。需要 R 4.1 或更高版本，以及带 pip 和 venv 的常规 64 位 CPython 3.10–3.13。建议使用 Python 3.12。R 源码包包含相同版本的轻量 Python 引擎文件。首次安装需要联网获取依赖。

This Shiny application uses the same local engine as the Python edition. Install R 4.1 or later and standard 64-bit CPython 3.10–3.13 with pip and venv. Python 3.12 is recommended. In the directory containing the downloaded R archive, run these commands in a clean R session.

```r
install.packages(c("shiny", "processx", "jsonlite"))
install.packages("tabcompass_1.0.0.tar.gz", repos = NULL, type = "source")
tabcompass::setup_workbench()
tabcompass::tabcompass_help()
tabcompass::model_plan("tabicl")
tabcompass::run_app()
```

若已解压启动包，请先选择 `R/` 中对应系统的启动文件。也可把工作目录设为 `packages/`，运行 `source("Start R.R")`。如需要指定解释器，可用 `setup_workbench(python = "/path/to/python3.12")`。要复用装有同版引擎的现有环境，可在启动前设置 `TABBENCH_WORKBENCH_PYTHON` 为该环境的 Python 可执行文件。

Use the corresponding launcher in `R/` or, from `packages/`, run `source("Start R.R")`. Use `setup_workbench(python = "/path/to/python3.12")` to choose the interpreter or point `TABBENCH_WORKBENCH_PYTHON` to an existing installation of the matching engine.

## 命令行与兼容性 / Command line and compatibility

R 使用 `library(tabcompass)`。启动包里的 Python 和 R 共用模型与历史记录。命令行示例见 `packages/INSTALL-CLI.md`。R 脚本可直接使用 `Rscript my_analysis.R` 运行。

Load the package with `library(tabcompass)`. The two launchers share model storage and experiment history. See `packages/INSTALL-CLI.md` for shell commands. Run an R script with `Rscript my_analysis.R`.

## 自训模型 / Import your model

在模型评估或独立预测中选择任务，再打开「资源库 → 模型库 → 上传自己的模型」。手动选择架构和版本，按提示准备原版环境，导入完整的 `.safetensors` 微调权重。自研架构请导出含推理图、预处理、权重和任务标记的单个 `.onnx` 文件。部分 scikit-learn 模型可使用 TabCompass 导出的 `.npz` 文件。文件要求与示例见使用说明。

Choose the task in Evaluation or Prediction, then open Library → Models → Import your model. Select the exact architecture and version, prepare the matching runtime and import the full fine-tuned `.safetensors` file. For a new architecture, provide one `.onnx` file with the graph, preprocessing, weights and task metadata. Supported scikit-learn models may also use TabCompass NPZ. See Guide for export examples.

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

```r
library(tabcompass)
model_storage()
# plan <- removal_plan("tabicl")
# Review plan before calling remove_model(plan).
```

## 从一次比较开始 · Your first comparison

在「模型评估」选择示例或上传带表头的文件，确认分类或回归和目标列。通过「检查数据与选择特征」排除编号和预测时无法获得的字段。保留默认模型，点击「运行评估」。结果中可以查看推荐依据、每条预测、误差分布和堆叠权重。在「独立预测」中上传训练集和测试集，自行选择目标列和模型。

In **Evaluation**, select an example or upload a table with column names. Check the task and target. Exclude IDs and information unavailable at prediction time. Run the default comparison. Inspect performance and row-level predictions. In **Prediction**, upload training and test files and choose the target and models.

- 首次使用可直接运行线性模型、决策树和 K 近邻。数据集库提供 73 条记录，其中 10 份 CSV 随包提供，63 份 UCI 数据支持「下载并使用」。R 和 Python 共用本机副本，可在资源库删除。模型库按任务检查本机依赖。安装包不含预训练权重。仅 11 个开放版本支持直接获取权重。其余预训练模型（包括 TabPFN）须自行获取有权使用的文件，在模型库点击「安装模型」后按提示导入。
- Linear models, a decision tree and nearest neighbors work with the core installation. The dataset table lists 10 included CSVs and 63 verified UCI datasets with **Download & use**. R and Python share these downloads. Choose **Delete** in Library to remove a local copy. In **Library → Models**, review access terms and install optional runtimes or select official files. No pretrained weights ship in this release. Only 11 approved releases support direct acquisition. For the others, including TabPFN, select **Set up model** and supply authorized local files.
- 界面默认在训练数据内为支持的树模型选择深度并自动拟合线性堆叠。至少需要两个不同的可用成员。自动模式下相同的模型组只训练一次。每轮单模型拟合及其折外预测分别计时，默认各限 120 秒。完整实验可能需要更长时间。
- The interface defaults to nested tree tuning and automatic stacking. With two or more eligible learners, classification minimizes cross-entropy and regression minimizes average pinball loss over 199 levels. Stacks are evaluated on held-out data alongside individual learners. In each outer split, a learner’s full fit and its batch of out-of-fold fits each have a 120-second default limit. The limit applies separately to each job.
- 运行后可在「模型排名」中选择排序指标。新训练的每个堆叠权重至少为 0.000001，权重之和为 1。所有测试行共用同组权重。等权集成直接平均预测值或类别概率。
- Choose a ranking metric under **Model ranking** after the run. Each new stack uses weights of at least 0.000001 that sum to one, shared across test rows. Equal-weight ensembles directly average predictions or class probabilities.
- 真实数据的 TabCUQ 支持指定行号。例如，在 `run_tabcuq` 中传入 `data`、`target` 和 `query_rows=c(2, 5, 8:10)`。从 1 开始计数，表头不计。所选行不参与拟合，目标值可为空。
- With real data, pass `data`, `target` and `query_rows=c(2, 5, 8:10)` to `run_tabcuq` to select specific rows. Count from 1 after the header. Selected rows are excluded from fitting and may have missing targets.
- 为兼容已有脚本，函数接口仍需显式启用 `tune` 和 `stacking`。堆叠只在外层训练集学习权重。回归堆叠使用共享斜率与分位点截距，同一折、同一名义水平的区间等宽。预测区间用于单次观测，TabCUQ 置信区间用于条件均值。
- Scripted calls opt in to tuning and stacking for backwards compatibility. Regression stacks use point predictions with shared weights and quantile-specific intercepts. Intervals have constant width for a given level within each split. Use TabCUQ for pointwise uncertainty about conditional means.
- 历史实验含目标值、预测和设置，默认保存在本机用户目录的 `.tabbench/experiments.sqlite3`。可在历史实验中删除，或在启动前设置 `TABBENCH_HISTORY` 指定目录。导出脚本需要相同的输入数据和模型环境。
- Experiment history stores targets, predictions and settings on the local machine. Delete sensitive entries in **Experiment history**. Set `TABBENCH_HISTORY` to change the storage directory before launching. Reproducing an export requires the same input data, software and weights.

回归可选 `primary_metric="pearson_r2"`，按真实值与预测值的 Pearson 相关系数平方（0–1）从高到低排名。方向相反或整体有偏时也可能接近 1。请结合 RMSE 或 MAE 判断误差。任一组数值恒定时该项无定义。

For regression, `primary_metric="pearson_r2"` ranks models by squared Pearson correlation (0–1), highest first. Reversed or biased predictions can also score close to 1. Use RMSE or MAE for the size of errors. A constant series makes this metric undefined.

## 区间估计 · Choosing an interval

在「不确定性量化」中选择 **Split Conformal** 可估计一条新记录的数值结果范围。需要估计给定特征下的平均值时，选择 **TabCUQ**。两种方法都支持线性演示、真实表格和多个回归模型。

Choose **Split Conformal** under **Uncertainty quantification** for an individual numeric outcome. Choose **TabCUQ** for a confidence interval for the conditional mean. Both support the linear demo, real tables and comparisons of regression models.

```r
library(tabcompass)
result <- run_split_conformal("linear", context_size = 10L, calibration_size = 19L,
                              data = mtcars, target = "mpg", query_rows = c(2L, 5L, 8L))
result$curve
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

使用期间请保留终端窗口。再次启动会重启空闲的工作台。训练、下载或写入文件时请等待任务完成。若无法检查旧版状态，请先保存临时预测并在旧版中选择「退出」。升级保留已下载的模型和历史实验。命令行直接启动时仍可复用同一版本的工作台。关闭所有页面后，独立工作台会等待后台任务结束，连续 5 分钟没有请求便自动退出。需要保留的新数据预测结果请及时下载，临时 CSV 最多保留最近 3 份，15 分钟后会清理。已保存的实验和模型文件会保留在本机。 如需持续运行，使用 `tabcompass::run_app(idle_timeout = 0)`。

TabCUQ 与预测评估共用资源库。可用于区间估计的回归模型标有 UQ。设备选「自动」时，如出现显存不足等 GPU 错误，程序会先释放该任务的资源，再在剩余时限内用 CPU 重试一次。部分模型失败时，仍可查看成功的结果。

Keep the terminal open. Starting again restarts an idle workbench. Wait for training, downloads and file writes to finish. If an older version cannot report its status, export temporary predictions and select Exit before updating. Saved experiments and downloaded models are kept. Direct CLI sessions can still reuse an open instance of the same version. After you close all tabs, the standalone workbench waits for background jobs and exits after five minutes without requests. Download new predictions promptly. Only the three most recent temporary CSV files are kept and they expire after 15 minutes. Saved experiments and model files stay on your computer. To disable idle shutdown, use `tabcompass::run_app(idle_timeout = 0)`.

TabCUQ shares the library with prediction evaluation. Look for the UQ label on compatible regression models. With Auto selected, a GPU memory or device error releases the worker and triggers one CPU retry within the remaining time. If some models fail, you can still open the successful results.

## 可复现实例 · Reproducible example

```r
library(tabcompass)
d <- tab_dataset("uci_165")
target <- "Concrete compressive strength"
train <- head(d, -5)
new <- tail(d, 5)[setdiff(names(d), target)]
result <- run_benchmark(train, target, "regression", models = c("linear", "tree", "knn"),
                        tune = "auto", stacking = "auto", seed = 42L, primary_metric = "rmse")
print(result$scores[c("model", "status", "rmse", "pinball_p90")])
plan <- make_recipe(result, "stack_traditional", fold = 1L)
predictions <- predict_new_data(train, new, target, "regression", recipe = plan)
```

用 `read_tabcompass_table("data.csv")` 读取文件。使用 `tab_datasets(include_external = TRUE)` 和 `model_library()` 查看目录。打开程序中的「使用说明」或用 `help(package = "tabcompass")` 查看函数帮助。

For a complete three-group comparison use `stacking = c("traditional", "foundation", "all")` with two or more prepared models in each of the first two groups. Add neural networks to include them in the all-model stack. Use `result$folds[[1]]$stacking` to inspect fitted weights. See the in-app **Guide** and `help(package = "tabcompass")` for prediction, interpretation and TabCUQ.

[平台与安装要求 · Runtime support](inst/extdata/PLATFORM_SUPPORT.md) · [数据来源 · Data sources](inst/extdata/ATTRIBUTION.md) · [授权状态 · License status](LICENSE)

## 追加模型 / Extend a comparison

在模型列表中保留之前的模型，加入新模型，将上次结果传入 `previous_result`。查看 `reuse$models` 可确认已复用的模型。再次评估全部模型时省略 `previous_result`。

```r
library(tabcompass)
d <- tab_dataset("iris")
m <- c("linear", "tree")
first <- run_benchmark(d, "Species", "classification", m, stacking = "auto")
more <- run_benchmark(d, "Species", "classification", c(m, "knn"),
                      stacking = "auto", previous_result = first)
more$reuse$models
```

List all desired models, including the earlier ones. Matching successful predictions can be reused. Changed data or training settings and missing predictions require new fits. The previous result stays unchanged. Protect the returned object, including its prediction cache, as sensitive data.

### 检查下载来源 · Check download access

运行 `tabcompass::check_model_network("tabicl")` 可按需检查官方来源，只请求响应头。模型库中的「检查下载连接」提供相同功能。安装前请核对所选版本的许可。在 Apple 芯片 Mac 上，部分方法可使用已通过检查的 MPS 后端。本版 XGBoost 使用 CPU。

This optional check tests representative endpoints without downloading checkpoints. A redirect does not confirm access to the whole file. Review the version-specific terms before setup. Apple GPU (MPS) is available for selected models after local checks. XGBoost runs on CPU in this build.
