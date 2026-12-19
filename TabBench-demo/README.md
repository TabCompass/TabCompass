# TabBench 1.0.0

**内部试用 · Internal evaluation only**  仅限已获授权的试用人员。No public distribution licence has been granted.

**用自己的表格比较预测方法。** 在本机运行 R 或 Python 界面，从同一组训练和测试样本比较传统方法、神经网络、表格基础模型以及线性堆叠。可导出逐行预测、复现实验或在新数据上复用方案。界面支持中文和英文。

**Compare models on your own table.** The local Python workbench and R Shiny entry point share an evaluation engine. Compare methods on the same splits, inspect individual predictions and reuse a fitted plan on new data. Both interfaces support English and Chinese.

## 直接使用 · Getting started

下载并完整解压 `TabBench 1.0.zip`。常规 64 位 Python 3.12 是首选运行环境。需要 R 界面时请另装 R 4.1 或更高版本。首次使用需要网络。默认的三个方法可在核心依赖安装后直接运行。无需提前下载模型。

Extract `TabBench 1.0.zip`. Standard 64-bit Python 3.12 with pip and venv is recommended. The R edition additionally requires R 4.1 or newer. Initial setup downloads the core dependencies. Optional runtimes and weights are installed from the model library.

| 系统或入口 / Entry point | 解压后运行 / From the extracted folder |
| --- | --- |
| Windows | `Start Windows.cmd` |
| macOS | `Start macOS.command` |
| Linux | `Start Linux.sh` 或 `sh "Start Linux.sh"` |
| R / RStudio | `R/` 中对应的启动文件，或在 `packages/` 运行 `source("Start R.R")` |

- **模型评估 / Evaluation** 选择示例或上传训练表，确认目标和输入列。在「调参与堆叠」中调整组合方式，运行后在「模型排名」中选择排序指标。高级设置提供设备、时限和划分选项。Choose a target and compare models on held-out rows. Change the ranking metric in the results.
- **独立预测 / Prediction** 上传训练和测试文件或复用某一轮评估的方案。Refit a selected plan on labeled rows and export predictions for new observations.
- **资源库 / Library** 数据集采用按领域筛选的表格。模型库提供本机诊断、下载或文件导入。原始权重不随安装包分发。Filter datasets by domain, check model requirements and choose how to set up each runtime.
- **使用说明 / Guide** 按操作流程查看中英文说明，可直接前往相关设置。Follow each question to the relevant controls.

## 研究使用 · Research use

三个线性堆叠组遵循相同的外层数据划分。组内分类以交叉熵训练，回归以 199 个分位点的平均分位数损失训练。各轮仅在训练数据内学习权重，每个成员权重至少为 0.000001，权重之和为 1。多次尝试不同方案后，正式报告模型表现宜增加独立验证。TabCUQ 的条件均值置信区间与单个观测的预测区间含义不同。

Automatic stacking covers classical methods, foundation models and all eligible methods. Every stack uses out-of-fold predictions inside the outer training set. Classification minimizes cross-entropy and regression minimizes mean quantile risk. Matching candidate sets are evaluated once in automatic mode. Use an independent final sample to assess a procedure selected after comparing many alternatives.

## 源码与验证 · Source and checks

在源码目录中阅读 `tabbench-python/README.md`、`tabbenchR/README.md` 和 `tabbench-python/docs/stacking.md`。轻量启动器位于 `TabBench-demo/lightweight/`。已生成的 R 源码包内嵌匹配的 Python wheel。测试截图展示的是测试机上已准备的模型，新环境中的可用模型取决于安装情况。

For a source installation see the READMEs in `tabbench-python` and `tabbenchR`. The method note is in `tabbench-python/docs/stacking.md`. From the root of a source checkout, `python TabBench-demo/lightweight/build_release.py` rebuilds distributions into `dist/` with an installed R toolchain and Python build dependencies. Use `python -m unittest discover -s tabbench-python/tests` in a Python environment with the package installed. Set `TABBENCH_WORKBENCH_PYTHON` to that environment’s Python before running `R CMD check --no-manual` on the generated R archive to include the bridge tests.

内部验收版。项目维护者尚需确定项目授权并补齐真实维护者资料。发布前请复核各上游数据、模型和依赖的授权与引用。此版本未上传公共平台。

This is a development snapshot. The project owner has yet to choose a public license and provide maintainer details. Review the upstream terms and attribution for datasets, dependencies and models before public release.
