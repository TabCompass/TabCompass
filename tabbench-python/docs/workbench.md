# 工作台使用说明 · Workbench guide

## 选择数据 · Select data

打开「资源库 → 数据集」，通过领域、任务、规模或来源筛选。选择表格中的数据集名称查看说明和目标列。可用数据可直接带回评估。外部数据保留来源链接和导入说明。自行上传的 CSV、TSV、TXT、XLSX 或 JSON 需有唯一列名。多工作表文件请先选择数据所在的工作表。

Use **Library → Datasets** to filter the table by domain, task, size or access. Choose a row to see the description and target. For an external dataset consult its source and import notes. Uploaded files require unique column names. Choose the relevant Excel sheet before checking the table.

- 每个文件默认上限为 200 MiB，可调至 1–2048 MiB。Excel 解压后限额为该上限的五倍，最低 100 MiB，最高 2048 MiB。内存使用可能远高于文件大小。
- The default file limit is 200 MiB. Adjust it between 1 and 2048 MiB. Unpacked Excel files are limited to five times the selected size, bounded between 100 and 2048 MiB. Leave room in memory for preprocessing and models.
- 默认使用全部记录。大表可在选择文件前打开「随机抽样」，设置行数和随机种子后应用。评估先抽样再划分，独立预测只抽训练集。抽样保留原顺序。导出数据行号从 1 开始。
- Random sampling preserves source order. Evaluation samples before splitting, while prediction keeps every test row and samples the training table only. Repeat a sample with the same dataset, ordering, sample size and seed. Exported source row numbers start at one.

## 选择模型 · Choose models

第一轮可直接使用默认的三种方法。需要额外模型时，从评估或预测页进入模型库，在对应任务下选择安装或导入本地文件。运行环境初次准备需要联网。可在准备期间继续使用已经可用的方法。评估和预测的模型选择相互独立。

Start with the three default methods. Select **Add models from the library** for additional models. Choose the task before installing a runtime or importing weights. Keep the page open during setup. You can run ready methods in the meantime. Evaluation and Prediction maintain independent selections.

模型库按基础模型、神经网络和传统方法分组。点击组名收起或展开，搜索会临时展开匹配的组。「检查下载连接」可先检查软件和权重的来源。首次安装前请阅读 [下载与许可](RESOURCE_ACCESS.md)。

Models are grouped into foundation models, neural networks and classical methods. Collapse a group by its name. Search temporarily reveals matches. Use **Check download access** to test the software and weight sources. Review [access and licences](RESOURCE_ACCESS.md) before installation.

## 划分与比较 · Validate and compare

运行后可在「模型排名」中选择排序指标。在「高级设置」中选择计算设备、单模型时限和数据划分。除随机留出外，可选日期或数值外推、K 折、重复留出、分组 K 折、滚动时间验证。不要使用预测时无法获得的变量。重复对象可考虑按对象分组，预测未来时可按时间划分。外推切点属于测试侧，同值记录放在同一侧。请检查每轮可用样本量和分类标签。缺失类别可能使部分指标无法计算。

Choose a ranking metric under **Model ranking** after the run. Use **Advanced settings** to select a device, the per-model time limit and the split. Use group folds for repeated entities or ordered splits for future observations. Equal split values remain together. Check label counts in every split. An unavailable metric is never a zero loss. Keep a separate final validation set when selecting models on the comparison results.

回归点预测可按 Pearson r²（0–1）从高到低排名。它等于每轮测试集中真实值与预测值的 Pearson 相关系数平方，多轮时先平方再平均。任一轮真实值或预测值恒定时，该模型在此项显示「—」。方向相反或相差一个常数也可能得到 1，请同时检查 MAE 或 RMSE。历史实验打开时可用已保存的预测值重算，不会改写原始记录。结果 CSV 中 `rank` 对应实验主指标，`display_rank` 对应当前界面的排名依据。

For point predictions in regression, Pearson r² (0–1) ranks stronger linear relationships first. Square the correlation on each test split, then average across splits. A constant series in any split leaves the model unranked for this metric. Predictions can score 1 even when reversed or shifted, so check MAE or RMSE as well. Saved predictions can be rescored on opening a historical result without rewriting the archive. In the results CSV, `rank` refers to the primary metric and `display_rank` to the current ranking selection.

在「调参与堆叠」中可使用默认自动配置，或指定传统方法、基础模型、全部模型三个组。神经网络进入全部模型组。请选择参与比较的模型都能提供的排名指标。仅提供点预测的方法不会产生独立分位数评分。[堆叠方法与示例](stacking.md)

Review **Tuning and stacking** to override automatic choices. The all-model stack includes neural networks. Review eligibility for the chosen metric. Regression members with point-only predictions can contribute to a stack, even though their individual quantile scores are unavailable.

- 回归的 P10、P50、P90 分位数损失越小越好。平均分位数损失汇总 199 个水平。分位数校准误差描述各水平对应的实际累计比例与目标比例的平均绝对差。回归堆叠同一轮的等水平区间等宽。若误差随特征显著变化，请另行检查子组覆盖率。
- P10, P50 and P90 pinball losses are lower-is-better regression metrics. Mean pinball loss averages 199 levels. Quantile calibration error averages the absolute deviation between empirical and nominal cumulative proportions. The width of a given regression stack interval is constant within a split. Check subgroup coverage when spread varies across observations.
- 箱线图显示逐条损失的分布，便于检查典型误差和极端值。多轮评估中同一行可能重复出现在测试集。模型比较按轮汇总，箱线图按逐条测试预测汇总。两者的加权方式可能不同。
- Box plots describe per-prediction losses. A source row may occur more than once across repeated test splits. Averages over splits and summaries over pooled predictions can give different weights to observations.

在结果中展开「选择对比指标」。可勾选不同列，也可以「全选指标」。点预测与预测分布的指标可并排查看。当前排名指标始终保留在第一列指标中。切换列不会改变训练结果。只有提供相应输出的模型才有该项数值。

Expand **Choose metrics**. Pick individual columns across both views, or choose **Select all metrics**. The ranking metric stays first. Changing the display does not refit the models. Unavailable results appear as dashes.

## 解释模型 · Interpret a model

点击结果区顶部的「模型解释」，选择模型和轮次。系统沿用该次设置，在训练集重新拟合或加载模型，从测试集中抽样。结果会标明实际抽样数。训练存在随机性，抽样结果也可能与全部测试行的指标不同。

Select **Interpret model** above the results, then choose a model and a split. The workbench refits or loads that configuration on the split’s training data and samples held-out rows. The result shows the actual sample size. Sampled metrics and stochastic refits can differ from the original test result.

- **模型依赖哪些特征？** 分别打乱每列，比较分类错误率或回归 RMSE 的平均变化。错误率从 10% 升至 16% 对应增加 6 个百分点。该方法不随排行榜指标切换。**Which features matter?** Permutation importance measures the increase in classification error (percentage points) or RMSE. It is independent of the ranking metric.
- **改变一列时预测如何变化？** PDP 显示平均预测，ICE 显示各行预测。分类时可选择关注类别。高度相关的特征可能产生少见的取值组合。**How does changing one input affect predictions?** PDP summarizes individual ICE curves. Select a class to examine probabilities. Some combinations may be unrealistic.
- **某条记录为何得到这个结果？** 在 XGBoost 的 Tree SHAP 结果中选择测试行。正负贡献加到基准值上得到原始输出。分类的原始分数不能直接解读为概率。**Why this row?** XGBoost Tree SHAP adds signed contributions to the base value to recover the raw prediction. Classification uses raw margins. These plots describe model behavior and cannot establish causation.

## 预测与复现 · Predict and reproduce

在「独立预测」上传带目标列的训练表和特征列名匹配的测试表。选择目标列、任务类型和模型后，点击「生成预测」。测试表可省略目标列。结果预览至多 100 行，下载 CSV 可保留所有测试行。大结果的临时链接仅保留最近三次，服务关闭后失效。

In **Prediction**, upload a labeled training file and a test file with matching features. Select a target, task and models, then click **Generate predictions**. The test file can omit the target. Prediction shows up to 100 rows. Export the CSV to keep all test rows in source order. For large predictions only the three most recent temporary downloads are kept while the server is running.

历史实验可比较两次运行、恢复设置和导出 Python 或 R 脚本。历史记录含目标值、逐行预测和设置。重新关联原始表与自训权重后方可复现。置换重要性和部分依赖描述模型行为，不支持因果推断。

Use **Experiment history** to compare runs, restore settings and export scripts. Reattach the original table and external model files for reproduction. Feature importance and dependence curves describe model behavior. They do not establish causality.

## 条件均值区间 · Confidence intervals for conditional means

在「统计推断 · 不确定性量化」使用 [TabCUQ](https://arxiv.org/abs/2610.39558)。线性演示 U1 的真实条件均值为 μ(x) = x。可比较多个模型和多个上下文样本量，调整 wild bootstrap 次数和置信水平。演示曲线显示第一个上下文的逐点置信区间，覆盖率按独立抽样次数计算。真实回归数据可随机留出，或选择「指定行号」，勾选预览中的记录或输入 `2, 5, 8-10`。编号从表头后的第 1 条记录开始。抽样后需使用样本中的原始行号。指定行的目标可为空。所有配置共用这些记录，按输入顺序输出原表行号及区间上下限，留出行不参与拟合。条件均值未知，真实数据不报告覆盖率。请保持本地服务开启。

TabCUQ estimates pointwise intervals for the conditional mean. Compare models and context sizes with a chosen number of wild bootstrap draws. The U1 linear demo uses a known mean curve and reports empirical coverage across independently sampled contexts. For regression data, use a random holdout or **Choose row numbers**. Select rows in the preview or enter `2, 5, 8-10`. Row 1 is the first record after the header. Use source numbers present in the current sample. Selected targets may be missing. Every combination excludes these rows from fitting and reports confidence bounds in the requested order. Completed results remain available in history. Restarting the service clears pending jobs.

```python
from tabcompass import run_tabcuq
demo = run_tabcuq(scenario="U1", model=["kernel"], context_size=[25, 50],
                  bootstrap=20, repetitions=5, confidence=0.95)
```

These small counts are intended for a quick demonstration. Stable empirical coverage estimates require more independent samples and bootstrap draws.
