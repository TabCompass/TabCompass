# TabCompass 1.0.0 · 快速开始 / Quick start

**MIT**  请先阅读 LICENSE 和 authorizations.md。Review LICENSE and authorizations.md before use.

## 中文

解压整个文件夹，选择下列一个入口即可。启动器会查找已有的 64 位 [Python](https://www.python.org/downloads/) 3.10–3.13（含 venv、ensurepip）。找不到可用版本时，可按 Y 下载 TabCompass 专用 Python 3.12。首次准备依赖需要联网，预训练模型按需另行下载。

| 使用方式 | 操作 |
| --- | --- |
| Windows | 双击 `Start Windows.cmd`。若出现系统提示，请先确认文件来自可信来源。 |
| macOS | 访达中双击 `Start macOS.command`。如果 macOS 拦截了来自网络的文件，请核实来源并参阅 [Apple 指引](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac)。 |
| Linux | 选择在终端中运行 `Start Linux.sh`。若文件管理器只打开文本，在解压后的目录运行 `sh "Start Linux.sh"`。 |
| R / RStudio | 打开 `R` 子目录，运行对应系统的启动文件。优先使用已有的 [R](https://cran.r-project.org/) 4.1 或更高版本。若未找到，输入 S 选择本机 Rscript，或输入 D 安装 TabCompass 专用 R 和 Shiny（约数百 MB）。按回车取消。 |

同版本复测请解压到新目录，导出未保存的结果并退出旧工作台。若访达提示无法验证开发者，请先核实来源并阅读 Apple 指引。仅在确认可信后，才可在解压目录打开终端，运行 `/bin/sh "./Start macOS.command"`（Python）或 `/bin/sh "./R/Start macOS.command"`（R）。请保留系统安全设置。如果系统报告恶意软件或文件已损坏，请停止运行。

两个入口共用 TabCompass 专用 Python 虚拟环境。R 依赖按版本和平台单独存放，不写入个人包库。Linux 使用已有 R 时可能需要系统编译工具。请保留完整的解压目录。手动安装或指定解释器请参阅 [INSTALL-CLI.md](INSTALL-CLI.md)。

**追加模型**　评估完成后点击「添加模型」，保留已有选择并加入新模型。返回评估页，确认显示的复用数量。需要重新评估全部模型时取消勾选。再次打开软件后，从「历史实验」恢复设置，上传的数据需重新选择原文件。对相同数据、划分和模型设置，系统复用已保存的预测，更新排名和组合权重。首次开启堆叠可能需要补算折外预测。旧记录如只保存了单个模型的最终结果，可选择「仅比较单个模型」。历史记录中的实验保持不变。

使用期间请保留终端窗口。再次启动会重启空闲的工作台。训练、下载或写入文件时请等待任务完成。若无法检查旧版状态，请先保存临时预测并在旧版中选择「退出」。升级保留已下载的模型和历史实验。

TabCUQ 与预测评估共用资源库。可用于区间估计的回归模型标有 UQ。设备选「自动」时，如出现显存不足等 GPU 错误，程序会先释放该任务的资源，再在剩余时限内用 CPU 重试一次。部分模型失败时，仍可查看成功的结果。

1. 默认以英文打开，可在页首切换到中文。点击「运行评估」，在「模型排名」选择排名依据。分类同时显示六项指标，回归可切换点预测和分布预测。默认比较线性模型、决策树和 K 近邻，并拟合一个传统方法堆叠。三者不需要下载权重。
2. 使用自己的数据时，上传带表头的文件，确认任务和目标列。取消选择编号和预测时未知的列。预测未来时请在「高级设置」中按时间划分。
3. 打开「资源库 → 模型库」准备更多模型。选择任务并查看对应的安装要求和使用条款。可自动准备的模型提供安装或下载按钮，已有文件可直接选择导入。模型运行在本机。
4. 同时选择至少两种可用传统方法和两种可用基础模型。自动模式会分别训练传统方法组、基础模型组和全部模型组三个堆叠。查看「堆叠权重与调参结果」，用测试集结果比较表现。
5. 在「统计推断」中选择区间估计方法。TabCUQ 估计条件均值的置信区间。Split Conformal 基于独立的校准样本估计新观测的预测区间。选择真实回归数据后，可在「计算区间的记录」中选择「指定行号」，勾选记录或输入 `2, 5, 8-10`。表头后的首条数据为第 1 行。指定行不参与拟合或校准。
6. 训练时可浏览资源库和使用说明。完成后点击「查看评估结果」。所有指标默认勾选，可在排名菜单切换指标，无需重新训练。
6. 真实结果与预测值会保存在本机历史实验中。含敏感信息的实验可自行删除。模型拟合限时按轮及每个任务分别计算。

若 Mac 上的 XGBoost 报错，请先展开模型库中的「本机环境」。Apple Silicon 应优先选原生 arm64 Python。仅当错误提示缺少 `libomp.dylib` 时，在匹配的 Homebrew 环境执行 `brew install libomp` 并重试。其他原因请根据显示的诊断处理。参阅 [平台说明](../../tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md)。

## English

Extract the whole folder. TabCompass checks for standard 64-bit [Python](https://www.python.org/downloads/) 3.10–3.13 with venv and ensurepip. If none is usable, press Y to install private Python 3.12. Initial setup needs internet access. Pretrained weights are optional.

- **Windows** — Open `Start Windows.cmd`.
- **macOS** — Double-click `Start macOS.command` in Finder. If blocked, verify the source and review [Apple’s guidance](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac). For a retest, extract into a new folder, export unsaved results and quit the previous workbench. If Finder cannot verify the developer, verify the source and review Apple’s guidance. Only for a trusted copy, open Terminal in the extracted folder and run `/bin/sh "./Start macOS.command"` (Python) or `/bin/sh "./R/Start macOS.command"` (R). Keep system protections enabled. Stop if macOS reports malware or damage.
- **Linux** — Choose Run in Terminal for `Start Linux.sh`. If your file manager opens it as text, use `sh "Start Linux.sh"` in the extracted folder.
- **R or RStudio** — Open the corresponding launcher inside the `R` folder. TabCompass looks for [R](https://cran.r-project.org/) 4.1 or newer. If needed, enter S to select an existing Rscript, D to install private R and Shiny (several hundred MB), or press Enter to cancel.

Both launchers share a private Python virtual environment. R packages go into a TabCompass library for the selected R version and platform. Linux builds may need system development tools. Keep the folder intact. See [INSTALL-CLI.md](INSTALL-CLI.md) for manual setup or custom interpreter paths.

**Add another model** — Choose Add models in the results. Keep the original selection and add the new model. Check the reuse count before running, or uncheck the option for a fresh run. After restarting, restore the settings from Experiment history and reselect the original file for uploaded data. For compatible data, splits and model settings, TabCompass reuses saved predictions and updates rankings and combination weights. Enabling stacking may require computing missing out-of-fold predictions. For older results with only final predictions, choose Compare individual models only. The original experiment stays in history.

Keep the terminal open. Starting again restarts an idle workbench. Wait for training, downloads and file writes to finish. If an older version cannot report its status, export temporary predictions and select Exit before updating. Saved experiments and downloaded models are kept.

TabCUQ shares the library with prediction evaluation. Look for the UQ label on compatible regression models. With Auto selected, a GPU memory or device error releases the worker and triggers one CPU retry within the remaining time. If some models fail, you can still open the successful results.

1. The workbench opens in English. Choose **Run comparison**, then select a metric under **Model ranking**. Linear models, a decision tree, nearest neighbors and an automatic stack run without optional downloads.
2. For your own data, check the task, target and features. Exclude identifiers and information unavailable when predicting. Use time-based splitting for future data.
3. Use **Library → Models** to set up optional models or import local files. Check requirements and access terms. If XGBoost reports a missing `libomp.dylib` on Mac, check your Python architecture and see [platform support](../../tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md).
4. Select two eligible classical methods and two eligible foundation models to compare three stacks. Open **Stacking weights and tuning results** to inspect how they were fitted. A model time limit covers each fit and its out-of-fold batch separately for each split.
5. For the conditional mean, choose TabCUQ. For a new observation, choose Split Conformal, which sets the interval width from separate calibration rows. With real regression data, choose **Rows for intervals → Choose row numbers**. Select records or enter `2, 5, 8-10`. The first record after the header is row 1. Selected rows are excluded from fitting and calibration.
6. Browse the library or guide during training. Select **View results** when the run finishes. All metrics are selected by default. Change **Rank by** to compare them without refitting.
6. Observed targets and results are saved locally. Delete sensitive entries from experiment history.

[完整说明 · Guide](../../tabbench-python/docs/workbench.md) · [方法 · Methods](../../tabbench-python/docs/stacking.md) · [自训模型 · Custom models](../../tabbench-python/docs/custom-models.md) · [下载与许可 · Access and licences](../../tabbench-python/docs/RESOURCE_ACCESS.md) · [数据来源 · Data sources](../../tabbench-python/src/tabcompass/data/ATTRIBUTION.md) · [校验值 · Checksums](../../RELEASE.md)
