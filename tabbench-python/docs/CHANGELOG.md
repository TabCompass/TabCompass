# TabCompass · 内部试用 · Internal evaluation

## 1.0.0

- Isolate backend-specific packages for new TabICL, TabDPT, Kumo and TabM installations.
- Share compatible local engines across the R and Python entry points. Keep model weights and saved experiments independent of the application.
- Validate local updates before switching. Refuse busy restarts and retain the previous application for recovery. No online updater.
- Protect published version numbers and refuse overwrites.

- 同一份内部试用包含 Python 和 R。双击启动器会重启同一存储目录中的工作台。进度条平滑显示预计进度，另列实际完成步骤。
- The internal kit contains Python and R. Double-clicking a launcher restarts workbenches sharing its storage. Estimated progress moves smoothly alongside confirmed step counts.
- 独立的诊断图和模型解释入口、单文件模型导入及按模型汇总的实测覆盖率。默认调参仅使用当前折的训练标签。
- Separate diagnostic and interpretation controls, one file picker for imports and observed coverage by model. Automatic tuning uses only the current split's training labels.

## 0.17.0

- 资源库仅保留 10 份随包示例和 63 份 UCI 数据。10 个预训练版本可自动获取，其余 12 个使用已获授权的本机文件。网页、命令行、R 和 Python 使用同一套规则。
- Keep 10 bundled examples and 63 UCI entries. Ten pretrained releases support automatic downloads and 12 require authorized local files across the web interface, CLI, R and Python.

- 按组收起模型，在排名中勾选或全选指标。调整独立预测、评估进度、区间对比与解释结果的展示。真实数据的 TabCUQ 保留指定行号，仅报告条件均值区间。
- 新增可选的下载来源检查。区分安装依赖、从发布方下载、核对受限用途和手动导入。移除两个未确认授权的 OpenML 直链。
- 按系统和模型判断设备支持。部分模型可在 Apple 芯片上检查 MPS。保留符合条件的 0.16.0 预测和折外结果。

- Collapse model groups, choose comparison columns or select all metrics. Clarify prediction previews, progress, intervals and model explanations. Preserve selected source rows for TabCUQ on real data.
- Check download endpoints on request. Distinguish software, publisher downloads, use restrictions and authorized imports. Replace two uncertain direct data downloads with source pages.
- Check acceleration per platform and model, including optional Apple GPU (MPS) checks. Retain compatible saved predictions and cross-fits from 0.16.0.

## 0.16.0

- Windows、macOS 和 Linux 共用一个启动包。解压后选择当前系统的启动文件，R 入口位于 R 子目录。首次使用安装核心依赖，预训练权重按需准备。
- 支持向已有实验追加模型。数据和训练设置相符时，复用成功的测试集预测和已有折外预测，重新计算组合、排名和推荐。原实验独立保留。
- 本地历史对额外的预测缓存设置容量上限，并在删除实验后释放未被其他实验引用的记录。旧版 0.15.0 中兼容的单模型结果也可以继续比较。

- One starter ZIP for Windows, macOS and Linux, with separate R shortcuts and the original command-line workflow. The engine and launchers contain no pretrained weights.
- Extend an existing comparison in either interface or pass an earlier result to the Python or R API. Reuse successful held-out and out-of-fold predictions on matching inputs. Recompute combinations, metrics and recommendations. Preserve previous experiments.
- Limit extra local prediction data, share identical entries across experiments and remove unreferenced entries on history deletion. Earlier history can still be viewed. Compatible 0.15.0 final predictions support individual comparisons without stacked or averaged combinations.

## 0.15.0

- 模型库、命令行和 R/Python 的 `prepare_model` 默认准备全部支持的任务。复用已有文件，按任务反馈结果，支持单任务重试。  
  Both supported tasks are selected by default. Review the plan, reuse ready files and retry missing tasks.
- 增加 `help`、`info`、`version`、`versions`、`doctor` 和固定版本的 `update`。  
  Inspect local versions, model terms and installation plans before changing anything.
- 回归排名和调参可用 Pearson r²（`pearson_r2`，0–1）。使用旧指标的脚本需手动更新参数。切换排名指标时，摘要和 CSV 展示名次同步。历史预测按需重算，原始记录保留。  
  Regression ranking and tuning now use `pearson_r2` for squared correlation (0–1). Update scripts that used the retired `r_squared` metric. The ranking summary and CSV follow the selected metric. Saved predictions are rescored in memory.
- 默认包保留 10 份随包数据、6 份本机 R 示例和 72 条外部记录。Tree Cover 改为外部导入。  
  Tree Cover is now external. No pretrained weights or model environments are included.
- 项目仅供内部试用。R 与 Python 版本及数据一致性在构建时检查。  
  Internal use only. The build checks matched versions, data and notices across both packages.
