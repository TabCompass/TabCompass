# TabCompass 1.0

[English](README.md) · [Python](tabbench-python/README.md) · [R](tabbenchR/README.md) · [版本记录](tabbench-python/docs/CHANGELOG.md)

**用自己的表格比较模型。** 选定要预测的列，比较各模型在留出样本上的表现，再逐行查看哪些记录预测有误。Python 界面和 R Shiny 界面共用本地计算引擎，都支持中文和英文。

> **内部试用 · 1.0.0**  
> 使用范围见[内部许可声明](LICENSE)。请仅在获准范围内使用源码和安装包。反馈问题时请使用示例数据，避免分享个人信息。

![使用鸢尾花数据比较模型的中文界面](docs/images/overview-zh.png)

## 第一次运行

已获得内部启动包的用户，请完整解压 ZIP。Windows、macOS 和 Linux 分别打开 `Start Windows.cmd`、`Start macOS.command` 和 `Start Linux.sh`。要打开 R 界面，请使用 `R/` 目录下对应的启动文件。首次安装依赖需要联网。

**从仓库安装**时，建议用带 pip 和 venv 的 64 位 CPython 3.12，支持 3.10–3.13。打开仓库根目录，在终端运行下方命令。请按本地路径安装到独立环境。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\tabbench-python
.\.venv\Scripts\python.exe -m tabcompass run
```

**macOS 和 Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ./tabbench-python
.venv/bin/python -m tabcompass run
```

**R 入口**需要 R 4.1 或更高版本及 Python。请先按[构建说明](CONTRIBUTING.md#build-and-test-both-packages)生成含配套引擎的 R 源码包，再按 [R 安装说明](tabbenchR/README.md)操作。

打开工作台，切换到中文。选择 **鸢尾花品种**，保留目标列 `Species`，点击 **运行评估**。默认方法使用 CPU，无需下载模型。选一条测试记录，核对各模型预测的品种和实际品种。比较多个模型后，如需对外报告泛化性能，请另留一份独立数据做最终验证。

## 命令行分析

激活安装时使用的 Python 环境后，可以直接运行以下命令。使用启动包时，请先按[命令行说明](TabBench-demo/lightweight/INSTALL-CLI.md)设置当前终端。

```sh
tabcompass help evaluate
tabcompass datasets
tabcompass evaluate iris --models linear tree knn
tabcompass uq uci_9 --method split-conformal --rows 1,3,7
tabcompass uq uci_9 --method tabcuq --context-size 100 --bootstrap 20 --rows 1,3,7
tabcompass history --limit 5
```

分析自己的表格时，先用 `tabcompass inspect sales.csv` 确认列名，再运行下例。把文件、目标列和要排除的列换成自己的。分类任务用 `--task classification`。评估单份数据用 evaluate，已有训练和测试两个文件时用 predict。

```sh
tabcompass evaluate --file sales.csv --target price --task regression --ignore order_id --predictions --output results.json
tabcompass predict --train train.csv --test test.csv --target price --task regression --output predictions.json
```

默认仅在屏幕显示结果。加 `--json` 输出 JSON，加 `--output` 保存为新文件，加 `--predictions` 会在 JSON 中包含逐行测试结果。命令行分析不会自动写入工作台历史。`history` 只读本机记录。

Python 导入、R 包名和命令均为 `tabcompass`。本版沿用已有模型路径和历史记录，无需手动搬迁。保留原来的存储环境变量。安装新版不会卸载其他环境中的旧程序。内部试用请按本地路径安装。

## 教程与反馈

[中文图文教程](https://tabcompass.github.io/zh/workbench.html) · [English guide](https://tabcompass.github.io/workbench.html)

在线教程可能与当前版本存在差异，操作步骤以应用内的「使用说明」为准。有仓库访问权限的用户可在 [GitHub Issues](https://github.com/TabCompass/TabCompass/issues) 报告问题或建议新功能。学术合作、安全或隐私问题，以及无法访问仓库时的反馈，请联系 [nofish@zju.edu.cn](mailto:nofish@zju.edu.cn)。请勿附上原始数据、密钥或模型权重。

## 接下来可以做什么

| 目标 | 对应入口 |
| --- | --- |
| 比较分类或回归模型 | [Python 示例](examples/quickstart.py) · [R 示例](examples/quickstart.R) · [线性堆叠](tabbench-python/docs/stacking.md) |
| 预测新样本 | [工作台使用说明](tabbench-python/docs/workbench.md) · [导入自己的模型](tabbench-python/docs/custom-models.md) |
| 估计区间 | 关心相同条件下的平均结果时用 TabCUQ。关心单个新观测值的可能范围时用 Split Conformal。 |
| 了解运行条件 | [模型下载与使用条款](tabbench-python/docs/RESOURCE_ACCESS.md) · [系统兼容性](tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md) |

目录收录 42 个模型条目（含 19 个基础模型版本）、10 个内置数据集和 63 个外部数据集。可选权重和外部数据集需按各自条款另行获取。详见[第三方材料说明](THIRD_PARTY.md)、[问题反馈](SECURITY.md)和[发布前清单](docs/release-checklist.md)。
