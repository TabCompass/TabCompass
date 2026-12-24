# TabCompass 1.0

[快速开始](#中文) · [Illustrated guide](https://tabcompass.github.io/workbench.html) · [Report an issue](https://github.com/TabCompass/TabCompass/issues)

**Download [TabCompass-1.0.0-Start.zip](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Start.zip)** for Windows, macOS or Linux. Extract the entire ZIP. Choose the launcher for your system in the top folder for Python or in `R/` for R Shiny.

| System | Launcher |
| --- | --- |
| Windows | `Start Windows.cmd` |
| macOS | `Start macOS.command` |
| Linux | `Start Linux.sh` |

Compare models on a held-out test set, inspect individual predictions, and predict on your own tables. TabCUQ estimates confidence intervals for the conditional mean. Split conformal produces prediction intervals for individual outcomes.

Setup needs internet access for missing dependencies. Use 64-bit Python 3.10–3.13 with pip and venv, preferably 3.12. The R interface also requires R 4.1 or later. Optional models may require additional dependencies, credentials or permission. The starter contains ten example datasets and no pretrained weights.

## 中文

**[下载三系统通用启动包](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Start.zip)**，完整解压后按上表启动。顶层打开 Python 界面，`R/` 目录打开 R Shiny 界面。首次启动需要联网安装缺少的依赖，推荐使用 64 位 Python 3.12。R 入口还需要 R 4.1 或更高版本。

可以直接用内置数据比较模型，也可以导入自己的训练集和测试集。TabCUQ 估计条件均值的置信区间，Split Conformal 给出单条观测的预测区间。基础模型权重需从各发布方另行获取，部分模型需要登录或申请授权。[中文图文教程](https://tabcompass.github.io/zh/workbench.html)

## Files / 文件

| Asset | Use / 用途 |
| --- | --- |
| `TabCompass-1.0.0-Start.zip` | Both interfaces and all six launchers / 双界面、六个启动入口 |
| `tabcompass-1.0.0-py3-none-any.whl` | Python wheel / Python 安装包 |
| `tabcompass-1.0.0.tar.gz` | Python source / Python 源码 |
| `tabcompass_1.0.0.tar.gz` | R source with the same Python engine / 内含配套引擎的 R 源码包 |
| `TabCompass-1.0.0-Source.zip` | Buildable source and examples / 可构建源码及示例 |
| `SHA256.txt` | SHA-256 checksums of the five files above / 以上五份文件的校验值 |

[Terminal installation / 命令行安装](https://github.com/TabCompass/TabCompass/blob/v1.0.0/TabBench-demo/lightweight/INSTALL-CLI.md) · [MIT licence / 软件许可](https://github.com/TabCompass/TabCompass/blob/v1.0.0/LICENSE) · [Third-party terms / 第三方条款](https://github.com/TabCompass/TabCompass/blob/v1.0.0/THIRD_PARTY.md)

Keep credentials, private datasets, weights and experiment records out of public issues. For sensitive reports contact [Yuebei Shi](mailto:nofish@zju.edu.cn). 请勿公开上传私有数据、账户凭据、模型权重或实验记录。
