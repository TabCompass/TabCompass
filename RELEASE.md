# TabCompass 1.0

🌐 **English** &nbsp; | &nbsp; [**切换到简体中文 →**](https://github.com/TabCompass/TabCompass/blob/main/releases/v1.0.0.zh-CN.md)

## 🚀 Quick Start

**[Download TabCompass 1.0 for Windows, macOS and Linux](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Start.zip)**

Extract the entire ZIP and open the `TabCompass-1.0.0` folder. For Python, double-click the launcher below. For R Shiny, open the file with the same name inside `R/`.

| System | Double-click |
| --- | --- |
| Windows | `Start Windows.cmd` |
| macOS | `Start macOS.command` |
| Linux | `Start Linux.sh` |

If Linux opens the script as text, open a terminal in the script’s folder and run `sh "Start Linux.sh"`.

**First launch.** Stay online to install missing dependencies. Both interfaces use 64-bit Python 3.10–3.13 with pip and venv. We recommend Python 3.12. R Shiny also requires R 4.1 or later.

**Try a comparison.** In **Evaluation**, choose **Iris species**, keep `Species` as the target and click **Run comparison**. The default models run on CPU without any model downloads.

## ✨ Features

- Compare classification and regression models on held-out data. Review individual predictions alongside the observed values.
- Upload separate training and test files to predict new rows.
- Estimate confidence intervals for the conditional mean with TabCUQ or prediction intervals for individual outcomes with Split Conformal.

## 📦 Downloads

The starter includes ten example datasets. Pretrained weights are available separately from model providers. Some models require extra dependencies, sign-in or approval.

| File | When to use it |
| --- | --- |
| [**TabCompass-1.0.0-Start.zip**](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Start.zip) | **Recommended.** Launch either interface on any of the three systems. |
| [tabcompass-1.0.0-py3-none-any.whl](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/tabcompass-1.0.0-py3-none-any.whl) | Install the Python package with pip. |
| [tabcompass-1.0.0.tar.gz](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/tabcompass-1.0.0.tar.gz) | Build the Python package from source. |
| [tabcompass_1.0.0.tar.gz](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/tabcompass_1.0.0.tar.gz) | Install the R source package with the matching Python engine. |
| [TabCompass-1.0.0-Source.zip](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Source.zip) | Build both packages and explore the examples. |
| [SHA256.txt](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/SHA256.txt) | Verify the five downloads above. |

## 📖 Documentation

[Illustrated guide](https://tabcompass.github.io/workbench.html) · [Command-line installation](https://github.com/TabCompass/TabCompass/blob/v1.0.0/TabBench-demo/lightweight/INSTALL-CLI.md) · [Report an issue](https://github.com/TabCompass/TabCompass/issues)

Keep credentials, private datasets, model weights and experiment records out of public issues. For sensitive reports, contact [Yuebei Shi](mailto:nofish@zju.edu.cn).

## License

TabCompass code is available under the [MIT License](https://github.com/TabCompass/TabCompass/blob/v1.0.0/LICENSE). Models, datasets and dependencies have their own [third-party terms](https://github.com/TabCompass/TabCompass/blob/v1.0.0/THIRD_PARTY.md).
