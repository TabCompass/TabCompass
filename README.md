# TabCompass 1.0

🌐 **English** &nbsp; | &nbsp; [**切换到简体中文 →**](README.zh-CN.md)

[Python](tabbench-python/README.md) · [R](tabbenchR/README.md) · [Changes](tabbench-python/docs/CHANGELOG.md) · [MIT](LICENSE)

**Compare models on your own table.** Select a target column, compare predictions on held-out rows and inspect where the models disagree. The Python interface and R Shiny app share a local engine. Both support English and Chinese.

## 🚀 Quick Start

### 1. [Download TabCompass 1.0](https://github.com/TabCompass/TabCompass/releases/download/v1.0.0/TabCompass-1.0.0-Start.zip)

The same `TabCompass-1.0.0-Start.zip` works on Windows, macOS and Linux. Stay online the first time you launch it so TabCompass can install its dependencies.

### 2. Extract the ZIP and launch

Extract the entire ZIP. Open the `TabCompass-1.0.0` folder and double-click the file for your system.

| System | Double-click |
| --- | --- |
| Windows | `Start Windows.cmd` |
| macOS | `Start macOS.command` |
| Linux | `Start Linux.sh` |

For **R Shiny**, open the file with the same name inside `R/`. If Linux opens the script as text, open a terminal in the folder containing the script and run `sh "Start Linux.sh"`.

### 3. Run your first comparison

In **Evaluation**, choose **Iris species**, keep `Species` as the target and click **Run comparison**. The default models run on CPU without any model downloads. Open **Predictions** to see which flowers each model misclassified.

When comparing models on your own data, keep a separate test set for a final check after selecting a model.

## Install from source

For a manual installation, use 64-bit CPython 3.10–3.13 with pip and venv. Python 3.12 is recommended. Run the commands below from the repository root to create a dedicated environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\tabbench-python
.\.venv\Scripts\python.exe -m tabcompass run
```

**macOS and Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ./tabbench-python
.venv/bin/python -m tabcompass run
```

**R 4.1 or later** also requires Python. The [build instructions](CONTRIBUTING.md#build-and-test-both-packages) generate the R archive with its matching engine. Follow the [R installation guide](tabbenchR/README.md) once you have the archive.

## Command-line analysis

Activate the Python environment used for installation. If you have a starter ZIP, follow the [terminal setup instructions](TabBench-demo/lightweight/INSTALL-CLI.md) first.

```sh
tabcompass help evaluate
tabcompass datasets
tabcompass evaluate iris --models linear tree knn
tabcompass uq uci_9 --method split-conformal --rows 1,3,7
tabcompass uq uci_9 --method tabcuq --context-size 100 --bootstrap 20 --rows 1,3,7
tabcompass history --limit 5
```

Run `tabcompass inspect sales.csv` to check your column names. Replace the file name, target and excluded column in this example. Use evaluate for a single file or predict for separate training and test files. For classification, use `--task classification`.

```sh
tabcompass evaluate --file sales.csv --target price --task regression --ignore order_id --predictions --output results.json
tabcompass predict --train train.csv --test test.csv --target price --task regression --output predictions.json
```

Use `--json` for machine-readable stdout or `--output` for a new file. Adding `--predictions` includes individual test results in the JSON. CLI runs do not automatically enter workbench history. The `history` command is read-only.

The Python import, R package and command are all named `tabcompass`. Existing storage settings, model paths and history remain in use. Keep any previously configured storage environment variables. Installing this package leaves other installations intact.

## Guides and feedback

[Illustrated guide](https://tabcompass.github.io/workbench.html) · [中文图文教程](https://tabcompass.github.io/zh/workbench.html)

The website may describe a different build. Use the in-app **Guide** for this installation. You can [report bugs and suggest features](https://github.com/TabCompass/TabCompass/issues). For research enquiries, private reports or feedback without repository access, email [Yuebei Shi](mailto:nofish@zju.edu.cn). Please leave out private data, credentials and weights.

## Explore further

| Goal | Where to start |
| --- | --- |
| Compare classification or regression models | [Python example](examples/quickstart.py) · [R example](examples/quickstart.R) · [Stacking](tabbench-python/docs/stacking.md) |
| Predict new rows | [Workbench guide](tabbench-python/docs/workbench.md) · [Import a model](tabbench-python/docs/custom-models.md) |
| Quantify uncertainty | TabCUQ estimates a confidence interval for the conditional mean. Split conformal gives a prediction interval for a new outcome. |
| Check availability | [Model access and downloads](tabbench-python/docs/RESOURCE_ACCESS.md) · [Supported platforms](tabbench-python/src/tabcompass/data/PLATFORM_SUPPORT.md) |

The catalog lists 42 model entries including 19 foundation model versions, 10 bundled datasets and 63 external datasets. Optional model weights and external datasets are acquired separately under their own terms. See [third-party materials](THIRD_PARTY.md), [reporting guidance](SECURITY.md) and the [release notes](https://github.com/TabCompass/TabCompass/releases/tag/v1.0.0).
