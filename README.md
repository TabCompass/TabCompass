# TabBench 1.0

[简体中文](README.zh-CN.md) · [Python](tabbench-python/README.md) · [R](tabbenchR/README.md) · [Changes](tabbench-python/docs/CHANGELOG.md)

**Compare models on your own table.** Select a target column, compare predictions on held-out rows and inspect where the models disagree. The Python interface and R Shiny app share a local engine. Both support English and Chinese.

> **Private evaluation · 1.0.0**  
> Access is limited to authorized testers. The [internal notice](LICENSE) applies. Please keep the source, screenshots of private data and builds within the approved group.

![A local comparison of models predicting iris species](docs/images/overview-en.png)

## Run a first comparison

With an internal starter ZIP, extract the entire folder and open `Start Windows.cmd`, `Start macOS.command` or `Start Linux.sh`. For Shiny, use the matching launcher inside `R/`. The first launch needs internet access to install dependencies.

**From this repository** use standard 64-bit CPython 3.10–3.13 with pip and venv. Python 3.12 is recommended. Run the commands from the root of the checkout. The [`tabbench` project on PyPI](https://pypi.org/project/tabbench/) is a different project. Install this repository by path in a dedicated environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\tabbench-python
.\.venv\Scripts\python.exe -m tabbench run
```

**macOS and Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ./tabbench-python
.venv/bin/python -m tabbench run
```

**R 4.1 or later** also requires Python. The [build instructions](CONTRIBUTING.md#build-and-test-both-packages) generate the R archive with its matching engine. Follow the [R installation guide](tabbenchR/README.md) once you have the archive.

Choose **Iris species**, keep `Species` as the target and click **Run comparison**. The default methods work on CPU with no model download. Inspect a test row and compare the predicted species with the observed one. A single split illustrates the workflow. Reserve separate data for a final estimate after model selection.

## Explore further

| Goal | Where to start |
| --- | --- |
| Compare classification or regression models | [Python example](examples/quickstart.py) · [R example](examples/quickstart.R) · [Stacking](tabbench-python/docs/stacking.md) |
| Inspect predictions by row | [Workbench guide](tabbench-python/docs/workbench.md) · [Import a model](tabbench-python/docs/custom-models.md) |
| Quantify uncertainty | TabCUQ estimates a confidence interval for the conditional mean. Split conformal gives a prediction interval for a new outcome. |
| Check availability | [Model access and downloads](tabbench-python/docs/RESOURCE_ACCESS.md) · [Supported platforms](tabbench-python/src/tabbench/data/PLATFORM_SUPPORT.md) |

The catalog lists 42 model entries including 19 foundation model versions, 10 bundled datasets and 63 external datasets. Optional model weights and external datasets are acquired separately under their own terms. See [third-party materials](THIRD_PARTY.md), [reporting guidance](SECURITY.md) and the [release checklist](docs/release-checklist.md).
