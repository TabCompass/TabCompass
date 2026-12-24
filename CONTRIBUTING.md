# Working on TabCompass

Use an individual account and a topic branch. Describe the issue, tests and any differences across platforms. Keep rights confirmations and contact details outside the repository. Do not submit other people's code, data or weights without permission.

## Build and test both packages

Run these steps in an activated Python 3.12 environment from the checkout root. Put R and Rscript on PATH. The builder accepts R_HOME when R is installed elsewhere. On Windows, a standard R installation includes both executables under its bin directory. Install the required R packages in your development library.

```sh
python -m pip install "setuptools>=77.0.3" wheel ./tabbench-python
Rscript -e "install.packages(c('jsonlite','processx','shiny'), repos='https://cloud.r-project.org')"
python TabBench-demo/lightweight/check_release.py
python TabBench-demo/lightweight/build_release.py --starter-only --draft --out dist
python tools/check_starter.py dist
```

Use a fresh output directory. The check expects one `TabCompass-*-Start.zip` there. Run it only on your own trusted build. It checks six launchers, unpacks the wheel in a temporary folder, installs the R package in a temporary library, and runs both scripts in [examples](examples). The examples compare CPU models on Iris and score a predictive distribution on Auto MPG. They need no optional weights.

The R archive in the extracted starter's `packages/` directory contains the matching wheel. See [R setup](tabbenchR/README.md). The Git checkout omits generated wheels and installers. Drafts are for local verification only. The build leaves the version ledger unchanged.

## Tests

```sh
python -m unittest discover -s tabbench-python/tests -v
```

The [GitHub workflow](.github/workflows/checks.yml) runs a smaller set on Windows, macOS and Linux when triggered manually or by a pull request to main. It never publishes packages. For new models, follow the [model update notes](tabbench-python/docs/model-updates.md). For release review, use the [release guide](tabbench-python/docs/release.md).

## TestPyPI

Open [Publish Python to TestPyPI](https://github.com/TabCompass/TabCompass/actions/workflows/publish-pypi.yml) and choose **Run workflow** on `main`. Leave the upload box unchecked to validate the source archive, install its wheel in a clean environment and run an Iris comparison. Check it to upload those two files to TestPyPI after validation.

Publishing a GitHub Release with a matching version tag such as `v1.2.3` also triggers a TestPyPI upload. A push or a pull request does not. Use a fresh version for each upload. If the same version was already tested, check the existing TestPyPI files before retrying a duplicate-file error.

The [workflow](.github/workflows/publish-pypi.yml) uses the `testpypi` environment and OpenID Connect only for the upload job. Keep its filename and environment aligned with the TestPyPI trusted publisher. The target is fixed to TestPyPI. No production publishing credentials are needed.
