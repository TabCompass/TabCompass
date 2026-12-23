# TabCompass release procedure

The current channel is internal. Do not publish the private checkout, old archives, research data, model caches or build directories. The release script stages a short allowlist. The package license and third-party notices have separate scopes.

## Starter kit

For internal verification, run `python TabBench-demo/lightweight/build_release.py --starter-only --draft --out <new-directory>` from a clean, matching checkout. This produces one ZIP with Windows, macOS and Linux launchers, R shortcuts, an offline quick-start page and both packages. The manual installation commands run from `packages/`. Use `--cli-only` for a kit without shortcuts.

Before delivery, extract to a path with spaces, verify checksums, test a blank launch home, reopen while running, and confirm the service exits after inactivity. Test both entries on the target operating systems. Compare adding a model against a full run using identical data and settings. Check for unexpected downloads or surviving workers.

## Versions and evidence

- TabCompass 1.0 is the display name for the planned first release, `1.0.0`. Use `1.0.1` for a compatible fix and `1.1.0` for new compatible features. Document breaking changes and increase the major version for them.
- Use the version from `tabbench-python/pyproject.toml`. Update the matching R DESCRIPTION, CITATION.cff, wheel lookup in `R/engine.R`, starter scripts, notices and user guides. Check the packaged versions with `tabcompass version` and `tabcompass::tabcompass_version()`.
- Record the package version, exact model ID, adapter pins, task, device, checkpoint revision and hashes in a study record. Save `tabcompass version --json`, `tabcompass info MODEL --json`, the experiment settings and the relevant dependency lock for the machine.
- The catalog digest identifies the local definitions used by this build. It is not a signature or proof that a GPL, MIT, bespoke or gated model may be redistributed. An older receipt with no release ID is explicitly marked in CLI inspection. Do not infer the exact old model solely from the app version.

## Registering a new foundation model

1. Verify the publisher, release-specific code and weight terms, gated access and permitted deployment. Record how to test without distributing a checkpoint or copying upstream model cards. Review dependencies, helper code and pretraining overlap with proposed evaluation tables.
2. Assign a new workbench ID for a different weight release. Keep prior IDs working. Update `data/model_library.json` and `data/catalog_weights.json` and their R copies. Pin the upstream revision, exact file names, byte sizes and SHA-256 or supported Git blob hashes. The first-party adapters keep their pins in `_foundation_weights.py` and `kumo.py`. Never point a published release at a moving branch for its weights.
3. Register the task list, package requirements, device limits, runtime compatibility and input limits. For TabPFN, update `VERSIONS` and the default only after validation. Preserve the version-to-ID mapping for reproducibility. When a newer adapter is incompatible with an older one, use a separate compatible runtime group. Shared numerical layers remain immutable. Do not upgrade an existing incompatible group in place.
4. Mark regression inference or quantile support only when tested. Check the class order, probability sums, continuous target units, interval and quantile ordering, CPU/GPU fallbacks, offline execution and reuse. Verify a cold start, both tasks, cancellation while queued, partial failure and a warm restart. Run the existing benchmarks and R smoke tests. Use a disposable model cache for integration testing.
5. Update the bilingual help, platform guide and change log. Publish no external results or trained ensembles until permitted. Release a new package after testing. The end-user `update` command only applies registrations in the installed package.

## Local checks

Run from the project root. Use isolated temporary model, history and startup directories. No command below publishes to a registry.

```sh
python TabBench-demo/lightweight/check_release.py
python -m unittest discover -s tabbench-python/tests -v
python TabBench-demo/lightweight/build_release.py --cli-only --out <internal-directory>
python TabBench-demo/lightweight/check_release.py --public
```

The first check validates internal metadata. The last must fail on an internal build. Use a matching installed Python wheel for the tests, or point PYTHONPATH at the current source tree. The builder needs setuptools 77.0.3 or later and local R. For the R source package, install and run `R CMD check --no-manual` and `Rscript --vanilla tabbenchR/tests/smoke.R`. An optional `TABBENCH_TEST_CATALOG_UQ=lightgbm` exercises a previously installed adapter. Verify the ZIP checksums, absence of pretrained files and equality of the embedded R wheel and the CLI wheel. Verify both launch commands and idle shutdown.

## Public release is pending

Get approval from the owners of the original work, institutional collaborators and holders of incorporated material. Confirm author order, public email, repository, citation and contact details. Audit data, model terms and third-party notices. Choose a licence only after approval. Review the [Python packaging guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/), [CRAN policy](https://cran.r-project.org/web/packages/policies.html) and the [JOSS submission requirements](https://joss.readthedocs.io/en/latest/submitting.html). Check the names on the intended registries before making any public claim. Evaluate a separate CRAN layout for source and installation requirements. A passing internal check is insufficient for a public release.

Keep both files under version control in `TabBench-demo/lightweight/`. The old TabBench ledger `published.json` is read-only. Only `tabcompass-releases.json` determines whether a TabCompass version has already been recorded. Leave it empty until the first approved release. Drafts do not reserve versions.

For an approved final starter, replace `--draft` with `--record-release` in the starter command above. This creates the archive without overwriting a previous delivery and records its SHA-256 locally. Commit the updated TabCompass ledger with the release. Use a newer version for any later delivery. The build does not publish to a network service.
