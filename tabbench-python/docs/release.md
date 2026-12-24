# Building TabCompass locally

Run the following commands from a source checkout with R and Python build tools available. Use a new output directory. These commands create local archives only.

~~~sh
python TabBench-demo/lightweight/check_release.py
python TabBench-demo/lightweight/build_release.py --draft --out dist
~~~

## Versions and evidence

- TabCompass 1.0 is the display name for the first release, `1.0.0`. Use `1.0.1` for a compatible fix and `1.1.0` for new compatible features. Document breaking changes and increase the major version for them.
- Use the version from `tabbench-python/pyproject.toml`. Update the matching R DESCRIPTION, CITATION.cff, wheel lookup in `R/engine.R`, starter scripts, notices and user guides. Check the packaged versions with `tabcompass version` and `tabcompass::tabcompass_version()`.
- Record the package version, exact model ID, adapter pins, task, device, checkpoint revision and hashes in a study record. Save `tabcompass version --json`, `tabcompass info MODEL --json`, the experiment settings and the relevant dependency lock for the machine.
- The catalog digest identifies the local definitions used by this build. It is not a signature or proof that a GPL, MIT, bespoke or gated model may be redistributed. An older receipt with no release ID is explicitly marked in CLI inspection. Do not infer the exact old model solely from the app version.

## Registering a new foundation model

1. Verify the publisher, release-specific code and weight terms, gated access and permitted deployment. Record how to test without distributing a checkpoint or copying upstream model cards. Review dependencies, helper code and pretraining overlap with proposed evaluation tables.
2. Assign a new workbench ID for a different weight release. Keep prior IDs working. Update `data/model_library.json` and `data/catalog_weights.json` and their R copies. Pin the upstream revision, exact file names, byte sizes and SHA-256 or supported Git blob hashes. The first-party adapters keep their pins in `_foundation_weights.py` and `kumo.py`. Never point a published release at a moving branch for its weights.
3. Register the task list, package requirements, device limits, runtime compatibility and input limits. For TabPFN, update `VERSIONS` and the default only after validation. Preserve the version-to-ID mapping for reproducibility. When a newer adapter is incompatible with an older one, use a separate compatible runtime group. Shared numerical layers remain immutable. Do not upgrade an existing incompatible group in place.
4. Mark regression inference or quantile support only when tested. Check the class order, probability sums, continuous target units, interval and quantile ordering, CPU/GPU fallbacks, offline execution and reuse. Verify a cold start, both tasks, cancellation while queued, partial failure and a warm restart. Run the existing benchmarks and R smoke tests. Use a disposable model cache for integration testing.
5. Update the bilingual help, platform guide and change log. Publish no external results or trained ensembles until permitted. Release a new package after testing. The end-user `update` command only applies registrations in the installed package.

