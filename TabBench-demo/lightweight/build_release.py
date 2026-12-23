"""Build TabCompass starter files and a clean source tree without distributing model weights.

Run from a checkout with Python (setuptools >= 77.0.3 and wheel) and R. The
--from-built option repackages prebuilt distributions after consistency checks.
All work takes place in a temporary staging directory. No network calls.
"""
import argparse
from csv import DictReader
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
from check_release import PROFILE, check, github_profile, version
VERSION = version(ROOT)
# published.json is the original TabBench archive. Never reuse its version space.
LEDGER = HERE / "tabcompass-releases.json"
NAME = "TabCompass-" + VERSION
WHEEL = f"tabcompass-{VERSION}-py3-none-any.whl"
R_PACKAGE = f"tabcompass_{VERSION}.tar.gz"
SDIST = f"tabcompass-{VERSION}.tar.gz"
LAUNCH = ("Start Windows.cmd", "Start macOS and Linux.command", "start_tabcompass.py",
          "Start R.R", "START-HERE.md", "START-HERE.html")
DATA_FILES = {"catalog.csv", "iris.csv", "wine.csv", "digits.csv", "uci_144.csv", "uci_165.csv",
              "uci_17.csv", "uci_291.csv", "uci_9.csv", "palmer_penguins.csv", "uci_560.csv"}
NOTICES = {"SOURCES.md"} | {m + "-LICENSE.txt" for m in ("Kumo", "TabDPT", "TabICL")}
METADATA = {"catalog_weights.json", "model_library.json", "ATTRIBUTION.md", "PLATFORM_SUPPORT.md",
            "TFM-Workbench-LICENSE.txt"}
PY_ROOT = Path("tabbench-python")
PKG = PY_ROOT / "src/tabcompass"
R_ROOT = Path("tabbenchR")
FORBIDDEN = (".pt", ".pth", ".bin", ".pkl", ".pickle", ".safetensors", ".ckpt", ".cpkt", ".joblib",
             ".npz", ".onnx", ".rds", ".rda", ".rdata", ".npy", ".parquet", ".sqlite3", ".dll", ".exe")


def copy_checked(source, destination):
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 5_000_000:
        raise ValueError(f"Check source file {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def source_tree(stage):
    def include(folder, names):
        for name in sorted(names):
            copy_checked(ROOT / folder / name, stage / folder / name)

    def matches(folder, *patterns):
        include(folder, {p.name for pattern in patterns for p in (ROOT / folder).glob(pattern)})

    include(PY_ROOT, ["pyproject.toml", "README.md", "LICENSE", "MANIFEST.in", ".gitignore"])
    matches(PY_ROOT / "tests", "test_*.py")
    matches(PY_ROOT / "docs", "*.md")
    matches(PKG, "*.py")
    matches(PKG / "assets", "*.css", "*.html", "*.js")
    include(PKG / "checkpoints", NOTICES)
    include(PKG / "data", DATA_FILES | METADATA | {"GPL-2.txt", "GPL-3.txt"})
    include(R_ROOT, ["DESCRIPTION", "NAMESPACE", "README.md", "LICENSE", ".Rbuildignore", ".gitignore"])
    include(R_ROOT / "R", {f.name for f in (ROOT / R_ROOT / "R").glob("*.R") if f.name != "local_examples.R"})
    matches(R_ROOT / "man", "*.Rd")
    matches(R_ROOT / "tests", "*.R")
    include(R_ROOT / "inst", ["COPYRIGHTS"])
    include(R_ROOT / "inst/extdata", DATA_FILES | METADATA)
    include(Path("TabBench-demo/lightweight"), LAUNCH + (
        "build_release.py", "check_release.py", "INSTALL-CLI.md", "published.json", LEDGER.name))
    include(Path("TabBench-demo"), ["README.md"])
    copy_checked(ROOT / "LICENSE", stage / "LICENSE")
    if github_profile(ROOT):
        copy_checked(ROOT / PROFILE, stage / PROFILE)
        copy_checked(ROOT / R_ROOT / "inst/MIT-LICENSE.txt", stage / R_ROOT / "inst/MIT-LICENSE.txt")
        include(Path("."), ["README.md", "README.zh-CN.md", "CITATION.cff", "THIRD_PARTY.md",
                            "CONTRIBUTING.md", "SECURITY.md", "RELEASE.md"])
        include(Path("examples"), ["quickstart.py", "quickstart.R"])
        include(Path("tools"), ["check_starter.py"])
        include(Path(".github/workflows"), ["checks.yml"])
        include(Path(".github"), ["ISSUE_TEMPLATE/bug_report.md", "pull_request_template.md"])
    else:
        copy_checked(ROOT / "TabBench-demo/README.md", stage / "README.md")
    (stage / ".gitignore").write_text(
        "dist/\nbuild/\n*.egg-info/\n__pycache__/\n.venv/\n*.pyc\n.DS_Store\n*.Rcheck/\n"
        "*.whl\n!tabbenchR/inst/python/tabcompass-*-py3-none-any.whl\ntree_cover.csv\n"
        + "".join("*" + ext + "\n" for ext in FORBIDDEN), encoding="utf-8"
    )
    for name in ("check_platform.py", f"REVIEW-{VERSION}.md"):
        if (HERE / name).exists():
            include(Path("TabBench-demo/lightweight"), [name])


def verify(stage, dist):
    github = github_profile(stage)
    license_id = "MIT" if github else "LicenseRef-TabCompass-Internal"
    wheel = (dist / WHEEL).read_bytes()
    if len(wheel) > 3_000_000 or (dist / R_PACKAGE).stat().st_size > 5_000_000:
        raise ValueError("Unexpectedly large release. Check package contents.")
    pkg = stage / PKG
    expected = {"tabcompass/" + p.relative_to(pkg).as_posix(): p.read_bytes()
                for p in pkg.rglob("*") if p.is_file()}
    with ZipFile(BytesIO(wheel)) as z:
        files = z.namelist()
        if len(set(files)) != len(files) or set(files) - {p for p in files if ".dist-info/" in p} != expected.keys():
            raise ValueError("Unexpected wheel file inventory")
        for name, data in expected.items():
            if z.read(name) != data:
                raise ValueError(f"Wheel and source differ at {name}")
        dist_info = f"tabcompass-{VERSION}.dist-info/"
        meta = z.read(dist_info + "METADATA").decode("utf-8")
        if (f"Version: {VERSION}" not in meta.splitlines() or
                f"License-Expression: {license_id}" not in meta.splitlines() or
                ("Classifier: Private :: Do Not Upload" in meta.splitlines()) != (github is None) or
                z.read(dist_info + "licenses/LICENSE") != (stage / "LICENSE").read_bytes()):
            raise ValueError("Incorrect or missing wheel release metadata")
        models = json.loads(z.read("tabcompass/data/model_library.json"))
        records = list(DictReader(StringIO(z.read("tabcompass/data/catalog.csv").decode("utf-8"))))
        bundled = {r["id"] + ".csv" for r in records if r["access"] == "bundled"}
        if bundled != DATA_FILES - {"catalog.csv"} or any(m["weights_bundled"] for m in models):
            raise ValueError("Unexpected data or weight distribution")
    for archive in (SDIST, R_PACKAGE):
        with tarfile.open(dist / archive, "r:gz") as t:
            items = [p for p in t.getmembers() if not p.isdir()]
            for item in items:
                name = item.name
                if (not item.isfile() or item.size > 5_000_000 or name.lower().endswith(FORBIDDEN)
                        or (name.endswith(".csv") and Path(name).name not in DATA_FILES)):
                    raise ValueError(f"Review {name} before distribution")
            wheels = [p for p in items if p.name.endswith(".whl")]
            if github:
                base = "tabcompass/" if archive == R_PACKAGE else f"tabcompass-{VERSION}/"
                pairs = (("DESCRIPTION", "LICENSE", "inst/MIT-LICENSE.txt") if archive == R_PACKAGE
                         else ("LICENSE", "pyproject.toml"))
                folder = R_ROOT if archive == R_PACKAGE else PY_ROOT
                for filename in pairs:
                    actual = t.extractfile(base + filename).read().replace(b"\r\n", b"\n")
                    expected_file = (stage / folder / filename).read_bytes().replace(b"\r\n", b"\n")
                    # R CMD build adds build fields to DESCRIPTION and may reflow it.
                    if filename == "DESCRIPTION":
                        if not all(line in actual.splitlines() for line in expected_file.splitlines()
                                   if line.startswith((b"License:", b"BugReports:", b"Version:"))):
                            raise ValueError("R archive release metadata mismatch")
                    elif actual != expected_file:
                        raise ValueError(f"Archive metadata mismatch: {filename}")
            if archive == R_PACKAGE:
                if len(wheels) != 1 or t.extractfile(wheels[0]).read() != wheel:
                    raise ValueError("R and Python engine versions do not match")
                for file in DATA_FILES | METADATA:
                    if t.extractfile(f"tabcompass/inst/extdata/{file}").read() != expected[f"tabcompass/data/{file}"]:
                        raise ValueError(f"R and Python data differ for {file}")
            elif wheels:
                raise ValueError("Unexpected wheel in Python source archive")


def sums(directory, names):
    lines = [f"{sha256((directory / n).read_bytes()).hexdigest()}  {n}\n" for n in sorted(names)]
    (directory / "SHA256.txt").write_bytes("".join(lines).encode("utf-8"))


def local_guide_links(folder):
    """Make source-tree references work offline in the flat installation kits."""
    for file in folder.glob("*.md"):
        source = file.read_text("utf-8")
        def local(match):
            name = Path(match.group(1)).name
            if name == "RELEASE.md":
                name = "SHA256.txt"
            elif not (folder / name).is_file():
                raise ValueError(f"Missing guide target: {name}")
            return f"]({name})"
        text = re.sub(r"\]\((\.\./[^)]+)\)", local, source)
        if text != source:
            file.write_bytes(text.encode("utf-8"))


def zipped(folder, target):
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(folder.rglob("*")):
            if not f.is_file():
                continue
            b = f.read_bytes()
            if f.suffix in (".command", ".sh", ".cmd"):
                b = b.replace(b"\r\n", b"\n")
                if f.suffix == ".cmd":
                    b = b.replace(b"\n", b"\r\n")
            info = ZipInfo(f.relative_to(folder.parent).as_posix())
            info.create_system = 3
            info.external_attr = (0o100755 if f.suffix in (".command", ".sh") else 0o100644) << 16
            z.writestr(info, b, compress_type=ZIP_DEFLATED, compresslevel=9)


def build(stage, dist, starter, prebuilt, cli_only=False, starter_only=False):
    check(ROOT)
    source_tree(stage)
    if prebuilt:
        for f in (WHEEL, R_PACKAGE, SDIST):
            copy_checked(prebuilt / f, dist / f)
    else:
        # setuptools may rewrite sys.argv between the two build steps.
        command = ("import sys, setuptools.build_meta as b; dest = sys.argv[1]; "
                   "print(b.build_wheel(dest)); print(b.build_sdist(dest))")
        subprocess.run([sys.executable, "-c", command, str(dist)], cwd=stage / PY_ROOT, check=True)
        if not (dist / SDIST).exists() and (dist / SDIST.replace('_', '-')).exists():
            (dist / SDIST.replace('_', '-')).rename(dist / SDIST)
    copy_checked(dist / WHEEL, stage / R_ROOT / "inst/python" / WHEEL)
    if not prebuilt:
        r = os.environ.get("R_HOME")
        exe = str(Path(r) / "bin" / ("R.exe" if os.name == "nt" else "R")) if r else "R"
        subprocess.run([exe, "CMD", "build", "--no-build-vignettes", "--no-manual", str(stage / R_ROOT)],
                       cwd=dist, check=True)
    verify(stage, dist)
    if cli_only:
        cli = stage.parent / (NAME + "-CLI")
        cli.mkdir()
        for name in (WHEEL, R_PACKAGE):
            copy_checked(dist / name, cli / name)
        for filename in ("INSTALL-CLI.md", "start_tabcompass.py", "Start R.R"):
            copy_checked(HERE / filename, cli / filename)
        copy_checked(stage / "LICENSE", cli / "LICENSE")
        copy_checked(stage / PKG / "data" / "ATTRIBUTION.md", cli / "ATTRIBUTION.md")
        copy_checked(stage / PKG / "data" / "TFM-Workbench-LICENSE.txt", cli / "TFM-Workbench-LICENSE.txt")
        for name in ("model-updates.md", "authorizations.md", "CHANGELOG.md"):
            copy_checked(stage / PY_ROOT / "docs" / name, cli / name)
        copy_checked(stage / PY_ROOT / "docs/RESOURCE_ACCESS.md", cli / "RESOURCE_ACCESS.md")
        copy_checked(stage / PKG / "data/PLATFORM_SUPPORT.md", cli / "PLATFORM_SUPPORT.md")
        local_guide_links(cli)
        sums(cli, [p.name for p in cli.iterdir()])
        target = dist / (cli.name + ".zip")
        zipped(cli, target)
        if target.stat().st_size >= 5_000_000:
            raise ValueError("Command-line kit must be under 5 MB.")
        return
    # Only three platform entry points at the top level. The R shortcuts call
    # those same launchers, sharing the matching local Python engine.
    package = starter / "packages"
    for name in ("start_tabcompass.py", "Start R.R", "INSTALL-CLI.md", "START-HERE.md"):
        copy_checked(HERE / name, package / name)
    copy_checked(HERE / "START-HERE.html", starter / "START-HERE.html")
    for name in (WHEEL, R_PACKAGE):
        copy_checked(dist / name, package / name)
    for name in ("PLATFORM_SUPPORT.md", "ATTRIBUTION.md", "TFM-Workbench-LICENSE.txt"):
        copy_checked(stage / PKG / "data" / name, package / name)
    for f in (stage / PY_ROOT / "docs").glob("*.md"):
        copy_checked(f, package / f.name)
    local_guide_links(package)
    copy_checked(stage / "LICENSE", package / "LICENSE")
    (starter / "R").mkdir()
    for name in ("Start Windows.cmd", "Start macOS.command", "Start Linux.sh"):
        source = name if name.endswith(".cmd") else "Start macOS and Linux.command"
        copy_checked(HERE / source, starter / name)
        if name.endswith(".cmd"):
            body = ('@echo off\nsetlocal DisableDelayedExpansion\n'
                    '"%~dp0..\\Start Windows.cmd" --r %*\n')
        else:
            body = f'#!/bin/sh\nexec /bin/sh "$(dirname "$0")/../{name}" --r "$@"\n'
        (starter / "R" / name).write_bytes(body.encode("utf-8"))
    for f in starter.rglob("*"):
        if f.suffix in (".command", ".sh", ".cmd"):
            b = f.read_bytes().replace(b"\r\n", b"\n")
            f.write_bytes(b.replace(b"\n", b"\r\n") if f.suffix == ".cmd" else b)
    sums(package, [f.name for f in package.iterdir()])
    target = dist / (NAME + "-Start.zip")
    zipped(starter, target)
    if target.stat().st_size >= 5_000_000:
        raise ValueError("Starter kit must be under 5 MB.")
    if starter_only:
        return
    # Use a second allowlisted copy to omit generated wheel build metadata.
    source = stage.parent / (NAME + "-Source")
    source_tree(source)
    copy_checked(dist / WHEEL, source / R_ROOT / "inst/python" / WHEEL)
    zipped(source, dist / (NAME + "-Source.zip"))
    sums(dist, [WHEEL, R_PACKAGE, SDIST, NAME + "-Start.zip", NAME + "-Source.zip"])


def check_next(ledger, version):
    if ledger.resolve() == (HERE / "published.json").resolve():
        raise ValueError("The legacy TabBench release ledger is read-only.")
    releases = json.loads(ledger.read_text("utf-8"))
    if not isinstance(releases, dict) or any(
        not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        for digest in releases.values()
    ):
        raise ValueError("Invalid TabCompass release ledger. Check the recorded SHA-256 values.")

    def numbers(value):
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", value):
            raise ValueError(f"Invalid release version {value!r}. Expected major.minor.patch.")
        return tuple(map(int, value.split(".")))

    current = numbers(version)
    if any(current <= numbers(previous) for previous in releases):
        raise ValueError(f"TabCompass {version} already released or superseded. Choose a newer version.")
    return releases


def record(ledger, version, source, destination):
    # Serialize release builders across output directories. Never replace a delivered ZIP.
    pending = ledger.with_suffix(".pending")
    with pending.open("x", encoding="utf-8") as handle:
        try:
            releases = check_next(ledger, version)
            content = source.read_bytes()
            releases[version] = sha256(content).hexdigest()
            handle.write(json.dumps(releases, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            with destination.open("xb") as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
            if sha256(destination.read_bytes()).hexdigest() != releases[version]:
                raise ValueError("Local release verification failed")
        except BaseException:
            handle.close()
            pending.unlink(missing_ok=True)
            raise
    pending.replace(ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-built", type=Path, help="folder with Python wheel, sdist and matching R source archive")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--starter-only", action="store_true", help="One cross-platform ZIP with shortcuts and CLI")
    kind.add_argument("--cli-only", action="store_true", help="Only the small command-line test kit")
    parser.add_argument("--record-release", action="store_true",
                        help="Record one final local starter SHA-256 and reserve its version. No uploads.")
    parser.add_argument("--draft", action="store_true", help="Local verification only, even for a reserved version")
    args = parser.parse_args()
    github = github_profile(ROOT)
    if args.record_release and (args.draft or args.cli_only or args.from_built):
        parser.error("--record-release requires a new build from source, without --draft or --cli-only")
    if args.record_release and not github and not args.starter_only:
        parser.error("--record-release requires --starter-only for an internal kit")
    if args.record_release and github and args.out.exists():
        parser.error("Use a new directory for the final GitHub assets")
    if not args.draft:
        if github:
            check(ROOT, public=True)
        check_next(LEDGER, VERSION)
    with TemporaryDirectory(prefix="tabcompass-build-") as folder:
        temp = Path(folder)
        (temp / "out").mkdir()
        build(temp / "staging", temp / "out", temp / NAME, args.from_built, args.cli_only, args.starter_only)
        args.out.mkdir(parents=True, exist_ok=True)
        # Record the exact starter from this build after its other assets have been written.
        starter = NAME + "-Start.zip"
        for artifact in sorted((temp / "out").iterdir(), key=lambda f: (f.name == starter, f.name)):
            if (artifact.is_file() and (not args.cli_only or artifact.name == NAME + "-CLI.zip")
                    and (not args.starter_only or artifact.name == NAME + "-Start.zip")):
                destination = args.out / artifact.name
                if args.record_release and artifact.name == starter:
                    if not github:
                        destination = args.out / ("TabCompass " + VERSION.removesuffix(".0") + ".zip")
                    record(LEDGER, VERSION, artifact, destination)
                else:
                    with destination.open("xb") as output:
                        output.write(artifact.read_bytes())
                print(artifact.name, artifact.stat().st_size)


if __name__ == "__main__":
    main()
