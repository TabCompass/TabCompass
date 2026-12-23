"""Offline checks for the R and Python distributions. No installation or upload."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
PY = Path("tabbench-python")
R = Path("tabbenchR")
LIGHT = Path("TabBench-demo/lightweight")
PROFILE = LIGHT / "github-release.json"


def github_profile(root):
    """Only the separate GitHub checkout contains this file. Fail closed on malformed settings."""
    path = root / PROFILE
    if not path.exists():
        return None
    info = json.loads(path.read_text("utf-8"))
    repo = info.get("repository") if isinstance(info, dict) else None
    if (not isinstance(repo, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", repo)
            or repo.endswith(".git") or type(info.get("approved")) is not bool
            or info.get("version") != version(root)):
        raise ValueError("Check the GitHub repository, exact version and approval flag")
    return info


def version(root=ROOT):
    src = (root / PY / "pyproject.toml").read_text("utf-8")
    found = re.findall(r'^version\s*=\s*"(\d+\.\d+\.\d+)"\s*$', src, re.M)
    if len(found) != 1:
        raise ValueError("Expected one three-part version in pyproject.toml")
    return found[0]


def check(root=ROOT, public=False):
    v = version(root)
    profile = github_profile(root)
    def read(name):
        return (root / name).read_text("utf-8-sig")
    issues = []
    def require(ok, msg):
        if not ok:
            issues.append(msg)
    desc, project = read(R / "DESCRIPTION"), read(PY / "pyproject.toml")
    require(f"Version: {v}" in desc.splitlines(), "R DESCRIPTION version mismatch")
    # The checkout includes citation metadata. Standalone starter sources may omit it.
    if (root / "CITATION.cff").is_file():
        require(f'version: "{v}"' in read("CITATION.cff").splitlines(), "CITATION.cff version mismatch")
    for file in (R / "R/engine.R", R / "README.md", PY / "README.md",
                 LIGHT / "start_tabcompass.py", LIGHT / "Start R.R", LIGHT / "INSTALL-CLI.md",
                 LIGHT / "START-HERE.md", LIGHT / "START-HERE.html", Path("TabBench-demo/README.md")):
        source = read(file)
        require(v in source, f"Package version missing from {file}")
        for pinned in re.findall(r'(?:workbench-|tabcompass-|tabcompass_|TabCompass-|TabCompass (?:Python |R )?|^VERSION = "|getNamespaceVersion\("tabcompass"\)\) != ")(\d+\.\d+\.\d+)',source,re.M):
            require(pinned==v, f"Stale version {pinned} in {file}")
    require(read("LICENSE")==read(PY / "LICENSE"), "Root and Python notices differ")
    if profile:
        repo = "https://github.com/" + profile["repository"]
        runtime = read(PY / "src/tabcompass/_release.py").splitlines()
        require('license = "MIT"' in project.splitlines() and "Private ::" not in project
                and 'CHANNEL = "stable"' in runtime and 'LICENSE = "MIT"' in runtime,
                "Check GitHub licence, CLI channel and classifier")
        require("License: MIT + file LICENSE" in desc.splitlines()
                and read(R / "LICENSE").splitlines() == ["YEAR: 2026", "COPYRIGHT HOLDER: TabCompass Contributors"]
                and read(R / "inst/MIT-LICENSE.txt") == read("LICENSE")
                and read("LICENSE").startswith("MIT License\n\nCopyright (c) 2026 TabCompass Contributors\n")
                and 'THE SOFTWARE IS PROVIDED "AS IS"' in read("LICENSE"), "Check the MIT notices")
        citation = read("CITATION.cff").splitlines()
        require(f'repository-code: "{repo}"' in citation and 'license: MIT' in citation
                and f'Repository = "{repo}"' in project.splitlines()
                and f'"Issue tracker" = "{repo}/issues"' in project.splitlines()
                and f'BugReports: {repo}/issues' in desc.splitlines()
                and repo + "/issues" in read(PY / "src/tabcompass/assets/guide.html"),
                "Project links differ across GitHub, citation, Python, R or the guide")
        require("nofish@zju.edu.cn" in desc and "nofish@zju.edu.cn" in project
                and any("nofish@zju.edu.cn" in s for s in citation), "Missing maintainer contact")
    else:
        require(read(R / "LICENSE")==read(PY / "LICENSE") and v in read(R / "LICENSE"),
                "R and Python internal notices differ or have the wrong version")
    data = PY / "src/tabcompass/data"
    other = R / "inst/extdata"
    require(v in read(data / "PLATFORM_SUPPORT.md"), "Platform guide has a stale version")
    for f in ("catalog.csv","catalog_weights.json","model_library.json","ATTRIBUTION.md",
              "PLATFORM_SUPPORT.md","TFM-Workbench-LICENSE.txt"):
        require((root/data/f).read_bytes()==(root/other/f).read_bytes(),f"R/Python mismatch in {f}")
    with (root / data / "catalog.csv").open(encoding="utf-8-sig",newline="") as stream:
        catalog = list(csv.DictReader(stream))
    require(len(catalog) == len({x['id'] for x in catalog}),"Duplicate data ID")
    for row in catalog:
        if row["access"] != "bundled":
            continue
        name = row["id"]+".csv"
        require(row["license"] in {"CC-BY-4.0","CC0-1.0"} and row["creators"] and
                row["license_url"].startswith("https://") and row["source"].startswith("https://"),
                f"Check redistribution and attribution for {name}")
        require(row["id"] in read(data / "ATTRIBUTION.md"),f"Missing data attribution for {name}")
        require((root/data/name).read_bytes()==(root/other/name).read_bytes(),f"R/Python mismatch in {name}")
    require("tree_cover.csv" not in project and "tree_cover[.]csv" in read(R / ".Rbuildignore")
            and "exclude src/tabcompass/data/tree_cover.csv" in read(PY / "MANIFEST.in"),
            "Exclude private Tree Cover data from source and binary builds")
    require(all(x["access"] in {"bundled", "external"} and x["license"] in {"CC-BY-4.0", "CC0-1.0"}
                and x["license_url"] and x["id"] != "uci_360" for x in catalog),
            "Review dataset licence and conflicting usage notes")
    models = json.loads(read(data/"model_library.json"))
    ids = {m["workbench_id"]:m for m in models}
    require(len(ids)==len(models), "Duplicate model identifier")
    for k,m in ids.items():
        require(m.get("weights_bundled") is False and all(m.get(key,"").startswith("https://")
                    for key in ("source","terms")),f"Check model terms, source or weights for {k}")
    for k,record in json.loads(read(data/"catalog_weights.json")).items():
        require(k in ids and set(record)==set(ids[k]["tasks"]),f"Task manifest mismatch for {k}")
        for task,spec in record.items():
            if spec.get("repo"):
                require(re.fullmatch(r"[0-9a-f]{40}",spec.get("revision","")),f"Unpinned revision for {k}")
            require(bool(spec["files"]),f"Missing files for {k} {task}")
            for item in spec["files"]:
                path=PurePosixPath(item["name"])
                require(not path.is_absolute() and ".." not in path.parts and "\\" not in str(path)
                    and ":" not in str(path) and item["size"] > 0
                    and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", item["digest"])
                    and spec.get("repo"),
                    f"Check pinned file for {k} {task}")
    if public:
        require(profile is not None, "Internal checkout. Prepare a separate GitHub release tree first.")
        require(profile and profile["approved"], "Public release has not been approved.")
    if not profile:
        require('license = "LicenseRef-TabCompass-Internal"' in project and "Private :: Do Not Upload" in project
                and "Internal evaluation" in read(PY/"LICENSE")
                and 'CHANNEL = "internal"' in read(PY / "src/tabcompass/_release.py"),
                "Missing internal release protection")
    if issues:
        raise ValueError("\n".join(issues))
    return v


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", help="Check public metadata blockers. Does not grant rights.")
    args = parser.parse_args()
    try:
        print("Release metadata checked:", check(public=args.public))
    except (ValueError, KeyError, OSError) as exc:
        print("Release blocked:",exc,file=sys.stderr)
        sys.exit(1)
