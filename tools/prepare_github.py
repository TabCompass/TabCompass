"""Assemble a separate, local GitHub checkout and release assets. Never upload or tag."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tools/release"
sys.path.insert(0, str(ROOT / "TabBench-demo/lightweight"))
from build_release import copy_checked, source_tree
from check_release import LIGHT, PROFILE, PY, R, check, github_profile, version

SOURCE_URL = "https://github.com/TabCompass/TabCompass"
PKG = PY / "src/tabcompass"
DOC = PY / "docs"


def read(path):
    return path.read_text(encoding="utf-8-sig")


def write(path, text):
    path.write_bytes(text.encode("utf-8"))


def edit(path, changes):
    """Refuse a stale template rather than silently generating mixed editions."""
    text = read(path)
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"Review release wording in {path.name}: {old[:48]!r}")
        text = text.replace(old, new)
    write(path, text)


def copy_sources(out):
    source_tree(out)
    for path in ("README.md", "README.zh-CN.md", "CITATION.cff", "SECURITY.md", "CONTRIBUTING.md",
                 "THIRD_PARTY.md", ".gitattributes", ".gitignore", "tools/check_starter.py",
                 "examples/quickstart.py", "examples/quickstart.R", ".github/workflows/checks.yml",
                 ".github/ISSUE_TEMPLATE/bug_report.md", ".github/pull_request_template.md"):
        copy_checked(ROOT / path, out / path)


def metadata(out, repo):
    for path in ("LICENSE", PY / "LICENSE", R / "inst/MIT-LICENSE.txt"):
        copy_checked(CONFIG / "MIT.txt", out / path)
    write(out / R / "LICENSE", "YEAR: 2026\nCOPYRIGHT HOLDER: TabCompass Contributors\n")
    edit(out / R / "DESCRIPTION", [
        ("License: file LICENSE", "License: MIT + file LICENSE"),
        ("URL: https://tabcompass.github.io/workbench.html",
         f"URL: https://tabcompass.github.io/workbench.html, {repo}"),
    ])
    edit(out / PY / "pyproject.toml", [
        ('license = "LicenseRef-TabCompass-Internal"', 'license = "MIT"'),
        ('classifiers = ["Private :: Do Not Upload"]\n', ''),
        ('[project.urls]', f'[project.urls]\nRepository = "{repo}"\nChangelog = "{repo}/releases"'),
    ])
    edit(out / PKG / "_release.py", [
        ('CHANNEL = "internal"', 'CHANNEL = "stable"'),
        ('LICENSE = "LicenseRef-TabCompass-Internal"', 'LICENSE = "MIT"'),
    ])
    edit(out / "CITATION.cff", [
        ('this internal evaluation version of TabCompass', 'TabCompass'),
        ('type: software', f'type: software\nlicense: MIT\nrepository-code: "{repo}"\nurl: "https://tabcompass.github.io/"'),
    ])
    # The staged test suite must check the published metadata, not the evaluation channel.
    edit(out / PY / "tests/test_release.py", [('data["channel"],"internal"', 'data["channel"],"stable"')])
    for file in ("README.md", "README.zh-CN.md", PY / "README.md", R / "README.md",
                 R / "DESCRIPTION", PY / "pyproject.toml", PKG / "assets/guide.html",
                 PY / "tests/test_navigation.py"):
        edit(out / file, [(SOURCE_URL + "/issues", repo + "/issues")])


def documentation(out, repo, v):
    starter = f"TabCompass-{v}-Start.zip"
    download = f"{repo}/releases/download/v{v}/{starter}"
    note = f"[{starter}]({download}) · [MIT](LICENSE)"
    # Keep the walkthroughs, but omit the old screenshots bearing the TabBench name.
    for file, lang, access, replacements in (
        ("README.md", "en", "Private evaluation", [
            ("With an internal starter ZIP, extract", "Download the starter ZIP above, extract"),
            (" Use local installation paths for this internal trial.", ""),
            ("Members with repository access can", "You can"),
            ("[release checklist](docs/release-checklist.md)", "[release notes](RELEASE.md)"),
        ]),
        ("README.zh-CN.md", "zh", "内部试用", [
            ("已获得内部启动包的用户，请完整解压 ZIP。", "下载上方启动包并完整解压。"),
            ("内部试用请按本地路径安装。", ""),
            ("有仓库访问权限的用户可在", "可在"),
            ("[发布前清单](docs/release-checklist.md)", "[版本说明](RELEASE.md)"),
        ]),
    ):
        path = out / file
        blocks = read(path).split("\n\n")
        if access not in blocks[3] or "docs/images/overview-" not in blocks[4]:
            raise ValueError(f"Review the release introduction in {file}")
        label = "Download for Windows, macOS and Linux" if lang == "en" else "下载 Windows、macOS 和 Linux 通用包"
        blocks[3:5] = [f"**{label}** · {note}"]
        write(path, "\n\n".join(blocks))
        edit(path, replacements)
    edit(out / "CONTRIBUTING.md", [
        ("Contributions are limited to the authorized evaluation group. ", ""),
        ("[checklist](docs/release-checklist.md)", "[release guide](tabbench-python/docs/release.md)"),
    ])
    edit(out / "THIRD_PARTY.md", [("[internal project notice]", "[MIT licence]")])
    edit(out / ".github/workflows/checks.yml", [("Verify internal notices", "Verify package notices")])
    for path in (PY / "README.md", R / "README.md"):
        edit(out / path, [
            ("**内部试用版 · Internal evaluation only**  尚未授予公开分发许可。No public distribution licence has been granted.",
             f"[下载 / Downloads]({repo}/releases/tag/v{v}) · MIT"),
        ])
    edit(out / R / "man/tabcompass-package.Rd", [(" This build is for internal evaluation.", "")])
    edit(out / PKG / "assets/guide.html", [
        ('{{ t("内部试用", "Internal evaluation") }}', 'MIT'),
        ('"有仓库访问权限的用户可在", "If you have repository access, use"', '"请在", "Use"'),
    ])
    edit(out / LIGHT / "START-HERE.html", [
        ("First launch and updating the trial", "First launch and updates"),
        ("仅限内部试用", '<a href="packages/LICENSE">MIT 许可</a>'),
        ("Internal evaluation only", '<a href="packages/LICENSE">MIT licence</a>'),
    ])
    edit(out / LIGHT / "START-HERE.md", [("**内部试用 · Internal evaluation only**", "**MIT**")])
    edit(out / LIGHT / "INSTALL-CLI.md", [
        ("**仅供已获授权的内部试用人员使用，请勿公开上传。**", "**TabCompass 原创代码采用 MIT 许可。**"),
        ("**For authorised internal evaluation only.**", "**TabCompass code is available under MIT.**"),
        (" Do not upload or redistribute this build.", ""),
    ])
    demo = out / "TabBench-demo/README.md"
    text = read(demo).replace("TabCompass 1.0.zip", starter)
    intro = text.split("\n\n")
    if ("Internal evaluation only" not in intro[1] or "内部验收版" not in intro[-2]
            or "development snapshot" not in intro[-1]):
        raise ValueError("Review demo release notes")
    intro[1] = f"[下载 / Download]({download}) · MIT"
    intro[-2:] = ["第三方材料保留各自的许可。Third-party materials retain their own terms.\n"]
    write(demo, "\n\n".join(intro).replace("and `tabcompass`.", "and `tabbenchR`.")
          .replace("build_release.py` rebuilds", "build_release.py --draft` rebuilds"))
    edit(out / DOC / "model-updates.md", [("**内部试用 · Internal evaluation only**", "**TabCompass · MIT**")])
    edit(out / DOC / "CHANGELOG.md", [
        ("# TabCompass · 内部试用 · Internal evaluation", "# TabCompass"),
        ("同一份内部试用包含", "通用启动包包含"), ("The internal kit contains", "The starter contains"),
        ("项目仅供内部试用。", "该历史版本仅供内部试用。"),
        ("Internal use only.", "That earlier version was for internal use only."),
    ])
    access = out / DOC / "RESOURCE_ACCESS.md"
    edit(access, [
        ("供已获授权的内部试用人员参考。", ""),
        ("原始 TabCompass 代码仅限已获授权的内部试用。", "TabCompass 原创代码采用 MIT 许可。"),
        ("This internal evaluation build is not licensed for public distribution.", "TabCompass code is licensed under MIT."),
    ])
    auth = out / DOC / "authorizations.md"
    _, sep, terms = read(auth).partition("- 数据来源、作者、许可及变更")
    if not sep:
        raise ValueError("Missing third-party permissions")
    write(auth, "# 许可与第三方材料 · Licensing and third-party materials\n\n"
          "MIT 许可适用于 TabCompass 原创代码。第三方数据、模型、权重和依赖保留各自的条款。\n\n"
          "The MIT licence covers original TabCompass code. Check each dataset, model, checkpoint "
          "and dependency under its own terms.\n\n" + sep + terms)
    release = out / DOC / "release.md"
    guide = read(release)
    policies = guide[guide.index("## Versions and evidence"):guide.index("## Local checks")]
    policies = policies.replace("the planned first release", "the first release")
    write(release, "# Building TabCompass locally\n\n"
          "Run the following commands from a source checkout with R and Python build tools available. "
          "Use a new output directory. These commands create local archives only.\n\n"
          "~~~sh\npython TabBench-demo/lightweight/check_release.py\n"
          "python TabBench-demo/lightweight/build_release.py --draft --out dist\n~~~\n\n" + policies)
    write(out / "RELEASE.md", read(CONFIG / "RELEASE.md").replace("@REPO@", repo).replace("@VERSION@", v))
    # In GitHub these files live in different folders. The starter flattens them under packages/.
    for file in (out / LIGHT / "INSTALL-CLI.md", out / LIGHT / "START-HERE.md", access):
        text = read(file)
        for name in ("workbench.md", "stacking.md", "custom-models.md", "RESOURCE_ACCESS.md",
                     "PLATFORM_SUPPORT.md", "ATTRIBUTION.md"):
            folder = PKG / "data" if name in {"PLATFORM_SUPPORT.md", "ATTRIBUTION.md"} else DOC
            relative = Path(os.path.relpath(out / folder / name, file.parent)).as_posix()
            text = text.replace(f"]({name})", f"]({relative})")
        write(file, text.replace("](SHA256.txt)", "](../../RELEASE.md)"))


def prepare(out, preview_repo=None):
    check(ROOT)
    profile = json.loads(read(CONFIG / "github.json"))
    if preview_repo is not None:
        profile.update(repository=preview_repo, approved=False)
    if not profile.get("repository"):
        raise ValueError("Set the confirmed repository in tools/release/github.json "
                         "or pass --preview-repo OWNER/REPO for local testing.")
    if profile["repository"].lower() == "n0-f1sh/tabbench":
        raise ValueError("The private evaluation repository cannot be used as the public URL.")
    out.mkdir()
    copy_sources(out)
    write(out / PROFILE, json.dumps(profile, indent=2) + "\n")
    github_profile(out)
    repo = "https://github.com/" + profile["repository"]
    metadata(out, repo)
    documentation(out, repo, version(ROOT))
    check(out, public=profile["approved"])
    for path in out.rglob("*"):
        if path.is_file() and path.suffix in {".md", ".html", ".Rd", ".toml", ".cff", ".R", ".js"}:
            if re.search(r"Private evaluation|Internal evaluation|尚未授予公开|仅限内部试用|"
                         r"N0-F1sh/TabBench|@REPO@|@VERSION@", read(path), re.I):
                raise ValueError(f"Review internal text in {path.relative_to(out)}")
            if path.suffix == ".md":
                for link in re.findall(r"\]\(([^)#]+)", read(path)):
                    if ":" not in link and not (path.parent / link).exists():
                        raise ValueError(f"Missing document {link} in {path.relative_to(out)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-repo", help="Test an unconfirmed OWNER/REPO locally. Always unapproved.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the checkout and assets")
    args = parser.parse_args()
    destination = args.out.resolve()
    if destination.exists():
        parser.error("Use a new output directory to keep previous drafts intact.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tabcompass-review-", dir=destination.parent) as directory:
        work = Path(directory)
        checkout = work / "checkout"
        prepare(checkout, args.preview_repo)
        assets = work / "assets"
        subprocess.run([sys.executable, "-B", str(checkout / LIGHT / "build_release.py"),
                        "--draft", "--out", str(assets)], cwd=checkout, check=True)
        # Keep review files and binaries out of a parent checkout.
        write(work / ".gitignore", "*\n")
        profile = github_profile(checkout)
        state = "Local build" if profile["approved"] else "PRIVATE PREVIEW - not approved for distribution"
        write(work / "REVIEW.txt", f"{state}\nRepository for links: {profile['repository']}\n"
              "Do not upload this directory. Only assets/ contains candidate release files.\n"
              "Release notes: checkout/RELEASE.md\n")
        destination.mkdir()
        for entry in work.iterdir():
            shutil.move(str(entry), destination / entry.name)
    print(state, destination)


if __name__ == "__main__":
    main()
