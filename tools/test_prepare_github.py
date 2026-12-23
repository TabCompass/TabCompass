"""Local metadata checks. Do not install, publish or reserve any version."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prepare_github as stage
from build_release import source_tree
from check_release import LIGHT, PROFILE, PY, R, check, version


class GithubPreview(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tree = self.root / "candidate"

    def test_preview_and_rebuild_are_private(self):
        before = {f: f.read_bytes() for f in (stage.ROOT / "LICENSE", stage.ROOT / PY / "pyproject.toml",
                                             stage.ROOT / R / "DESCRIPTION", stage.ROOT / LIGHT / "published.json",
                                             stage.ROOT / LIGHT / "tabcompass-releases.json")}
        repo = "example-lab/project"
        stage.prepare(self.tree, repo)
        profile = json.loads((self.tree / PROFILE).read_text("utf-8"))
        self.assertIs(profile["approved"], False)
        self.assertFalse((self.tree / ".git").exists())
        self.assertFalse((self.tree / "dist").exists())
        self.assertFalse(any(self.tree.rglob("*.whl")))
        self.assertEqual(version(), check(self.tree))
        with self.assertRaisesRegex(ValueError, "not been approved"):
            check(self.tree, public=True)
        with self.assertRaisesRegex(ValueError, "Internal checkout"):
            check(stage.ROOT, public=True)
        # A generated checkout must remain buildable from the source ZIP alone.
        rebuilt = self.root / "source"
        with patch("build_release.ROOT", self.tree):
            source_tree(rebuilt)
        self.assertEqual(check(rebuilt), version())
        self.assertEqual((rebuilt / PROFILE).read_bytes(), (self.tree / PROFILE).read_bytes())
        self.assertIn(f"{repo}/releases/download/v{version()}/TabCompass-{version()}-Start.zip",
                      (rebuilt / "RELEASE.md").read_text("utf-8"))
        result = subprocess.run([sys.executable, "-B", self.tree / LIGHT / "build_release.py",
                                 "--record-release", "--out", self.root / "final"], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"not been approved", result.stderr)
        self.assertFalse((self.root / "final").exists())
        for f, content in before.items():
            self.assertEqual(f.read_bytes(), content)

    def test_malformed_destinations_are_rejected(self):
        for i, name in enumerate(("owner/project/issues", "../other", "https://github.com/user/repo",
                                  "N0-F1sh/TabBench", "team/repo?alt=1", "")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                stage.prepare(self.root / str(i), name)

    def test_licence_and_support_drift_are_blocked(self):
        stage.prepare(self.tree, "example-lab/project")
        for file, old, new in ((R / "LICENSE", "2026", "1999"),
                               (PY / "pyproject.toml", 'license = "MIT"', 'license = "Unknown"'),
                               (R / "DESCRIPTION", "project/issues", "other/issues"),
                               (PY / "src/tabcompass/assets/guide.html", "project/issues", "other/issues"),
                               (PROFILE, '"approved": false', '"approved": "false"')):
            with self.subTest(file=file):
                path = self.tree / file
                original = path.read_bytes()
                stage.edit(path, [(old, new)])
                with self.assertRaises(ValueError):
                    check(self.tree)
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
