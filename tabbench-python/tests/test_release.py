"""Quiet, installation-free checks of release metadata and help commands."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import tabcompass
from tabcompass import _cli


class ReleaseTest(unittest.TestCase):
    def test_commands_do_not_install_or_launch(self):
        with TemporaryDirectory() as d, patch.dict(os.environ, TABBENCHR_CACHE_DIR=str(Path(d)/"new")), \
                patch("tabcompass.web.main") as server, \
                patch("tabcompass.catalog_adapters.prepare_catalog_model") as setup:
            for argv in (["help"], ["help","install"], ["--help"], ["--version"]):
                buf=io.StringIO()
                with redirect_stdout(buf),self.assertRaises(SystemExit) as exit_:
                    _cli.main(argv)
                self.assertEqual(exit_.exception.code,0)
                self.assertIn("tabcompass",buf.getvalue().lower())
            for cmd in ("doctor","version","versions tabpfn","info tabpfn --device cpu"):
                buf=io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(_cli.main(cmd.split()+["--json"]),0)
                data=json.loads(buf.getvalue())
                if cmd in ("doctor","version"):
                    self.assertEqual(data["version"],tabcompass.__version__)
                    self.assertEqual(data["channel"],"internal")
                    self.assertRegex(data["catalog_sha256"],r"^[0-9a-f]{64}$")
                    if cmd=="doctor":
                        self.assertFalse(data["cache_exists"])
                        self.assertTrue(data["ok"])
                elif cmd.startswith("versions"):
                    self.assertEqual([x["release"] for x in data if x["default"]],["3.5"])
                else:
                    self.assertEqual(len(data["tasks"]),2)
            log=io.StringIO()
            with redirect_stdout(log),redirect_stderr(log):
                self.assertEqual(_cli.main(["update","tabpfn","--version","2.5","--device","cpu","--dry-run"]),0)
            self.assertIn("tabpfn_2_5",log.getvalue())
            self.assertFalse((Path(d)/"new").exists())
            server.assert_not_called()
            setup.assert_not_called()
