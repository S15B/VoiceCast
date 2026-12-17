from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from actor_voice_id import cli
from actor_voice_id.annotation import AnnotationLibrary


class AnnotationCLITests(unittest.TestCase):
    def test_app_parser_accepts_workspace_manifests_and_port(self) -> None:
        parser = cli._build_parser()
        args = parser.parse_args(
            [
                "app",
                "--workspace",
                "custom/workspace",
                "--manifests-dir",
                "custom/manifests",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
            ]
        )
        self.assertEqual(args.command, "app")
        self.assertEqual(args.workspace, Path("custom/workspace"))
        self.assertEqual(args.manifests_dir, Path("custom/manifests"))
        self.assertEqual(args.port, 0)

    def test_app_entry_point_initializes_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            manifests = Path(tmp) / "manifests"
            library = AnnotationLibrary(workspace, manifests)
            self.assertTrue((workspace / "library.sqlite3").is_file())
            self.assertEqual(library.summary()["counts"]["queue_items"], 0)

    def test_app_entry_point_rejects_invalid_port(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(["app", "--port", "70000"])
        self.assertEqual(code, 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("port must be between 0 and 65535", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
