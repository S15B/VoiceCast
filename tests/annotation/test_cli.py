from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from actor_voice_id import cli
from actor_voice_id.annotation import AnnotationLibrary

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import write_cast_credits_csv
except ImportError:  # pragma: no cover
    from fixtures import write_cast_credits_csv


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
                "--cast-credits",
                "custom/cast_credits.csv",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
            ]
        )
        self.assertEqual(args.command, "app")
        self.assertEqual(args.workspace, Path("custom/workspace"))
        self.assertEqual(args.manifests_dir, Path("custom/manifests"))
        self.assertEqual(args.cast_credits, Path("custom/cast_credits.csv"))
        self.assertEqual(args.port, 0)

    def test_app_entry_point_initializes_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            manifests = Path(tmp) / "manifests"
            library = AnnotationLibrary(workspace, manifests)
            self.assertTrue((workspace / "library.sqlite3").is_file())
            self.assertEqual(library.summary()["counts"]["queue_items"], 0)

    def test_app_entry_point_imports_cast_before_serving(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            workspace = tmp_path / "ws"
            manifests = tmp_path / "manifests"
            cast_csv = write_cast_credits_csv(tmp_path / "cast_credits.csv")
            with patch("actor_voice_id.annotation.serve") as serve_mock:
                code = cli.main(
                    [
                        "app",
                        "--workspace",
                        str(workspace),
                        "--manifests-dir",
                        str(manifests),
                        "--cast-credits",
                        str(cast_csv),
                        "--port",
                        "0",
                    ]
                )
            self.assertEqual(code, 0)
            serve_mock.assert_called_once()
            library = AnnotationLibrary(workspace, manifests)
            cast_summary = library.cast_summary()
            self.assertEqual(cast_summary["credits_active"], 4)
            self.assertEqual(cast_summary["actors"], 3)
            self.assertEqual(len(cast_summary["snapshots"]), 1)

    def test_app_entry_point_auto_imports_default_cast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            workspace = tmp_path / "ws"
            manifests = tmp_path / "manifests"
            cast_csv = write_cast_credits_csv(tmp_path / "cast_credits.csv")
            with patch("actor_voice_id.cli.DEFAULT_CAST_CREDITS", cast_csv), patch(
                "actor_voice_id.annotation.serve"
            ) as serve_mock:
                code = cli.main(
                    [
                        "app",
                        "--workspace",
                        str(workspace),
                        "--manifests-dir",
                        str(manifests),
                        "--port",
                        "0",
                    ]
                )
            self.assertEqual(code, 0)
            serve_mock.assert_called_once()
            library = AnnotationLibrary(workspace, manifests)
            self.assertEqual(library.cast_summary()["credits_active"], 4)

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
