from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from actor_voice_id import cli
from actor_voice_id.asr.engine import (
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    MODEL_REPO_IDS,
)
from actor_voice_id.asr.overlap import (
    DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
)
from actor_voice_id.asr.transcribe import DEFAULT_CACHE_DIR, DEFAULT_MODEL_CACHE_DIR
from actor_voice_id.asr.windows import DEFAULT_OVERLAP_SECONDS, DEFAULT_WINDOW_SECONDS


class TranscribeCLITests(unittest.TestCase):
    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_defaults_and_model_choices(self) -> None:
        parser = cli._build_parser()
        args = parser.parse_args(["transcribe", "input.mp3", "--start", "10", "--end", "20"])
        self.assertEqual(args.command, "transcribe")
        self.assertEqual(args.model_selector, DEFAULT_MODEL)
        self.assertEqual(args.model_cache_dir, DEFAULT_MODEL_CACHE_DIR)
        self.assertIsNone(args.model_dir)
        self.assertEqual(args.model_revision, "main")
        self.assertFalse(args.allow_download)
        self.assertEqual(args.cache_dir, DEFAULT_CACHE_DIR)
        self.assertIsNone(args.output)
        self.assertEqual(args.cpu_threads, DEFAULT_CPU_THREADS)
        self.assertEqual(args.window_seconds, DEFAULT_WINDOW_SECONDS)
        self.assertEqual(args.overlap_seconds, DEFAULT_OVERLAP_SECONDS)
        self.assertEqual(args.match_tolerance, DEFAULT_WORD_MATCH_TOLERANCE_SECONDS)
        self.assertEqual(args.conflict_tolerance, DEFAULT_CONFLICT_TOLERANCE_SECONDS)
        self.assertFalse(args.force_refresh)
        small = parser.parse_args(
            ["transcribe", "input.mp3", "--start", "0", "--end", "10", "--model", "small"]
        )
        self.assertEqual(small.model_selector, "small")
        self.assertEqual(tuple(MODEL_REPO_IDS), ("base", "small"))

    def test_transcribe_cli_passes_options_and_prints_sorted_summary(self) -> None:
        summary = {"status": "completed", "words": 3, "cache_hits": 1}
        with mock.patch("actor_voice_id.cli.run_transcription", return_value=summary) as run:
            code, stdout, stderr = self._invoke(
                [
                    "transcribe", "input.mp3", "--start", "10", "--end", "20",
                    "--model", "small", "--model-revision", "rev", "--allow-download",
                    "--cpu-threads", "2", "--window-seconds", "20", "--overlap-seconds", "3",
                    "--match-tolerance", "0.5", "--conflict-tolerance", "0.2",
                    "--force-refresh", "--output", "/tmp/out.json",
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(stdout, json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
        run.assert_called_once_with(
            Path("input.mp3"),
            10.0,
            20.0,
            model_selector="small",
            model_cache_dir=DEFAULT_MODEL_CACHE_DIR,
            model_dir=None,
            model_revision="rev",
            allow_download=True,
            cache_dir=DEFAULT_CACHE_DIR,
            output_path=Path("/tmp/out.json"),
            cpu_threads=2,
            window_seconds=20.0,
            overlap_seconds=3.0,
            match_tolerance_seconds=0.5,
            conflict_tolerance_seconds=0.2,
            force_refresh=True,
        )

    def test_transcribe_cli_runtime_validation_errors_return_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.mp3"
            source.write_bytes(b"x")

            missing = root / "missing.mp3"
            code, stdout, stderr = self._invoke(
                ["transcribe", str(missing), "--start", "0", "--end", "10"]
            )
            self.assertEqual((code, stdout), (1, ""))
            self.assertEqual(stderr, f"error: Source audio file not found: {missing}\n")

            code, stdout, stderr = self._invoke(
                ["transcribe", str(source), "--start", "0", "--end", "10", "--cpu-threads", "0"]
            )
            self.assertEqual((code, stdout), (1, ""))
            self.assertEqual(stderr, "error: cpu_threads must be between 1 and 8\n")

            code, stdout, stderr = self._invoke(
                ["transcribe", str(source), "--start", "0", "--end", "10", "--window-seconds", "31"]
            )
            self.assertEqual((code, stdout), (1, ""))
            self.assertEqual(stderr, "error: window_seconds must not exceed 30.0\n")

            code, stdout, stderr = self._invoke(
                ["transcribe", str(source), "--start", "0", "--end", "10", "--output", str(source)]
            )
            self.assertEqual((code, stdout), (1, ""))
            self.assertEqual(stderr, "error: Output path must differ from the source audio path\n")

    def test_transcribe_cli_argument_validation_exits_two(self) -> None:
        cases = [
            (["transcribe", "input.mp3", "--start", "10"], "the following arguments are required: --end"),
            (
                ["transcribe", "input.mp3", "--start", "10", "--end", "20", "--model", "large"],
                "invalid choice: 'large'",
            ),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exit_info,
                ):
                    cli.main(argv)
                self.assertEqual(exit_info.exception.code, 2)
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("usage:", stderr.getvalue())
                self.assertIn(expected, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
