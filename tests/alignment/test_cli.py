from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from actor_voice_id import cli
from actor_voice_id.artifacts import sha256_file


def _book_record(section_id: str, paragraph_id: str, tokens: list[str]) -> dict[str, object]:
    return {
        "record_kind": "paragraph",
        "section_id": section_id,
        "paragraph_id": paragraph_id,
        "display_text": " ".join(tokens),
        "tokens": tokens,
        "direct_speech_ids": [],
    }


def _asr_document(path: str, words: list[tuple[str, float, float]]) -> dict[str, object]:
    return {
        "source": {"path": path},
        "result": {
            "words": [
                {"word": word, "start": start, "end": end}
                for word, start, end in words
            ]
        },
    }


class AlignCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tempdir.name)
        self.book_path = self.tmp / "book.jsonl"
        book_records = [
            {
                "record_kind": "section",
                "section_id": "sec-0001",
                "section_ordinal": 1,
                "display_text": "Первый",
                "tokens": ["первый"],
            },
            _book_record("sec-0001", "sec-0001-p0001", ["первый", "отрывок", "текста"]),
            {
                "record_kind": "section",
                "section_id": "sec-0002",
                "section_ordinal": 2,
                "display_text": "Второй",
                "tokens": ["второй"],
            },
            _book_record("sec-0002", "sec-0002-p0001", ["второй", "отрывок", "текста"]),
        ]
        self.book_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in book_records),
            encoding="utf-8",
        )

        self.asr_dir = self.tmp / "asr"
        self.asr_dir.mkdir()
        first = self.asr_dir / "story-2-1.json"
        second = self.asr_dir / "story-1-2.json"
        first.write_text(
            json.dumps(
                _asr_document(
                    "story-1-2.mp3",
                    [("второй", 1.0, 1.4), ("отрывок", 1.4, 1.8), ("текста", 1.8, 2.2)],
                )
            ),
            encoding="utf-8",
        )
        second.write_text(
            json.dumps(
                _asr_document(
                    "story-2-1.mp3",
                    [("первый", 0.0, 0.4), ("отрывок", 0.4, 0.8), ("текста", 0.8, 1.2)],
                )
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_writes_jsonl_and_summary_for_selected_section(self) -> None:
        code, stdout, stderr = self._invoke(
            [
                "align",
                str(self.book_path),
                str(self.asr_dir / "story-1-2.json"),
                "--sections",
                "sec-0002",
                "--summary",
            ]
        )

        self.assertEqual(code, 0)
        self.assertTrue(stdout.endswith("\n"))
        lines = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["target_id"], "sec-0002-p0001")
        self.assertEqual(lines[0]["status"], "found")
        summary = json.loads(stderr)
        self.assertEqual(summary["targets"], 1)
        self.assertEqual(summary["found"], 1)

    def test_output_file_matches_stdout(self) -> None:
        _, stdout, _ = self._invoke(
            [
                "align",
                str(self.book_path),
                str(self.asr_dir / "story-1-2.json"),
                "--section",
                "sec-0002",
            ]
        )
        output_path = self.tmp / "nested" / "alignment.jsonl"

        code, option_stdout, stderr = self._invoke(
            [
                "align",
                "--text",
                str(self.book_path),
                "--asr",
                str(self.asr_dir / "story-1-2.json"),
                "--sections",
                "sec-0002",
                "--output",
                str(output_path),
            ]
        )

        self.assertEqual(code, 0)
        self.assertEqual(option_stdout, "")
        self.assertEqual(stderr, "")
        self.assertEqual(output_path.read_text(encoding="utf-8"), stdout)
        sidecar = Path(str(output_path) + ".metadata.json")
        self.assertTrue(sidecar.is_file())
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(metadata["selected_sections"], ["sec-0002"])
        self.assertEqual(metadata["output"]["sha256"], sha256_file(output_path))

    def test_metadata_sidecar_contains_model_settings_and_input_hashes(self) -> None:
        asr_path = self.asr_dir / "with-metadata.json"
        payload = _asr_document(
            "story-1-2.mp3",
            [("второй", 1.0, 1.4), ("отрывок", 1.4, 1.8), ("текста", 1.8, 2.2)],
        )
        payload.update(
            {
                "schema_version": 1,
                "source": {
                    "path": "story-1-2.mp3",
                    "sha256": "audio-sha",
                    "probe": {"usable_duration_seconds": 100.0},
                },
                "selection": {"effective_start_seconds": 0.0, "effective_end_seconds": 60.0},
                "windowing": {
                    "window_seconds": 30.0,
                    "overlap_seconds": 5.0,
                    "windows": [{"index": 0}],
                },
                "model": {
                    "selector": "base",
                    "repo_id": "Systran/faster-whisper-base",
                    "resolved_revision": "rev-test",
                },
                "runtime": {"device": "cpu", "compute_type": "int8"},
                "asr_settings": {"language": "ru", "beam_size": 5},
                "packages": {"faster-whisper": "1.2.1"},
            }
        )
        asr_path.write_text(json.dumps(payload), encoding="utf-8")
        output_path = self.tmp / "with-metadata.jsonl"

        code, stdout, stderr = self._invoke(
            [
                "align",
                str(self.book_path),
                str(asr_path),
                "--sections",
                "sec-0002",
                "--output",
                str(output_path),
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr, "")

        sidecar = Path(str(output_path) + ".metadata.json")
        self.assertTrue(sidecar.is_file())
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["alignment"]["aligner"], "align.py")
        self.assertEqual(metadata["book"]["sha256"], sha256_file(self.book_path))
        self.assertEqual(metadata["selected_sections"], ["sec-0002"])
        self.assertEqual(metadata["summary"]["found"], 1)
        self.assertEqual(metadata["output"]["sha256"], sha256_file(output_path))
        asr_input = metadata["asr_inputs"][0]
        self.assertEqual(asr_input["sha256"], sha256_file(asr_path))
        self.assertEqual(asr_input["document_count"], 1)
        document = asr_input["documents"][0]
        self.assertEqual(document["model"]["resolved_revision"], "rev-test")
        self.assertEqual(document["runtime"]["compute_type"], "int8")
        self.assertEqual(document["asr_settings"]["language"], "ru")
        self.assertEqual(document["source"]["sha256"], "audio-sha")
        self.assertEqual(document["windowing"]["windows_recorded"], 1)
        self.assertEqual(document["result_summary"]["word_count"], 3)

        custom_metadata = self.tmp / "custom-alignment-metadata.json"
        code, stdout, stderr = self._invoke(
            [
                "align",
                str(self.book_path),
                str(asr_path),
                "--sections",
                "sec-0002",
                "--metadata-output",
                str(custom_metadata),
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(stdout.endswith("\n"))
        self.assertEqual(stderr, "")
        self.assertTrue(custom_metadata.is_file())
        custom = json.loads(custom_metadata.read_text(encoding="utf-8"))
        self.assertEqual(custom["output"]["path"], "-")

    def test_asr_directory_uses_natural_filename_order(self) -> None:
        code, stdout, stderr = self._invoke(
            ["align", str(self.book_path), "--asr-dir", str(self.asr_dir)]
        )

        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        records = [json.loads(line) for line in stdout.splitlines()]
        by_id = {item["target_id"]: item for item in records}
        self.assertEqual(
            by_id["sec-0001-p0001"]["segments"][0]["audio_file"],
            "story-2-1.mp3",
        )
        self.assertEqual(
            by_id["sec-0002-p0001"]["segments"][0]["audio_file"],
            "story-1-2.mp3",
        )

    def test_runtime_errors_return_one(self) -> None:
        missing = self.tmp / "missing.json"
        cases = [
            (["align", str(missing)], "cannot read book JSONL"),
            (
                ["align", str(self.book_path), "--sections", "sec-9999"],
                "unknown section ID(s): sec-9999",
            ),
            (
                ["align", str(self.book_path), "--asr-dir", str(self.tmp / "nope")],
                "ASR directory not found",
            ),
            (
                ["align", str(self.book_path), "--output", str(self.book_path)],
                "output path must differ",
            ),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv):
                code, stdout, stderr = self._invoke(argv)
                self.assertEqual(code, 1)
                self.assertEqual(stdout, "")
                self.assertTrue(stderr.startswith("error: "))
                self.assertIn(expected, stderr)

    def test_missing_text_exits_two_and_version_is_available(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_info:
            cli.main(["align"])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("the following arguments are required: text", stderr.getvalue())

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as exit_info:
            cli.main(["align", "--version"])
        self.assertEqual(exit_info.exception.code, 0)
        self.assertEqual(stdout.getvalue(), "align.py 1.0.0\n")


if __name__ == "__main__":
    unittest.main()
