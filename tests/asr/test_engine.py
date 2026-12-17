from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from actor_voice_id.asr.engine import (
    ModelResolutionError,
    ModelSnapshot,
    _resolve_model_live,
    _snapshot_revision,
    _transcribe_window_live,
    _validate_model_dir,
)
from actor_voice_id.asr.overlap import RawWord
from actor_voice_id.asr.windows import WindowSpec


class EngineTests(unittest.TestCase):
    def test_missing_cached_model_fails_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelResolutionError) as ctx:
                _resolve_model_live("small", Path(tmp), None, "main", False)
            self.assertIn("not present in local cache", str(ctx.exception))

    def test_model_download_reports_byte_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "models"
            revision = "a" * 40
            snapshot_dir = cache_dir / "models--Systran--faster-whisper-base" / "snapshots" / revision
            snapshot_dir.mkdir(parents=True)
            for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
                (snapshot_dir / name).write_bytes(b"x")
            events: list[dict[str, object]] = []

            def fake_snapshot_download(repo_id: str, **kwargs):
                if kwargs.get("local_files_only"):
                    raise OSError("not cached")
                progress_class = kwargs["tqdm_class"]
                bar = progress_class(
                    total=1000,
                    initial=0,
                    desc="Downloading bytes",
                    unit="B",
                )
                bar.update(250)
                bar.set_description_str("Download complete")
                bar.close()
                return str(snapshot_dir)

            with mock.patch(
                "huggingface_hub.snapshot_download",
                side_effect=fake_snapshot_download,
            ):
                snapshot = _resolve_model_live(
                    "base",
                    cache_dir,
                    None,
                    "main",
                    True,
                    progress_callback=events.append,
                )
            self.assertEqual(snapshot.resolved_revision, revision)
            phases = [event.get("phase") for event in events]
            self.assertIn("model_download_started", phases)
            self.assertIn("model_download", phases)
            self.assertIn("model_download_complete", phases)
            progress_event = next(event for event in events if event.get("phase") == "model_download")
            self.assertEqual(progress_event["bytes_done"], 250)
            self.assertEqual(progress_event["bytes_total"], 1000)

    def test_validate_model_dir_reports_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            with self.assertRaises(ModelResolutionError) as ctx:
                _validate_model_dir(model_dir)
            self.assertEqual(
                str(ctx.exception),
                f"Model directory {model_dir} is incomplete; missing: model.bin, config.json, tokenizer.json, vocabulary.*",
            )

    def test_snapshot_revision_uses_snapshot_name_or_local_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            revision = "e" * 40
            snapshot_dir = root / "snapshots" / revision
            snapshot_dir.mkdir(parents=True)
            self.assertEqual(_snapshot_revision(snapshot_dir), (revision, "snapshot_path"))

            local_dir = root / "local"
            local_dir.mkdir()
            (local_dir / "model.bin").write_bytes(b"m")
            (local_dir / "vocabulary.txt").write_bytes(b"v")
            resolved, source = _snapshot_revision(local_dir)
            self.assertTrue(resolved.startswith("sha256:"))
            self.assertEqual(source, "local_files")

    def test_transcribe_window_live_extracts_words_and_inference_fields(self) -> None:
        class Word:
            def __init__(self, word, start, end, probability):
                self.word = word
                self.start = start
                self.end = end
                self.probability = probability

        class Segment:
            words = [
                Word(" привет", 0.1, 0.4, 0.9),
                Word(" без времени", None, None, None),
            ]

        class Info:
            language = "ru"
            language_probability = 0.99
            duration = 3.0
            duration_after_vad = 2.5

        class Model:
            def __init__(self) -> None:
                self.calls = []

            def transcribe(self, audio, **settings):
                self.calls.append((audio, settings))
                return [Segment()], Info()

        model = Model()
        window = WindowSpec(0, 0.0, 3.0, 0, 48_000, 48_000)
        audio = [0.0] * 48_000
        settings = {"language": "ru"}
        inference = _transcribe_window_live(model, audio, settings, window)
        self.assertEqual(model.calls, [(audio, settings)])
        self.assertEqual(inference.words[0], RawWord(" привет", 0.1, 0.4, 0.9))
        self.assertTrue(math.isnan(inference.words[1].start))
        self.assertTrue(math.isnan(inference.words[1].end))
        self.assertEqual(inference.words[1].probability, 0.0)
        self.assertEqual(inference.language, "ru")
        self.assertEqual(inference.language_probability, 0.99)
        self.assertEqual(inference.duration, 3.0)
        self.assertEqual(inference.duration_after_vad, 2.5)


if __name__ == "__main__":
    unittest.main()
