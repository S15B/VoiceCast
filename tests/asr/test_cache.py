from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from actor_voice_id.asr.cache import (
    CACHE_SCHEMA_VERSION,
    _atomic_write_json,
    _load_cache_entry,
    build_cache_key_payload,
    cache_file_path,
    compute_cache_key,
)
from actor_voice_id.asr.engine import ASR_SETTINGS, MODEL_REPO_IDS, ModelSnapshot
from actor_voice_id.asr.windows import WindowSpec
from actor_voice_id.audio.source import SourceIdentity


class CacheTests(unittest.TestCase):
    def _fixtures(self):
        source = SourceIdentity("/x.mp3", 100, 123, "a" * 64)
        window = WindowSpec(0, 0.0, 30.0, 0, 480_000, 480_000)
        snapshot = ModelSnapshot(
            "base", MODEL_REPO_IDS["base"], "main", "b" * 40,
            "cache_ref", "/models/snap", 1000, 2000,
        )
        versions = {"av": "19.1.0", "faster-whisper": "1.2.1"}
        return source, window, snapshot, versions

    def _valid_entry(self, cache_key: str) -> dict[str, object]:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "window": {
                "start_sample": 0,
                "end_sample": 480_000,
                "samples": 480_000,
            },
            "inference": {"language": "ru"},
            "words": [
                {
                    "word": " слово",
                    "start": 0.25,
                    "end": 0.5,
                    "probability": 0.9,
                }
            ],
        }

    def test_cache_key_sensitivity_and_roundtrip(self) -> None:
        source, window, snapshot, versions = self._fixtures()
        payload = build_cache_key_payload(source, window, snapshot, versions, 4)
        self.assertEqual(CACHE_SCHEMA_VERSION, 2)
        self.assertEqual(payload["cache_schema_version"], CACHE_SCHEMA_VERSION)
        key = compute_cache_key(payload)
        self.assertEqual(key, compute_cache_key(build_cache_key_payload(source, window, snapshot, versions, 4)))
        self.assertNotEqual(key, compute_cache_key(build_cache_key_payload(source, window, snapshot, versions, 2)))
        other_window = WindowSpec(0, 5.0, 35.0, 80_000, 560_000, 480_000)
        self.assertNotEqual(key, compute_cache_key(build_cache_key_payload(source, other_window, snapshot, versions, 4)))
        other_source = SourceIdentity("/y.mp3", 100, 123, "c" * 64)
        self.assertNotEqual(key, compute_cache_key(build_cache_key_payload(other_source, window, snapshot, versions, 4)))
        other_model = ModelSnapshot(
            "base", MODEL_REPO_IDS["base"], "main", "d" * 40,
            "cache_ref", "/models/snap", 1000, 2000,
        )
        self.assertNotEqual(key, compute_cache_key(build_cache_key_payload(source, window, other_model, versions, 4)))
        changed_settings = json.loads(json.dumps(ASR_SETTINGS))
        changed_settings["language"] = "en"
        self.assertNotEqual(
            key,
            compute_cache_key(build_cache_key_payload(source, window, snapshot, versions, 4, changed_settings)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            path = cache_file_path(cache_dir, key)
            entry = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "cache_key": key,
                "window": {"start_sample": 0, "end_sample": 480_000, "samples": 480_000},
                "inference": {"language": "ru"},
                "words": [],
            }
            _atomic_write_json(path, entry)
            self.assertIsNotNone(_load_cache_entry(cache_dir, key, window))
            path.write_text("{broken", encoding="utf-8")
            self.assertIsNone(_load_cache_entry(cache_dir, key, window))

    def test_exact_cache_key_vector(self) -> None:
        source, window, snapshot, versions = self._fixtures()
        payload = build_cache_key_payload(source, window, snapshot, versions, 4)
        self.assertEqual(
            compute_cache_key(payload),
            "dc0ffe425bba62b65dce86cf758add779e589046e843ffa93180e9545613f82e",
        )

    def test_cache_payload_defaults_to_asr_settings_object(self) -> None:
        source, window, snapshot, versions = self._fixtures()
        default_payload = build_cache_key_payload(source, window, snapshot, versions, 4)
        explicit_payload = build_cache_key_payload(source, window, snapshot, versions, 4, ASR_SETTINGS)
        self.assertEqual(default_payload, explicit_payload)

    def test_cache_load_rejects_corrupt_invalid_utf8_and_bad_words(self) -> None:
        source, window, snapshot, versions = self._fixtures()
        key = compute_cache_key(
            build_cache_key_payload(source, window, snapshot, versions, 4)
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            path = cache_file_path(cache_dir, key)
            path.parent.mkdir(parents=True, exist_ok=True)

            path.write_bytes(b"\xff\xfe\x00")
            self.assertIsNone(_load_cache_entry(cache_dir, key, window))

            path.write_text("{broken", encoding="utf-8")
            self.assertIsNone(_load_cache_entry(cache_dir, key, window))

            valid = self._valid_entry(key)
            _atomic_write_json(path, valid)
            self.assertEqual(_load_cache_entry(cache_dir, key, window), valid)

            bad_words = [
                {},
                {"word": " слово", "start": 0.1, "end": 10**400, "probability": 0.9},
                {"word": " слово", "start": 0.1, "end": 0.2},
                {"word": "", "start": 0.1, "end": 0.2, "probability": 0.9},
                {"word": 7, "start": 0.1, "end": 0.2, "probability": 0.9},
                {
                    "word": " слово",
                    "start": math.nan,
                    "end": 0.2,
                    "probability": 0.9,
                },
                {
                    "word": " слово",
                    "start": 0.1,
                    "end": math.inf,
                    "probability": 0.9,
                },
                {
                    "word": " слово",
                    "start": 0.1,
                    "end": 0.2,
                    "probability": math.nan,
                },
                {
                    "word": " слово",
                    "start": 0.1,
                    "end": 0.2,
                    "probability": "0.9",
                },
                {
                    "word": " слово",
                    "start": 0.1,
                    "end": 0.2,
                    "probability": 1.1,
                },
                {
                    "word": " слово",
                    "start": 0.3,
                    "end": 0.2,
                    "probability": 0.9,
                },
                {
                    "word": " слово",
                    "start": 30.1,
                    "end": 30.2,
                    "probability": 0.9,
                },
            ]
            for bad_word in bad_words:
                with self.subTest(word=bad_word):
                    entry = json.loads(json.dumps(valid))
                    entry["words"] = [bad_word]
                    _atomic_write_json(path, entry)
                    self.assertIsNone(_load_cache_entry(cache_dir, key, window))

    def test_cache_load_validates_optional_fields_and_preserves_valid_metadata(self) -> None:
        source, window, snapshot, versions = self._fixtures()
        key = compute_cache_key(
            build_cache_key_payload(source, window, snapshot, versions, 4)
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            path = cache_file_path(cache_dir, key)

            entry = self._valid_entry(key)
            entry["inference"] = {
                "language": None,
                "language_probability": None,
                "duration": None,
                "duration_after_vad": None,
            }
            _atomic_write_json(path, entry)
            self.assertEqual(_load_cache_entry(cache_dir, key, window), entry)

            entry["word_stats"] = {
                "raw_word_count": 1,
                "accepted_word_count": 1,
                "custom_counter": 3,
            }
            entry["timings"] = {
                "decode_seconds": 0.25,
                "inference_seconds": 1.5,
                "custom_timing": "kept",
            }
            _atomic_write_json(path, entry)
            self.assertEqual(_load_cache_entry(cache_dir, key, window), entry)

            malformed_optionals = [
                ("word_stats", []),
                ("word_stats", None),
                ("word_stats", {"raw_word_count": "1"}),
                ("word_stats", {"raw_word_count": -1}),
                ("word_stats", {"accepted_word_count": True}),
                ("timings", []),
                ("timings", None),
                ("timings", {"decode_seconds": "1.0"}),
                ("timings", {"decode_seconds": math.nan}),
                ("timings", {"inference_seconds": -0.1}),
            ]
            for field, malformed in malformed_optionals:
                with self.subTest(field=field, malformed=malformed):
                    broken = json.loads(json.dumps(self._valid_entry(key)))
                    broken[field] = malformed
                    _atomic_write_json(path, broken)
                    self.assertIsNone(_load_cache_entry(cache_dir, key, window))

            old_schema = self._valid_entry(key)
            old_schema["schema_version"] = CACHE_SCHEMA_VERSION - 1
            _atomic_write_json(path, old_schema)
            self.assertIsNone(_load_cache_entry(cache_dir, key, window))


if __name__ == "__main__":
    unittest.main()
