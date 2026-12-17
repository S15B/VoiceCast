from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from actor_voice_id.annotation import AnnotationLibrary, PreparationPipeline
from actor_voice_id.annotation.preparation import (
    normalize_preparation_settings,
    suggest_audio_groups,
)
from actor_voice_id.artifacts import sha256_file, write_jsonl

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import write_cast_credits_csv, write_tiny_mp3
except ImportError:  # pragma: no cover
    from fixtures import write_cast_credits_csv, write_tiny_mp3


TINY_FB2 = """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <body>
    <title><p>Тестовый том</p></title>
    <section>
      <title><p>Пролог</p></title>
      <p>Первая реплика пролога.</p>
      <p>- Привет, — сказал он. — Как дела?</p>
    </section>
    <section>
      <title><p>Великая охота</p></title>
      <p>- Ладно, — сказал он. Тогда начнём.</p>
      <p>Третий абзац.</p>
    </section>
  </body>
</FictionBook>
"""


def write_tiny_fb2(path: Path, *, title: str = "Тестовый том") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TINY_FB2.replace("Тестовый том", title), encoding="utf-8")
    return path


def write_fb2_zip(path: Path, fb2_path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(fb2_path, arcname="book.fb2")
    return path


class PreparationBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.library = AnnotationLibrary(self.tmp / "workspace", self.tmp / "manifests")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_volume_text_import_scopes_section_ids_and_orders_collection(self) -> None:
        fb2 = write_tiny_fb2(self.tmp / "book.fb2")
        fb2_zip = write_fb2_zip(self.tmp / "book.fb2.zip", fb2)

        second = self.library.import_volume_text(
            volume_id="vol-2",
            volume_number=2,
            volume_title="Второй том",
            source_path=fb2_zip,
        )
        first = self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Первый том",
            source_path=fb2,
        )
        self.assertEqual(second["sections"][0]["section_id"], "sec-0001")
        self.assertEqual(first["sections"][0]["section_id"], "sec-0001")
        self.assertNotEqual(first["text_revision"], second["text_revision"])

        ordered = self.library.list_sections()
        self.assertEqual(
            [(item["volume_id"], item["section_id"]) for item in ordered],
            [
                ("vol-1", "sec-0001"),
                ("vol-1", "sec-0002"),
                ("vol-2", "sec-0001"),
                ("vol-2", "sec-0002"),
            ],
        )
        self.assertEqual(
            [item["section_kind"] for item in self.library.list_sections(volume_id="vol-1")],
            ["prologue", "story"],
        )

        repeated = self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Первый том",
            source_path=fb2,
        )
        self.assertEqual(repeated["text_revision"], first["text_revision"])
        self.assertEqual(len(self.library.list_sections(volume_id="vol-1")), 2)

    def test_suggest_audio_groups_uses_numeric_order_for_9_and_10(self) -> None:
        names = [
            "2-10-part.mp3",
            "2-9-part.mp3",
            "2-1-part.mp3",
            "1-2.mp3",
            "1-1.mp3",
            "story-10.mp3",
            "story-9.mp3",
        ]
        paths = []
        for name in names:
            path = self.tmp / name
            path.write_bytes(b"placeholder")
            paths.append(path)

        result = suggest_audio_groups(paths)
        self.assertEqual(
            [group["group_key"] for group in result["groups"]],
            ["1", "2", ""],
        )
        by_key = {group["group_key"]: group for group in result["groups"]}
        self.assertEqual(
            [part["file_name"] for part in by_key["2"]["parts"]],
            ["2-1-part.mp3", "2-9-part.mp3", "2-10-part.mp3"],
        )
        self.assertEqual(
            [part["file_name"] for part in by_key["1"]["parts"]],
            ["1-1.mp3", "1-2.mp3"],
        )
        self.assertEqual(
            [part["file_name"] for part in by_key[""]["parts"]],
            ["story-9.mp3", "story-10.mp3"],
        )
        self.assertEqual(
            by_key["2"]["parts"][2]["numeric_order"],
            [2, 10],
        )

    def test_interrupted_run_is_recovered_as_retryable_failure(self) -> None:
        fb2 = write_tiny_fb2(self.tmp / "book.fb2")
        self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Первый том",
            source_path=fb2,
        )
        audio = write_tiny_mp3(self.tmp / "1-9.mp3", seconds=1.0)
        prepared = self.library.create_preparation_run(
            volume_id="vol-1",
            recording_id="rec-interrupted",
            recording_title="Прерванная запись",
            section_ids=["sec-0001"],
            audio_parts=[audio],
            settings={"model_selector": "base"},
        )
        self.library.start_preparation_run(prepared["run_id"])

        reopened_library = AnnotationLibrary(self.tmp / "workspace", self.tmp / "manifests")
        PreparationPipeline(reopened_library, background=False)
        recovered = reopened_library.get_preparation_run(prepared["run_id"])
        self.assertEqual(recovered["status"], "failed")
        self.assertEqual(recovered["error"]["stage"], "transcribe")
        self.assertIn("restarted", recovered["error"]["message"].lower())

    def test_settings_reuse_shared_model_cache_when_workspace_cache_is_empty(self) -> None:
        shared = (self.tmp / "shared-models").resolve()
        workspace = (self.tmp / "empty-workspace").resolve()
        explicit = (self.tmp / "explicit-models").resolve()
        with mock.patch(
            "actor_voice_id.annotation.preparation.DEFAULT_MODEL_CACHE_DIR",
            shared,
        ), mock.patch(
            "actor_voice_id.annotation.preparation._cached_model_available",
            side_effect=lambda selector, cache_dir, revision: Path(cache_dir).resolve()
            == shared,
        ):
            settings = normalize_preparation_settings(
                {"model_selector": "base"},
                workspace,
            )
            self.assertEqual(Path(settings["model_cache_dir"]), shared)
            explicit_settings = normalize_preparation_settings(
                {"model_selector": "base", "model_cache_dir": str(explicit)},
                workspace,
            )
            self.assertEqual(Path(explicit_settings["model_cache_dir"]), explicit)

    def test_existing_run_switches_default_empty_cache_to_shared_model_cache(self) -> None:
        fb2 = write_tiny_fb2(self.tmp / "book.fb2")
        self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Первый том",
            source_path=fb2,
        )
        audio = write_tiny_mp3(self.tmp / "1-1.mp3", seconds=1.0)
        workspace_cache = (self.tmp / "workspace" / "asr" / "models").resolve()
        prepared = self.library.create_preparation_run(
            volume_id="vol-1",
            recording_id="rec-cache-fallback",
            recording_title="Фолбэк кэша",
            section_ids=["sec-0001"],
            audio_parts=[audio],
            settings=normalize_preparation_settings(
                {"model_selector": "base", "model_cache_dir": str(workspace_cache)},
                self.tmp / "workspace",
            ),
        )
        shared = (self.tmp / "shared-models").resolve()
        pipeline = PreparationPipeline(self.library, background=False)
        with mock.patch(
            "actor_voice_id.annotation.preparation.DEFAULT_MODEL_CACHE_DIR",
            shared,
        ), mock.patch(
            "actor_voice_id.annotation.preparation._cached_model_available",
            side_effect=lambda selector, cache_dir, revision: Path(cache_dir).resolve()
            == shared,
        ):
            effective = pipeline._effective_run_settings(
                self.library.get_preparation_run(prepared["run_id"])
            )
        self.assertEqual(Path(effective["model_cache_dir"]), shared)
        self.assertEqual(
            Path(self.library.get_preparation_run(prepared["run_id"])["settings"]["model_cache_dir"]),
            shared,
        )

    def test_pipeline_retry_summary_review_manifest_and_alignment_rerun(self) -> None:
        fb2 = write_tiny_fb2(self.tmp / "book.fb2")
        self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Первый том",
            source_path=fb2,
        )
        part_9 = write_tiny_mp3(self.tmp / "audio" / "1-9.mp3", seconds=5.0, frequency=220.0)
        part_10 = write_tiny_mp3(self.tmp / "audio" / "1-10.mp3", seconds=5.0, frequency=330.0)
        suggested = suggest_audio_groups([part_10, part_9])["groups"][0]["parts"]
        ordered_paths = [part["path"] for part in suggested]
        self.assertEqual([Path(path).name for path in ordered_paths], ["1-9.mp3", "1-10.mp3"])

        calls = {"transcribe": [], "align": 0, "progress": []}
        state = {"fail_transcribe_once": "1-10.mp3", "fail_align_once": True, "changed": False}

        def fake_transcribe(source_path, start, end, **kwargs):
            name = Path(source_path).name
            calls["transcribe"].append(name)
            callback = kwargs.get("progress_callback")
            if callback:
                callback(
                    {
                        "phase": "cache_ready",
                        "windows_total": 1,
                        "windows_completed": 0,
                        "cache_hits": 0,
                        "cache_misses": 1,
                    }
                )
                callback(
                    {
                        "phase": "window_completed",
                        "windows_total": 1,
                        "windows_completed": 1,
                        "cache_hits": 0,
                        "cache_misses": 1,
                    }
                )
            if state["fail_transcribe_once"] == name:
                state["fail_transcribe_once"] = ""
                raise RuntimeError("synthetic transcription failure")
            output_path = Path(kwargs["output_path"])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    {
                        "source": {"path": str(source_path)},
                        "selection": {
                            "effective_start_seconds": start,
                            "effective_end_seconds": end,
                        },
                    }
                ),
                encoding="utf-8",
            )
            return {
                "status": "completed",
                "output": str(output_path),
                "interval_seconds": [start, end],
                "model": "base",
                "resolved_revision": "r" * 40,
                "cache_hits": 0,
                "cache_misses": 1,
            }

        def alignment_records():
            second_end = 1.35 if state["changed"] else 1.2
            return [
                {
                    "target_id": "sec-0001-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(part_9), "start_sec": 0.1, "end_sec": 0.8}
                    ],
                    "start_trimmed": True,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0001-p0002-s001",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(part_9), "start_sec": 3.0, "end_sec": 4.9},
                        {"audio_file": str(part_10), "start_sec": 0.1, "end_sec": second_end},
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0001-p0002-s002",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(part_10), "start_sec": 1.5, "end_sec": 2.5}
                    ],
                    "start_trimmed": False,
                    "end_trimmed": True,
                },
                {
                    "target_id": "sec-0002-p0001-s001",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(part_10), "start_sec": 2.8, "end_sec": 3.4}
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0002-p0001",
                    "target_kind": "paragraph",
                    "status": "not_found",
                    "reason": "ambiguous_match",
                    "segments": [],
                    "start_trimmed": False,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0002-p0002",
                    "target_kind": "paragraph",
                    "status": "not_found",
                    "reason": "no_reliable_match",
                    "segments": [],
                    "start_trimmed": False,
                    "end_trimmed": False,
                },
            ]

        def fake_align(
            book_path,
            asr_paths,
            *,
            output_path,
            section_ids,
            metadata_output_path=None,
            progress_callback=None,
        ):
            calls["align"] += 1
            if progress_callback:
                progress_callback({"phase": "targets_selected", "targets_total": 6, "completed_targets": 0})
                progress_callback({"phase": "evaluating_targets", "targets_total": 6, "completed_targets": 6})
                progress_callback({"phase": "writing"})
            if state["fail_align_once"]:
                state["fail_align_once"] = False
                raise RuntimeError("synthetic alignment failure")
            records = alignment_records()
            output_path = Path(output_path)
            write_jsonl(records, str(output_path))
            if metadata_output_path is not None:
                metadata_path = Path(metadata_output_path)
                metadata_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "selected_sections": list(section_ids),
                            "book": {"path": str(book_path)},
                            "asr_inputs": [{"path": str(path)} for path in asr_paths],
                            "output": {
                                "path": str(output_path),
                                "sha256": sha256_file(output_path),
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            return records

        pipeline = PreparationPipeline(
            self.library,
            transcribe_runner=fake_transcribe,
            align_runner=fake_align,
            background=False,
        )
        prepared = pipeline.prepare_run(
            volume_id="vol-1",
            recording_id="rec-1",
            recording_title="Первый рассказ и пролог",
            section_ids=["sec-0002", "sec-0001"],
            audio_parts=ordered_paths,
            settings={"model_selector": "base", "cpu_threads": 1},
        )
        self.assertEqual(
            [part["file_name"] for part in prepared["parts"]],
            ["1-9.mp3", "1-10.mp3"],
        )
        self.assertEqual(
            [section["section_id"] for section in prepared["selected_sections"]],
            ["sec-0001", "sec-0002"],
        )
        run_id = prepared["run_id"]

        first = pipeline.start(run_id, background=False)
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["stage"], "transcribe")
        self.assertEqual(first["error"]["stage"], "transcribe")
        self.assertEqual(first["error"]["source"], "1-10.mp3")
        self.assertEqual([part["status"] for part in first["parts"]], ["completed", "failed"])

        second = pipeline.retry(run_id, background=False)
        self.assertEqual(second["status"], "failed")
        self.assertEqual(second["stage"], "align")
        self.assertEqual(second["error"]["stage"], "align")
        self.assertTrue(second["all_parts_completed"])
        self.assertEqual(calls["transcribe"], ["1-9.mp3", "1-10.mp3", "1-10.mp3"])
        self.assertEqual(calls["align"], 1)

        completed = pipeline.retry(run_id, background=False)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["stage"], "completed")
        self.assertEqual(completed["attempt_count"], 3)
        self.assertEqual(calls["transcribe"], ["1-9.mp3", "1-10.mp3", "1-10.mp3"])
        self.assertEqual(calls["align"], 2)
        summary = completed["summary"]
        self.assertEqual(summary["targets"], 6)
        self.assertEqual(summary["found"], 4)
        self.assertEqual(summary["trimmed"], 2)
        self.assertEqual(summary["start_trimmed"], 1)
        self.assertEqual(summary["end_trimmed"], 1)
        self.assertEqual(summary["cross_file"], 1)
        self.assertEqual(summary["not_found"], 2)
        self.assertEqual(
            summary["not_found_reasons"],
            {"ambiguous_match": 1, "no_reliable_match": 1},
        )
        self.assertEqual(len(summary["asr_coverage"]), 2)
        self.assertAlmostEqual(
            summary["total_asr_seconds"],
            sum(part["duration_seconds"] for part in prepared["parts"]),
            places=4,
        )
        self.assertEqual(summary["model"]["resolved_revisions"], ["r" * 40])

        cast_csv = write_cast_credits_csv(self.tmp / "cast_credits.csv")
        self.library.import_cast_credits(cast_csv)
        actor = self.library.list_actors(query="Анна", limit=1)[0]
        credit = self.library.search_cast_credits(
            actor_id=actor["actor_id"], limit=1
        )[0]
        role = self.library.create_role(
            "Бельзедор",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        resolved = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )
        clip_id = resolved["clip_id"]
        proposal = self.library.get_clip(clip_id)["current_proposal"]
        corrected_segments = [
            {
                "source_audio_id": proposal["segments"][0]["source_audio_id"],
                "start_sec": 3.05,
                "end_sec": 4.85,
            },
            {
                "source_audio_id": proposal["segments"][1]["source_audio_id"],
                "start_sec": 0.12,
                "end_sec": 1.22,
            },
        ]
        saved = self.library.save_review(
            clip_id,
            segments=corrected_segments,
            role_id=role["role_id"],
            actor_id=actor["actor_id"],
            cast_credit_id=credit["cast_credit_id"],
            quality_flags=["overlapping_speakers"],
            notes="reviewed cross-file interval",
        )
        self.assertEqual(saved["review"]["file"], "")
        manifest_path = Path(saved["manifest_files"][0])
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["clip_id"], clip_id)
        self.assertEqual(row["target_id"], "sec-0001-p0002-s001")
        self.assertEqual(row["target_kind"], "direct_speech")
        self.assertEqual(row["volume_id"], "vol-1")
        self.assertEqual(row["section_id"], "sec-0001")
        self.assertEqual(row["segments"], corrected_segments)
        self.assertEqual(row["role_id"], role["role_id"])
        self.assertEqual(row["actor_id"], actor["actor_id"])
        self.assertEqual(row["review_status"], "reviewed")
        self.assertEqual(row["quality_flags"], ["overlapping_speakers"])
        self.assertEqual(row["file"], "")
        self.assertEqual(row["source_catalog_file"], "../sources.jsonl")

        source_catalog_path = self.tmp / "manifests" / "sources.jsonl"
        source_rows = [
            json.loads(line)
            for line in source_catalog_path.read_text(encoding="utf-8").splitlines()
        ]
        by_name = {item["file_name"]: item for item in source_rows}
        self.assertEqual(by_name["1-9.mp3"]["content_sha256"], sha256_file(part_9))
        self.assertEqual(by_name["1-10.mp3"]["content_sha256"], sha256_file(part_10))
        self.assertEqual(by_name["1-9.mp3"]["recordings"][0]["recording_id"], "rec-1")
        self.assertEqual(by_name["1-10.mp3"]["recordings"][0]["position"], 2)

        state["changed"] = True
        rerun = pipeline.rerun_alignment(run_id, background=False)
        self.assertEqual(rerun["status"], "completed")
        self.assertEqual(calls["transcribe"], ["1-9.mp3", "1-10.mp3", "1-10.mp3"])
        self.assertEqual(calls["align"], 3)
        detail = self.library.get_clip(clip_id)
        self.assertIsNotNone(detail["review"])
        self.assertEqual(detail["review"]["segments"], corrected_segments)
        self.assertEqual(detail["review"]["role_id"], role["role_id"])
        self.assertTrue(detail["proposal_changed"])

        reopened_library = AnnotationLibrary(
            self.tmp / "workspace", self.tmp / "manifests"
        )
        reopened_run = reopened_library.get_preparation_run(run_id)
        self.assertEqual(reopened_run["status"], "completed")
        self.assertEqual(reopened_run["summary"]["found"], 4)
        reopened_clip = reopened_library.get_clip(clip_id)
        self.assertEqual(reopened_clip["review"]["segments"], corrected_segments)


if __name__ == "__main__":
    unittest.main()
