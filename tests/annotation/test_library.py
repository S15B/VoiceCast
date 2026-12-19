from __future__ import annotations

import concurrent.futures
import json
import math
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from actor_voice_id.annotation import (
    AnnotationError,
    AnnotationLibrary,
    AnnotationImportError,
)
from actor_voice_id.annotation.library import QueueFilters, normalize_queue_filters
from actor_voice_id.annotation.models import stable_role_id

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_cast_credits_csv,
        write_text_jsonl,
        write_tiny_mp3,
        write_two_section_text_jsonl,
    )
except ImportError:  # pragma: no cover
    from fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_cast_credits_csv,
        write_text_jsonl,
        write_tiny_mp3,
        write_two_section_text_jsonl,
    )


class AnnotationLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._audio_tmp = tempfile.TemporaryDirectory()
        audio_root = Path(cls._audio_tmp.name)
        cls.audio_a = write_tiny_mp3(audio_root / "part-a.mp3", frequency=220.0)
        cls.audio_b = write_tiny_mp3(audio_root / "part-b.mp3", frequency=440.0)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._audio_tmp.cleanup()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.workspace = self.tmp / "workspace"
        self.manifests = self.tmp / "manifests"
        self.library = AnnotationLibrary(self.workspace, self.manifests)
        self.text_v1 = write_text_jsonl(self.tmp / "text-v1.jsonl", variant="v1")
        self.text_v2 = write_text_jsonl(self.tmp / "text-v2.jsonl", variant="v2")
        self.align_v1 = write_alignment_jsonl(
            self.tmp / "align-v1.jsonl", alignment_rows(self.audio_a, self.audio_b)
        )
        self.cast_csv = write_cast_credits_csv(self.tmp / "cast_credits.csv")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _import(
        self,
        *,
        volume_id: str = "vol-1",
        volume_number: int = 1,
        recording_id: str = "rec-1",
        text_path: Path | None = None,
        alignment_path: Path | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        return self.library.import_alignment(
            volume_id=volume_id,
            volume_number=volume_number,
            volume_title=f"Том {volume_number}",
            text_jsonl=text_path or self.text_v1,
            recording_id=recording_id,
            recording_title=f"Запись {recording_id}",
            alignment_jsonl=alignment_path or self.align_v1,
            **kwargs,
        )

    def _alignment_with_paragraph_p0003_found(self, path: Path) -> Path:
        rows = alignment_rows(self.audio_a, self.audio_b)
        for row in rows:
            if row["target_id"] == "sec-0001-p0003":
                row.pop("reason", None)
                row.update(
                    {
                        "status": "found",
                        "segments": [
                            {
                                "audio_file": str(self.audio_a),
                                "start_sec": 0.0,
                                "end_sec": 0.8,
                            }
                        ],
                        "start_trimmed": False,
                        "end_trimmed": False,
                    }
                )
        return write_alignment_jsonl(path, rows)

    def test_import_preserves_intervals_flags_and_orders_queue(self) -> None:
        result = self._import()

        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["found"], 3)
        self.assertEqual(result["not_found"], 1)
        self.assertEqual(result["clips_created"], 4)
        self.assertEqual(len(result["audio_sources"]), 2)
        self.assertTrue(all(src["availability"] == "available" for src in result["audio_sources"]))
        self.assertTrue(all(src["content_sha256"] for src in result["audio_sources"]))
        self.assertTrue(all(src["duration_seconds"] > 4.0 for src in result["audio_sources"]))

        queue = self.library.list_queue(scope="active", limit=None)
        self.assertEqual(queue["total"], 3)
        self.assertEqual(
            [item["target_id"] for item in queue["items"]],
            [
                "sec-0001-p0001",
                "sec-0001-p0002-s001",
                "sec-0001-p0002-s002",
            ],
        )
        self.assertEqual([item["queue_position"] for item in queue["items"]], [1, 2, 3])

        resolved = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )
        self.assertEqual(resolved["count"], 1)
        detail = self.library.get_clip(resolved["clip_id"])
        self.assertEqual(detail["paragraph"]["paragraph_id"], "sec-0001-p0002")
        self.assertEqual(detail["target"]["highlighted_text"], "Ладно,")
        proposal = detail["current_proposal"]
        self.assertEqual(
            proposal["segments"],
            [
                {
                    "source_audio_id": proposal["segments"][0]["source_audio_id"],
                    "start_sec": 3.0,
                    "end_sec": 5.0,
                },
                {
                    "source_audio_id": proposal["segments"][1]["source_audio_id"],
                    "start_sec": 0.2,
                    "end_sec": 1.4,
                },
            ],
        )
        self.assertNotEqual(
            proposal["segments"][0]["source_audio_id"],
            proposal["segments"][1]["source_audio_id"],
        )
        self.assertFalse(proposal["start_trimmed"])
        self.assertFalse(proposal["end_trimmed"])
        self.assertEqual(len(proposal["segment_details"]), 2)
        self.assertTrue(all(seg["duration_seconds"] > 4.0 for seg in proposal["segment_details"]))

        partial = self.library.get_clip(
            self.library.resolve_target(volume_id="vol-1", target_id="sec-0001-p0001")["clip_id"]
        )
        self.assertTrue(partial["current_proposal"]["start_trimmed"])
        self.assertFalse(partial["current_proposal"]["end_trimmed"])

        summary = self.library.summary()
        self.assertEqual(summary["counts"]["queue_items"], 3)
        self.assertEqual(summary["counts"]["not_found"], 1)
        self.assertEqual(summary["counts"]["not_found_reasons"], {"no_reliable_match": 1})
        self.assertEqual(summary["counts"]["trimmed"], 1)
        self.assertEqual(summary["counts"]["cross_file"], 1)

    def test_two_volumes_with_matching_local_ids_remain_distinct(self) -> None:
        self._import(volume_id="vol-1", volume_number=1, recording_id="rec-1")
        align_v2 = write_alignment_jsonl(
            self.tmp / "align-v2.jsonl", alignment_rows(self.audio_a, self.audio_b)
        )
        self._import(
            volume_id="vol-2",
            volume_number=2,
            recording_id="rec-2",
            text_path=self.text_v2,
            alignment_path=align_v2,
        )

        first = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )
        second = self.library.resolve_target(
            volume_id="vol-2", target_id="sec-0001-p0002-s002"
        )
        self.assertEqual(first["count"], 1)
        self.assertEqual(second["count"], 1)
        self.assertNotEqual(first["clip_id"], second["clip_id"])
        first_detail = self.library.get_clip(first["clip_id"])
        second_detail = self.library.get_clip(second["clip_id"])
        self.assertEqual(first_detail["clip"]["volume_id"], "vol-1")
        self.assertEqual(second_detail["clip"]["volume_id"], "vol-2")
        self.assertIn("вариант v1", first_detail["target"]["highlighted_text"])
        self.assertIn("вариант v2", second_detail["target"]["highlighted_text"])
        queue = self.library.list_queue(scope="active", limit=None)
        volumes_in_order = [item["volume_id"] for item in queue["items"]]
        self.assertEqual(volumes_in_order, ["vol-1", "vol-1", "vol-1", "vol-2", "vol-2", "vol-2"])

    def test_repeated_import_preserves_clip_ids_and_is_idempotent(self) -> None:
        first = self._import()
        before = self.library.list_queue(scope="active", limit=None)
        first_ids = [item["clip_id"] for item in before["items"]]

        second = self._import()
        after = self.library.list_queue(scope="active", limit=None)
        second_ids = [item["clip_id"] for item in after["items"]]

        self.assertEqual(first_ids, second_ids)
        self.assertEqual(second["clips_created"], 0)
        self.assertEqual(second["clips_existing"], 4)
        self.assertEqual(second["proposals_created"], 0)
        self.assertEqual(second["proposals_unchanged"], 4)
        self.assertEqual(first["alignment_runs"][0]["alignment_run_id"], second["alignment_runs"][0]["alignment_run_id"])
        summary = self.library.summary()
        self.assertEqual(len(summary["alignment_runs"]), 1)
        self.assertEqual(summary["alignment_runs"][0]["import_count"], 2)
        detail = self.library.get_clip(first_ids[1])
        self.assertEqual(len(detail["proposal_history"]), 1)

    def test_changed_alignment_preserves_review_and_exposes_changed_proposal(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        saved = self.library.save_review(clip_id)
        old_basis_id = saved["review"]["basis_proposal_id"]
        self.assertEqual(saved["review"]["review_revision"], 1)
        manifest_path = Path(saved["manifest_files"][0])
        self.assertTrue(manifest_path.is_file())
        manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(manifest_rows), 1)
        self.assertEqual(manifest_rows[0]["schema_version"], 2)
        self.assertEqual(manifest_rows[0]["segments_source"], "alignment")
        self.assertEqual(manifest_rows[0]["alignment_status_at_review"], "found")
        self.assertEqual(manifest_rows[0]["proposal_id"], old_basis_id)
        self.assertEqual(manifest_rows[0]["segments"][0]["end_sec"], 5.0)

        changed_path = write_alignment_jsonl(
            self.tmp / "align-changed.jsonl",
            alignment_rows(self.audio_a, self.audio_b, changed=True),
        )
        result = self._import(alignment_path=changed_path)
        self.assertEqual(result["clips_created"], 0)
        self.assertEqual(result["changed_reviewed_proposals"], 1)

        detail = self.library.get_clip(clip_id)
        self.assertTrue(detail["proposal_changed"])
        self.assertIn("segments", detail["changed_fields"])
        self.assertIn("start_trimmed", detail["changed_fields"])
        self.assertEqual(detail["review"]["basis_proposal_id"], old_basis_id)
        self.assertEqual(detail["review"]["segments"][0]["end_sec"], 5.0)
        self.assertEqual(detail["basis_proposal"]["segments"][0]["end_sec"], 5.0)
        self.assertEqual(detail["current_proposal"]["segments"][0]["end_sec"], 4.6)
        self.assertTrue(detail["current_proposal"]["start_trimmed"])
        self.assertEqual(detail["review"]["review_revision"], 1)

        manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(manifest_rows[0]["proposal_id"], old_basis_id)
        self.assertEqual(manifest_rows[0]["segments"][0]["end_sec"], 5.0)
        summary = self.library.summary()
        self.assertEqual(summary["counts"]["proposal_changed"], 1)

    def test_not_found_and_omitted_targets_remain_addressable(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        self.library.save_review(clip_id)

        not_found_path = write_alignment_jsonl(
            self.tmp / "align-not-found.jsonl",
            alignment_rows(
                self.audio_a,
                self.audio_b,
                not_found_target="sec-0001-p0002-s001",
            ),
        )
        self._import(alignment_path=not_found_path)
        detail = self.library.get_clip(clip_id)
        self.assertEqual(detail["clip"]["latest_state"], "not_found")
        self.assertEqual(detail["current_proposal"]["reason"], "no_reliable_match")
        self.assertIsNotNone(detail["review"])
        self.assertTrue(detail["proposal_changed"])
        self.assertFalse(detail["queue"]["eligible"])
        self.assertNotIn(
            clip_id,
            {item["clip_id"] for item in self.library.list_queue(scope="active", limit=None)["items"]},
        )
        self.assertIn(
            clip_id,
            {item["clip_id"] for item in self.library.list_queue(scope="retained", limit=None)["items"]},
        )
        summary = self.library.summary()
        self.assertEqual(summary["counts"]["not_found"], 2)
        self.assertEqual(summary["counts"]["not_found_reasons"], {"no_reliable_match": 2})

        omitted_path = write_alignment_jsonl(
            self.tmp / "align-omitted.jsonl",
            alignment_rows(
                self.audio_a,
                self.audio_b,
                omit_target="sec-0001-p0002-s001",
            ),
        )
        self._import(alignment_path=omitted_path)
        detail = self.library.get_clip(clip_id)
        self.assertEqual(detail["clip"]["latest_state"], "absent")
        self.assertIsNotNone(detail["review"])
        self.assertIn(
            clip_id,
            {item["clip_id"] for item in self.library.list_queue(scope="retained", limit=None)["items"]},
        )
        self.assertEqual(self.library.resolve_target(volume_id="vol-1", target_id="sec-0001-p0002-s001")["clip_id"], clip_id)

    def test_changed_fb2_revision_keeps_prior_review_on_original_revision(self) -> None:
        self._import()
        old_clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]
        self.library.save_review(old_clip_id)

        align_v2 = write_alignment_jsonl(
            self.tmp / "align-v2-revision.jsonl",
            alignment_rows(self.audio_a, self.audio_b),
        )
        self._import(text_path=self.text_v2, alignment_path=align_v2)

        current = self.library.resolve_target(
            volume_id="vol-1",
            target_id="sec-0001-p0002-s002",
            current_text_only=True,
        )
        self.assertEqual(current["count"], 1)
        self.assertNotEqual(current["clip_id"], old_clip_id)
        all_matches = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )
        self.assertEqual(all_matches["count"], 2)
        old_detail = self.library.get_clip(old_clip_id)
        self.assertFalse(old_detail["clip"]["text_is_current"])
        self.assertIsNotNone(old_detail["review"])
        self.assertIn("вариант v1", old_detail["target"]["highlighted_text"])
        new_detail = self.library.get_clip(current["clip_id"])
        self.assertTrue(new_detail["clip"]["text_is_current"])
        self.assertIn("вариант v2", new_detail["target"]["highlighted_text"])
        self.assertEqual(self.library.summary()["counts"]["retained_reviews"], 1)

    def test_review_validates_interval_bounds(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        source_id = self.library.get_clip(clip_id)["current_proposal"]["segments"][0]["source_audio_id"]
        with self.assertRaises(AnnotationError):
            self.library.save_review(
                clip_id,
                segments=[{"source_audio_id": source_id, "start_sec": 3.0, "end_sec": 2.0}],
            )
        with self.assertRaises(AnnotationError):
            self.library.save_review(
                clip_id,
                segments=[{"source_audio_id": source_id, "start_sec": 0.0, "end_sec": 99.0}],
            )
        saved = self.library.save_review(
            clip_id,
            segments=[{"source_audio_id": source_id, "start_sec": 2.5, "end_sec": 4.25}],
            notes="manual interval",
        )
        self.assertEqual(saved["review"]["segments"][0]["start_sec"], 2.5)
        self.assertEqual(saved["review"]["segments"][0]["end_sec"], 4.25)
        self.assertEqual(saved["review"]["notes"], "manual interval")

    def test_review_session_navigation_and_resume_survive_reopen(self) -> None:
        self._import()
        first = self.library.review_resume()
        self.assertFalse(first["all_reviewed"])
        self.assertEqual(first["unreviewed_total"], 3)
        first_id = first["clip_id"]
        self.assertIsNotNone(first_id)

        first_detail = self.library.get_clip(first_id)
        queue = first_detail["queue"]
        self.assertEqual(queue["position"], 1)
        self.assertEqual(queue["total"], 3)
        self.assertEqual(queue["reviewed"], 0)
        self.assertEqual(queue["unreviewed"], 3)
        self.assertIsNone(queue["previous_clip_id"])
        second_id = queue["next_clip_id"]
        self.assertIsNotNone(second_id)
        self.assertEqual(queue["first_unreviewed_clip_id"], first_id)

        segment = first_detail["current_proposal"]["segments"][0]
        duration = first_detail["current_proposal"]["segment_details"][0]["duration_seconds"]
        self.library.save_review(
            first_id,
            segments=[
                {
                    "source_audio_id": segment["source_audio_id"],
                    "start_sec": 0.0,
                    "end_sec": duration,
                }
            ],
        )

        reopened = AnnotationLibrary(self.workspace, self.manifests)
        resumed = reopened.review_resume()
        self.assertEqual(resumed["clip_id"], second_id)
        self.assertFalse(resumed["all_reviewed"])
        self.assertEqual(resumed["reviewed_total"], 1)
        self.assertEqual(resumed["unreviewed_total"], 2)
        self.assertEqual(reopened.next_unreviewed_clip_id(first_id), second_id)

        saved_detail = reopened.get_clip(first_id)
        self.assertEqual(saved_detail["review"]["segments"][0]["start_sec"], 0.0)
        self.assertEqual(saved_detail["review"]["segments"][0]["end_sec"], duration)
        self.assertTrue(saved_detail["queue"]["eligible"])
        self.assertEqual(saved_detail["queue"]["position"], 1)
        self.assertEqual(saved_detail["queue"]["next_clip_id"], second_id)

        second_detail = reopened.get_clip(second_id)
        self.assertEqual(second_detail["queue"]["previous_clip_id"], first_id)
        third_id = second_detail["queue"]["next_clip_id"]
        self.assertIsNotNone(third_id)
        reopened.save_review(second_id)
        reopened.save_review(third_id)

        all_reviewed = reopened.review_resume()
        self.assertTrue(all_reviewed["all_reviewed"])
        self.assertEqual(all_reviewed["clip_id"], first_id)
        self.assertEqual(all_reviewed["reviewed_total"], 3)
        self.assertEqual(all_reviewed["unreviewed_total"], 0)
        self.assertIsNone(reopened.next_unreviewed_clip_id(third_id))

    def test_review_segment_order_and_audio_part_edges_are_validated(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        detail = self.library.get_clip(clip_id)
        first_detail, second_detail = detail["current_proposal"]["segment_details"]
        first_source = first_detail["source_audio_id"]
        second_source = second_detail["source_audio_id"]
        first_duration = first_detail["duration_seconds"]
        second_duration = second_detail["duration_seconds"]

        saved = self.library.save_review(
            clip_id,
            segments=[
                {
                    "source_audio_id": first_source,
                    "start_sec": 0.0,
                    "end_sec": first_duration,
                },
                {
                    "source_audio_id": second_source,
                    "start_sec": 0.0,
                    "end_sec": second_duration,
                },
            ],
        )
        self.assertEqual(saved["review"]["segments"][0]["start_sec"], 0.0)
        self.assertEqual(saved["review"]["segments"][0]["end_sec"], first_duration)
        self.assertEqual(saved["review"]["segments"][1]["end_sec"], second_duration)

        with self.assertRaisesRegex(AnnotationError, "recording part order"):
            self.library.save_review(
                clip_id,
                segments=[
                    {
                        "source_audio_id": second_source,
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                    },
                    {
                        "source_audio_id": first_source,
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                    },
                ],
            )
        with self.assertRaisesRegex(AnnotationError, "non-overlapping"):
            self.library.save_review(
                clip_id,
                segments=[
                    {
                        "source_audio_id": first_source,
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                    },
                    {
                        "source_audio_id": first_source,
                        "start_sec": 1.5,
                        "end_sec": 3.0,
                    },
                ],
            )
        for bad_start, bad_end in (
            (-0.1, 1.0),
            (1.0, 1.0),
            (0.0, first_duration + 0.01),
            (math.nan, 1.0),
            (0.0, math.inf),
        ):
            with self.subTest(start=bad_start, end=bad_end):
                with self.assertRaises(AnnotationError):
                    self.library.save_review(
                        clip_id,
                        segments=[
                            {
                                "source_audio_id": first_source,
                                "start_sec": bad_start,
                                "end_sec": bad_end,
                            }
                        ],
                    )

    def test_playback_plan_clamps_context_and_crosses_part_boundary(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        detail = self.library.get_clip(clip_id)
        first_detail, second_detail = detail["current_proposal"]["segment_details"]
        first_source = first_detail["source_audio_id"]
        second_source = second_detail["source_audio_id"]
        first_duration = first_detail["duration_seconds"]
        second_duration = second_detail["duration_seconds"]

        clip_plan = self.library.build_playback_plan(clip_id, mode="clip")
        self.assertEqual([item["role"] for item in clip_plan["segments"]], ["clip", "clip"])
        self.assertAlmostEqual(clip_plan["duration_sec"], 3.2, places=6)

        edge_plan = self.library.build_playback_plan(
            clip_id,
            segments=[
                {
                    "source_audio_id": first_source,
                    "start_sec": first_duration - 1.0,
                    "end_sec": first_duration,
                }
            ],
            mode="context",
            context_sec=2.0,
        )
        self.assertEqual(
            [item["role"] for item in edge_plan["segments"]],
            ["context_before", "clip", "context_after"],
        )
        before, clip, after = edge_plan["segments"]
        self.assertEqual(before["source_audio_id"], first_source)
        self.assertGreaterEqual(before["start_sec"], 0.0)
        self.assertAlmostEqual(before["end_sec"], first_duration - 1.0, places=6)
        self.assertEqual(clip["source_audio_id"], first_source)
        self.assertAlmostEqual(clip["end_sec"], first_duration, places=6)
        self.assertEqual(after["source_audio_id"], second_source)
        self.assertEqual(after["start_sec"], 0.0)
        self.assertAlmostEqual(after["end_sec"], 2.0, places=6)
        self.assertLessEqual(after["end_sec"], second_duration)

        start_plan = self.library.build_playback_plan(
            clip_id,
            segments=[
                {
                    "source_audio_id": second_source,
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                }
            ],
            mode="context",
            context_sec=2.0,
        )
        self.assertEqual(
            [item["role"] for item in start_plan["segments"]],
            ["context_before", "clip", "context_after"],
        )
        self.assertEqual(start_plan["segments"][0]["source_audio_id"], first_source)
        self.assertAlmostEqual(start_plan["segments"][0]["end_sec"], first_duration, places=6)
        self.assertEqual(start_plan["segments"][1]["source_audio_id"], second_source)
        self.assertEqual(start_plan["segments"][1]["start_sec"], 0.0)
        self.assertGreaterEqual(
            min(item["start_sec"] for item in start_plan["segments"]), 0.0
        )

        first_queue_clip = self.library.get_clip(
            self.library.resolve_target(
                volume_id="vol-1", target_id="sec-0001-p0001"
            )["clip_id"]
        )
        first_segment = first_queue_clip["current_proposal"]["segment_details"][0]
        clamped_plan = self.library.build_playback_plan(
            first_queue_clip["clip"]["clip_id"], mode="context", context_sec=3.0
        )
        self.assertEqual(clamped_plan["segments"][0]["role"], "context_before")
        self.assertEqual(clamped_plan["segments"][0]["start_sec"], 0.0)
        self.assertAlmostEqual(
            clamped_plan["segments"][0]["end_sec"],
            first_segment["start_sec"],
            places=6,
        )
        self.assertTrue(
            all(
                item["start_sec"] >= 0.0
                and item["end_sec"]
                <= float(item["duration_seconds"] or item["end_sec"])
                for item in clamped_plan["segments"]
            )
        )

    def test_skip_unskip_and_target_kind_filters(self) -> None:
        self._import()
        active = self.library.list_queue(scope="active", limit=None)
        first_id, second_id, third_id = [item["clip_id"] for item in active["items"]]

        direct_speech = self.library.list_queue(
            scope="active", target_kind="direct_speech", limit=None
        )
        self.assertEqual(
            [item["target_id"] for item in direct_speech["items"]],
            ["sec-0001-p0002-s001", "sec-0001-p0002-s002"],
        )
        paragraphs = self.library.list_queue(
            scope="all", target_kind="paragraph", limit=None
        )
        self.assertEqual(
            [item["target_id"] for item in paragraphs["items"]],
            ["sec-0001-p0001", "sec-0001-p0003"],
        )
        with self.assertRaises(AnnotationError):
            self.library.list_queue(target_kind="invalid")

        self.library.skip_clip(first_id)
        skipped_detail = self.library.get_clip(first_id)
        self.assertIsNone(skipped_detail["review"])
        self.assertTrue(skipped_detail["queue"]["skipped"])
        self.assertTrue(skipped_detail["queue"]["alignment_active"])
        self.assertFalse(skipped_detail["queue"]["eligible"])
        self.assertIsNone(skipped_detail["queue"]["position"])

        after_first_skip = self.library.list_queue(scope="active", limit=None)
        self.assertEqual(after_first_skip["total"], 2)
        self.assertEqual(after_first_skip["unreviewed_total"], 2)
        self.assertEqual(
            [item["queue_position"] for item in after_first_skip["items"]],
            [1, 2],
        )
        self.assertEqual(self.library.review_resume()["clip_id"], second_id)
        skipped = self.library.list_queue(scope="skipped", limit=None)
        self.assertEqual(skipped["total"], 1)
        self.assertTrue(skipped["items"][0]["skipped"])
        self.assertFalse(skipped["items"][0]["queue_eligible"])
        self.assertFalse(skipped["items"][0]["reviewed"])

        self.library.skip_clip(second_id)
        direct_active = self.library.list_queue(
            scope="active", target_kind="direct_speech", limit=None
        )
        self.assertEqual([item["clip_id"] for item in direct_active["items"]], [third_id])
        direct_skipped = self.library.list_queue(
            scope="skipped", target_kind="direct_speech", limit=None
        )
        self.assertEqual([item["clip_id"] for item in direct_skipped["items"]], [second_id])
        summary = self.library.summary()
        self.assertEqual(summary["counts"]["queue_items"], 1)
        self.assertEqual(summary["counts"]["skipped"], 2)
        self.assertEqual(summary["counts"]["active_unreviewed"], 1)

        self._import()
        self.assertTrue(self.library.get_clip(first_id)["queue"]["skipped"])
        self.library.unskip_clip(first_id)
        self.assertFalse(self.library.get_clip(first_id)["queue"]["skipped"])
        self.assertEqual(self.library.list_queue(scope="active", limit=None)["total"], 2)

        self.library.save_review(second_id)
        second_after_review = self.library.get_clip(second_id)
        self.assertFalse(second_after_review["queue"]["skipped"])
        self.assertTrue(second_after_review["queue"]["eligible"])
        self.assertEqual(self.library.list_queue(scope="active", limit=None)["total"], 3)

    def test_review_trim_metadata_persists_and_publishes_manifest(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        saved = self.library.save_review(
            clip_id,
            start_trimmed=True,
            end_trimmed=True,
        )
        self.assertTrue(saved["review"]["start_trimmed"])
        self.assertTrue(saved["review"]["end_trimmed"])
        manifest_path = Path(saved["manifest_files"][0])
        manifest_rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(manifest_rows[0]["start_trimmed"])
        self.assertTrue(manifest_rows[0]["end_trimmed"])

        reopened = AnnotationLibrary(self.workspace, self.manifests)
        reopened_detail = reopened.get_clip(clip_id)
        self.assertTrue(reopened_detail["review"]["start_trimmed"])
        self.assertTrue(reopened_detail["review"]["end_trimmed"])

        reopened.save_review(clip_id, notes="keep trim flags")
        kept = reopened.get_clip(clip_id)["review"]
        self.assertTrue(kept["start_trimmed"])
        self.assertTrue(kept["end_trimmed"])
        self.assertEqual(kept["notes"], "keep trim flags")

        reopened.save_review(clip_id, end_trimmed=False)
        changed = reopened.get_clip(clip_id)["review"]
        self.assertTrue(changed["start_trimmed"])
        self.assertFalse(changed["end_trimmed"])

        partial_id = reopened.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0001"
        )["clip_id"]
        inherited = reopened.save_review(partial_id)["review"]
        self.assertTrue(inherited["start_trimmed"])
        self.assertFalse(inherited["end_trimmed"])

        with self.assertRaises(AnnotationError):
            reopened.save_review(clip_id, start_trimmed="yes")  # type: ignore[arg-type]

    def test_explicit_audio_part_order_and_missing_audio_are_recorded(self) -> None:
        self._import(audio_parts=[self.audio_b, self.audio_a])
        summary = self.library.summary()
        parts = summary["recordings"][0]["parts"]
        self.assertEqual([part["file_name"] for part in parts], ["part-b.mp3", "part-a.mp3"])

        missing_library = AnnotationLibrary(self.tmp / "missing-ws", self.tmp / "missing-manifests")
        missing_path = write_alignment_jsonl(
            self.tmp / "align-missing.jsonl",
            alignment_rows(self.tmp / "missing-a.mp3", self.tmp / "missing-b.mp3"),
        )
        result = missing_library.import_alignment(
            volume_id="vol-missing",
            volume_number=3,
            text_jsonl=self.text_v1,
            recording_id="rec-missing",
            alignment_jsonl=missing_path,
        )
        self.assertEqual(result["found"], 3)
        self.assertTrue(all(src["availability"] == "missing" for src in result["audio_sources"]))
        self.assertEqual(missing_library.summary()["counts"]["queue_items"], 3)

    def test_audio_appearing_and_disappearing_keeps_one_part_per_file(self) -> None:
        audio_a = self.tmp / "ephemeral-a.mp3"
        audio_b = self.tmp / "ephemeral-b.mp3"
        alignment_path = write_alignment_jsonl(
            self.tmp / "align-ephemeral.jsonl",
            alignment_rows(audio_a, audio_b),
        )

        first = self._import(alignment_path=alignment_path)
        self.assertTrue(
            all(source["availability"] == "missing" for source in first["audio_sources"])
        )
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(
            [part["file_name"] for part in parts],
            ["ephemeral-a.mp3", "ephemeral-b.mp3"],
        )
        self.assertTrue(all(part["availability"] == "missing" for part in parts))
        placeholder_ids = {part["file_name"]: part["source_audio_id"] for part in parts}
        self.assertTrue(all(source_id.startswith("aud-ref-") for source_id in placeholder_ids.values()))

        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        self.library.save_review(clip_id)

        audio_a.write_bytes(self.audio_a.read_bytes())
        audio_b.write_bytes(self.audio_b.read_bytes())
        appeared = self._import(alignment_path=alignment_path)
        self.assertEqual(appeared["proposals_created"], 0)
        self.assertEqual(appeared["changed_reviewed_proposals"], 0)
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(part["availability"] == "available" for part in parts))
        self.assertTrue(all(part["content_sha256"] for part in parts))
        content_ids = {part["file_name"]: part["source_audio_id"] for part in parts}
        self.assertTrue(
            all(source_id.startswith("aud-") and not source_id.startswith("aud-ref-") for source_id in content_ids.values())
        )
        self.assertNotEqual(content_ids, placeholder_ids)
        detail = self.library.get_clip(clip_id)
        self.assertFalse(detail["proposal_changed"])
        self.assertEqual(detail["review"]["review_revision"], 1)
        self.assertEqual(
            detail["review"]["segments"][0]["source_audio_id"],
            detail["current_proposal"]["segments"][0]["source_audio_id"],
        )
        hashes = {part["file_name"]: part["content_sha256"] for part in parts}
        durations = {part["file_name"]: part["duration_seconds"] for part in parts}

        audio_a.unlink()
        disappeared = self._import(alignment_path=alignment_path)
        self.assertEqual(disappeared["proposals_created"], 0)
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(len(parts), 2)
        by_name = {part["file_name"]: part for part in parts}
        self.assertEqual(by_name["ephemeral-a.mp3"]["availability"], "missing")
        self.assertEqual(
            by_name["ephemeral-a.mp3"]["content_sha256"],
            hashes["ephemeral-a.mp3"],
        )
        self.assertEqual(
            by_name["ephemeral-a.mp3"]["duration_seconds"],
            durations["ephemeral-a.mp3"],
        )
        self.assertEqual(by_name["ephemeral-b.mp3"]["availability"], "available")
        self.assertEqual(
            {part["file_name"]: part["source_audio_id"] for part in parts},
            content_ids,
        )

        audio_a.write_bytes(self.audio_a.read_bytes())
        reappeared = self._import(alignment_path=alignment_path)
        self.assertEqual(reappeared["proposals_created"], 0)
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(part["availability"] == "available" for part in parts))
        self.assertEqual(
            {part["file_name"]: part["source_audio_id"] for part in parts},
            content_ids,
        )

    def test_recording_parts_follow_sections_and_corrected_alignment(self) -> None:
        text_path = write_two_section_text_jsonl(self.tmp / "two-sections.jsonl")
        align_sec2 = write_alignment_jsonl(
            self.tmp / "align-sec2.jsonl",
            [
                {
                    "target_id": "sec-0002-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(self.audio_b), "start_sec": 0.5, "end_sec": 2.0}
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                }
            ],
        )
        align_sec1 = write_alignment_jsonl(
            self.tmp / "align-sec1.jsonl",
            [
                {
                    "target_id": "sec-0001-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(self.audio_a), "start_sec": 0.5, "end_sec": 2.0}
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                }
            ],
        )

        self._import(
            text_path=text_path,
            alignment_path=align_sec2,
            recording_sections=["sec-0002"],
        )
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual([part["file_name"] for part in parts], ["part-b.mp3"])

        self._import(text_path=text_path, alignment_path=align_sec1)
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(
            [part["file_name"] for part in parts],
            ["part-a.mp3", "part-b.mp3"],
        )

        align_sec1_corrected = write_alignment_jsonl(
            self.tmp / "align-sec1-corrected.jsonl",
            [
                {
                    "target_id": "sec-0001-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(self.audio_b), "start_sec": 2.0, "end_sec": 3.0},
                        {"audio_file": str(self.audio_a), "start_sec": 0.5, "end_sec": 2.0},
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                }
            ],
        )
        self._import(text_path=text_path, alignment_path=align_sec1_corrected)
        parts = self.library.summary()["recordings"][0]["parts"]
        self.assertEqual(
            [part["file_name"] for part in parts],
            ["part-b.mp3", "part-a.mp3"],
        )

    def test_queue_progress_counters_use_active_population_for_all_scopes(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]
        self.library.save_review(clip_id)

        for scope in ("active", "retained", "changed", "reviewed", "all"):
            with self.subTest(scope=scope):
                queue = self.library.list_queue(scope=scope, limit=None)
                self.assertEqual(queue["active_total"], 3)
                self.assertEqual(queue["reviewed_total"], 1)
                self.assertEqual(queue["unreviewed_total"], 2)

    def test_review_publication_failure_rolls_back_and_retry_is_current(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]

        self.manifests.mkdir(parents=True, exist_ok=True)
        blocked_reviews = self.manifests / "reviews"
        blocked_reviews.write_text("blocked", encoding="utf-8")
        with self.assertRaises(OSError):
            self.library.save_review(clip_id)
        self.assertIsNone(self.library.get_clip(clip_id)["review"])

        blocked_reviews.unlink()
        first = self.library.save_review(clip_id)
        self.assertEqual(first["review"]["review_revision"], 1)
        manifest_path = Path(first["manifest_files"][0])
        previous_manifest = manifest_path.read_bytes()

        with patch(
            "actor_voice_id.annotation.library.save_review_manifest_records",
            side_effect=OSError("blocked publication"),
        ):
            with self.assertRaises(OSError):
                self.library.save_review(clip_id)
        self.assertEqual(self.library.get_clip(clip_id)["review"]["review_revision"], 1)
        self.assertEqual(manifest_path.read_bytes(), previous_manifest)

        retried = self.library.save_review(clip_id)
        self.assertEqual(retried["review"]["review_revision"], 2)
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_revision"], 2)

    def test_concurrent_review_saves_publish_latest_revision(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]
        barrier = threading.Barrier(4)

        def save_one(index: int) -> dict[str, object]:
            barrier.wait(timeout=5)
            return self.library.save_review(clip_id, notes=f"save-{index}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(save_one, index) for index in range(4)]
            results = [future.result(timeout=10) for future in futures]

        final_review = self.library.get_clip(clip_id)["review"]
        self.assertEqual(final_review["review_revision"], 4)
        manifest_path = Path(results[-1]["manifest_files"][0])  # type: ignore[arg-type,index]
        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_revision"], 4)

    def test_cast_import_is_idempotent_and_preserves_review_labels(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        first_import = self.library.import_cast_credits(self.cast_csv)
        self.assertEqual(first_import["rows"], 4)
        self.assertEqual(first_import["actors_created"], 3)
        self.assertEqual(first_import["credits_created"], 4)
        self.assertEqual(first_import["role_labels"], 3)
        self.assertFalse(first_import["reimported"])

        bridge_credit = self.library.search_cast_credits(
            query="староста", limit=None
        )
        self.assertEqual(len(bridge_credit), 3)
        anna_credit = next(
            item
            for item in bridge_credit
            if item["actor_name"] == "Анна Петрова"
            and item["clean_label"] == "староста деревни"
        )
        self.assertEqual(anna_credit["source_sheet"], "Лист1")
        self.assertEqual(anna_credit["excel_row"], 10)
        self.assertEqual(anna_credit["item_index"], 1)
        self.assertEqual(anna_credit["raw_item"], " староста деревни")
        self.assertEqual(anna_credit["matching_key"], "староста деревни")
        self.assertEqual(
            anna_credit["provenance"], "Лист1 · строка 10 · п. 1"
        )

        candidates = self.library.cast_candidates(
            role_key="староста деревни", limit=None
        )
        self.assertEqual(
            [item["actor_name"] for item in candidates],
            ["Анна Петрова", "Борис Иванов"],
        )
        role = self.library.create_role(
            "староста деревни",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        saved = self.library.save_review(
            clip_id,
            role_id=role["role_id"],
            actor_id=anna_credit["actor_id"],
            cast_credit_id=anna_credit["cast_credit_id"],
            role_evidence="Ремарка и контекст сцены",
            scene_id="scene-01",
            quality_flags=["music", "overlapping_speakers"],
            notes="Проверено на слух",
        )
        self.assertEqual(saved["review"]["role"]["display_name"], "староста деревни")
        self.assertNotIn("scope_kind", saved["review"]["role"])
        self.assertNotIn("scope_label", saved["review"]["role"])
        self.assertEqual(saved["review"]["actor"]["display_name"], "Анна Петрова")
        self.assertEqual(
            saved["review"]["cast_credit"]["source_sheet"], "Лист1"
        )
        self.assertEqual(saved["review"]["role_evidence"], "Ремарка и контекст сцены")
        self.assertEqual(saved["review"]["scene_id"], "scene-01")
        self.assertEqual(
            saved["review"]["quality_flags"],
            ["music", "overlapping_speakers"],
        )

        second_import = self.library.import_cast_credits(self.cast_csv)
        self.assertTrue(second_import["reimported"])
        self.assertEqual(second_import["actors_created"], 0)
        self.assertEqual(second_import["credits_created"], 0)
        self.assertEqual(second_import["credits_existing"], 4)
        self.assertEqual(second_import["import_count"], 2)

        reopened = AnnotationLibrary(self.workspace, self.manifests)
        reopened_review = reopened.get_clip(clip_id)["review"]
        self.assertEqual(reopened_review["role_id"], role["role_id"])
        self.assertEqual(reopened_review["actor_id"], anna_credit["actor_id"])
        self.assertEqual(
            reopened_review["cast_credit_id"], anna_credit["cast_credit_id"]
        )
        self.assertEqual(reopened_review["scene_id"], "scene-01")
        self.assertEqual(
            reopened_review["quality_flags"],
            ["music", "overlapping_speakers"],
        )
        manifest_rows = [
            json.loads(line)
            for line in Path(saved["manifest_files"][0])
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(manifest_rows[0]["role_id"], role["role_id"])
        self.assertEqual(manifest_rows[0]["actor_id"], anna_credit["actor_id"])
        self.assertEqual(
            manifest_rows[0]["cast_credit_id"], anna_credit["cast_credit_id"]
        )
        self.assertEqual(manifest_rows[0]["role_evidence"], "Ремарка и контекст сцены")

    def test_roles_are_global_and_reused_across_sections(self) -> None:
        self._import(volume_id="vol-1", volume_number=1, recording_id="rec-1")
        align_v2 = write_alignment_jsonl(
            self.tmp / "align-v2.jsonl", alignment_rows(self.audio_a, self.audio_b)
        )
        self._import(
            volume_id="vol-2",
            volume_number=2,
            recording_id="rec-2",
            text_path=self.text_v2,
            alignment_path=align_v2,
        )
        first = self.library.create_role(
            "староста",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        repeated = self.library.create_role(
            "Староста",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        second = self.library.create_role(
            "староста",
            scope_kind="story",
            volume_id="vol-2",
            section_id="sec-0001",
        )
        scene_one = self.library.create_role(
            "староста",
            scope_kind="scene",
            volume_id="vol-1",
            section_id="sec-0001",
            scene_id="scene-01",
        )
        scene_two = self.library.create_role(
            "староста",
            scope_kind="scene",
            volume_id="vol-1",
            section_id="sec-0001",
            scene_id="scene-02",
        )
        self.assertTrue(first["created"])
        self.assertFalse(repeated["created"])
        self.assertEqual(first["role_id"], repeated["role_id"])
        self.assertEqual(first["role_id"], second["role_id"])
        self.assertEqual(first["role_id"], scene_one["role_id"])
        self.assertEqual(first["role_id"], scene_two["role_id"])
        for role in (first, repeated, second, scene_one, scene_two):
            self.assertNotIn("scope_kind", role)
            self.assertNotIn("scope_label", role)
            self.assertNotIn("section_id", role)
        self.assertEqual(
            first["role_id"],
            stable_role_id(normalized_name="староста"),
        )

        first_clip = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        second_clip = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]
        self.library.save_review(first_clip, role_id=first["role_id"])
        self.library.save_review(
            second_clip,
            role_id=first["role_id"],
            scene_id="scene-01",
        )
        reopened = AnnotationLibrary(self.workspace, self.manifests)
        self.assertEqual(
            reopened.get_clip(first_clip)["review"]["role_id"], first["role_id"]
        )
        second_review = reopened.get_clip(second_clip)["review"]
        self.assertEqual(second_review["role_id"], first["role_id"])
        self.assertEqual(second_review["scene_id"], "scene-01")
        options = reopened.list_roles(query="староста")
        self.assertEqual([item["role_id"] for item in options], [first["role_id"]])

    def test_legacy_scoped_roles_are_merged_and_manifests_reexported(self) -> None:
        self._import()
        first_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        second_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s002"
        )["clip_id"]
        self.library.save_review(first_id, role_id="", actor_id="")
        self.library.save_review(second_id, role_id="", actor_id="")
        global_role_id = stable_role_id(normalized_name="бельзедор")

        with sqlite3.connect(self.workspace / "library.sqlite3") as connection:
            connection.execute("DROP TABLE roles")
            connection.execute(
                """
                CREATE TABLE roles (
                    role_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    scope_kind TEXT NOT NULL,
                    volume_id TEXT NOT NULL DEFAULT '',
                    section_id TEXT NOT NULL DEFAULT '',
                    scene_id TEXT NOT NULL DEFAULT '',
                    origin TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE UNIQUE INDEX idx_roles_identity ON roles("
                "normalized_name, scope_kind, volume_id, section_id, scene_id)"
            )
            connection.executemany(
                "INSERT INTO roles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        "role-old-sec1",
                        "Бельзедор",
                        "бельзедор",
                        "story",
                        "vol-1",
                        "sec-0001",
                        "",
                        "manual",
                        "2026-01-01T00:00:01+00:00",
                        "2026-01-01T00:00:01+00:00",
                    ),
                    (
                        "role-old-sec2",
                        "бельзедор",
                        "бельзедор",
                        "story",
                        "vol-1",
                        "sec-0002",
                        "",
                        "manual",
                        "2026-01-01T00:00:02+00:00",
                        "2026-01-01T00:00:02+00:00",
                    ),
                ],
            )
            connection.execute(
                "UPDATE reviews SET role_id = 'role-old-sec1' WHERE clip_id = ?",
                (first_id,),
            )
            connection.execute(
                "UPDATE reviews SET role_id = 'role-old-sec2' WHERE clip_id = ?",
                (second_id,),
            )
            connection.commit()

        manifest_path = self.manifests / "reviews" / "vol-1.jsonl"
        self.library.export_reviews()
        before = manifest_path.read_text(encoding="utf-8")
        self.assertIn("role-old-sec1", before)
        self.assertIn("role-old-sec2", before)

        reopened = AnnotationLibrary(self.workspace, self.manifests)
        with sqlite3.connect(self.workspace / "library.sqlite3") as connection:
            connection.row_factory = sqlite3.Row
            role_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(roles)").fetchall()
            }
            self.assertNotIn("scope_kind", role_columns)
            self.assertNotIn("section_id", role_columns)
            role_rows = [
                dict(row)
                for row in connection.execute("SELECT * FROM roles").fetchall()
            ]
            self.assertEqual(len(role_rows), 1)
            self.assertEqual(role_rows[0]["role_id"], global_role_id)
            self.assertEqual(role_rows[0]["normalized_name"], "бельзедор")
            review_roles = {
                row["clip_id"]: row["role_id"]
                for row in connection.execute(
                    "SELECT clip_id, role_id FROM reviews WHERE clip_id IN (?, ?)",
                    (first_id, second_id),
                ).fetchall()
            }
            self.assertEqual(
                review_roles,
                {first_id: global_role_id, second_id: global_role_id},
            )

        after = manifest_path.read_text(encoding="utf-8")
        manifest_rows = [
            json.loads(line) for line in after.splitlines() if line.strip()
        ]
        self.assertEqual(len(manifest_rows), 2)
        self.assertEqual(
            {row["role_id"] for row in manifest_rows},
            {global_role_id},
        )
        self.assertNotIn("role-old-", after)
        self.assertEqual(
            [
                item["clip_id"]
                for item in reopened.list_queue(
                    scope="active", role_id=global_role_id, limit=None
                )["items"]
            ],
            [first_id, second_id],
        )
        self.assertEqual(
            [role["role_id"] for role in reopened.list_roles(query="бельзедор")],
            [global_role_id],
        )

    def test_review_labels_allow_unknown_values_and_validate_references(self) -> None:
        self._import()
        self.library.import_cast_credits(self.cast_csv)
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        unknown = self.library.save_review(
            clip_id,
            role_id="",
            actor_id="",
            cast_credit_id="",
            notes="Роль и актёр пока неизвестны",
        )
        self.assertEqual(unknown["review"]["role_id"], "")
        self.assertEqual(unknown["review"]["actor_id"], "")
        self.assertEqual(unknown["review"]["notes"], "Роль и актёр пока неизвестны")

        candidate = self.library.cast_candidates(
            role_key="матрос", limit=None
        )[0]
        other_actor = self.library.list_actors(query="Борис")[0]
        with self.assertRaisesRegex(AnnotationError, "unknown role_id"):
            self.library.save_review(clip_id, role_id="role-missing")
        with self.assertRaisesRegex(AnnotationError, "unknown actor_id"):
            self.library.save_review(clip_id, actor_id="actor-missing")
        with self.assertRaisesRegex(AnnotationError, "unknown cast_credit_id"):
            self.library.save_review(clip_id, cast_credit_id="credit-missing")
        with self.assertRaisesRegex(AnnotationError, "does not belong"):
            self.library.save_review(
                clip_id,
                actor_id=other_actor["actor_id"],
                cast_credit_id=candidate["cast_credit_id"],
            )
        with self.assertRaises(AnnotationError):
            self.library.save_review(clip_id, scene_id="scene with spaces")

        saved = self.library.save_review(
            clip_id,
            actor_id=candidate["actor_id"],
            cast_credit_id=candidate["cast_credit_id"],
            role_evidence="Каст указывает исполнителя",
            scene_id="scene-02",
            quality_flags=["strong_effects", "strong_effects", "custom_flag"],
            notes="Актёр подтверждён, роль не указана",
        )
        self.assertEqual(saved["review"]["role_id"], "")
        self.assertEqual(saved["review"]["actor_id"], candidate["actor_id"])
        self.assertEqual(
            saved["review"]["cast_credit_id"], candidate["cast_credit_id"]
        )
        self.assertEqual(
            saved["review"]["quality_flags"], ["strong_effects", "custom_flag"]
        )

    def test_role_pins_persist_and_expose_cast_links(self) -> None:
        self._import()
        self.library.import_cast_credits(self.cast_csv)
        self.assertEqual(
            self.library.list_pinned_role_keys(),
            ["янгфанхофен", "бельзедор", "майно дегатти"],
        )

        self.library.set_role_pin("матрос", True)
        options = self.library.role_picker_options(
            volume_id="vol-1", section_id="sec-0001"
        )
        self.assertEqual(options[0]["value"], "cast:матрос")
        self.assertTrue(options[0]["pinned"])

        self.library.set_role_pin("бельзедор", False)
        reopened = AnnotationLibrary(self.workspace, self.manifests)
        self.assertEqual(
            reopened.list_pinned_role_keys(),
            ["янгфанхофен", "майно дегатти", "матрос"],
        )
        clip_id = reopened.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        label_options = reopened.get_clip(clip_id)["label_options"]
        self.assertEqual(
            label_options["pinned_roles"],
            ["янгфанхофен", "майно дегатти", "матрос"],
        )
        links = {
            (item["actor_id"], item["role_key"])
            for item in label_options["cast_links"]
        }
        anna = reopened.list_actors(query="Анна")[0]
        self.assertIn((anna["actor_id"], "матрос"), links)
        self.assertIn((anna["actor_id"], "староста деревни"), links)

    def test_advanced_queue_duration_source_and_cross_file_filters(self) -> None:
        self._import()
        active = self.library.list_queue(scope="active", limit=None)["items"]
        by_target = {item["target_id"]: item for item in active}
        paragraph = by_target["sec-0001-p0001"]
        cross = by_target["sec-0001-p0002-s001"]
        second = by_target["sec-0001-p0002-s002"]

        self.assertAlmostEqual(paragraph["duration_seconds"], 1.5)
        self.assertAlmostEqual(cross["duration_seconds"], 3.2)
        self.assertAlmostEqual(second["duration_seconds"], 1.6)
        self.assertTrue(paragraph["start_trimmed"])
        self.assertTrue(cross["cross_file"])
        self.assertFalse(second["cross_file"])

        source_a = paragraph["source_audio_ids"][0]
        source_b = second["source_audio_ids"][0]
        self.assertNotEqual(source_a, source_b)
        self.assertEqual(set(cross["source_audio_ids"]), {source_a, source_b})

        def targets(**kwargs: object) -> list[str]:
            return [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", limit=None, **kwargs
                )["items"]
            ]

        self.assertEqual(
            targets(duration_min=1.5, duration_max=1.5),
            ["sec-0001-p0001"],
        )
        self.assertEqual(
            targets(duration_min=3.2, duration_max=3.2),
            ["sec-0001-p0002-s001"],
        )
        self.assertEqual(
            targets(duration_min=1.6, duration_max=1.6),
            ["sec-0001-p0002-s002"],
        )
        self.assertEqual(
            targets(source_audio_id=source_a),
            ["sec-0001-p0001", "sec-0001-p0002-s001"],
        )
        self.assertEqual(
            targets(source_audio_id=source_b),
            ["sec-0001-p0002-s001", "sec-0001-p0002-s002"],
        )
        self.assertEqual(targets(cross_file=True), ["sec-0001-p0002-s001"])
        self.assertEqual(
            targets(cross_file=False),
            ["sec-0001-p0001", "sec-0001-p0002-s002"],
        )

        self.library.save_review(
            paragraph["clip_id"],
            segments=[
                {
                    "source_audio_id": source_b,
                    "start_sec": 0.5,
                    "end_sec": 3.5,
                }
            ],
        )
        self.assertEqual(
            targets(duration_min=3.0, duration_max=3.0),
            ["sec-0001-p0001"],
        )
        self.assertNotIn("sec-0001-p0001", targets(duration_max=1.6))
        self.assertEqual(
            targets(source_audio_id=source_b),
            ["sec-0001-p0001", "sec-0001-p0002-s001", "sec-0001-p0002-s002"],
        )
        self.assertEqual(
            targets(source_audio_id=source_a),
            ["sec-0001-p0002-s001"],
        )

        self.library.save_review(
            cross["clip_id"],
            segments=[
                {
                    "source_audio_id": source_a,
                    "start_sec": 3.0,
                    "end_sec": 4.0,
                }
            ],
        )
        self.assertEqual(targets(cross_file=True), [])
        self.assertEqual(
            targets(cross_file=False),
            ["sec-0001-p0001", "sec-0001-p0002-s001", "sec-0001-p0002-s002"],
        )
        self.assertEqual(
            targets(duration_min=1.0, duration_max=1.0),
            ["sec-0001-p0002-s001"],
        )
        self.assertEqual(targets(source_audio_id=source_b), ["sec-0001-p0001", "sec-0001-p0002-s002"])

    def test_advanced_queue_actor_role_completeness_quality_and_trim_filters(self) -> None:
        fourth_alignment = self._alignment_with_paragraph_p0003_found(
            self.tmp / "align-fourth.jsonl"
        )
        self._import(alignment_path=fourth_alignment)
        unreviewed_ids = [
            item["target_id"]
            for item in self.library.list_queue(scope="active", limit=None)["items"]
        ]
        self.assertEqual(
            self.library.list_queue(
                scope="active", label_completeness="both_present", limit=None
            )["total"],
            0,
        )
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", label_completeness="both_missing", limit=None
                )["items"]
            ],
            unreviewed_ids,
        )
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", label_completeness="missing_actor", limit=None
                )["items"]
            ],
            unreviewed_ids,
        )
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", review_state="unreviewed", limit=None
                )["items"]
            ],
            unreviewed_ids,
        )
        self.assertEqual(
            self.library.list_queue(
                scope="active", review_state="reviewed", limit=None
            )["total"],
            0,
        )

        self.library.import_cast_credits(self.cast_csv)
        actors = {
            actor["display_name"]: actor
            for actor in self.library.list_actors(limit=None)
        }
        anna = actors["Анна Петрова"]
        story_role = self.library.create_role("староста")
        other_role = self.library.create_role("матрос")
        self.assertNotEqual(story_role["role_id"], other_role["role_id"])

        active = self.library.list_queue(scope="active", limit=None)["items"]
        by_target = {item["target_id"]: item for item in active}
        paragraph = by_target["sec-0001-p0001"]
        cross = by_target["sec-0001-p0002-s001"]
        second = by_target["sec-0001-p0002-s002"]
        fourth = by_target["sec-0001-p0003"]

        self.library.save_review(
            paragraph["clip_id"],
            actor_id=anna["actor_id"],
            role_id=story_role["role_id"],
            quality_flags=["music"],
            start_trimmed=True,
            end_trimmed=False,
        )
        self.library.save_review(
            cross["clip_id"],
            actor_id=anna["actor_id"],
            role_id="",
            quality_flags=["music", "strong_effects"],
            start_trimmed=False,
            end_trimmed=True,
        )
        self.library.save_review(
            second["clip_id"],
            actor_id="",
            role_id=other_role["role_id"],
            start_trimmed=False,
            end_trimmed=False,
        )
        self.library.save_review(
            fourth["clip_id"],
            actor_id="",
            role_id="",
            quality_flags=["custom_flag"],
            start_trimmed=False,
            end_trimmed=False,
        )

        def targets(**kwargs: object) -> list[str]:
            return [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", limit=None, **kwargs
                )["items"]
            ]

        self.assertEqual(
            targets(actor_id=anna["actor_id"]),
            ["sec-0001-p0001", "sec-0001-p0002-s001"],
        )
        self.assertEqual(targets(role_id=story_role["role_id"]), ["sec-0001-p0001"])
        self.assertEqual(targets(role_id=other_role["role_id"]), ["sec-0001-p0002-s002"])
        self.assertEqual(targets(label_completeness="both_present"), ["sec-0001-p0001"])
        self.assertEqual(
            targets(label_completeness="missing_actor"),
            ["sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(
            targets(label_completeness="missing_role"),
            ["sec-0001-p0002-s001", "sec-0001-p0003"],
        )
        self.assertEqual(targets(label_completeness="both_missing"), ["sec-0001-p0003"])
        self.assertEqual(
            targets(review_state="reviewed"),
            [
                "sec-0001-p0001",
                "sec-0001-p0002-s001",
                "sec-0001-p0002-s002",
                "sec-0001-p0003",
            ],
        )
        self.assertEqual(targets(review_state="unreviewed"), [])
        self.assertEqual(
            targets(review_state="reviewed", label_completeness="both_missing"),
            ["sec-0001-p0003"],
        )
        self.assertEqual(
            targets(quality_flag="music"),
            ["sec-0001-p0001", "sec-0001-p0002-s001"],
        )
        self.assertEqual(targets(quality_flag="strong_effects"), ["sec-0001-p0002-s001"])
        self.assertEqual(targets(quality_flag="custom_flag"), ["sec-0001-p0003"])
        quality_option_values = {
            item["value"] for item in self.library.queue_filter_options()["quality_flags"]
        }
        self.assertIn("custom_flag", quality_option_values)
        self.assertEqual(targets(start_trimmed=True), ["sec-0001-p0001"])
        self.assertEqual(
            targets(start_trimmed=False),
            ["sec-0001-p0002-s001", "sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(targets(end_trimmed=True), ["sec-0001-p0002-s001"])
        self.assertEqual(
            targets(end_trimmed=False),
            ["sec-0001-p0001", "sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(
            targets(
                actor_id=anna["actor_id"],
                quality_flag="music",
                end_trimmed=False,
            ),
            ["sec-0001-p0001"],
        )
        self.assertEqual(
            targets(
                role_id=other_role["role_id"],
                start_trimmed=False,
                cross_file=False,
            ),
            ["sec-0001-p0002-s002"],
        )

    def test_advanced_queue_source_ids_are_distinct_across_volumes(self) -> None:
        self._import(volume_id="vol-1", volume_number=1, recording_id="rec-1")
        alignment_v2 = write_alignment_jsonl(
            self.tmp / "align-vol2.jsonl",
            alignment_rows(self.audio_a, self.audio_b),
        )
        self._import(
            volume_id="vol-2",
            volume_number=2,
            recording_id="rec-2",
            text_path=self.text_v2,
            alignment_path=alignment_v2,
        )

        first_story = self.library.list_queue(
            scope="active",
            story_id="vol-1:sec-0001",
            limit=None,
        )
        second_story = self.library.list_queue(
            scope="active",
            story_id="vol-2:sec-0001",
            limit=None,
        )
        self.assertEqual(first_story["total"], 3)
        self.assertEqual(second_story["total"], 3)
        self.assertEqual({item["volume_id"] for item in first_story["items"]}, {"vol-1"})
        self.assertEqual({item["volume_id"] for item in second_story["items"]}, {"vol-2"})
        self.assertEqual(
            [item["volume_id"] for item in self.library.list_queue(volume_id="vol-1", limit=None)["items"]],
            ["vol-1", "vol-1", "vol-1"],
        )
        self.assertEqual(
            [item["recording_id"] for item in self.library.list_queue(recording_id="rec-2", limit=None)["items"]],
            ["rec-2", "rec-2", "rec-2"],
        )
        combined = self.library.list_queue(
            scope="active",
            volume_id="vol-2",
            story_id="vol-2:sec-0001",
            recording_id="rec-2",
            duration_min=1.6,
            duration_max=1.6,
            limit=None,
        )
        self.assertEqual([item["target_id"] for item in combined["items"]], ["sec-0001-p0002-s002"])

        options = self.library.queue_filter_options()
        self.assertEqual(
            {(section["volume_id"], section["section_id"]) for section in options["sections"]},
            {("vol-1", "sec-0001"), ("vol-2", "sec-0001")},
        )

    def test_queue_filter_validation_rejects_invalid_durations(self) -> None:
        self._import()
        invalid_values = (
            {"duration_min": -0.1},
            {"duration_max": -1},
            {"duration_min": math.nan},
            {"duration_max": math.inf},
            {"duration_min": "not-a-number"},
            {"duration_min": True},
            {"duration_min": 2.0, "duration_max": 1.0},
        )
        for kwargs in invalid_values:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(AnnotationError):
                    self.library.list_queue(**kwargs)
        with self.assertRaises(AnnotationError):
            normalize_queue_filters(story_id="sec-0001")
        with self.assertRaises(AnnotationError):
            self.library.list_queue(label_completeness="unknown")
        with self.assertRaises(AnnotationError):
            self.library.list_queue(review_state="unknown")

    def test_next_unreviewed_uses_filters_and_reading_order(self) -> None:
        fourth_alignment = self._alignment_with_paragraph_p0003_found(
            self.tmp / "align-fourth.jsonl"
        )
        self._import(alignment_path=fourth_alignment)
        active = self.library.list_queue(scope="active", limit=None)["items"]
        first, cross, second, fourth = active
        filters = QueueFilters(duration_max=2.0)
        self.assertEqual(
            self.library.next_unreviewed_clip_id(
                first["clip_id"], queue_filters=filters
            ),
            second["clip_id"],
        )
        self.assertIsNone(
            self.library.next_unreviewed_clip_id(
                fourth["clip_id"], queue_filters=filters
            )
        )

        source_id = first["source_audio_ids"][0]
        self.library.save_review(
            first["clip_id"],
            segments=[
                {
                    "source_audio_id": source_id,
                    "start_sec": 0.0,
                    "end_sec": 3.0,
                }
            ],
        )
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", filters=filters, limit=None
                )["items"]
            ],
            ["sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(
            self.library.next_unreviewed_clip_id(
                first["clip_id"], queue_filters=filters
            ),
            second["clip_id"],
        )

    def test_paragraph_targets_inherit_previous_non_speech_labels(self) -> None:
        fourth_alignment = self._alignment_with_paragraph_p0003_found(
            self.tmp / "align-fourth.jsonl"
        )
        self._import(alignment_path=fourth_alignment)
        self.library.import_cast_credits(self.cast_csv)
        actor = self.library.list_actors(query="Анна", limit=1)[0]
        role = self.library.create_role(
            "матрос",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        credit = self.library.cast_candidates(role_id=role["role_id"], limit=None)[0]
        first_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0001"
        )["clip_id"]
        self.library.save_review(
            first_id,
            actor_id=actor["actor_id"],
            role_id=role["role_id"],
            cast_credit_id=credit["cast_credit_id"],
        )

        fourth_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0003"
        )["clip_id"]
        defaults = self.library.get_clip(fourth_id)["label_defaults"]
        self.assertEqual(defaults["actor_id"], actor["actor_id"])
        self.assertEqual(defaults["role_id"], role["role_id"])
        self.assertEqual(defaults["cast_credit_id"], credit["cast_credit_id"])
        self.assertEqual(defaults["source_clip_id"], first_id)

        direct_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        self.assertEqual(self.library.get_clip(direct_id)["label_defaults"], {})

        saved = self.library.save_review(fourth_id)["review"]
        self.assertEqual(saved["actor_id"], actor["actor_id"])
        self.assertEqual(saved["role_id"], role["role_id"])
        self.assertEqual(saved["cast_credit_id"], credit["cast_credit_id"])

    def test_manual_link_on_not_found_with_cross_file_segments_and_labels(self) -> None:
        self._import()
        self.library.import_cast_credits(self.cast_csv)
        role = self.library.create_role("староста деревни")
        credit = next(
            item
            for item in self.library.cast_candidates(
                role_id=role["role_id"], limit=None
            )
            if item["actor_name"] == "Анна Петрова"
        )
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0003"
        )["clip_id"]
        before = self.library.get_clip(clip_id)
        self.assertEqual(before["clip"]["latest_state"], "not_found")
        self.assertEqual(before["current_proposal"]["status"], "not_found")
        self.assertFalse(before["queue"]["eligible"])
        self.assertTrue(before["queue"]["needs_manual_link"])
        self.assertEqual(
            before["manual_locator"]["previous"]["target_id"],
            "sec-0001-p0002-s002",
        )
        suggested = before["manual_locator"]["suggested_window"]
        self.assertIsNotNone(suggested)
        self.assertEqual(
            suggested["source_audio_id"],  # type: ignore[index]
            before["manual_locator"]["previous"]["source_audio_id"],
        )
        self.assertAlmostEqual(suggested["start_sec"], 2.2, places=6)  # type: ignore[index]

        with self.assertRaises(AnnotationError):
            self.library.save_review(clip_id, segments_source="alignment")
        with self.assertRaises(AnnotationError):
            self.library.save_review(clip_id, segments_source="manual")

        parts = before["manual_locator"]["parts"]
        manual_segments = [
            {
                "source_audio_id": parts[0]["source_audio_id"],
                "start_sec": 0.2,
                "end_sec": 1.0,
            },
            {
                "source_audio_id": parts[1]["source_audio_id"],
                "start_sec": 0.3,
                "end_sec": 1.2,
            },
        ]
        saved = self.library.save_review(
            clip_id,
            segments=manual_segments,
            segments_source="manual",
            role_id=role["role_id"],
            actor_id=credit["actor_id"],
            cast_credit_id=credit["cast_credit_id"],
            scene_id="scene-01",
            quality_flags=["music"],
            notes="ручная привязка",
        )
        review = saved["review"]
        self.assertEqual(review["segments_source"], "manual")
        self.assertEqual(review["segments"], manual_segments)
        self.assertEqual(
            review["basis_proposal_id"],
            before["current_proposal"]["proposal_id"],
        )
        self.assertEqual(review["role_id"], role["role_id"])
        self.assertEqual(review["actor_id"], credit["actor_id"])

        detail = self.library.get_clip(clip_id)
        self.assertEqual(detail["clip"]["latest_state"], "not_found")
        self.assertEqual(detail["current_proposal"]["status"], "not_found")
        self.assertTrue(detail["queue"]["eligible"])
        self.assertTrue(detail["queue"]["manual_linked"])
        self.assertFalse(detail["queue"]["needs_manual_link"])

        active = self.library.list_queue(scope="active", limit=None)
        self.assertIn(clip_id, {item["clip_id"] for item in active["items"]})
        self.assertEqual(
            self.library.list_queue(scope="needs_manual", limit=None)["total"], 0
        )
        manual_items = self.library.list_queue(scope="manual", limit=None)["items"]
        self.assertEqual([item["target_id"] for item in manual_items], ["sec-0001-p0003"])
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="active", segments_source="manual", limit=None
                )["items"]
            ],
            ["sec-0001-p0003"],
        )
        self.assertEqual(
            self.library.list_queue(
                scope="active", segments_source="alignment", limit=None
            )["total"],
            3,
        )

        summary = self.library.summary()
        self.assertEqual(summary["counts"]["queue_items"], 4)
        self.assertEqual(summary["counts"]["manual_linked"], 1)
        self.assertEqual(summary["counts"]["needs_manual"], 0)
        self.assertEqual(summary["counts"]["not_found"], 1)

        manifest_rows = [
            json.loads(line)
            for line in Path(saved["manifest_files"][0])
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        manifest = manifest_rows[0]
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["segments_source"], "manual")
        self.assertEqual(manifest["proposal_id"], review["basis_proposal_id"])
        self.assertEqual(manifest["alignment_status_at_review"], "not_found")
        self.assertEqual(manifest["alignment_reason_at_review"], "no_reliable_match")
        self.assertEqual(manifest["current_alignment_status"], "not_found")
        self.assertEqual(manifest["segments"], manual_segments)

        reopened = AnnotationLibrary(self.workspace, self.manifests)
        reopened_detail = reopened.get_clip(clip_id)
        self.assertEqual(reopened_detail["review"]["segments"], manual_segments)
        self.assertEqual(reopened_detail["review"]["segments_source"], "manual")
        self.assertEqual(
            reopened_detail["review"]["actor_id"], credit["actor_id"]
        )

        plan = reopened.build_playback_plan(clip_id)
        self.assertEqual(
            [item["role"] for item in plan["segments"]],
            ["clip", "clip"],
        )

    def test_manual_link_survives_alignment_rerun_and_can_switch_to_proposal(self) -> None:
        self._import()
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0003"
        )["clip_id"]
        detail = self.library.get_clip(clip_id)
        source_id = detail["manual_locator"]["parts"][0]["source_audio_id"]
        manual_segment = {
            "source_audio_id": source_id,
            "start_sec": 0.4,
            "end_sec": 1.4,
        }
        saved = self.library.save_review(
            clip_id,
            segments=[manual_segment],
            segments_source="manual",
            notes="manual",
        )
        old_basis_id = saved["review"]["basis_proposal_id"]

        found_alignment = self._alignment_with_paragraph_p0003_found(
            self.tmp / "align-p0003-found.jsonl"
        )
        result = self._import(alignment_path=found_alignment)
        self.assertEqual(result["changed_reviewed_proposals"], 1)
        detail = self.library.get_clip(clip_id)
        self.assertEqual(detail["clip"]["latest_state"], "found")
        self.assertEqual(detail["current_proposal"]["status"], "found")
        self.assertTrue(detail["proposal_changed"])
        self.assertEqual(detail["review"]["segments"], [manual_segment])
        self.assertEqual(detail["review"]["segments_source"], "manual")
        self.assertEqual(detail["review"]["basis_proposal_id"], old_basis_id)

        labeled = self.library.save_review(clip_id, notes="labels updated")
        self.assertEqual(labeled["review"]["segments"], [manual_segment])
        self.assertEqual(labeled["review"]["segments_source"], "manual")
        self.assertEqual(labeled["review"]["basis_proposal_id"], old_basis_id)

        switched = self.library.save_review(
            clip_id,
            segments=detail["current_proposal"]["segments"],
            segments_source="alignment",
        )
        self.assertEqual(switched["review"]["segments_source"], "alignment")
        self.assertEqual(
            switched["review"]["basis_proposal_id"],
            detail["current_proposal"]["proposal_id"],
        )
        self.assertFalse(switched["proposal_changed"])

    def test_next_needs_manual_link_follows_reading_order(self) -> None:
        rows = alignment_rows(self.audio_a, self.audio_b)
        for row in rows:
            if row["target_id"] in {"sec-0001-p0001", "sec-0001-p0003"}:
                row.update(
                    {
                        "status": "not_found",
                        "reason": "no_reliable_match",
                        "segments": [],
                        "start_trimmed": False,
                        "end_trimmed": False,
                    }
                )
                row.pop("reason", None)
                row["reason"] = "no_reliable_match"
        alignment_path = write_alignment_jsonl(
            self.tmp / "align-two-missing.jsonl", rows
        )
        self._import(alignment_path=alignment_path)
        first_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0001"
        )["clip_id"]
        second_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0003"
        )["clip_id"]
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="needs_manual", limit=None
                )["items"]
            ],
            ["sec-0001-p0001", "sec-0001-p0003"],
        )
        self.assertEqual(
            self.library.next_needs_manual_clip_id(first_id), second_id
        )
        detail = self.library.get_clip(first_id)
        self.library.save_review(
            first_id,
            segments=[
                {
                    "source_audio_id": detail["manual_locator"]["parts"][0][
                        "source_audio_id"
                    ],
                    "start_sec": 0.1,
                    "end_sec": 0.9,
                }
            ],
            segments_source="manual",
        )
        self.assertEqual(
            [
                item["target_id"]
                for item in self.library.list_queue(
                    scope="needs_manual", limit=None
                )["items"]
            ],
            ["sec-0001-p0003"],
        )

    def test_existing_database_without_segments_source_is_migrated(self) -> None:
        from actor_voice_id.annotation.schema import SCHEMA_SQL, connect

        db_path = self.workspace / "library.sqlite3"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        old_schema = SCHEMA_SQL.replace(
            "    segments_source TEXT NOT NULL DEFAULT 'alignment'\n"
            "        CHECK (segments_source IN ('alignment', 'manual')),\n",
            "",
        )
        self.assertNotEqual(old_schema, SCHEMA_SQL)
        connection = connect(db_path)
        connection.executescript(old_schema)
        connection.close()

        AnnotationLibrary(self.workspace, self.manifests)
        with sqlite3.connect(db_path) as migrated:
            columns = {
                row[1] for row in migrated.execute("PRAGMA table_info(reviews)")
            }
        self.assertIn("segments_source", columns)

    def test_invalid_alignment_target_raises_import_error(self) -> None:
        invalid = write_alignment_jsonl(
            self.tmp / "invalid.jsonl",
            [
                {
                    "target_id": "sec-0001-p9999",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {"audio_file": str(self.audio_a), "start_sec": 0.0, "end_sec": 1.0}
                    ],
                }
            ],
        )
        with self.assertRaises(AnnotationImportError):
            self._import(alignment_path=invalid)


if __name__ == "__main__":
    unittest.main()
