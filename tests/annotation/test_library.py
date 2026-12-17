from __future__ import annotations

import concurrent.futures
import json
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

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_text_jsonl,
        write_tiny_mp3,
        write_two_section_text_jsonl,
    )
except ImportError:  # pragma: no cover
    from fixtures import (
        alignment_rows,
        write_alignment_jsonl,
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
        self.assertEqual(manifest_rows[0]["schema_version"], 1)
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
