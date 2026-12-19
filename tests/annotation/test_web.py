from __future__ import annotations

import html
import io
import json
import re
import tempfile
import unittest
import wave
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlparse

from actor_voice_id.annotation import AnnotationLibrary
from actor_voice_id.annotation.web import AnnotationApplication, _middle_ellipsis_filename
from actor_voice_id.artifacts import sha256_file

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_cast_credits_csv,
        write_text_jsonl,
        write_tiny_mp3,
    )
except ImportError:  # pragma: no cover
    from fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_cast_credits_csv,
        write_text_jsonl,
        write_tiny_mp3,
    )


class AnnotationWebTests(unittest.TestCase):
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
        self.text_path = write_text_jsonl(self.tmp / "text.jsonl", variant="v1")
        self.alignment_path = write_alignment_jsonl(
            self.tmp / "alignment.jsonl", alignment_rows(self.audio_a, self.audio_b)
        )
        self.cast_csv = write_cast_credits_csv(self.tmp / "cast_credits.csv")
        self.library = AnnotationLibrary(self.tmp / "workspace", self.tmp / "manifests")
        self.app = AnnotationApplication(self.library)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        response = self.app.handle_request(
            method,
            path,
            body=body or b"",
            headers=headers or {},
        )
        return response.status, response.headers, response.body

    def _json_request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> tuple[int, object]:
        body = None
        headers: dict[str, str] = {}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        status, _, raw = self._request(method, path, body=body, headers=headers)
        return status, json.loads(raw.decode("utf-8"))

    def _api_import(self, *, alignment_path: Path | None = None) -> tuple[int, dict[str, object]]:
        status, data = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-1",
                "volume_number": 1,
                "volume_title": "Том 1",
                "recording_id": "rec-1",
                "recording_title": "Запись 1",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(alignment_path or self.alignment_path),
            },
        )
        return status, data  # type: ignore[return-value]

    def _resolve(self, target_id: str) -> str:
        status, data = self._json_request(
            "GET",
            f"/api/resolve?{urlencode({'volume_id': 'vol-1', 'target_id': target_id})}",
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["count"], 1)  # type: ignore[index]
        return str(data["clip_id"])  # type: ignore[index]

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

    def _review_form_fields(
        self,
        clip_id: str,
        *,
        after: str = "stay",
        filter_params: dict[str, str] | None = None,
        **overrides: str,
    ) -> list[tuple[str, str]]:
        detail = self.library.get_clip(clip_id)
        fields = [
            ("segment_count", str(len(detail["current_proposal"]["segments"])))
        ]
        for index, segment in enumerate(detail["current_proposal"]["segments"]):
            fields.extend(
                [
                    (f"segment_{index}_source_audio_id", segment["source_audio_id"]),
                    (f"segment_{index}_start_sec", str(segment["start_sec"])),
                    (f"segment_{index}_end_sec", str(segment["end_sec"])),
                ]
            )
        fields.extend(
            [
                ("start_trimmed", "0"),
                ("end_trimmed", "0"),
                ("after", after),
            ]
        )
        for key, value in (filter_params or {}).items():
            fields.append((f"filter_{key}", value))
        for key, value in overrides.items():
            fields.append((key, value))
        return fields

    def _write_sidecar(
        self,
        path: Path,
        alignment_path: Path,
        *,
        revision: str,
        output_sha256: str | None = None,
    ) -> Path:
        payload = {
            "schema_version": 1,
            "alignment": {
                "aligner": "align.py",
                "version": "1.0.0",
                "algorithm": "monotonic_anchor_chain_character_edit_v1",
            },
            "book": {"path": str(self.text_path), "sha256": sha256_file(self.text_path)},
            "selected_sections": ["sec-0001"],
            "asr_inputs": [
                {
                    "path": str(self.audio_a),
                    "sha256": sha256_file(self.audio_a),
                    "document_count": 1,
                    "documents": [
                        {
                            "source": {
                                "path": str(self.audio_a),
                                "sha256": sha256_file(self.audio_a),
                            },
                            "model": {
                                "selector": "base",
                                "repo_id": "example/faster-whisper-base",
                                "resolved_revision": revision,
                            },
                            "runtime": {"device": "cpu", "compute_type": "int8"},
                            "asr_settings": {"language": "ru", "beam_size": 5},
                        }
                    ],
                }
            ],
            "summary": {"targets": 4, "found": 3, "not_found": 1},
            "output": {
                "path": str(alignment_path),
                "sha256": output_sha256 or sha256_file(alignment_path),
                "size_bytes": alignment_path.stat().st_size,
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_import_queue_resolve_review_and_detail_flow(self) -> None:
        status, health = self._json_request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")  # type: ignore[index]

        status, _, library_html = self._request("GET", "/library")
        self.assertEqual(status, 200)
        self.assertIn("Локальная библиотека разметки", library_html.decode("utf-8"))

        status, result = self._api_import()
        self.assertEqual(status, 200)
        self.assertEqual(result["found"], 3)
        self.assertEqual(result["not_found"], 1)
        self.assertEqual(result["clips_created"], 4)

        status, _, queue_html = self._request("GET", "/queue")
        self.assertEqual(status, 200)
        queue_text = queue_html.decode("utf-8")
        self.assertIn("Очередь проверки", queue_text)
        self.assertIn("sec-0001-p0001", queue_text)
        self.assertIn("sec-0001-p0002-s001", queue_text)
        self.assertIn("sec-0001-p0002-s002", queue_text)
        self.assertNotIn("sec-0001-p0003", queue_text)

        status, _, all_html = self._request("GET", "/queue?scope=all")
        self.assertEqual(status, 200)
        self.assertIn("sec-0001-p0003", all_html.decode("utf-8"))
        self.assertIn("no_reliable_match", all_html.decode("utf-8"))

        status, summary = self._json_request("GET", "/api/library/summary")
        self.assertEqual(status, 200)
        self.assertEqual(summary["counts"]["queue_items"], 3)  # type: ignore[index]
        self.assertEqual(summary["counts"]["not_found"], 1)  # type: ignore[index]
        self.assertEqual(
            summary["counts"]["not_found_reasons"],  # type: ignore[index]
            {"no_reliable_match": 1},
        )

        clip_id = self._resolve("sec-0001-p0002-s001")
        status, headers, _ = self._request(
            "GET",
            f"/resolve?{urlencode({'volume_id': 'vol-1', 'target_id': 'sec-0001-p0002-s001'})}",
        )
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], f"/targets/{clip_id}")

        status, _, detail_html = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        detail_text = detail_html.decode("utf-8")
        self.assertIn("<mark>Ладно,</mark>", detail_text)
        self.assertIn("3.000 s – 5.000 s", detail_text)
        self.assertIn("0.200 s – 1.400 s", detail_text)
        self.assertIn("cross-file", detail_text)
        self.assertIn("part-a.mp3", detail_text)
        self.assertIn("part-b.mp3", detail_text)
        self.assertIn("Том 1", detail_text)
        self.assertNotIn("Доступность", detail_text)

        status, detail_json = self._json_request("GET", f"/api/targets/{clip_id}")
        self.assertEqual(status, 200)
        self.assertEqual(len(detail_json["current_proposal"]["segments"]), 2)  # type: ignore[index]
        self.assertEqual(
            detail_json["current_proposal"]["segments"][0]["end_sec"],  # type: ignore[index]
            5.0,
        )

        status, headers, _ = self._request(
            "POST",
            f"/targets/{clip_id}/review",
            body=b"",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith(f"/targets/{quote(clip_id)}"))
        status, _, reviewed_html = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        self.assertIn("revision 1", reviewed_html.decode("utf-8"))
        self.assertTrue((self.tmp / "manifests" / "reviews" / "vol-1.jsonl").is_file())

        status, summary = self._json_request("GET", "/api/library/summary")
        self.assertEqual(status, 200)
        self.assertEqual(summary["counts"]["active_reviewed"], 1)  # type: ignore[index]
        self.assertEqual(summary["counts"]["active_unreviewed"], 2)  # type: ignore[index]

    def test_target_tables_hide_full_paths_and_middle_truncate_long_filenames(self) -> None:
        long_name = "1-1-demon-v-shkatulke-chast1-segment-with-extra-long-name.mp3"
        self.assertEqual(_middle_ellipsis_filename("part-a.mp3"), "part-a.mp3")
        abbreviated = _middle_ellipsis_filename(long_name)
        self.assertLessEqual(len(abbreviated), 28)
        self.assertIn("…", abbreviated)
        self.assertTrue(abbreviated.startswith("1-1-demon"))
        self.assertTrue(abbreviated.endswith("long-name.mp3"))

        long_audio = write_tiny_mp3(
            self.tmp / "long-source-directory" / long_name,
            seconds=1.0,
        )
        alignment_path = write_alignment_jsonl(
            self.tmp / "long-alignment.jsonl",
            alignment_rows(long_audio, self.audio_b),
        )
        status, _ = self._api_import(alignment_path=alignment_path)
        self.assertEqual(status, 200)
        clip_id = self._resolve("sec-0001-p0001")

        status, _, page = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        text = page.decode("utf-8")
        self.assertNotIn(str(long_audio.parent), text)
        self.assertNotIn(str(long_audio), text)
        expected_span = (
            f'<span class="mono filename" title="{html.escape(long_name, quote=True)}">'
            f'{html.escape(abbreviated, quote=True)}</span>'
        )
        self.assertGreaterEqual(text.count(expected_span), 2)

    def test_review_navigation_preview_and_resume_after_restart(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        queue_items = self.library.list_queue(scope="active", limit=None)["items"]
        first_id, second_id, third_id = [item["clip_id"] for item in queue_items]

        status, headers, _ = self._request("GET", "/")
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], "/review")
        status, headers, _ = self._request("GET", "/review")
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], f"/targets/{first_id}")

        status, _, first_html = self._request("GET", f"/targets/{first_id}")
        self.assertEqual(status, 200)
        first_text = first_html.decode("utf-8")
        self.assertIn("Прослушать клип", first_text)
        self.assertIn("Прослушать с контекстом", first_text)
        self.assertIn("Восстановить границы предложения", first_text)
        self.assertIn('id="review-player"', first_text)
        self.assertIn('name="segment_0_start_sec"', first_text)
        self.assertIn('name="segment_0_end_sec"', first_text)
        self.assertIn("Позиция 1 из 3", first_text)
        self.assertIn("проверено 0 · осталось 3", first_text)
        self.assertIn("Текущее предложение", first_text)

        first_detail = self.library.get_clip(first_id)
        first_segment = first_detail["current_proposal"]["segment_details"][0]
        first_source = first_segment["source_audio_id"]
        first_duration = first_segment["duration_seconds"]
        first_form = {
            "segment_count": "1",
            "segment_0_source_audio_id": first_source,
            "segment_0_start_sec": "0",
            "segment_0_end_sec": str(first_duration),
            "after": "next",
        }
        status, headers, _ = self._request(
            "POST",
            f"/targets/{first_id}/review",
            body=urlencode(first_form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], f"/targets/{second_id}")

        restarted_library = AnnotationLibrary(self.tmp / "workspace", self.tmp / "manifests")
        restarted_app = AnnotationApplication(restarted_library)
        resumed_response = restarted_app.handle_request("GET", "/review")
        self.assertEqual(resumed_response.status, 303)
        self.assertEqual(resumed_response.headers["Location"], f"/targets/{second_id}")

        saved_response = restarted_app.handle_request("GET", f"/targets/{first_id}")
        self.assertEqual(saved_response.status, 200)
        saved_text = saved_response.body.decode("utf-8")
        self.assertIn('name="segment_0_start_sec"', saved_text)
        self.assertIn('value="0.000"', saved_text)
        self.assertIn(f'value="{first_duration:.3f}"', saved_text)
        self.assertIn("revision 1", saved_text)
        restored_response = restarted_app.handle_request(
            "GET", f"/targets/{first_id}?restore=proposal"
        )
        self.assertEqual(restored_response.status, 200)
        restored_text = restored_response.body.decode("utf-8")
        self.assertIn('value="0.500"', restored_text)
        self.assertIn('value="2.000"', restored_text)
        self.assertIn("восстановлены границы текущего предложения", restored_text)

        second_detail = restarted_library.get_clip(second_id)
        second_segments = second_detail["current_proposal"]["segment_details"]
        first_source = second_segments[0]["source_audio_id"]
        second_source = second_segments[1]["source_audio_id"]
        edited_segments = [
            {"source_audio_id": first_source, "start_sec": 2.5, "end_sec": 4.5},
            {"source_audio_id": second_source, "start_sec": 0.1, "end_sec": 1.3},
        ]
        cross_form = {
            "segment_count": "2",
            "segment_0_source_audio_id": first_source,
            "segment_0_start_sec": "2.5",
            "segment_0_end_sec": "4.5",
            "segment_1_source_audio_id": second_source,
            "segment_1_start_sec": "0.1",
            "segment_1_end_sec": "1.3",
            "after": "next",
        }
        cross_response = restarted_app.handle_request(
            "POST",
            f"/targets/{second_id}/review",
            body=urlencode(cross_form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(cross_response.status, 303)
        self.assertEqual(cross_response.headers["Location"], f"/targets/{third_id}")
        saved_cross = restarted_library.get_clip(second_id)["review"]["segments"]
        self.assertEqual(saved_cross, edited_segments)

        plan_response = restarted_app.handle_request(
            "POST",
            f"/api/targets/{second_id}/playback-plan",
            body=json.dumps(
                {
                    "mode": "context",
                    "context_sec": 1.0,
                    "segments": edited_segments,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(plan_response.status, 200)
        plan = json.loads(plan_response.body.decode("utf-8"))
        self.assertEqual(
            [item["role"] for item in plan["segments"]],
            ["context_before", "clip", "clip", "context_after"],
        )
        self.assertAlmostEqual(plan["duration_sec"], 5.2, places=6)
        self.assertIn("segments=", plan["audio_url"])

        wav_response = restarted_app.handle_request("GET", plan["audio_url"])
        self.assertEqual(wav_response.status, 200)
        self.assertEqual(wav_response.content_type, "audio/wav")
        self.assertTrue(wav_response.body.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_response.body), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertEqual(wav_file.getframerate(), 16000)
            self.assertAlmostEqual(
                wav_file.getnframes() / wav_file.getframerate(),
                plan["duration_sec"],
                delta=0.002,
            )
            self.assertTrue(any(wav_file.readframes(wav_file.getnframes())))

        third_detail = restarted_library.get_clip(third_id)
        third_segment = third_detail["current_proposal"]["segment_details"][0]
        third_form = {
            "segment_count": "1",
            "segment_0_source_audio_id": third_segment["source_audio_id"],
            "segment_0_start_sec": str(third_segment["start_sec"]),
            "segment_0_end_sec": str(third_segment["end_sec"]),
            "after": "next",
        }
        final_save = restarted_app.handle_request(
            "POST",
            f"/targets/{third_id}/review",
            body=urlencode(third_form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(final_save.status, 303)
        self.assertTrue(final_save.headers["Location"].startswith("/queue?"))

        final_app = AnnotationApplication(
            AnnotationLibrary(self.tmp / "workspace", self.tmp / "manifests")
        )
        all_reviewed_response = final_app.handle_request("GET", "/review")
        self.assertEqual(all_reviewed_response.status, 303)
        self.assertTrue(
            all_reviewed_response.headers["Location"].startswith(
                f"/targets/{first_id}?notice="
            )
        )

    def test_invalid_review_boundaries_do_not_save_or_advance(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        queue_items = self.library.list_queue(scope="active", limit=None)["items"]
        first_id, second_id = queue_items[0]["clip_id"], queue_items[1]["clip_id"]
        first_detail = self.library.get_clip(first_id)
        first_source = first_detail["current_proposal"]["segments"][0]["source_audio_id"]

        invalid_form = {
            "segment_count": "1",
            "segment_0_source_audio_id": first_source,
            "segment_0_start_sec": "5",
            "segment_0_end_sec": "2",
            "after": "next",
        }
        response = self.app.handle_request(
            "POST",
            f"/targets/{first_id}/review",
            body=urlencode(invalid_form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(response.status, 400)
        self.assertIn(
            "segment 1 requires 0 &lt;= start_sec &lt; end_sec",
            response.body.decode("utf-8"),
        )
        self.assertIsNone(self.library.get_clip(first_id)["review"])
        resume = self.app.handle_request("GET", "/review")
        self.assertEqual(resume.status, 303)
        self.assertEqual(resume.headers["Location"], f"/targets/{first_id}")

        for bad_value in ("nan", "inf"):
            with self.subTest(bad_value=bad_value):
                form = {
                    "segment_count": "1",
                    "segment_0_source_audio_id": first_source,
                    "segment_0_start_sec": bad_value,
                    "segment_0_end_sec": "1",
                }
                bad_response = self.app.handle_request(
                    "POST",
                    f"/targets/{first_id}/review",
                    body=urlencode(form).encode("utf-8"),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                self.assertEqual(bad_response.status, 400)
                self.assertIn("finite", bad_response.body.decode("utf-8"))
        self.assertIsNone(self.library.get_clip(first_id)["review"])

        second_detail = self.library.get_clip(second_id)
        second_segments = second_detail["current_proposal"]["segments"]
        reordered = [second_segments[1], second_segments[0]]
        status, error = self._json_request(
            "POST",
            f"/api/targets/{second_id}/playback-plan",
            {"mode": "clip", "segments": reordered},
        )
        self.assertEqual(status, 400)
        self.assertIn("recording part order", error["error"])  # type: ignore[index]

        status, error = self._json_request(
            "POST",
            f"/api/targets/{first_id}/playback-plan",
            {
                "mode": "clip",
                "segments": [
                    {
                        "source_audio_id": first_source,
                        "start_sec": 5.0,
                        "end_sec": 3.0,
                    }
                ],
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("0 <= start_sec < end_sec", error["error"])  # type: ignore[index]

    def test_skip_unskip_trim_metadata_and_queue_filters(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        queue_items = self.library.list_queue(scope="active", limit=None)["items"]
        first_id, second_id, third_id = [item["clip_id"] for item in queue_items]

        status, _, direct_html = self._request(
            "GET", "/queue?target_kind=direct_speech"
        )
        self.assertEqual(status, 200)
        direct_text = direct_html.decode("utf-8")
        self.assertIn("Только прямая речь", direct_text)
        self.assertIn("sec-0001-p0002-s001", direct_text)
        self.assertIn("sec-0001-p0002-s002", direct_text)
        self.assertNotIn("sec-0001-p0001", direct_text)

        status, _, paragraph_html = self._request(
            "GET", "/queue?scope=all&target_kind=paragraph"
        )
        self.assertEqual(status, 200)
        paragraph_text = paragraph_html.decode("utf-8")
        self.assertIn("sec-0001-p0001", paragraph_text)
        self.assertNotIn("sec-0001-p0002-s001", paragraph_text)

        status, direct_api = self._json_request(
            "GET", "/api/queue?target_kind=direct_speech&limit=50"
        )
        self.assertEqual(status, 200)
        self.assertEqual(direct_api["total"], 2)  # type: ignore[index]
        self.assertTrue(
            all(item["target_kind"] == "direct_speech" for item in direct_api["items"])  # type: ignore[index]
        )

        status, headers, _ = self._request(
            "GET", "/review?target_kind=direct_speech"
        )
        self.assertEqual(status, 303)
        self.assertEqual(
            headers["Location"],
            f"/targets/{second_id}?target_kind=direct_speech",
        )

        status, _, second_html = self._request(
            "GET", f"/targets/{second_id}?target_kind=direct_speech"
        )
        self.assertEqual(status, 200)
        second_text = second_html.decode("utf-8")
        self.assertIn("Позиция 1 из 2", second_text)
        self.assertIn('name="start_trimmed"', second_text)
        self.assertIn('name="end_trimmed"', second_text)
        self.assertIn('<audio id="review-player" controls', second_text)
        self.assertNotIn('id="player-position"', second_text)
        self.assertNotIn('id="play-from-position"', second_text)
        self.assertIn("annotation-review-scroll", second_text)
        self.assertIn('data-preserve-scroll="1"', second_text)

        second_detail = self.library.get_clip(second_id)
        second_segments = second_detail["current_proposal"]["segments"]
        review_fields = [
            ("segment_count", "2"),
            ("segment_0_source_audio_id", second_segments[0]["source_audio_id"]),
            ("segment_0_start_sec", str(second_segments[0]["start_sec"])),
            ("segment_0_end_sec", str(second_segments[0]["end_sec"])),
            ("segment_1_source_audio_id", second_segments[1]["source_audio_id"]),
            ("segment_1_start_sec", str(second_segments[1]["start_sec"])),
            ("segment_1_end_sec", str(second_segments[1]["end_sec"])),
            ("start_trimmed", "0"),
            ("start_trimmed", "1"),
            ("end_trimmed", "0"),
            ("view_target_kind", "direct_speech"),
            ("after", "next"),
        ]
        status, headers, _ = self._request(
            "POST",
            f"/targets/{second_id}/review",
            body=urlencode(review_fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertEqual(
            headers["Location"],
            f"/targets/{third_id}?target_kind=direct_speech",
        )
        saved_review = self.library.get_clip(second_id)["review"]
        self.assertTrue(saved_review["start_trimmed"])
        self.assertFalse(saved_review["end_trimmed"])
        status, _, saved_target_html = self._request(
            "GET", f"/targets/{second_id}?target_kind=direct_speech"
        )
        self.assertEqual(status, 200)
        saved_target_text = saved_target_html.decode("utf-8")
        self.assertIn(
            '<input type="checkbox" name="start_trimmed" value="1" checked>',
            saved_target_text,
        )
        self.assertNotIn(
            '<input type="checkbox" name="end_trimmed" value="1" checked>',
            saved_target_text,
        )
        manifest_path = self.tmp / "manifests" / "reviews" / "vol-1.jsonl"
        manifest_rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(manifest_rows[0]["start_trimmed"])
        self.assertFalse(manifest_rows[0]["end_trimmed"])

        status, headers, _ = self._request(
            "POST",
            f"/targets/{third_id}/skip",
            body=urlencode({"after": "next", "view_target_kind": "direct_speech"}).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith("/queue?"))
        self.assertIn("target_kind=direct_speech", headers["Location"])

        status, skipped = self._json_request(
            "POST", f"/api/targets/{first_id}/skip", {}
        )
        self.assertEqual(status, 200)
        self.assertTrue(skipped["skipped"])  # type: ignore[index]
        self.assertIsNone(self.library.get_clip(first_id)["review"])
        self.assertEqual(self.library.summary()["counts"]["skipped"], 2)

        status, _, skipped_html = self._request("GET", "/queue?scope=skipped")
        self.assertEqual(status, 200)
        skipped_text = skipped_html.decode("utf-8")
        self.assertIn("sec-0001-p0001", skipped_text)
        self.assertIn("sec-0001-p0002-s002", skipped_text)
        self.assertIn("skipped", skipped_text)

        status, _, first_skipped_html = self._request("GET", f"/targets/{first_id}")
        self.assertEqual(status, 200)
        first_skipped_text = first_skipped_html.decode("utf-8")
        self.assertIn("Вернуть в очередь", first_skipped_text)
        self.assertNotIn('id="boundary-form"', first_skipped_text)

        status, headers, _ = self._request(
            "POST",
            f"/targets/{first_id}/unskip",
            body=b"",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith(f"/targets/{first_id}?notice="))
        self.assertFalse(self.library.get_clip(first_id)["queue"]["skipped"])
        self.assertTrue(self.library.get_clip(first_id)["queue"]["eligible"])

        status, api_review = self._json_request(
            "POST",
            f"/api/reviews/{first_id}",
            {"start_trimmed": True, "end_trimmed": False},
        )
        self.assertEqual(status, 200)
        self.assertTrue(api_review["review"]["start_trimmed"])  # type: ignore[index]
        self.assertFalse(api_review["review"]["end_trimmed"])  # type: ignore[index]

    def test_audio_range_requests_for_seeking(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        clip_id = self.library.list_queue(scope="active", limit=1)["items"][0][
            "clip_id"
        ]
        wav_path = f"/api/targets/{clip_id}/playback.wav?mode=clip"
        full_response = self.app.handle_request("GET", wav_path)
        self.assertEqual(full_response.status, 200)
        self.assertEqual(full_response.content_type, "audio/wav")
        self.assertEqual(full_response.headers["Accept-Ranges"], "bytes")
        full_body = full_response.body
        self.assertTrue(full_body.startswith(b"RIFF"))

        status, headers, body = self._request(
            "GET", wav_path, headers={"Range": "bytes=0-99"}
        )
        self.assertEqual(status, 206)
        self.assertEqual(headers["Content-Range"], f"bytes 0-99/{len(full_body)}")
        self.assertEqual(body, full_body[:100])

        status, headers, body = self._request(
            "GET", wav_path, headers={"Range": "bytes=100-"}
        )
        self.assertEqual(status, 206)
        self.assertEqual(
            headers["Content-Range"],
            f"bytes 100-{len(full_body) - 1}/{len(full_body)}",
        )
        self.assertEqual(body, full_body[100:])

        status, headers, body = self._request(
            "GET", wav_path, headers={"Range": "bytes=-16"}
        )
        self.assertEqual(status, 206)
        self.assertEqual(
            headers["Content-Range"],
            f"bytes {len(full_body) - 16}-{len(full_body) - 1}/{len(full_body)}",
        )
        self.assertEqual(body, full_body[-16:])

        status, headers, body = self._request(
            "GET", wav_path, headers={"Range": "bytes=999999-"}
        )
        self.assertEqual(status, 416)
        self.assertEqual(headers["Content-Range"], f"bytes */{len(full_body)}")
        self.assertEqual(body, b"")

    def test_form_import_and_changed_alignment_are_visible(self) -> None:
        form = urlencode(
            {
                "volume_id": "vol-1",
                "volume_number": "1",
                "volume_title": "Том 1",
                "recording_id": "rec-1",
                "recording_title": "Запись 1",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(self.alignment_path),
                "recording_sections": "sec-0001",
                "audio_parts": "",
            }
        ).encode("utf-8")
        status, headers, _ = self._request(
            "POST",
            "/import",
            body=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith("/library?notice="))
        status, _, notice_html = self._request("GET", headers["Location"])
        self.assertEqual(status, 200)
        self.assertIn("Импортировано строк: 4", notice_html.decode("utf-8"))

        clip_id = self._resolve("sec-0001-p0002-s001")
        status, review_result = self._json_request("POST", f"/api/reviews/{clip_id}", {})
        self.assertEqual(status, 200)
        self.assertEqual(review_result["review"]["review_revision"], 1)  # type: ignore[index]

        changed_path = write_alignment_jsonl(
            self.tmp / "alignment-changed.jsonl",
            alignment_rows(self.audio_a, self.audio_b, changed=True),
        )
        status, changed_result = self._api_import(alignment_path=changed_path)
        self.assertEqual(status, 200)
        self.assertEqual(changed_result["changed_reviewed_proposals"], 1)

        status, _, detail_html = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        detail_text = detail_html.decode("utf-8")
        self.assertIn("Предложение изменилось", detail_text)
        self.assertIn("4.600 s", detail_text)
        self.assertIn("5.000 s", detail_text)
        self.assertIn("Сохранённая проверка", detail_text)

        status, summary = self._json_request("GET", "/api/library/summary")
        self.assertEqual(status, 200)
        self.assertEqual(summary["counts"]["proposal_changed"], 1)  # type: ignore[index]

        status, error = self._json_request("POST", "/api/import", {"volume_id": "vol-1"})
        self.assertEqual(status, 400)
        self.assertIn("error", error)  # type: ignore[operator]

        status, _, missing_html = self._request("GET", "/targets/clip-does-not-exist")
        self.assertEqual(status, 404)
        self.assertIn("clip not found", missing_html.decode("utf-8"))

    def test_resolve_lists_matches_when_target_exists_in_two_volumes(self) -> None:
        self._api_import()
        text_two = write_text_jsonl(self.tmp / "text-two.jsonl", variant="v2")
        align_two = write_alignment_jsonl(
            self.tmp / "align-two.jsonl", alignment_rows(self.audio_a, self.audio_b)
        )
        status, result = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-2",
                "volume_number": 2,
                "recording_id": "rec-2",
                "fb2_jsonl": str(text_two),
                "alignment_jsonl": str(align_two),
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["clips_created"], 4)  # type: ignore[index]

        status, _, html = self._request(
            "GET",
            f"/resolve?{urlencode({'target_id': 'sec-0001-p0002-s001'})}",
        )
        self.assertEqual(status, 400)
        self.assertIn("volume_id and target_id", html.decode("utf-8"))

        status, resolved = self._json_request(
            "GET",
            "/api/resolve?volume_id=vol-1&target_id=sec-0001-p0002-s001",
        )
        self.assertEqual(status, 200)
        self.assertEqual(resolved["clip_id"], self.library.resolve_target(  # type: ignore[index]
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"])

        # Without a volume filter the web resolver cannot know which volume is meant;
        # use the library API to verify both volume-scoped clips stay distinct.
        vol1 = self.library.resolve_target(volume_id="vol-1", target_id="sec-0001-p0002-s001")
        vol2 = self.library.resolve_target(volume_id="vol-2", target_id="sec-0001-p0002-s001")
        self.assertNotEqual(vol1["clip_id"], vol2["clip_id"])

    def test_import_form_accepts_metadata_and_auto_loads_align_sidecar(self) -> None:
        status, _, form_html = self._request("GET", "/import")
        self.assertEqual(status, 200)
        form_text = form_html.decode("utf-8")
        self.assertIn('name="alignment_metadata"', form_text)
        self.assertIn('name="volume_id" type="text" required value="vol-1"', form_text)
        self.assertIn('name="volume_number" type="number" min="1" required value="1"', form_text)
        self.assertIn(
            'name="volume_title" type="text" value="Паргоронские байки. Том 1"',
            form_text,
        )

        auto_sidecar = self.alignment_path.with_name(
            self.alignment_path.name + ".metadata.json"
        )
        self._write_sidecar(
            auto_sidecar,
            self.alignment_path,
            revision="rev-auto",
        )
        status, result = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-auto",
                "volume_number": 1,
                "recording_id": "rec-auto",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(self.alignment_path),
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["found"], 3)  # type: ignore[index]
        status, summary = self._json_request("GET", "/api/library/summary")
        self.assertEqual(status, 200)
        auto_run = next(
            run
            for run in summary["alignment_runs"]  # type: ignore[index]
            if run["volume_id"] == "vol-auto"
        )
        auto_metadata = auto_run["alignment_metadata"]
        self.assertEqual(auto_metadata["format"], "align_sidecar")
        self.assertEqual(
            auto_metadata["asr_inputs"][0]["documents"][0]["model"]["resolved_revision"],
            "rev-auto",
        )
        status, _, library_html = self._request("GET", "/library")
        self.assertEqual(status, 200)
        self.assertIn("rev-auto", library_html.decode("utf-8"))

        explicit_dir = self.tmp / "explicit"
        explicit_dir.mkdir()
        explicit_alignment = explicit_dir / "alignment.jsonl"
        explicit_alignment.write_bytes(self.alignment_path.read_bytes())
        explicit_sidecar = self.tmp / "explicit-metadata.json"
        self._write_sidecar(
            explicit_sidecar,
            explicit_alignment,
            revision="rev-explicit",
        )
        status, result = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-explicit",
                "volume_number": 2,
                "recording_id": "rec-explicit",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(explicit_alignment),
                "alignment_metadata": str(explicit_sidecar),
            },
        )
        self.assertEqual(status, 200)
        status, summary = self._json_request("GET", "/api/library/summary")
        self.assertEqual(status, 200)
        explicit_run = next(
            run
            for run in summary["alignment_runs"]  # type: ignore[index]
            if run["volume_id"] == "vol-explicit"
        )
        self.assertEqual(
            explicit_run["alignment_metadata"]["asr_inputs"][0]["documents"][0]["model"][
                "resolved_revision"
            ],
            "rev-explicit",
        )

    def test_stale_align_sidecar_is_rejected(self) -> None:
        stale_sidecar = self.alignment_path.with_name(
            self.alignment_path.name + ".metadata.json"
        )
        self._write_sidecar(
            stale_sidecar,
            self.alignment_path,
            revision="rev-stale",
            output_sha256="0" * 64,
        )
        status, error = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-stale",
                "volume_number": 1,
                "recording_id": "rec-stale",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(self.alignment_path),
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("sha256 does not match", error["error"])  # type: ignore[index]

    def test_cast_directory_and_review_labels_flow_survive_restart(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        status, cast_result = self._json_request(
            "POST",
            "/api/cast/import",
            {"csv_path": str(self.cast_csv)},
        )
        self.assertEqual(status, 200)
        self.assertEqual(cast_result["rows"], 4)  # type: ignore[index]
        self.assertEqual(cast_result["actors_created"], 3)  # type: ignore[index]

        status, _, cast_html = self._request("GET", "/cast")
        self.assertEqual(status, 200)
        cast_text = cast_html.decode("utf-8")
        self.assertIn("Справочник каста", cast_text)
        self.assertIn("Анна Петрова", cast_text)
        self.assertIn("Лист1", cast_text)
        self.assertIn("староста деревни", cast_text)

        status, _, filtered_html = self._request(
            "GET", f"/cast?{urlencode({'q': 'матрос'})}"
        )
        self.assertEqual(status, 200)
        filtered_text = filtered_html.decode("utf-8")
        self.assertIn("матрос", filtered_text)
        self.assertNotIn("Виктор Сидоров", filtered_text)

        status, candidate_data = self._json_request(
            "GET",
            f"/api/cast/candidates?{urlencode({'role_key': 'староста деревни'})}",
        )
        self.assertEqual(status, 200)
        candidates = candidate_data["items"]  # type: ignore[index]
        self.assertEqual(candidate_data["total"], 2)  # type: ignore[index]
        self.assertEqual(
            [item["actor_name"] for item in candidates],
            ["Анна Петрова", "Борис Иванов"],
        )
        self.assertEqual(
            candidates[0]["provenance"], "Лист1 · строка 10 · п. 1"
        )

        status, role_options = self._json_request(
            "GET",
            "/api/roles/options?"
            + urlencode({"volume_id": "vol-1", "section_id": "sec-0001"}),
        )
        self.assertEqual(status, 200)
        self.assertTrue(
            any(
                item["value"] == "cast:староста деревни"
                for item in role_options["items"]  # type: ignore[index]
            )
        )

        queue_items = self.library.list_queue(scope="active", limit=None)["items"]
        first_id, second_id = [item["clip_id"] for item in queue_items[:2]]
        first_detail = self.library.get_clip(first_id)
        fields: list[tuple[str, str]] = [
            ("segment_count", str(len(first_detail["current_proposal"]["segments"])))
        ]
        for index, segment in enumerate(first_detail["current_proposal"]["segments"]):
            fields.extend(
                [
                    (f"segment_{index}_source_audio_id", segment["source_audio_id"]),
                    (f"segment_{index}_start_sec", str(segment["start_sec"])),
                    (f"segment_{index}_end_sec", str(segment["end_sec"])),
                ]
            )
        fields.extend(
            [
                ("start_trimmed", "0"),
                ("end_trimmed", "0"),
                ("role_id", "cast:староста деревни"),
                ("actor_id", candidates[0]["actor_id"]),
                ("cast_credit_id", candidates[0]["cast_credit_id"]),
                ("role_evidence", "Ремарка и контекст сцены"),
                ("scene_id", "scene-01"),
                ("quality_flags", ""),
                ("quality_flags", "music"),
                ("quality_flags_present", "1"),
                ("custom_quality_flags", "custom_flag"),
                ("notes", "Проверено через веб-интерфейс"),
                ("after", "stay"),
            ]
        )
        status, headers, _ = self._request(
            "POST",
            f"/targets/{first_id}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith(f"/targets/{first_id}"))
        saved_first = self.library.get_clip(first_id)["review"]
        role_id = saved_first["role_id"]
        self.assertTrue(role_id)
        self.assertNotIn("scope_kind", saved_first["role"])
        self.assertNotIn("scope_label", saved_first["role"])
        self.assertEqual(saved_first["actor"]["display_name"], "Анна Петрова")
        self.assertEqual(saved_first["scene_id"], "scene-01")
        self.assertEqual(saved_first["quality_flags"], ["music", "custom_flag"])
        self.assertEqual(
            saved_first["notes"], "Проверено через веб-интерфейс"
        )

        status, _, first_html = self._request("GET", f"/targets/{first_id}")
        self.assertEqual(status, 200)
        first_text = first_html.decode("utf-8")
        self.assertIn('id="review-workspace"', first_text)
        self.assertIn('id="labels-editor"', first_text)
        self.assertIn('<aside class="review-sidebar"', first_text)
        self.assertLess(
            first_text.index('id="boundary-editor"'),
            first_text.index('<aside class="review-sidebar"'),
        )
        self.assertIn('id="role-combobox"', first_text)
        self.assertIn('id="actor-combobox"', first_text)
        self.assertIn('role="combobox"', first_text)
        self.assertIn('id="role-search"', first_text)
        self.assertIn('id="actor-search"', first_text)
        self.assertIn('form="boundary-form"', first_text)
        self.assertNotIn('name="new_role_name"', first_text)
        self.assertNotIn('name="new_role_scope_kind"', first_text)
        self.assertNotIn("Новая роль", first_text)
        self.assertNotIn("Создать роль", first_text)
        self.assertIn("Анна Петрова", first_text)
        self.assertIn("Борис Иванов", first_text)
        self.assertIn("Лист1 · строка 10 · п. 1", first_text)
        self.assertIn("Лист1 · строка 20 · п. 1", first_text)
        self.assertIn("scene-01", first_text)
        self.assertIn("custom_flag", first_text)

        status, _, second_html = self._request("GET", f"/targets/{second_id}")
        self.assertEqual(status, 200)
        second_text = second_html.decode("utf-8")
        self.assertIn(f"role:{role_id}", second_text)
        self.assertIn('id="role-listbox"', second_text)
        self.assertIn('<option value="scene-01"></option>', second_text)

        second_detail = self.library.get_clip(second_id)
        second_fields: list[tuple[str, str]] = [
            ("segment_count", str(len(second_detail["current_proposal"]["segments"])))
        ]
        for index, segment in enumerate(second_detail["current_proposal"]["segments"]):
            second_fields.extend(
                [
                    (f"segment_{index}_source_audio_id", segment["source_audio_id"]),
                    (f"segment_{index}_start_sec", str(segment["start_sec"])),
                    (f"segment_{index}_end_sec", str(segment["end_sec"])),
                ]
            )
        second_fields.extend(
            [
                ("start_trimmed", "0"),
                ("end_trimmed", "0"),
                ("role_id", f"role:{role_id}"),
                ("actor_id", ""),
                ("cast_credit_id", ""),
                ("scene_id", "scene-01"),
                ("quality_flags", ""),
                ("quality_flags_present", "1"),
                ("after", "stay"),
            ]
        )
        status, _, _ = self._request(
            "POST",
            f"/targets/{second_id}/review",
            body=urlencode(second_fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)

        reopened_library = AnnotationLibrary(
            self.tmp / "workspace", self.tmp / "manifests"
        )
        reopened_app = AnnotationApplication(reopened_library)
        reopened_first = reopened_library.get_clip(first_id)["review"]
        reopened_second = reopened_library.get_clip(second_id)["review"]
        self.assertEqual(reopened_first["role_id"], role_id)
        self.assertEqual(reopened_first["actor"]["display_name"], "Анна Петрова")
        self.assertEqual(
            reopened_first["cast_credit"]["source_sheet"], "Лист1"
        )
        self.assertEqual(reopened_second["role_id"], role_id)
        self.assertEqual(reopened_second["actor_id"], "")
        self.assertEqual(reopened_second["scene_id"], "scene-01")

        response = reopened_app.handle_request("GET", f"/targets/{first_id}")
        self.assertEqual(response.status, 200)
        reopened_text = response.body.decode("utf-8")
        self.assertIn("Сохранённая проверка", reopened_text)
        self.assertIn("Анна Петрова", reopened_text)
        self.assertIn("scene-01", reopened_text)

        status, repeated_import = self._json_request(
            "POST",
            "/api/cast/import",
            {"csv_path": str(self.cast_csv)},
        )
        self.assertEqual(status, 200)
        self.assertTrue(repeated_import["reimported"])  # type: ignore[index]
        self.assertEqual(repeated_import["credits_created"], 0)  # type: ignore[index]
        self.assertEqual(
            reopened_library.get_clip(first_id)["review"]["actor_id"],
            candidates[0]["actor_id"],
        )

    def test_role_api_creates_global_role_and_deduplicates_sections(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        status, story_role = self._json_request(
            "POST",
            "/api/roles",
            {
                "name": "староста",
                "scope_kind": "story",
                "volume_id": "vol-1",
                "section_id": "sec-0001",
            },
        )
        self.assertEqual(status, 200)
        status, scene_role = self._json_request(
            "POST",
            "/api/roles",
            {
                "name": "староста",
                "scope_kind": "scene",
                "volume_id": "vol-1",
                "section_id": "sec-0001",
                "scene_id": "scene-01",
            },
        )
        self.assertEqual(status, 200)
        status, collection_role = self._json_request(
            "POST",
            "/api/roles",
            {"name": "староста", "scope_kind": "collection"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(story_role["created"])  # type: ignore[index]
        self.assertFalse(scene_role["created"])  # type: ignore[index]
        self.assertFalse(collection_role["created"])  # type: ignore[index]
        self.assertEqual(
            len(
                {
                    story_role["role_id"],  # type: ignore[index]
                    scene_role["role_id"],  # type: ignore[index]
                    collection_role["role_id"],  # type: ignore[index]
                }
            ),
            1,
        )
        for role in (story_role, scene_role, collection_role):
            self.assertNotIn("scope_kind", role)  # type: ignore[operator]
            self.assertNotIn("scope_label", role)  # type: ignore[operator]
            self.assertNotIn("section_id", role)  # type: ignore[operator]

        status, roles = self._json_request("GET", "/api/roles?q=староста")
        self.assertEqual(status, 200)
        self.assertEqual(roles["total"], 1)  # type: ignore[index]
        only_role = roles["items"][0]  # type: ignore[index]
        self.assertEqual(only_role["role_id"], story_role["role_id"])  # type: ignore[index]
        self.assertNotIn("scope_kind", only_role)
        self.assertNotIn("scope_label", only_role)

    def test_cast_role_suggestion_reuses_global_role_on_save(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        status, _ = self._json_request(
            "POST",
            "/api/cast/import",
            {"csv_path": str(self.cast_csv)},
        )
        self.assertEqual(status, 200)
        clip_id = self._resolve("sec-0001-p0002-s001")
        detail = self.library.get_clip(clip_id)
        fields: list[tuple[str, str]] = [
            ("segment_count", str(len(detail["current_proposal"]["segments"])))
        ]
        for index, segment in enumerate(detail["current_proposal"]["segments"]):
            fields.extend(
                [
                    (f"segment_{index}_source_audio_id", segment["source_audio_id"]),
                    (f"segment_{index}_start_sec", str(segment["start_sec"])),
                    (f"segment_{index}_end_sec", str(segment["end_sec"])),
                ]
            )
        fields.extend(
            [
                ("start_trimmed", "0"),
                ("end_trimmed", "0"),
                ("role_id", "cast:матрос"),
                ("actor_id", ""),
                ("cast_credit_id", ""),
                ("after", "stay"),
            ]
        )
        status, _, _ = self._request(
            "POST",
            f"/targets/{clip_id}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        review = self.library.get_clip(clip_id)["review"]
        self.assertEqual(review["role"]["display_name"], "матрос")
        self.assertNotIn("scope_kind", review["role"])
        self.assertNotIn("scope_label", review["role"])
        self.assertEqual(review["actor_id"], "")
        self.assertEqual(
            [item["role_id"] for item in self.library.list_roles(query="матрос")],
            [review["role_id"]],
        )

    def test_sidebar_comboboxes_are_separate_and_have_no_manual_role_creation(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        clip_id = self._resolve("sec-0001-p0001")
        status, _, response = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        text = response.decode("utf-8")
        self.assertIn('<div class="review-workspace" id="review-workspace">', text)
        self.assertIn('<div class="review-main">', text)
        self.assertIn('<aside class="review-sidebar"', text)
        self.assertLess(
            text.index('id="boundary-editor"'),
            text.index('<aside class="review-sidebar"'),
        )
        self.assertIn('id="role-combobox"', text)
        self.assertIn('id="actor-combobox"', text)
        self.assertIn('role="combobox"', text)
        self.assertNotIn('id="role-select"', text)
        self.assertNotIn('id="actor-select"', text)
        self.assertNotIn('class="picker-search"', text)
        self.assertIn('aria-controls="role-listbox"', text)
        self.assertIn('aria-controls="actor-listbox"', text)
        self.assertIn('id="role-value" name="role_id" form="boundary-form"', text)
        self.assertIn('id="actor-value" name="actor_id" form="boundary-form"', text)
        self.assertIn('name="cast_credit_id" value="" form="boundary-form"', text)
        self.assertIn("Ничего не найдено", text)
        self.assertIn('id="label-details"', text)
        self.assertNotIn('id="label-details" open', text)
        self.assertNotIn('name="new_role_name"', text)
        self.assertNotIn('name="new_role_scope_kind"', text)
        self.assertNotIn("Новая роль", text)
        self.assertNotIn("Создать роль", text)

        status, _ = self._json_request(
            "POST",
            "/api/cast/import",
            {"csv_path": str(self.cast_csv)},
        )
        self.assertEqual(status, 200)
        status, pinned = self._json_request(
            "POST",
            "/api/role-pins",
            {"role_key": "матрос", "pinned": True},
        )
        self.assertEqual(status, 200)
        self.assertIn("матрос", pinned["pinned_roles"])  # type: ignore[index]
        status, pins = self._json_request("GET", "/api/role-pins")
        self.assertEqual(status, 200)
        self.assertIn("матрос", pins["pinned_roles"])  # type: ignore[index]
        status, role_options = self._json_request(
            "GET",
            "/api/roles/options?"
            + urlencode({"volume_id": "vol-1", "section_id": "sec-0001"}),
        )
        self.assertEqual(status, 200)
        self.assertEqual(role_options["items"][0]["value"], "cast:матрос")  # type: ignore[index]
        self.assertTrue(role_options["items"][0]["pinned"])  # type: ignore[index]

        status, _, updated = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        updated_text = updated.decode("utf-8")
        self.assertIn("initialPinnedRoleKeys", updated_text)
        self.assertIn("combobox-pin", updated_text)
        self.assertIn("actorRoleKeys", updated_text)
        self.assertIn("roleActorIds", updated_text)
        self.assertIn("visibleRoleItems", updated_text)
        self.assertIn("visibleActorItems", updated_text)

    def test_advanced_queue_panel_counts_reset_and_validation(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)

        status, _, raw_html = self._request("GET", "/queue")
        self.assertEqual(status, 200)
        fresh = raw_html.decode("utf-8")
        self.assertIn(
            '<details class="advanced-filters" id="advanced-filters">',
            fresh,
        )
        self.assertNotIn('id="advanced-filters" open', fresh)
        self.assertIn('id="active-advanced-filter-count">Активно: 0</span>', fresh)
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>3</strong></p>', fresh
        )
        self.assertLess(
            fresh.index('id="target_kind"'),
            fresh.index('id="advanced-filters"'),
        )
        for control in (
            'name="duration_min"',
            'name="duration_max"',
            'name="actor_id"',
            'name="role_id"',
            'name="story_id"',
            'name="recording_id"',
            'name="source_audio_id"',
            'name="review_state"',
            'name="label_completeness"',
            'name="quality_flag"',
            'name="start_trimmed"',
            'name="end_trimmed"',
            'name="cross_file"',
            "Дополнительные фильтры",
            "Применить",
            "Сбросить",
        ):
            self.assertIn(control, fresh)

        active_filters = {
            "scope": "reviewed",
            "target_kind": "direct_speech",
            "duration_min": "1.6",
            "duration_max": "1.6",
        }
        status, _, open_html = self._request(
            "GET", "/queue?" + urlencode({**active_filters, "advanced": "1"})
        )
        self.assertEqual(status, 200)
        open_text = open_html.decode("utf-8")
        self.assertIn(
            '<details class="advanced-filters" id="advanced-filters" open>',
            open_text,
        )
        self.assertIn('id="active-advanced-filter-count">Активно: 1</span>', open_text)
        reset_match = re.search(
            r'<a class="button secondary" href="(/queue\?[^"]+)">Сбросить</a>',
            open_text,
        )
        self.assertIsNotNone(reset_match)
        reset_query = parse_qs(
            urlparse(html.unescape(reset_match.group(1))).query
        )
        self.assertEqual(reset_query.get("scope"), ["reviewed"])
        self.assertEqual(reset_query.get("target_kind"), ["direct_speech"])
        self.assertNotIn("duration_min", reset_query)
        self.assertNotIn("duration_max", reset_query)
        self.assertNotIn("volume_id", reset_query)

        status, _, collapsed_html = self._request(
            "GET", "/queue?" + urlencode(active_filters)
        )
        self.assertEqual(status, 200)
        collapsed_text = collapsed_html.decode("utf-8")
        self.assertNotIn('id="advanced-filters" open', collapsed_text)
        self.assertIn(
            'id="active-advanced-filter-count">Активно: 1</span>',
            collapsed_text,
        )

        status, _, filtered_html = self._request(
            "GET",
            "/queue?"
            + urlencode(
                {
                    "target_kind": "direct_speech",
                    "duration_min": "1.6",
                    "duration_max": "1.6",
                }
            ),
        )
        self.assertEqual(status, 200)
        filtered_text = filtered_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>1</strong></p>',
            filtered_text,
        )
        self.assertIn("sec-0001-p0002-s002", filtered_text)
        self.assertNotIn("sec-0001-p0002-s001", filtered_text)

        status, _, missing_labels_html = self._request(
            "GET", "/queue?label_completeness=both_missing"
        )
        self.assertEqual(status, 200)
        missing_labels_text = missing_labels_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>3</strong></p>',
            missing_labels_text,
        )
        self.assertIn("sec-0001-p0001", missing_labels_text)
        status, _, unreviewed_html = self._request(
            "GET", "/queue?review_state=unreviewed"
        )
        self.assertEqual(status, 200)
        unreviewed_text = unreviewed_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>3</strong></p>',
            unreviewed_text,
        )
        self.assertIn(
            'id="active-advanced-filter-count">Активно: 1</span>',
            unreviewed_text,
        )
        status, _, reviewed_html = self._request(
            "GET", "/queue?review_state=reviewed"
        )
        self.assertEqual(status, 200)
        reviewed_text = reviewed_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>0</strong></p>',
            reviewed_text,
        )
        self.assertIn("Ничего не найдено по выбранным фильтрам", reviewed_text)

        status, _, invalid_number_html = self._request(
            "GET", "/queue?duration_min=not-a-number"
        )
        self.assertEqual(status, 200)
        self.assertIn(
            "введите конечное неотрицательное число секунд",
            invalid_number_html.decode("utf-8"),
        )
        status, _, invalid_nan_html = self._request(
            "GET", "/queue?duration_min=nan"
        )
        self.assertEqual(status, 200)
        self.assertIn(
            "значение должно быть конечным неотрицательным числом",
            invalid_nan_html.decode("utf-8"),
        )
        status, _, invalid_order_html = self._request(
            "GET", "/queue?duration_min=5&duration_max=2"
        )
        self.assertEqual(status, 200)
        invalid_order_text = invalid_order_html.decode("utf-8")
        self.assertIn(
            "Минимальная длительность не может быть больше максимальной.",
            invalid_order_text,
        )
        self.assertIn(
            '<details class="advanced-filters" id="advanced-filters" open>',
            invalid_order_text,
        )

        status, api_error = self._json_request(
            "GET", "/api/queue?duration_min=-1"
        )
        self.assertEqual(status, 400)
        self.assertIn("неотрицательным", api_error["error"])  # type: ignore[index]

        status, _, empty_html = self._request("GET", "/queue?duration_min=999")
        self.assertEqual(status, 200)
        empty_text = empty_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>0</strong></p>',
            empty_text,
        )
        self.assertIn("Ничего не найдено по выбранным фильтрам", empty_text)

    def test_advanced_queue_combines_filters_across_pages_and_directories(self) -> None:
        alignment_path = self._alignment_with_paragraph_p0003_found(
            self.tmp / "alignment-four.jsonl"
        )
        status, _ = self._api_import(alignment_path=alignment_path)
        self.assertEqual(status, 200)
        status, _ = self._json_request(
            "POST", "/api/cast/import", {"csv_path": str(self.cast_csv)}
        )
        self.assertEqual(status, 200)
        status, story_role = self._json_request(
            "POST",
            "/api/roles",
            {
                "name": "староста",
                "scope_kind": "story",
                "volume_id": "vol-1",
                "section_id": "sec-0001",
            },
        )
        self.assertEqual(status, 200)
        status, scene_role = self._json_request(
            "POST",
            "/api/roles",
            {
                "name": "матрос",
            },
        )
        self.assertEqual(status, 200)
        self.assertNotEqual(story_role["role_id"], scene_role["role_id"])  # type: ignore[index]

        active = self.library.list_queue(scope="active", limit=None)["items"]
        by_target = {item["target_id"]: item for item in active}
        paragraph = by_target["sec-0001-p0001"]
        cross = by_target["sec-0001-p0002-s001"]
        second = by_target["sec-0001-p0002-s002"]
        fourth = by_target["sec-0001-p0003"]
        anna = self.library.list_actors(query="Анна", limit=1)[0]

        def api_queue_total(**params: object) -> int:
            query = {"scope": "active", "limit": "50"}
            query.update({key: str(value) for key, value in params.items()})
            status, data = self._json_request("GET", "/api/queue?" + urlencode(query))
            self.assertEqual(status, 200)
            return int(data["total"])  # type: ignore[index]

        self.assertEqual(api_queue_total(label_completeness="both_present"), 0)
        self.assertEqual(api_queue_total(label_completeness="missing_actor"), 4)
        self.assertEqual(api_queue_total(label_completeness="both_missing"), 4)
        self.assertEqual(api_queue_total(review_state="unreviewed"), 4)
        self.assertEqual(api_queue_total(review_state="reviewed"), 0)

        self.library.save_review(
            paragraph["clip_id"],
            actor_id=anna["actor_id"],
            role_id=story_role["role_id"],  # type: ignore[index]
            quality_flags=["music"],
            start_trimmed=True,
            end_trimmed=False,
        )
        self.assertEqual(api_queue_total(review_state="reviewed"), 1)
        self.assertEqual(api_queue_total(review_state="unreviewed"), 3)
        self.assertEqual(api_queue_total(label_completeness="both_missing"), 3)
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
            role_id=scene_role["role_id"],  # type: ignore[index]
            start_trimmed=False,
            end_trimmed=False,
        )
        self.library.save_review(
            fourth["clip_id"],
            actor_id="",
            role_id="",
            start_trimmed=False,
            end_trimmed=False,
        )

        def queue_targets(**params: object) -> list[str]:
            query = {"scope": "active", "limit": "50"}
            query.update({key: str(value) for key, value in params.items()})
            status, data = self._json_request("GET", "/api/queue?" + urlencode(query))
            self.assertEqual(status, 200)
            return [item["target_id"] for item in data["items"]]  # type: ignore[index]

        self.assertEqual(
            queue_targets(actor_id=anna["actor_id"]),
            ["sec-0001-p0001", "sec-0001-p0002-s001"],
        )
        self.assertEqual(
            queue_targets(role_id=story_role["role_id"]),  # type: ignore[index]
            ["sec-0001-p0001"],
        )
        self.assertEqual(
            queue_targets(role_id=scene_role["role_id"]),  # type: ignore[index]
            ["sec-0001-p0002-s002"],
        )
        self.assertEqual(
            queue_targets(label_completeness="both_present"),
            ["sec-0001-p0001"],
        )
        self.assertEqual(
            queue_targets(label_completeness="missing_actor"),
            ["sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(
            queue_targets(label_completeness="missing_role"),
            ["sec-0001-p0002-s001", "sec-0001-p0003"],
        )
        self.assertEqual(
            queue_targets(label_completeness="both_missing"),
            ["sec-0001-p0003"],
        )
        self.assertEqual(
            queue_targets(review_state="reviewed"),
            [
                "sec-0001-p0001",
                "sec-0001-p0002-s001",
                "sec-0001-p0002-s002",
                "sec-0001-p0003",
            ],
        )
        self.assertEqual(queue_targets(review_state="unreviewed"), [])
        self.assertEqual(
            queue_targets(quality_flag="music"),
            ["sec-0001-p0001", "sec-0001-p0002-s001"],
        )
        self.assertEqual(queue_targets(start_trimmed=1), ["sec-0001-p0001"])
        self.assertEqual(
            queue_targets(start_trimmed=0),
            ["sec-0001-p0002-s001", "sec-0001-p0002-s002", "sec-0001-p0003"],
        )
        self.assertEqual(queue_targets(end_trimmed=1), ["sec-0001-p0002-s001"])
        self.assertEqual(queue_targets(cross_file=1), ["sec-0001-p0002-s001"])
        self.assertEqual(
            queue_targets(actor_id=anna["actor_id"], end_trimmed=0),
            ["sec-0001-p0001"],
        )

        page_path = "/queue?" + urlencode(
            {"duration_min": "1.5", "duration_max": "1.6", "limit": "1"}
        )
        status, _, page_one_html = self._request("GET", page_path)
        self.assertEqual(status, 200)
        page_one = page_one_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>2</strong></p>',
            page_one,
        )
        self.assertIn("sec-0001-p0001", page_one)
        self.assertNotIn("sec-0001-p0002-s002", page_one)
        next_link = re.search(
            r'<a class="button secondary" href="(/queue\?[^"]+)">Вперёд →</a>',
            page_one,
        )
        self.assertIsNotNone(next_link)
        next_url = html.unescape(next_link.group(1))
        next_query = parse_qs(urlparse(next_url).query)
        self.assertEqual(next_query.get("duration_min"), ["1.5"])
        self.assertEqual(next_query.get("duration_max"), ["1.6"])
        self.assertEqual(next_query.get("offset"), ["1"])
        self.assertEqual(next_query.get("limit"), ["1"])

        status, _, page_two_html = self._request("GET", next_url)
        self.assertEqual(status, 200)
        page_two = page_two_html.decode("utf-8")
        self.assertIn("sec-0001-p0002-s002", page_two)
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>2</strong></p>',
            page_two,
        )

        status, _, directory_html = self._request(
            "GET",
            "/queue?" + urlencode({"role_id": story_role["role_id"]}),  # type: ignore[index]
        )
        self.assertEqual(status, 200)
        directory_text = directory_html.decode("utf-8")
        self.assertIn(story_role["role_id"], directory_text)  # type: ignore[index]
        self.assertIn(scene_role["role_id"], directory_text)  # type: ignore[index]
        self.assertIn("Сохранённая роль", directory_text)
        self.assertIn("Анна Петрова", directory_text)
        self.assertIn("part-a.mp3", directory_text)
        self.assertIn("part-b.mp3", directory_text)
        scope_link = re.search(
            r'<a class="button secondary active" href="(/queue\?[^"]+)">Активная</a>',
            directory_text,
        )
        self.assertIsNotNone(scope_link)
        self.assertEqual(
            parse_qs(urlparse(html.unescape(scope_link.group(1))).query).get(
                "role_id"
            ),
            [story_role["role_id"]],  # type: ignore[index]
        )

    def test_target_navigation_and_save_next_preserve_advanced_filters(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        active = self.library.list_queue(scope="active", limit=None)["items"]
        by_target = {item["target_id"]: item for item in active}
        paragraph = by_target["sec-0001-p0001"]
        cross = by_target["sec-0001-p0002-s001"]
        second = by_target["sec-0001-p0002-s002"]
        filters = {"duration_min": "1.5", "duration_max": "1.6"}

        queue_path = "/queue?" + urlencode({**filters, "limit": "1"})
        status, _, page_one_html = self._request("GET", queue_path)
        self.assertEqual(status, 200)
        page_one = page_one_html.decode("utf-8")
        self.assertIn(
            'id="queue-match-count">Совпадений: <strong>2</strong></p>',
            page_one,
        )
        target_link = re.search(
            rf'<a class="mono" href="(/targets/{paragraph["clip_id"]}[^"]*)"',
            page_one,
        )
        self.assertIsNotNone(target_link)
        target_url = html.unescape(target_link.group(1))
        target_query = parse_qs(urlparse(target_url).query)
        self.assertEqual(target_query.get("duration_min"), ["1.5"])
        self.assertEqual(target_query.get("duration_max"), ["1.6"])

        status, _, target_html = self._request("GET", target_url)
        self.assertEqual(status, 200)
        target_text = target_html.decode("utf-8")
        self.assertIn("Позиция 1 из 2", target_text)
        self.assertIn('name="filter_duration_min" value="1.5"', target_text)
        self.assertIn('name="filter_duration_max" value="1.6"', target_text)
        next_target_link = re.search(
            rf'<a class="button secondary" href="(/targets/{second["clip_id"]}[^"]*)">Следующая →</a>',
            target_text,
        )
        self.assertIsNotNone(next_target_link)
        next_target_query = parse_qs(
            urlparse(html.unescape(next_target_link.group(1))).query
        )
        self.assertEqual(next_target_query.get("duration_min"), ["1.5"])
        self.assertEqual(next_target_query.get("duration_max"), ["1.6"])

        fields = self._review_form_fields(
            paragraph["clip_id"],
            after="next",
            filter_params=filters,
            segment_0_start_sec="0.0",
            segment_0_end_sec="3.0",
        )
        status, headers, _ = self._request(
            "POST",
            f"/targets/{paragraph['clip_id']}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        location = headers["Location"]
        parsed_location = urlparse(location)
        self.assertEqual(
            parsed_location.path,
            f"/targets/{second['clip_id']}",
        )
        location_query = parse_qs(parsed_location.query)
        self.assertEqual(location_query.get("duration_min"), ["1.5"])
        self.assertEqual(location_query.get("duration_max"), ["1.6"])
        self.assertNotEqual(parsed_location.path, f"/targets/{cross['clip_id']}")

        second_fields = self._review_form_fields(
            second["clip_id"],
            after="next",
            filter_params=filters,
        )
        status, headers, _ = self._request(
            "POST",
            f"/targets/{second['clip_id']}/review",
            body=urlencode(second_fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        queue_location = urlparse(headers["Location"])
        self.assertEqual(queue_location.path, "/queue")
        queue_query = parse_qs(queue_location.query)
        self.assertEqual(queue_query.get("duration_min"), ["1.5"])
        self.assertEqual(queue_query.get("duration_max"), ["1.6"])
        self.assertEqual(queue_query.get("scope"), ["active"])
        self.assertIn(
            "Дальше нет непроверенных целей по выбранным фильтрам",
            queue_query.get("notice", [""])[0],
        )

        status, headers, _ = self._request(
            "GET", "/review?" + urlencode(filters)
        )
        self.assertEqual(status, 303)
        review_location = urlparse(headers["Location"])
        self.assertEqual(review_location.path, f"/targets/{second['clip_id']}")
        review_query = parse_qs(review_location.query)
        self.assertEqual(review_query.get("duration_min"), ["1.5"])
        self.assertEqual(review_query.get("duration_max"), ["1.6"])
        self.assertIn("Все активные цели проверены", review_query["notice"][0])

    def test_target_actor_first_cast_verification_and_paragraph_label_carryover(self) -> None:
        alignment_path = self._alignment_with_paragraph_p0003_found(
            self.tmp / "alignment-four.jsonl"
        )
        status, _ = self._api_import(alignment_path=alignment_path)
        self.assertEqual(status, 200)
        status, _ = self._json_request(
            "POST", "/api/cast/import", {"csv_path": str(self.cast_csv)}
        )
        self.assertEqual(status, 200)
        actor = self.library.list_actors(query="Анна", limit=1)[0]
        role = self.library.create_role(
            "матрос",
            scope_kind="story",
            volume_id="vol-1",
            section_id="sec-0001",
        )
        credit = self.library.cast_candidates(role_id=role["role_id"], limit=None)[0]
        first_id = self._resolve("sec-0001-p0001")
        self.library.save_review(
            first_id,
            actor_id=actor["actor_id"],
            role_id=role["role_id"],
            cast_credit_id=credit["cast_credit_id"],
        )

        fourth_id = self._resolve("sec-0001-p0003")
        status, _, fourth_html = self._request("GET", f"/targets/{fourth_id}")
        self.assertEqual(status, 200)
        fourth_text = fourth_html.decode("utf-8")
        self.assertIn(
            f'id="actor-value" name="actor_id" form="boundary-form" value="{actor["actor_id"]}"',
            fourth_text,
        )
        self.assertIn(
            f'id="role-value" name="role_id" form="boundary-form" value="role:{role["role_id"]}"',
            fourth_text,
        )
        self.assertIn(
            f'value="{credit["cast_credit_id"]}" form="boundary-form"',
            fourth_text,
        )
        self.assertIn("перенесены из предыдущего абзаца", fourth_text)
        self.assertIn("preferredActorId", fourth_text)
        self.assertIn("function uniqueActorCandidate", fourth_text)
        self.assertIn("byActor.size === 1", fourth_text)
        self.assertIn("let autoCandidate", fourth_text)
        self.assertIn(
            "renderCandidateList(items, undefined, preferredActorId)",
            fourth_text,
        )
        self.assertIn(": uniqueActorCandidate(candidateItems)", fourth_text)
        self.assertIn("Актёр подтверждён по касту", fourth_text)

        fields = self._review_form_fields(
            fourth_id,
            after="stay",
            actor_id=actor["actor_id"],
            role_id=f"role:{role['role_id']}",
            cast_credit_id=credit["cast_credit_id"],
        )
        status, _, _ = self._request(
            "POST",
            f"/targets/{fourth_id}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        saved = self.library.get_clip(fourth_id)["review"]
        self.assertEqual(saved["actor_id"], actor["actor_id"])
        self.assertEqual(saved["role_id"], role["role_id"])
        self.assertEqual(saved["cast_credit_id"], credit["cast_credit_id"])

        direct_id = self._resolve("sec-0001-p0002-s001")
        status, _, direct_html = self._request("GET", f"/targets/{direct_id}")
        self.assertEqual(status, 200)
        direct_text = direct_html.decode("utf-8")
        self.assertNotIn("перенесены из предыдущего абзаца", direct_text)
        self.assertIn(
            'id="actor-value" name="actor_id" form="boundary-form" value=""',
            direct_text,
        )

    def test_availability_column_hidden_for_available_sources(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        available_clip = self._resolve("sec-0001-p0002-s001")
        status, _, available_html = self._request(
            "GET", f"/targets/{available_clip}"
        )
        self.assertEqual(status, 200)
        self.assertNotIn("Доступность", available_html.decode("utf-8"))

        missing_alignment = write_alignment_jsonl(
            self.tmp / "alignment-missing.jsonl",
            alignment_rows(
                self.tmp / "missing-a.mp3",
                self.tmp / "missing-b.mp3",
            ),
        )
        status, _ = self._json_request(
            "POST",
            "/api/import",
            {
                "volume_id": "vol-missing",
                "volume_number": 2,
                "volume_title": "Том 2",
                "recording_id": "rec-missing",
                "recording_title": "Запись без аудио",
                "fb2_jsonl": str(self.text_path),
                "alignment_jsonl": str(missing_alignment),
            },
        )
        self.assertEqual(status, 200)
        status, resolved = self._json_request(
            "GET",
            "/api/resolve?"
            + urlencode(
                {"volume_id": "vol-missing", "target_id": "sec-0001-p0002-s001"}
            ),
        )
        self.assertEqual(status, 200)
        missing_clip = resolved["clip_id"]  # type: ignore[index]
        status, _, missing_html = self._request(
            "GET", f"/targets/{missing_clip}"
        )
        self.assertEqual(status, 200)
        missing_text = missing_html.decode("utf-8")
        self.assertIn("<th>Доступность</th>", missing_text)
        self.assertIn("missing", missing_text)

    def test_manual_link_flow_for_not_found_target(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        self.library.import_cast_credits(self.cast_csv)
        role = self.library.create_role("староста деревни")
        credit = next(
            item
            for item in self.library.cast_candidates(
                role_id=role["role_id"], limit=None
            )
            if item["actor_name"] == "Анна Петрова"
        )
        clip_id = self._resolve("sec-0001-p0003")

        status, _, queue_html = self._request(
            "GET", "/queue?scope=needs_manual"
        )
        self.assertEqual(status, 200)
        queue_text = queue_html.decode("utf-8")
        self.assertIn("sec-0001-p0003", queue_text)
        self.assertIn("needs manual link", queue_text)
        self.assertNotIn("sec-0001-p0001", queue_text)

        status, _, target_html = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        target_text = target_html.decode("utf-8")
        self.assertIn("Ручная привязка и предпрослушивание", target_text)
        self.assertIn("Начало здесь", target_text)
        self.assertIn("Конец здесь", target_text)
        self.assertIn('id="locator-part"', target_text)
        self.assertIn('id="add-segment"', target_text)
        self.assertIn('name="segments_source" value="manual"', target_text)
        self.assertIn("Сохранить ручную привязку", target_text)
        self.assertIn("part-a.mp3", target_text)
        self.assertIn("part-b.mp3", target_text)

        status, before = self._json_request("GET", f"/api/targets/{clip_id}")
        self.assertEqual(status, 200)
        self.assertFalse(before["queue"]["eligible"])  # type: ignore[index]
        self.assertTrue(before["queue"]["needs_manual_link"])  # type: ignore[index]
        self.assertIsNotNone(before["manual_locator"]["suggested_window"])  # type: ignore[index]
        parts = before["manual_locator"]["parts"]  # type: ignore[index]
        self.assertEqual(len(parts), 2)

        fields = [
            ("segment_count", "2"),
            ("segment_0_source_audio_id", parts[0]["source_audio_id"]),
            ("segment_0_start_sec", "0.200"),
            ("segment_0_end_sec", "1.000"),
            ("segment_1_source_audio_id", parts[1]["source_audio_id"]),
            ("segment_1_start_sec", "0.100"),
            ("segment_1_end_sec", "0.600"),
            ("segments_source", "manual"),
            ("manual_next", "needs_manual"),
            ("start_trimmed", "0"),
            ("end_trimmed", "0"),
            ("role_id", f"role:{role['role_id']}"),
            ("actor_id", credit["actor_id"]),
            ("cast_credit_id", credit["cast_credit_id"]),
            ("role_evidence", "Подтверждено по ремарке"),
            ("scene_id", "scene-01"),
            ("quality_flags", "music"),
            ("notes", "Ручная привязка после not_found"),
            ("after", "stay"),
        ]
        status, headers, _ = self._request(
            "POST",
            f"/targets/{clip_id}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        self.assertTrue(headers["Location"].startswith(f"/targets/{quote(clip_id)}"))

        status, _, reviewed_html = self._request("GET", f"/targets/{clip_id}")
        self.assertEqual(status, 200)
        reviewed_text = reviewed_html.decode("utf-8")
        self.assertIn("manual link", reviewed_text)
        self.assertIn(
            'segments_source=<span class="mono">manual</span>',
            reviewed_text,
        )
        self.assertIn("0.200 s – 1.000 s", reviewed_text)
        self.assertIn("0.100 s – 0.600 s", reviewed_text)
        self.assertIn("Анна Петрова", reviewed_text)
        self.assertIn("староста деревни", reviewed_text)

        status, after = self._json_request("GET", f"/api/targets/{clip_id}")
        self.assertEqual(status, 200)
        self.assertEqual(after["current_proposal"]["status"], "not_found")  # type: ignore[index]
        self.assertEqual(after["review"]["segments_source"], "manual")  # type: ignore[index]
        self.assertEqual(len(after["review"]["segments"]), 2)  # type: ignore[index]
        self.assertEqual(after["review"]["actor_id"], credit["actor_id"])  # type: ignore[index]
        self.assertTrue(after["queue"]["eligible"])  # type: ignore[index]
        self.assertTrue(after["queue"]["manual_linked"])  # type: ignore[index]

        status, manifest_rows = self._json_request(
            "GET", "/api/library/summary"
        )
        self.assertEqual(status, 200)
        self.assertEqual(manifest_rows["counts"]["manual_linked"], 1)  # type: ignore[index]
        self.assertEqual(manifest_rows["counts"]["needs_manual"], 0)  # type: ignore[index]
        self.assertEqual(manifest_rows["counts"]["queue_items"], 4)  # type: ignore[index]
        self.assertEqual(manifest_rows["counts"]["not_found"], 1)  # type: ignore[index]

        status, _, active_html = self._request("GET", "/queue?scope=active")
        self.assertEqual(status, 200)
        self.assertIn("sec-0001-p0003", active_html.decode("utf-8"))
        self.assertIn("manual link", active_html.decode("utf-8"))
        status, _, manual_html = self._request("GET", "/queue?scope=manual")
        self.assertEqual(status, 200)
        self.assertIn("sec-0001-p0003", manual_html.decode("utf-8"))
        status, _, needs_html = self._request(
            "GET", "/queue?scope=needs_manual"
        )
        self.assertEqual(status, 200)
        self.assertNotIn("sec-0001-p0003", needs_html.decode("utf-8"))
        status, _, filtered_html = self._request(
            "GET", "/queue?segments_source=manual"
        )
        self.assertEqual(status, 200)
        filtered_text = filtered_html.decode("utf-8")
        self.assertIn("sec-0001-p0003", filtered_text)
        self.assertNotIn("sec-0001-p0001", filtered_text)

        status, plan = self._json_request(
            "POST", f"/api/targets/{clip_id}/playback-plan", {}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            [item["role"] for item in plan["segments"]],  # type: ignore[index]
            ["clip", "clip"],
        )

    def test_manual_link_validation_and_relink_controls(self) -> None:
        status, _ = self._api_import()
        self.assertEqual(status, 200)
        not_found_clip = self._resolve("sec-0001-p0003")
        status, detail = self._json_request(
            "GET", f"/api/targets/{not_found_clip}"
        )
        self.assertEqual(status, 200)
        source_id = detail["manual_locator"]["parts"][0]["source_audio_id"]  # type: ignore[index]
        invalid_fields = [
            ("segment_count", "1"),
            ("segment_0_source_audio_id", source_id),
            ("segment_0_start_sec", ""),
            ("segment_0_end_sec", ""),
            ("segments_source", "manual"),
            ("after", "stay"),
        ]
        status, _, invalid_html = self._request(
            "POST",
            f"/targets/{not_found_clip}/review",
            body=urlencode(invalid_fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 400)
        invalid_text = invalid_html.decode("utf-8")
        self.assertIn("Ручная привязка и предпрослушивание", invalid_text)
        self.assertIn("Начало здесь", invalid_text)
        self.assertIsNone(self.library.get_clip(not_found_clip)["review"])

        found_clip = self._resolve("sec-0001-p0001")
        status, _, found_html = self._request("GET", f"/targets/{found_clip}")
        self.assertEqual(status, 200)
        self.assertIn("Перепривязать вручную", found_html.decode("utf-8"))
        status, _, manual_html = self._request(
            "GET", f"/targets/{found_clip}?manual=1"
        )
        self.assertEqual(status, 200)
        manual_text = manual_html.decode("utf-8")
        self.assertIn("Ручная привязка и предпрослушивание", manual_text)
        self.assertIn("Обычный редактор", manual_text)

    def test_manual_save_and_next_advances_to_next_unfound(self) -> None:
        rows = alignment_rows(self.audio_a, self.audio_b)
        for row in rows:
            if row["target_id"] in {"sec-0001-p0001", "sec-0001-p0003"}:
                row["status"] = "not_found"
                row["reason"] = "no_reliable_match"
                row["segments"] = []
                row["start_trimmed"] = False
                row["end_trimmed"] = False
        alignment_path = write_alignment_jsonl(
            self.tmp / "alignment-two-unfound.jsonl", rows
        )
        status, _ = self._api_import(alignment_path=alignment_path)
        self.assertEqual(status, 200)
        first_id = self._resolve("sec-0001-p0001")
        second_id = self._resolve("sec-0001-p0003")
        status, detail = self._json_request("GET", f"/api/targets/{first_id}")
        self.assertEqual(status, 200)
        source_id = detail["manual_locator"]["parts"][0]["source_audio_id"]  # type: ignore[index]
        fields = [
            ("segment_count", "1"),
            ("segment_0_source_audio_id", source_id),
            ("segment_0_start_sec", "0.100"),
            ("segment_0_end_sec", "0.800"),
            ("segments_source", "manual"),
            ("manual_next", "needs_manual"),
            ("start_trimmed", "0"),
            ("end_trimmed", "0"),
            ("after", "next"),
        ]
        status, headers, _ = self._request(
            "POST",
            f"/targets/{first_id}/review",
            body=urlencode(fields).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(status, 303)
        location = urlparse(headers["Location"])
        self.assertEqual(location.path, f"/targets/{second_id}")
        self.assertEqual(parse_qs(location.query).get("manual"), ["1"])
        self.assertTrue(
            self.library.get_clip(first_id)["queue"]["manual_linked"]
        )
        self.assertTrue(
            self.library.get_clip(second_id)["queue"]["needs_manual_link"]
        )


if __name__ == "__main__":
    unittest.main()
