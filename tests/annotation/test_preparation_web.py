from __future__ import annotations

import html
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from actor_voice_id.annotation import AnnotationLibrary, PreparationPipeline
from actor_voice_id.annotation.web import AnnotationApplication
from actor_voice_id.artifacts import sha256_file, write_jsonl

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import write_tiny_mp3
except ImportError:  # pragma: no cover
    from fixtures import write_tiny_mp3


FB2_XML = """<?xml version="1.0" encoding="utf-8"?>
<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
  <body>
    <title><p>Браузерный том</p></title>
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


def encode_multipart(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
    *,
    boundary: str = "----annotation-test-boundary-7d4b2c",
) -> tuple[bytes, str]:
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )
    for field_name, filename, content, content_type in files:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                (
                    f'Content-Disposition: form-data; name="{field_name}"; '
                    f'filename="{filename}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
                content,
                b"\r\n",
            ]
        )
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class PreparationWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.workspace = self.tmp / "workspace"
        self.manifests = self.tmp / "manifests"
        self.library = AnnotationLibrary(self.workspace, self.manifests)
        self.fail_first_alignment = False
        self.changed_alignment = False

        def fake_transcribe(source_path, start, end, **kwargs):
            callback = kwargs.get("progress_callback")
            if callback:
                callback({"phase": "cache_ready", "windows_total": 1, "windows_completed": 0, "cache_hits": 0, "cache_misses": 1})
                callback({"phase": "window_completed", "windows_total": 1, "windows_completed": 1, "cache_hits": 0, "cache_misses": 1})
            output_path = Path(kwargs["output_path"])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "source": {"path": str(Path(source_path).resolve())},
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
                "resolved_revision": "b" * 40,
                "cache_hits": 1,
                "cache_misses": 0,
            }

        def fake_align(
            book_path,
            asr_paths,
            *,
            output_path,
            section_ids,
            metadata_output_path=None,
            progress_callback=None,
        ):
            if progress_callback:
                progress_callback({"phase": "targets_selected", "targets_total": 6, "completed_targets": 0})
                progress_callback({"phase": "evaluating_targets", "targets_total": 6, "completed_targets": 6})
                progress_callback({"phase": "writing"})
            if self.fail_first_alignment:
                self.fail_first_alignment = False
                raise RuntimeError("simulated alignment error")
            source_paths = []
            for asr_path in asr_paths:
                document = json.loads(Path(asr_path).read_text(encoding="utf-8"))
                source_paths.append(document["source"]["path"])
            second_end = 1.3 if self.changed_alignment else 1.2
            records = [
                {
                    "target_id": "sec-0001-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [{"audio_file": source_paths[0], "start_sec": 0.1, "end_sec": 0.8}],
                    "start_trimmed": True,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0001-p0002-s001",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [
                        {"audio_file": source_paths[0], "start_sec": 3.0, "end_sec": 4.9},
                        {"audio_file": source_paths[1], "start_sec": 0.1, "end_sec": second_end},
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                },
                {
                    "target_id": "sec-0001-p0002-s002",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [{"audio_file": source_paths[1], "start_sec": 1.5, "end_sec": 2.5}],
                    "start_trimmed": False,
                    "end_trimmed": True,
                },
                {
                    "target_id": "sec-0002-p0001-s001",
                    "target_kind": "direct_speech",
                    "status": "found",
                    "segments": [{"audio_file": source_paths[1], "start_sec": 2.8, "end_sec": 3.4}],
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
            selected_section_set = set(section_ids)
            records = [
                record
                for record in records
                if record["target_id"].split("-p", 1)[0] in selected_section_set
            ]
            output_path = Path(output_path)
            write_jsonl(records, str(output_path))
            if metadata_output_path is not None:
                Path(metadata_output_path).write_text(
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

        self.pipeline = PreparationPipeline(
            self.library,
            transcribe_runner=fake_transcribe,
            align_runner=fake_align,
            background=False,
        )
        self.app = AnnotationApplication(self.library, preparation=self.pipeline)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ):
        return self.app.handle_request(
            method,
            path,
            body=body or b"",
            headers=headers or {},
        )

    @staticmethod
    def _redirect_params(response) -> dict[str, list[str]]:
        return parse_qs(urlparse(response.headers["Location"]).query, keep_blank_values=True)

    def test_browser_upload_confirm_run_queue_review_and_restart(self) -> None:
        page = self._request("GET", "/prepare")
        self.assertEqual(page.status, 200)
        page_text = page.body.decode("utf-8")
        self.assertIn("Подготовка записи", page_text)
        self.assertIn('enctype="multipart/form-data"', page_text)
        self.assertIn('type="file" name="audio_files"', page_text)
        self.assertIn('href="/prepare"', page_text)

        fb2_body, fb2_type = encode_multipart(
            [
                ("volume_id", "vol-1"),
                ("volume_number", "1"),
                ("volume_title", "Браузерный том"),
            ],
            [("fb2_file", "book.fb2", FB2_XML.encode("utf-8"), "application/xml")],
        )
        response = self._request(
            "POST",
            "/prepare/text",
            body=fb2_body,
            headers={"Content-Type": fb2_type},
        )
        self.assertEqual(response.status, 303)
        params = self._redirect_params(response)
        self.assertEqual(params["volume_id"], ["vol-1"])

        prepared_page = self._request("GET", response.headers["Location"])
        text = prepared_page.body.decode("utf-8")
        self.assertIn("sec-0001", text)
        self.assertIn("sec-0002", text)
        self.assertIn("Пролог", text)
        self.assertIn("Великая охота", text)
        uploaded_fb2 = list((self.workspace / "media" / "fb2").rglob("book.fb2"))
        self.assertEqual(len(uploaded_fb2), 1)
        self.assertTrue(list((self.workspace / "text" / "vol-1").glob("txt-*.jsonl")))

        mp3_9 = write_tiny_mp3(
            self.tmp / "source" / "1-9.mp3", seconds=5.0, frequency=220.0
        )
        mp3_10 = write_tiny_mp3(
            self.tmp / "source" / "1-10.mp3", seconds=5.0, frequency=440.0
        )
        audio_body, audio_type = encode_multipart(
            [("volume_id", "vol-1")],
            [
                ("audio_files", "1-10.mp3", mp3_10.read_bytes(), "audio/mpeg"),
                ("audio_files", "1-9.mp3", mp3_9.read_bytes(), "audio/mpeg"),
            ],
        )
        response = self._request(
            "POST",
            "/prepare/audio",
            body=audio_body,
            headers={"Content-Type": audio_type},
        )
        self.assertEqual(response.status, 303)
        params = self._redirect_params(response)
        batch_id = params["batch"][0]
        confirm_page = self._request("GET", response.headers["Location"]).body.decode("utf-8")
        self.assertIn("Подтверждение записи", confirm_page)
        self.assertLess(confirm_page.index("1-9.mp3"), confirm_page.index("1-10.mp3"))
        self.assertIn("sec-0001", confirm_page)
        self.assertIn("sec-0002", confirm_page)
        stored_audio = sorted((self.workspace / "media" / "audio").rglob("*.mp3"))
        self.assertEqual(sorted(path.name for path in stored_audio), ["1-10.mp3", "1-9.mp3"])

        confirm_form = [
            ("batch_id", batch_id),
            ("volume_id", "vol-1"),
            ("selected_group", "0"),
            ("recording_id", "rec-1"),
            ("recording_title", "Первый рассказ и пролог"),
            ("section_ids", "sec-0001"),
            ("section_ids", "sec-0002"),
            ("order_0_0", "1"),
            ("order_0_1", "2"),
            ("model_selector", "base"),
            ("model_revision", "main"),
            ("cpu_threads", "1"),
            ("cache_dir", str(self.workspace / "asr" / "cache")),
            ("model_cache_dir", str(self.workspace / "asr" / "models")),
        ]
        response = self._request(
            "POST",
            "/prepare/confirm",
            body=urlencode(confirm_form).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(response.status, 303)
        run_path = response.headers["Location"].split("?", 1)[0]
        self.assertTrue(run_path.startswith("/prepare/runs/prep-"))
        run_id = run_path.rsplit("/", 1)[-1]

        run_page = self._request("GET", run_path)
        self.assertEqual(run_page.status, 200)
        run_text = run_page.body.decode("utf-8")
        self.assertIn("Сводка выравнивания", run_text)
        self.assertIn("Открыть очередь разметки", run_text)
        self.assertIn("cross-file", run_text.lower())
        self.assertIn("not_found", run_text.lower())
        queue_link = next(
            part.split('"', 1)[0]
            for part in run_text.split('href="')
            if part.startswith("/queue?")
        )
        self.assertIn("volume_id=vol-1", queue_link)
        self.assertIn("recording_id=rec-1", queue_link)

        queue_page = self._request("GET", queue_link.replace("&amp;", "&"))
        self.assertEqual(queue_page.status, 200)
        queue_text = queue_page.body.decode("utf-8")
        self.assertIn("sec-0001-p0002-s001", queue_text)

        run = self.library.get_preparation_run(run_id)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["summary"]["found"], 4)
        self.assertEqual(run["summary"]["trimmed"], 2)
        self.assertEqual(run["summary"]["cross_file"], 1)
        self.assertEqual(
            run["summary"]["not_found_reasons"],
            {"ambiguous_match": 1, "no_reliable_match": 1},
        )
        self.assertEqual(
            [part["file_name"] for part in run["parts"]],
            ["1-9.mp3", "1-10.mp3"],
        )

        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        detail = self.library.get_clip(clip_id)
        original_segments = detail["current_proposal"]["segments"]
        form_body = [
            ("segment_count", "2"),
            ("segment_0_source_audio_id", original_segments[0]["source_audio_id"]),
            ("segment_0_start_sec", "3.05"),
            ("segment_0_end_sec", "4.85"),
            ("segment_1_source_audio_id", original_segments[1]["source_audio_id"]),
            ("segment_1_start_sec", "0.12"),
            ("segment_1_end_sec", "1.18"),
            ("quality_flags_present", "1"),
            ("quality_flags", "overlapping_speakers"),
            ("after", "stay"),
        ]
        response = self._request(
            "POST",
            f"/targets/{clip_id}/review",
            body=urlencode(form_body).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(response.status, 303)
        saved = self.library.get_clip(clip_id)["review"]
        self.assertEqual(len(saved["segments"]), 2)
        self.assertEqual(saved["segments"][0]["start_sec"], 3.05)
        self.assertEqual(saved["segments"][1]["end_sec"], 1.18)
        self.assertEqual(saved["file"], "")

        restart_library = AnnotationLibrary(self.workspace, self.manifests)
        restart_app = AnnotationApplication(restart_library)
        reopened_run = restart_app.handle_request("GET", run_path)
        self.assertEqual(reopened_run.status, 200)
        self.assertIn("Сводка выравнивания", reopened_run.body.decode("utf-8"))
        reopened_clip = restart_app.handle_request("GET", f"/api/targets/{clip_id}")
        self.assertEqual(reopened_clip.status, 200)
        reopened_data = json.loads(reopened_clip.body.decode("utf-8"))
        self.assertEqual(reopened_data["review"]["segments"][0]["start_sec"], 3.05)
        manifest_path = self.manifests / "reviews" / "vol-1.jsonl"
        manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(manifest_rows), 1)
        self.assertEqual(len(manifest_rows[0]["segments"]), 2)
        self.assertEqual(manifest_rows[0]["file"], "")
        source_rows = [json.loads(line) for line in (self.manifests / "sources.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(source_rows), 2)
        self.assertTrue(all(len(row["content_sha256"]) == 64 for row in source_rows))

    def test_group_suggestion_api_and_sections_are_volume_scoped(self) -> None:
        fb2 = self.tmp / "book.fb2"
        fb2.write_text(FB2_XML, encoding="utf-8")
        fb2_zip = self.tmp / "book.fb2.zip"
        with zipfile.ZipFile(fb2_zip, "w") as archive:
            archive.write(fb2, arcname="book.fb2")
        for volume_id, number, source in (
            ("vol-2", 2, str(fb2_zip)),
            ("vol-1", 1, str(fb2)),
        ):
            response = self._request(
                "POST",
                "/api/preparation/import-volume",
                body=json.dumps({
                    "volume_id": volume_id,
                    "volume_number": number,
                    "volume_title": f"Том {number}",
                    "source_path": source,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status, 200)
        sections = json.loads(
            self._request("GET", "/api/preparation/sections").body.decode("utf-8")
        )
        self.assertEqual(
            [(item["volume_id"], item["section_id"]) for item in sections["items"]],
            [
                ("vol-1", "sec-0001"),
                ("vol-1", "sec-0002"),
                ("vol-2", "sec-0001"),
                ("vol-2", "sec-0002"),
            ],
        )
        part_9 = self.tmp / "2-9.mp3"
        part_10 = self.tmp / "2-10.mp3"
        part_9.write_bytes(b"placeholder")
        part_10.write_bytes(b"placeholder")
        suggestion = json.loads(
            self._request(
                "POST",
                "/api/preparation/suggest",
                body=json.dumps({"audio_paths": [str(part_10), str(part_9)]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            ).body.decode("utf-8")
        )
        self.assertEqual(
            [part["file_name"] for part in suggestion["groups"][0]["parts"]],
            ["2-9.mp3", "2-10.mp3"],
        )

    def test_running_page_reports_model_download_phase_and_bytes(self) -> None:
        fb2 = self.tmp / "book.fb2"
        fb2.write_text(FB2_XML, encoding="utf-8")
        self.library.import_volume_text(
            volume_id="vol-1",
            volume_number=1,
            volume_title="Том 1",
            source_path=fb2,
        )
        audio = write_tiny_mp3(self.tmp / "1-1.mp3", seconds=1.0)
        prepared = self.pipeline.prepare_run(
            volume_id="vol-1",
            recording_id="rec-progress",
            recording_title="Прогресс модели",
            section_ids=["sec-0001"],
            audio_parts=[audio],
            settings={"model_selector": "base", "cpu_threads": 1},
        )
        run_id = prepared["run_id"]
        self.library.start_preparation_run(run_id)
        self.library.update_preparation_progress(
            run_id,
            stage="transcribe",
            progress={
                "phase": "model_download",
                "percent": 2.5,
                "current_part_file": "1-1.mp3",
                "parts_total": 1,
                "parts_completed": 0,
                "current_part_position": 1,
                "model_cache_dir": str(self.workspace / "asr" / "models"),
                "model_download": {
                    "description": "Downloading bytes",
                    "bytes_done": 1048576,
                    "bytes_total": 10485760,
                },
            },
        )
        response = self._request("GET", f"/prepare/runs/{run_id}")
        self.assertEqual(response.status, 200)
        text = response.body.decode("utf-8")
        self.assertIn("Загрузка модели", text)
        self.assertIn("1.0 МБ / 10.0 МБ", text)
        self.assertIn("prep-progress-detail", text)
        self.assertIn("model_download", text)

    def test_uploaded_groups_stay_reachable_and_recording_id_guard_prevents_overwrite(self) -> None:
        fb2_path = self.tmp / "book.fb2"
        fb2_path.write_text(FB2_XML, encoding="utf-8")
        fb2_body, fb2_type = encode_multipart(
            [("volume_id", "vol-1"), ("volume_number", "1"), ("volume_title", "Том 1")],
            [("fb2_file", "book.fb2", fb2_path.read_bytes(), "application/xml")],
        )
        self.assertEqual(
            self._request(
                "POST",
                "/prepare/text",
                body=fb2_body,
                headers={"Content-Type": fb2_type},
            ).status,
            303,
        )
        names = [
            "1-1.mp3",
            "1-2.mp3",
            "2-1.mp3",
            "2-2.mp3",
            "2-3.mp3",
        ]
        upload_files = []
        for index, name in enumerate(names):
            path = write_tiny_mp3(
                self.tmp / "src-all" / name,
                seconds=1.0,
                frequency=200.0 + index * 20.0,
            )
            upload_files.append(("audio_files", name, path.read_bytes(), "audio/mpeg"))
        audio_body, audio_type = encode_multipart(
            [("volume_id", "vol-1")],
            upload_files,
        )
        upload = self._request(
            "POST",
            "/prepare/audio",
            body=audio_body,
            headers={"Content-Type": audio_type},
        )
        self.assertEqual(upload.status, 303)
        batch_id = self._redirect_params(upload)["batch"][0]

        def confirm_group(group_index: int, recording_id: str):
            order_fields = [
                (f"order_{group_index}_{part_index}", str(part_index + 1))
                for part_index in range(2 if group_index == 0 else 3)
            ]
            body = urlencode(
                [
                    ("batch_id", batch_id),
                    ("volume_id", "vol-1"),
                    ("selected_group", str(group_index)),
                    ("recording_id", recording_id),
                    ("recording_title", f"Запись {recording_id}"),
                    ("section_ids", "sec-0001"),
                    ("section_ids", "sec-0002"),
                    *order_fields,
                    ("cpu_threads", "1"),
                ]
            ).encode("utf-8")
            return self._request(
                "POST",
                "/prepare/confirm",
                body=body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )

        first = confirm_group(0, "rec-1")
        self.assertEqual(first.status, 303)
        first_run_path = first.headers["Location"].split("?", 1)[0]
        first_run_id = first_run_path.rsplit("/", 1)[-1]
        first_run = self.library.get_preparation_run(first_run_id)
        self.assertEqual(first_run["status"], "completed")
        self.assertEqual(
            [part["file_name"] for part in first_run["parts"]],
            ["1-1.mp3", "1-2.mp3"],
        )

        first_run_page = self._request("GET", first_run_path).body.decode("utf-8")
        self.assertIn("Все группы загрузки", first_run_page)
        self.assertIn(batch_id, first_run_page)

        prepare_page = self._request("GET", "/prepare?volume_id=vol-1").body.decode("utf-8")
        self.assertIn("Загруженные MP3 и группы", prepare_page)
        self.assertIn("2-1.mp3", prepare_page)
        self.assertIn("2-2.mp3", prepare_page)
        self.assertIn("2-3.mp3", prepare_page)
        group2_href = next(
            html.unescape(href)
            for href in re.findall(r'href="([^"]+)"', prepare_page)
            if f"batch={batch_id}" in href and "selected_group=1" in href
        )
        group2_page = self._request("GET", group2_href)
        self.assertEqual(group2_page.status, 200)
        group2_text = group2_page.body.decode("utf-8")
        self.assertIn('value="rec-2"', group2_text)
        self.assertIn("2-1.mp3", group2_text)
        self.assertIn("2-3.mp3", group2_text)

        guard = confirm_group(1, "rec-1")
        self.assertEqual(guard.status, 400)
        self.assertIn("already has aligned clips", guard.body.decode("utf-8"))
        unchanged = self.library.get_preparation_run(first_run_id)
        self.assertEqual(
            [part["file_name"] for part in unchanged["parts"]],
            ["1-1.mp3", "1-2.mp3"],
        )

        second = confirm_group(1, "rec-2")
        self.assertEqual(second.status, 303)
        second_run_path = second.headers["Location"].split("?", 1)[0]
        second_run_id = second_run_path.rsplit("/", 1)[-1]
        second_run = self.library.get_preparation_run(second_run_id)
        self.assertEqual(second_run["status"], "completed")
        self.assertEqual(
            [part["file_name"] for part in second_run["parts"]],
            ["2-1.mp3", "2-2.mp3", "2-3.mp3"],
        )

    def test_failed_alignment_retry_uses_completed_asr_and_preserves_review(self) -> None:
        fb2_path = self.tmp / "book.fb2"
        fb2_path.write_text(FB2_XML, encoding="utf-8")
        fb2_body, fb2_type = encode_multipart(
            [("volume_id", "vol-1"), ("volume_number", "1"), ("volume_title", "Том 1")],
            [("fb2_file", "book.fb2", fb2_path.read_bytes(), "application/xml")],
        )
        self.assertEqual(
            self._request("POST", "/prepare/text", body=fb2_body, headers={"Content-Type": fb2_type}).status,
            303,
        )
        mp3_9 = write_tiny_mp3(
            self.tmp / "src" / "1-9.mp3", seconds=5.0, frequency=220.0
        )
        mp3_10 = write_tiny_mp3(
            self.tmp / "src" / "1-10.mp3", seconds=5.0, frequency=440.0
        )
        audio_body, audio_type = encode_multipart(
            [("volume_id", "vol-1")],
            [
                ("audio_files", "1-9.mp3", mp3_9.read_bytes(), "audio/mpeg"),
                ("audio_files", "1-10.mp3", mp3_10.read_bytes(), "audio/mpeg"),
            ],
        )
        upload = self._request(
            "POST", "/prepare/audio", body=audio_body, headers={"Content-Type": audio_type}
        )
        batch_id = self._redirect_params(upload)["batch"][0]
        self.fail_first_alignment = True
        confirm_body = urlencode(
            [
                ("batch_id", batch_id),
                ("volume_id", "vol-1"),
                ("selected_group", "0"),
                ("recording_id", "rec-retry"),
                ("recording_title", "Повторная запись"),
                ("section_ids", "sec-0001"),
                ("section_ids", "sec-0002"),
                ("order_0_0", "1"),
                ("order_0_1", "2"),
                ("cpu_threads", "1"),
            ]
        ).encode("utf-8")
        response = self._request(
            "POST",
            "/prepare/confirm",
            body=confirm_body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(response.status, 303)
        run_path = response.headers["Location"].split("?", 1)[0]
        run_id = run_path.rsplit("/", 1)[-1]
        failed = self.library.get_preparation_run(run_id)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["stage"], "align")
        self.assertTrue(failed["all_parts_completed"])
        retry_page = self._request(
            "POST",
            f"/prepare/runs/{run_id}/retry",
            body=b"",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertIn(retry_page.status, (200, 303))
        completed = self.library.get_preparation_run(run_id)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["attempt_count"], 2)
        self.assertTrue(completed["alignment"]["output_path"].endswith(".jsonl"))
        clip_id = self.library.resolve_target(
            volume_id="vol-1", target_id="sec-0001-p0002-s001"
        )["clip_id"]
        proposal = self.library.get_clip(clip_id)["current_proposal"]
        reviewed_segments = [
            {
                "source_audio_id": proposal["segments"][0]["source_audio_id"],
                "start_sec": 3.05,
                "end_sec": 4.85,
            },
            {
                "source_audio_id": proposal["segments"][1]["source_audio_id"],
                "start_sec": 0.12,
                "end_sec": 1.18,
            },
        ]
        self.library.save_review(clip_id, segments=reviewed_segments)
        self.changed_alignment = True
        rerun = self._request(
            "POST",
            f"/prepare/runs/{run_id}/rerun-alignment",
            body=b"",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self.assertEqual(rerun.status, 303)
        after_rerun = self.library.get_clip(clip_id)
        self.assertEqual(after_rerun["review"]["segments"], reviewed_segments)
        self.assertTrue(after_rerun["proposal_changed"])


if __name__ == "__main__":
    unittest.main()
