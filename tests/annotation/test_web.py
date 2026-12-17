from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote, urlencode

from actor_voice_id.annotation import AnnotationLibrary
from actor_voice_id.annotation.web import AnnotationApplication
from actor_voice_id.artifacts import sha256_file

try:  # pragma: no cover - supports both discovery roots
    from .fixtures import (
        alignment_rows,
        write_alignment_jsonl,
        write_text_jsonl,
        write_tiny_mp3,
    )
except ImportError:  # pragma: no cover
    from fixtures import (
        alignment_rows,
        write_alignment_jsonl,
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
        self.assertIn('name="alignment_metadata"', form_html.decode("utf-8"))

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


if __name__ == "__main__":
    unittest.main()
