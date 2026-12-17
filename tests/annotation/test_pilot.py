from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from actor_voice_id.alignment import align_files
from actor_voice_id.annotation import AnnotationLibrary
from actor_voice_id.artifacts import sha256_file


ROOT = Path(__file__).resolve().parents[2]
TEXT_JSONL = ROOT / "data" / "pilot" / "text" / "fb2_records.jsonl"
ALIGNMENT_JSONL = (
    ROOT
    / "data"
    / "pilot"
    / "alignment"
    / "2-1__240.000-390.000s__base__sec-0004.jsonl"
)
SOURCE_AUDIO = Path("/mnt/c/Users/User/Downloads/2-1-velikaya-okhota-chast1.mp3")
ASR_JSONL = (
    ROOT
    / "data"
    / "pilot"
    / "asr"
    / "results"
    / "2-1-velikaya-okhota-chast1__240.000-390.000s__base.json"
)
CAST_CREDITS_CSV = ROOT / "data" / "cast" / "cast_credits.csv"


@unittest.skipUnless(
    TEXT_JSONL.is_file()
    and ALIGNMENT_JSONL.is_file()
    and SOURCE_AUDIO.is_file()
    and ASR_JSONL.is_file(),
    "local pilot artifacts and source MP3 are not available",
)
class PilotLibraryIntegrationTests(unittest.TestCase):
    def test_import_pilot_and_resolve_known_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            library = AnnotationLibrary(tmp_path / "workspace", tmp_path / "manifests")
            result = library.import_alignment(
                volume_id="vol-1",
                volume_number=1,
                volume_title="Паргоронские байки. Том 1",
                text_jsonl=TEXT_JSONL,
                recording_id="rec-great-hunt-2-1",
                recording_title="Великая охота — 2-1",
                alignment_jsonl=ALIGNMENT_JSONL,
            )
            self.assertEqual(result["rows"], 1101)
            self.assertEqual(result["found"], 23)
            self.assertEqual(result["not_found"], 1078)
            self.assertEqual(len(result["audio_sources"]), 1)
            self.assertEqual(result["audio_sources"][0]["availability"], "available")
            self.assertGreater(result["audio_sources"][0]["duration_seconds"], 3000.0)

            summary = library.summary()
            self.assertEqual(summary["counts"]["queue_items"], 23)
            self.assertEqual(summary["counts"]["not_found"], 1078)
            self.assertEqual(
                summary["counts"]["not_found_reasons"],
                {
                    "ambiguous_match": 1,
                    "no_reliable_match": 1002,
                    "too_short_to_disambiguate": 75,
                },
            )
            self.assertEqual(summary["counts"]["trimmed"], 5)
            self.assertEqual(summary["counts"]["cross_file"], 0)

            resolved = library.resolve_target(
                volume_id="vol-1", target_id="sec-0004-p0037-s002"
            )
            self.assertEqual(resolved["count"], 1)
            detail = library.get_clip(resolved["clip_id"])
            self.assertEqual(detail["paragraph"]["paragraph_id"], "sec-0004-p0037")
            self.assertEqual(
                detail["target"]["highlighted_text"],
                "Ладно. Тогда я сама сделаю пирожное. По рецепту моей бабуленьки.",
            )
            proposal = detail["current_proposal"]
            self.assertEqual(len(proposal["segments"]), 1)
            self.assertEqual(proposal["segments"][0]["start_sec"], 378.2)
            self.assertEqual(proposal["segments"][0]["end_sec"], 384.64)
            self.assertFalse(proposal["start_trimmed"])
            self.assertFalse(proposal["end_trimmed"])
            self.assertEqual(
                proposal["segment_details"][0]["file_name"],
                "2-1-velikaya-okhota-chast1.mp3",
            )

            repeated = library.import_alignment(
                volume_id="vol-1",
                volume_number=1,
                text_jsonl=TEXT_JSONL,
                recording_id="rec-great-hunt-2-1",
                alignment_jsonl=ALIGNMENT_JSONL,
            )
            self.assertEqual(repeated["clips_created"], 0)
            self.assertEqual(repeated["proposals_created"], 0)
            self.assertEqual(
                library.resolve_target(
                    volume_id="vol-1", target_id="sec-0004-p0037-s002"
                )["clip_id"],
                resolved["clip_id"],
            )

    def test_align_sidecar_is_imported_without_sibling_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            output_path = tmp_path / "generated-sec-0004.jsonl"
            records = align_files(
                TEXT_JSONL,
                [ASR_JSONL],
                output_path=output_path,
                section_ids=["sec-0004"],
            )
            self.assertEqual(len(records), 1101)
            sidecar = Path(str(output_path) + ".metadata.json")
            self.assertTrue(sidecar.is_file())
            self.assertFalse((tmp_path / "summary.json").exists())

            library = AnnotationLibrary(tmp_path / "workspace", tmp_path / "manifests")
            result = library.import_alignment(
                volume_id="vol-sidecar",
                volume_number=1,
                text_jsonl=TEXT_JSONL,
                recording_id="rec-sidecar",
                alignment_jsonl=output_path,
            )
            self.assertEqual(result["found"], 23)
            summary = library.summary()
            metadata = summary["alignment_runs"][0]["alignment_metadata"]
            self.assertEqual(metadata["format"], "align_sidecar")
            self.assertEqual(metadata["selected_sections"], ["sec-0004"])
            self.assertEqual(len(metadata["asr_inputs"]), 1)
            asr_input = metadata["asr_inputs"][0]
            self.assertEqual(asr_input["path"], str(ASR_JSONL.resolve()))
            document = asr_input["documents"][0]
            self.assertEqual(document["model"]["selector"], "base")
            self.assertEqual(
                document["model"]["resolved_revision"],
                "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
            )
            self.assertEqual(document["runtime"]["compute_type"], "int8")
            self.assertEqual(document["asr_settings"]["language"], "ru")
            self.assertEqual(
                document["source"]["sha256"],
                "5cc905976750dd08c3a0065b973b94a0940a8f2951ac2c3f2d30afacd1cbf42c",
            )
            self.assertEqual(metadata["output"]["sha256"], sha256_file(output_path))


@unittest.skipUnless(
    CAST_CREDITS_CSV.is_file(),
    "local cast_credits.csv is not available",
)
class PilotCastIntegrationTests(unittest.TestCase):
    def test_import_real_cast_snapshot_preserves_provenance_and_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            library = AnnotationLibrary(tmp_path / "workspace", tmp_path / "manifests")
            first = library.import_cast_credits(CAST_CREDITS_CSV)
            self.assertEqual(first["rows"], 804)
            self.assertEqual(first["actors_created"], 185)
            self.assertEqual(first["credits_created"], 804)
            self.assertEqual(first["role_labels"], 743)
            self.assertFalse(first["reimported"])

            actors = library.list_actors(limit=None)
            self.assertEqual(
                [item["display_name"] for item in actors[:6]],
                [
                    "Камиль Хамитов",
                    "Михаил Верпш",
                    "Павел Ломакин",
                    "Евгений Лукашевич",
                    "Роман Панков",
                    "Глеб Фирсов",
                ],
            )
            self.assertTrue(all(item["source_priority"] for item in actors[:6]))
            self.assertFalse(actors[6]["source_priority"])
            self.assertEqual(actors[6]["display_name"], "Александр Варакин")

            self.assertEqual(
                library.list_pinned_role_keys(),
                ["янгфанхофен", "бельзедор", "майно дегатти"],
            )
            role_options = library.role_picker_options()
            self.assertEqual(
                [item["name"] for item in role_options[:3]],
                ["Янгфанхофен", "Бельзедор", "Майно Дегатти"],
            )
            self.assertTrue(all(item["pinned"] for item in role_options[:3]))

            credits = library.search_cast_credits(
                query="староста деревни", limit=None
            )
            credit = next(
                item
                for item in credits
                if item["actor_name"] == "Сергей Шевкунов"
                and item["clean_label"] == "староста деревни"
            )
            self.assertEqual(credit["source_sheet"], "Лист1")
            self.assertEqual(credit["excel_row"], 109)
            self.assertEqual(credit["item_index"], 2)
            self.assertEqual(credit["raw_item"], " староста деревни")

            candidates = library.cast_candidates(
                role_key="староста деревни", limit=None
            )
            self.assertEqual([item["actor_name"] for item in candidates], ["Сергей Шевкунов"])
            self.assertEqual(candidates[0]["cast_credit_id"], credit["cast_credit_id"])
            many_candidates = library.cast_candidates(
                role_key="наложница", limit=None
            )
            self.assertEqual(len(many_candidates), 9)
            self.assertGreater(
                len({item["actor_id"] for item in many_candidates}), 1
            )

            second = library.import_cast_credits(CAST_CREDITS_CSV)
            self.assertTrue(second["reimported"])
            self.assertEqual(second["actors_created"], 0)
            self.assertEqual(second["credits_created"], 0)
            self.assertEqual(
                library.cast_candidates(
                    role_key="староста деревни", limit=None
                )[0]["cast_credit_id"],
                credit["cast_credit_id"],
            )


if __name__ == "__main__":
    unittest.main()
