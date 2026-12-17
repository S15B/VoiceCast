from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from actor_voice_id.artifacts import write_jsonl
from actor_voice_id.text import (
    DIALOGUE_HEURISTIC_ID,
    NORMALIZATION_ID,
    PARSER_NAME,
    PARSER_VERSION,
    SCHEMA,
    build_records,
    build_summary,
    summary_json,
)


PROVENANCE = {
    "source_path": "/tmp/book.fb2",
    "source_sha256": "a" * 64,
    "source_kind": "fb2",
    "archive_member": None,
    "fb2_sha256": "b" * 64,
    "fb2_bytes": 123,
}

BASE_FIELDS = {
    "schema",
    "record_kind",
    "section_id",
    "section_ordinal",
    "section_kind",
    "paragraph_id",
    "paragraph_ordinal",
    "speech_id",
    "speech_ordinal",
    "display_text",
    "tokens",
    "provenance",
}


def _records(xml: str) -> list[dict[str, object]]:
    return build_records(ET.fromstring(xml), dict(PROVENANCE))


class ParseRecordsTests(unittest.TestCase):
    def test_nested_sections_duplicate_titles_stable_ids_and_order(self) -> None:
        records = _records(
            "<FictionBook>"
            "<description><p>Игнорируемая метаинформация.</p></description>"
            "<body>"
            "<section>"
            "<title><p>Пролог</p></title>"
            "<p>Первый.</p>"
            "<section>"
            "<title><p>Интерлюдия</p></title>"
            "<p>Вложенный.</p>"
            "</section>"
            "<p>Второй.</p>"
            "</section>"
            "<section>"
            "<title><p>Интерлюдия</p></title>"
            "<p>Ещё один.</p>"
            "</section>"
            "</body>"
            "</FictionBook>"
        )

        self.assertEqual(
            [
                (
                    record["record_kind"],
                    record["section_id"],
                    record["paragraph_id"],
                    record["speech_id"],
                )
                for record in records
            ],
            [
                ("document", None, None, None),
                ("section", "sec-0001", None, None),
                ("paragraph", "sec-0001", "sec-0001-p0001", None),
                ("section", "sec-0002", None, None),
                ("paragraph", "sec-0002", "sec-0002-p0001", None),
                ("paragraph", "sec-0001", "sec-0001-p0002", None),
                ("section", "sec-0003", None, None),
                ("paragraph", "sec-0003", "sec-0003-p0001", None),
            ],
        )

        section_one, section_two, section_three = (
            records[1],
            records[3],
            records[6],
        )
        self.assertEqual(section_one["section_kind"], "prologue")
        self.assertEqual(section_one["section_ordinal"], 1)
        self.assertEqual(section_one["section_depth"], 1)
        self.assertIsNone(section_one["parent_section_id"])
        self.assertEqual(section_one["paragraph_count"], 2)
        self.assertEqual(section_one["child_section_ids"], ["sec-0002"])
        self.assertEqual(
            section_one["provenance"]["element_xpath"],
            "/FictionBook/body[1]/section[1]",
        )

        self.assertEqual(section_two["section_kind"], "interlude")
        self.assertEqual(section_two["section_ordinal"], 2)
        self.assertEqual(section_two["section_depth"], 2)
        self.assertEqual(section_two["parent_section_id"], "sec-0001")
        self.assertEqual(
            section_two["provenance"]["element_xpath"],
            "/FictionBook/body[1]/section[1]/section[1]",
        )

        self.assertEqual(section_three["display_text"], "Интерлюдия")
        self.assertEqual(section_three["section_kind"], "interlude")
        self.assertEqual(section_three["section_ordinal"], 3)
        self.assertEqual(section_three["section_depth"], 1)
        self.assertIsNone(section_three["parent_section_id"])
        self.assertEqual(
            section_three["provenance"]["element_xpath"],
            "/FictionBook/body[1]/section[2]",
        )
        self.assertNotEqual(section_two["section_id"], section_three["section_id"])
        self.assertEqual(records[2]["section_ordinal"], 1)
        self.assertEqual(records[4]["section_ordinal"], 2)
        self.assertEqual(records[5]["section_ordinal"], 1)
        self.assertEqual(records[7]["section_ordinal"], 3)

        section_ids = [
            record["section_id"]
            for record in records
            if record["record_kind"] == "section"
        ]
        paragraph_ids = [
            record["paragraph_id"]
            for record in records
            if record["record_kind"] == "paragraph"
        ]
        self.assertEqual(len(section_ids), len(set(section_ids)))
        self.assertEqual(len(paragraph_ids), len(set(paragraph_ids)))

        counts = records[0]["counts"]
        self.assertEqual(counts["sections"], 3)
        self.assertEqual(
            counts["section_kinds"],
            {"interlude": 2, "prologue": 1},
        )
        self.assertEqual(counts["paragraphs"], 4)
        self.assertEqual(counts["sections_with_titles"], 3)

    def test_nested_direct_speech_inherits_section_ordinal(self) -> None:
        records = _records(
            "<FictionBook><body>"
            "<section>"
            "<title><p>Пролог</p></title>"
            "<p>— Родитель до.</p>"
            "<section>"
            "<title><p>Интерлюдия</p></title>"
            "<p>— Ребёнок.</p>"
            "</section>"
            "<p>— Родитель после.</p>"
            "</section>"
            "</body></FictionBook>"
        )
        speeches = [
            record for record in records if record["record_kind"] == "direct_speech"
        ]

        self.assertEqual(
            [
                (
                    record["speech_id"],
                    record["paragraph_id"],
                    record["section_id"],
                    record["section_ordinal"],
                    record["display_text"],
                )
                for record in speeches
            ],
            [
                (
                    "sec-0001-p0001-s001",
                    "sec-0001-p0001",
                    "sec-0001",
                    1,
                    "Родитель до.",
                ),
                (
                    "sec-0002-p0001-s001",
                    "sec-0002-p0001",
                    "sec-0002",
                    2,
                    "Ребёнок.",
                ),
                (
                    "sec-0001-p0002-s001",
                    "sec-0001-p0002",
                    "sec-0001",
                    1,
                    "Родитель после.",
                ),
            ],
        )

    def test_section_kind_classification(self) -> None:
        records = _records(
            "<FictionBook><body>"
            "<section><title><p>Перед прологом</p></title><p/></section>"
            "<section><title><p>Интерлюдия</p></title><p/></section>"
            "<section><title><p>Рассказ</p></title><p/></section>"
            "<section><p/></section>"
            "</body></FictionBook>"
        )
        sections = [
            record for record in records if record["record_kind"] == "section"
        ]
        self.assertEqual(
            [record["section_kind"] for record in sections],
            ["prologue", "interlude", "story", "untitled"],
        )
        self.assertEqual(
            [record["title_present"] for record in sections],
            [True, True, True, False],
        )
        self.assertEqual(
            records[0]["counts"]["section_kinds"],
            {
                "interlude": 1,
                "prologue": 1,
                "story": 1,
                "untitled": 1,
            },
        )
        self.assertEqual(records[0]["counts"]["sections_with_titles"], 3)

    def test_multiple_bodies_keep_one_based_xpaths_and_section_ids(self) -> None:
        records = _records(
            "<FictionBook>"
            "<body><section><p>Первый.</p></section></body>"
            "<body><section><p>Второй.</p></section></body>"
            "</FictionBook>"
        )
        sections = [
            record for record in records if record["record_kind"] == "section"
        ]
        self.assertEqual(
            [record["section_id"] for record in sections],
            ["sec-0001", "sec-0002"],
        )
        self.assertEqual(
            [record["provenance"]["element_xpath"] for record in sections],
            [
                "/FictionBook/body[1]/section[1]",
                "/FictionBook/body[2]/section[1]",
            ],
        )
        paragraphs = [
            record for record in records if record["record_kind"] == "paragraph"
        ]
        self.assertEqual(
            [record["paragraph_id"] for record in paragraphs],
            ["sec-0001-p0001", "sec-0002-p0001"],
        )
        self.assertEqual(
            [record["provenance"]["element_xpath"] for record in paragraphs],
            [
                "/FictionBook/body[1]/section[1]/p[1]",
                "/FictionBook/body[2]/section[1]/p[1]",
            ],
        )

    def test_empty_paragraphs_are_emitted_and_counted(self) -> None:
        records = _records(
            "<FictionBook><body><section>"
            "<p/>"
            "<p>   </p>"
            "<p><emphasis/></p>"
            "<p>Не пустой</p>"
            "</section></body></FictionBook>"
        )
        paragraphs = [
            record for record in records if record["record_kind"] == "paragraph"
        ]

        self.assertEqual(len(paragraphs), 4)
        self.assertEqual(
            [record["display_text"] for record in paragraphs],
            ["", "   ", "", "Не пустой"],
        )
        self.assertEqual(
            [record["tokens"] for record in paragraphs],
            [[], [], [], ["не", "пустой"]],
        )
        self.assertEqual(
            paragraphs[2]["inline_markup"],
            [{"tag": "emphasis", "start": 0, "end": 0}],
        )
        counts = records[0]["counts"]
        self.assertEqual(counts["paragraphs"], 4)
        self.assertEqual(counts["empty_paragraphs"], 3)
        self.assertEqual(counts["inline_markup_spans"], 1)

    def test_offsets_use_unicode_codepoints(self) -> None:
        records = _records(
            "<FictionBook><body><section>"
            "<title><p>Сцена</p></title>"
            "<p>  <emphasis>— Привет 😀!</emphasis> — сказал он.</p>"
            "</section></body></FictionBook>"
        )
        paragraph = next(
            record for record in records if record["record_kind"] == "paragraph"
        )
        speech = next(
            record for record in records if record["record_kind"] == "direct_speech"
        )

        self.assertEqual(
            paragraph["display_text"],
            "  — Привет 😀! — сказал он.",
        )
        self.assertEqual(
            paragraph["inline_markup"],
            [{"tag": "emphasis", "start": 2, "end": 13}],
        )
        self.assertEqual(speech["display_text"], "Привет 😀!")
        self.assertEqual(speech["tokens"], ["привет"])
        self.assertEqual(speech["status"], "confident")
        self.assertEqual(speech["basis"], ["leading_dialogue_dash"])

        start = speech["provenance"]["paragraph_display_text_start"]
        end = speech["provenance"]["paragraph_display_text_end"]
        self.assertEqual((start, end), (4, 13))
        self.assertEqual(
            speech["provenance"]["offset_unit"],
            "unicode_codepoints",
        )
        self.assertEqual(paragraph["display_text"][start:end], speech["display_text"])
        self.assertEqual(len(speech["display_text"]), 9)
        self.assertEqual(paragraph["direct_speech_ids"], [speech["speech_id"]])

        counts = records[0]["counts"]
        self.assertEqual(counts["direct_speech_confident"], 1)
        self.assertEqual(counts["narrator_interruptions_excluded"], 1)

    def test_confident_and_uncertain_direct_speech_records(self) -> None:
        records = _records(
            "<FictionBook><body><section>"
            "<title><p>Сцена</p></title>"
            "<p>— Привет, — Алексей.</p>"
            "<p>— Привет! — Он улыбнулся.</p>"
            "</section></body></FictionBook>"
        )
        self.assertEqual(
            [record["record_kind"] for record in records],
            [
                "document",
                "section",
                "paragraph",
                "direct_speech",
                "direct_speech",
                "paragraph",
                "direct_speech",
                "direct_speech",
            ],
        )

        speeches = [
            record for record in records if record["record_kind"] == "direct_speech"
        ]
        self.assertEqual(
            [record["speech_id"] for record in speeches],
            [
                "sec-0001-p0001-s001",
                "sec-0001-p0001-s002",
                "sec-0001-p0002-s001",
                "sec-0001-p0002-s002",
            ],
        )
        self.assertEqual(
            [record["status"] for record in speeches],
            ["confident", "uncertain", "confident", "uncertain"],
        )
        self.assertEqual(
            [record["basis"] for record in speeches],
            [
                ["leading_dialogue_dash"],
                ["comma_before_dash_uppercase_conflict"],
                ["leading_dialogue_dash"],
                ["uppercase_short_narrator_cue"],
            ],
        )
        self.assertEqual(speeches[1]["display_text"], "Алексей.")
        self.assertEqual(speeches[3]["display_text"], "Он улыбнулся.")

        counts = records[0]["counts"]
        self.assertEqual(counts["direct_speech_confident"], 2)
        self.assertEqual(counts["direct_speech_uncertain"], 2)
        self.assertEqual(counts["paragraphs_with_direct_speech"], 2)
        self.assertEqual(counts["narrator_interruptions_excluded"], 0)

    def test_guillemet_extraction_and_summary_serialization(self) -> None:
        records = _records(
            "<FictionBook><body><section>"
            "<title><p>Рассказ</p></title>"
            "<p>Он тихо сказал: «  Привет, мир!  » И улыбнулся.</p>"
            "<p>Он улыбнулся: «Не реплика».</p>"
            "</section></body></FictionBook>"
        )
        speeches = [
            record for record in records if record["record_kind"] == "direct_speech"
        ]
        self.assertEqual(len(speeches), 1)
        self.assertEqual(speeches[0]["display_text"], "Привет, мир!")
        self.assertEqual(speeches[0]["tokens"], ["привет", "мир"])
        self.assertEqual(
            speeches[0]["basis"],
            ["quotation_marks", "colon_plus_speech_cue"],
        )
        self.assertEqual(
            (
                speeches[0]["provenance"]["paragraph_display_text_start"],
                speeches[0]["provenance"]["paragraph_display_text_end"],
            ),
            (19, 31),
        )

        expected_summary = {
            "schema": SCHEMA,
            "record_counts": {
                "direct_speech": 1,
                "document": 1,
                "paragraph": 2,
                "section": 1,
            },
            "sections": 1,
            "section_kinds": {"story": 1},
            "paragraphs": 2,
            "direct_speech_confident": 1,
            "direct_speech_uncertain": 0,
            "paragraphs_with_direct_speech": 1,
            "narrator_interruptions_excluded": 0,
            "internal_dashes_merged": 0,
            "inline_markup_spans": 0,
        }
        self.assertEqual(build_summary(records), expected_summary)
        self.assertEqual(
            summary_json(records),
            json.dumps(expected_summary, ensure_ascii=False, sort_keys=True),
        )
        self.assertIn('": ', summary_json(records))

    def test_record_fields_provenance_and_deterministic_jsonl(self) -> None:
        xml = (
            "<FictionBook><body><section>"
            "<title><p><emphasis>Рассказ</emphasis></p></title>"
            "<p><strong>Он</strong> сказал: «Да!»</p>"
            "</section></body></FictionBook>"
        )
        records = _records(xml)
        again = _records(xml)
        self.assertEqual(records, again)
        self.assertEqual(
            [record["record_kind"] for record in records],
            ["document", "section", "paragraph", "direct_speech"],
        )

        document, section, paragraph, speech = records
        self.assertEqual(set(document), BASE_FIELDS | {"parser", "counts"})
        self.assertEqual(
            set(section),
            BASE_FIELDS
            | {
                "section_depth",
                "parent_section_id",
                "title_present",
                "paragraph_count",
                "child_section_ids",
                "inline_markup",
            },
        )
        self.assertEqual(
            set(paragraph),
            BASE_FIELDS | {"inline_markup", "direct_speech_ids"},
        )
        self.assertEqual(set(speech), BASE_FIELDS | {"status", "basis"})

        self.assertEqual(
            document["parser"],
            {
                "name": PARSER_NAME,
                "version": PARSER_VERSION,
                "normalization": NORMALIZATION_ID,
                "dialogue_heuristic": DIALOGUE_HEURISTIC_ID,
            },
        )
        self.assertEqual(document["provenance"], {**PROVENANCE, "element_xpath": "/FictionBook"})
        self.assertEqual(
            section["provenance"],
            {
                **PROVENANCE,
                "element_xpath": "/FictionBook/body[1]/section[1]",
                "title_xpath": "/FictionBook/body[1]/section[1]/title[1]",
            },
        )
        self.assertEqual(
            paragraph["provenance"],
            {
                **PROVENANCE,
                "element_xpath": "/FictionBook/body[1]/section[1]/p[1]",
            },
        )
        self.assertEqual(
            speech["provenance"],
            {
                **PROVENANCE,
                "element_xpath": "/FictionBook/body[1]/section[1]/p[1]",
                "paragraph_display_text_start": 12,
                "paragraph_display_text_end": 15,
                "offset_unit": "unicode_codepoints",
            },
        )

        with tempfile.TemporaryDirectory() as tempdir:
            first_path = Path(tempdir) / "first.jsonl"
            second_path = Path(tempdir) / "second.jsonl"
            write_jsonl(records, str(first_path))
            write_jsonl(again, str(second_path))

            first_bytes = first_path.read_bytes()
            self.assertEqual(first_bytes, second_path.read_bytes())
            self.assertIn("Рассказ".encode("utf-8"), first_bytes)
            self.assertNotIn(b"\r\n", first_bytes)
            self.assertTrue(first_bytes.endswith(b"\n"))

            lines = first_bytes.decode("utf-8").splitlines()
            self.assertEqual(len(lines), len(records))
            for line, record in zip(lines, records, strict=True):
                self.assertEqual(
                    line,
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                )


if __name__ == "__main__":
    unittest.main()
