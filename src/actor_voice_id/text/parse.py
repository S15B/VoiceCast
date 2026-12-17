"""FB2 parser record construction, identifiers, counts, and orchestration."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from ..artifacts import write_jsonl
from .dialogue import DIALOGUE_HEURISTIC_ID, extract_direct_speech
from .fb2 import (
    InputError,
    ParagraphNode,
    SectionNode,
    extract_title,
    flatten_element,
    load_fb2,
    traverse_document,
)
from .normalize import NORMALIZATION_ID, normalize_tokens


SCHEMA = "speech-processing.fb2-jsonl.v1"
PARSER_NAME = "parse_fb2.py"
PARSER_VERSION = "1.0.0"


def _section_kind(title_text: str) -> str:
    """Classify a section from explicit title keywords, without inventing labels."""
    tokens = normalize_tokens(title_text)
    if any(tok.startswith("пролог") for tok in tokens):
        return "prologue"
    if any(tok.startswith("интерлюди") for tok in tokens):
        return "interlude"
    return "story" if title_text.strip() else "untitled"


def build_records(
    root: ET.Element,
    source_provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build document, section, paragraph, and direct-speech JSONL records."""
    document = traverse_document(root)
    section_ordinal = 0
    section_states: dict[int, dict[str, Any]] = {}
    paragraph_states: dict[int, dict[str, Any]] = {}

    def assign_section(
        section: SectionNode,
        parent_section_id: str | None,
        depth: int,
    ) -> None:
        nonlocal section_ordinal
        section_ordinal += 1
        section_id = f"sec-{section_ordinal:04d}"
        title_text, title_markup = extract_title(section.title_element)
        section_states[id(section)] = {
            "section_id": section_id,
            "section_ordinal": section_ordinal,
            "section_kind": _section_kind(title_text),
            "section_depth": depth,
            "parent_section_id": parent_section_id,
            "xpath": section.xpath,
            "title_xpath": section.title_xpath,
            "title_text": title_text,
            "title_markup": title_markup,
        }
        for paragraph_ordinal, paragraph in enumerate(section.paragraphs, start=1):
            paragraph_states[id(paragraph)] = {
                "paragraph_id": f"{section_id}-p{paragraph_ordinal:04d}",
                "paragraph_ordinal": paragraph_ordinal,
                "xpath": paragraph.xpath,
            }
        for child_section in section.child_sections:
            assign_section(child_section, section_id, depth + 1)

    for section in document.sections:
        assign_section(section, None, 1)

    counts: dict[str, Any] = {
        "sections": 0,
        "section_kinds": {},
        "paragraphs": 0,
        "empty_paragraphs": 0,
        "sections_with_titles": 0,
        "inline_markup_spans": 0,
        "direct_speech_confident": 0,
        "direct_speech_uncertain": 0,
        "paragraphs_with_direct_speech": 0,
        "narrator_interruptions_excluded": 0,
        "internal_dashes_merged": 0,
    }
    kind_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    def base_record(
        *,
        record_kind: str,
        display_text: str,
        tokens: list[str],
        section_info: dict[str, Any] | None = None,
        paragraph_info: dict[str, Any] | None = None,
        speech_id: str | None = None,
        speech_ordinal: int | None = None,
        extra_provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        provenance = dict(source_provenance)
        if extra_provenance:
            provenance.update(extra_provenance)
        return {
            "schema": SCHEMA,
            "record_kind": record_kind,
            "section_id": section_info["section_id"] if section_info else None,
            "section_ordinal": section_info["section_ordinal"] if section_info else None,
            "section_kind": section_info["section_kind"] if section_info else None,
            "paragraph_id": paragraph_info["paragraph_id"] if paragraph_info else None,
            "paragraph_ordinal": paragraph_info["paragraph_ordinal"] if paragraph_info else None,
            "speech_id": speech_id,
            "speech_ordinal": speech_ordinal,
            "display_text": display_text,
            "tokens": tokens,
            "provenance": provenance,
        }

    def render_section(section: SectionNode) -> None:
        section_info = section_states[id(section)]
        counts["sections"] += 1
        kind_counts[section_info["section_kind"]] += 1
        if section_info["title_text"].strip():
            counts["sections_with_titles"] += 1
        counts["inline_markup_spans"] += len(section_info["title_markup"])

        provenance_extras: dict[str, Any] = {"element_xpath": section_info["xpath"]}
        if section_info["title_xpath"] is not None:
            provenance_extras["title_xpath"] = section_info["title_xpath"]

        section_record = base_record(
            record_kind="section",
            display_text=section_info["title_text"],
            tokens=normalize_tokens(section_info["title_text"]),
            section_info=section_info,
            extra_provenance=provenance_extras,
        )
        section_record.update({
            "section_depth": section_info["section_depth"],
            "parent_section_id": section_info["parent_section_id"],
            "title_present": section_info["title_xpath"] is not None,
            "paragraph_count": len(section.paragraphs),
            "child_section_ids": [
                section_states[id(child)]["section_id"]
                for child in section.child_sections
            ],
            "inline_markup": section_info["title_markup"],
        })
        records.append(section_record)

        for _, item in section.ordered_children:
            if isinstance(item, SectionNode):
                render_section(item)
            else:
                render_paragraph(section_info, item)

    def render_paragraph(
        section_info: dict[str, Any],
        paragraph: ParagraphNode,
    ) -> None:
        paragraph_info = paragraph_states[id(paragraph)]
        counts["paragraphs"] += 1
        display_text, inline_markup = flatten_element(paragraph.element)
        tokens = normalize_tokens(display_text)
        if not tokens:
            counts["empty_paragraphs"] += 1
        counts["inline_markup_spans"] += len(inline_markup)

        speech_spans, speech_stats = extract_direct_speech(display_text)
        counts["narrator_interruptions_excluded"] += speech_stats[
            "narrator_interruptions_excluded"
        ]
        counts["internal_dashes_merged"] += speech_stats["internal_dashes_merged"]

        speech_records: list[dict[str, Any]] = []
        speech_ids: list[str] = []
        for speech_ordinal, span in enumerate(speech_spans, start=1):
            speech_id = f"{paragraph_info['paragraph_id']}-s{speech_ordinal:03d}"
            speech_ids.append(speech_id)
            if span["status"] == "confident":
                counts["direct_speech_confident"] += 1
            else:
                counts["direct_speech_uncertain"] += 1

            speech_record = base_record(
                record_kind="direct_speech",
                display_text=span["display_text"],
                tokens=span["tokens"],
                section_info=section_info,
                paragraph_info=paragraph_info,
                speech_id=speech_id,
                speech_ordinal=speech_ordinal,
                extra_provenance={
                    "element_xpath": paragraph_info["xpath"],
                    "paragraph_display_text_start": span["start"],
                    "paragraph_display_text_end": span["end"],
                    "offset_unit": "unicode_codepoints",
                },
            )
            speech_record.update({
                "status": span["status"],
                "basis": span["basis"],
            })
            speech_records.append(speech_record)

        if speech_records:
            counts["paragraphs_with_direct_speech"] += 1

        paragraph_record = base_record(
            record_kind="paragraph",
            display_text=display_text,
            tokens=tokens,
            section_info=section_info,
            paragraph_info=paragraph_info,
            extra_provenance={"element_xpath": paragraph_info["xpath"]},
        )
        paragraph_record.update({
            "inline_markup": inline_markup,
            "direct_speech_ids": speech_ids,
        })
        records.append(paragraph_record)
        records.extend(speech_records)

    for section in document.sections:
        render_section(section)

    counts["section_kinds"] = dict(sorted(kind_counts.items()))

    document_record = base_record(
        record_kind="document",
        display_text="",
        tokens=[],
        extra_provenance={"element_xpath": document.root_xpath},
    )
    document_record.update({
        "parser": {
            "name": PARSER_NAME,
            "version": PARSER_VERSION,
            "normalization": NORMALIZATION_ID,
            "dialogue_heuristic": DIALOGUE_HEURISTIC_ID,
        },
        "counts": counts,
    })
    return [document_record, *records]


def build_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    document = records[0]
    return {
        "schema": document["schema"],
        "record_counts": dict(sorted(Counter(r["record_kind"] for r in records).items())),
        "sections": document["counts"]["sections"],
        "section_kinds": document["counts"]["section_kinds"],
        "paragraphs": document["counts"]["paragraphs"],
        "direct_speech_confident": document["counts"]["direct_speech_confident"],
        "direct_speech_uncertain": document["counts"]["direct_speech_uncertain"],
        "paragraphs_with_direct_speech": document["counts"]["paragraphs_with_direct_speech"],
        "narrator_interruptions_excluded": document["counts"]["narrator_interruptions_excluded"],
        "internal_dashes_merged": document["counts"]["internal_dashes_merged"],
        "inline_markup_spans": document["counts"]["inline_markup_spans"],
    }


def summary_json(records: list[dict[str, Any]]) -> str:
    return json.dumps(build_summary(records), ensure_ascii=False, sort_keys=True)


def parse_fb2(
    input_path: str | Path,
    member: str | None = None,
) -> list[dict[str, Any]]:
    root, source_provenance = load_fb2(Path(input_path), member)
    return build_records(root, source_provenance)


def parse_fb2_to_jsonl(
    input_path: str | Path,
    output_path: str = "-",
    member: str | None = None,
) -> list[dict[str, Any]]:
    input_path_obj = Path(input_path)
    if output_path != "-" and Path(output_path).resolve() == input_path_obj.resolve():
        raise InputError("output path must differ from the source FB2 path")
    records = parse_fb2(input_path_obj, member)
    write_jsonl(records, output_path)
    return records
