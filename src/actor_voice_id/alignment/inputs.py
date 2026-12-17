"""Loading and normalization of book records and ASR documents."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from ..text.normalize import normalize_tokens
from .models import AlignmentError, _AsrToken, _Target


def _record_tokens(record: dict[str, Any]) -> tuple[str, ...]:
    raw = record.get("tokens")
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens.extend(normalize_tokens(raw))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                tokens.extend(normalize_tokens(item))
    if not tokens:
        display_text = record.get("display_text")
        if isinstance(display_text, str):
            tokens.extend(normalize_tokens(display_text))
    return tuple(tokens)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        stream = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise AlignmentError(f"cannot read book JSONL {path}: {exc}") from exc
    with stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AlignmentError(
                    f"{path}: line {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise AlignmentError(
                    f"{path}: line {line_number}: expected a JSON object"
                )
            records.append(record)
    return records


def _load_asr_documents(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AlignmentError(f"{path}: invalid ASR JSON: {exc.msg}") from exc
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        return payload
    raise AlignmentError(f"{path}: expected an ASR JSON object")


def _speech_is_followed_by_narration(
    paragraph: dict[str, Any],
    speech: dict[str, Any],
) -> bool:
    paragraph_text = paragraph.get("display_text")
    provenance = speech.get("provenance")
    if isinstance(paragraph_text, str) and isinstance(provenance, dict):
        end = provenance.get("paragraph_display_text_end")
        if isinstance(end, int) and 0 <= end <= len(paragraph_text):
            return bool(normalize_tokens(paragraph_text[end:]))

    speech_text = speech.get("display_text")
    if isinstance(paragraph_text, str) and isinstance(speech_text, str) and speech_text:
        position = paragraph_text.rfind(speech_text)
        if position >= 0:
            return bool(normalize_tokens(paragraph_text[position + len(speech_text) :]))

    paragraph_tokens = _record_tokens(paragraph)
    speech_tokens = _record_tokens(speech)
    return (
        len(paragraph_tokens) > len(speech_tokens)
        and paragraph_tokens[: len(speech_tokens)] == speech_tokens
    )


def _select_targets(
    book_records: Sequence[dict[str, Any]],
    section_ids: Sequence[str] | None,
) -> tuple[list[_Target], list[str]]:
    section_order: list[str] = []
    seen_sections: set[str] = set()
    paragraphs: list[dict[str, Any]] = []
    speech_by_paragraph: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)

    for record_index, record in enumerate(book_records):
        if not isinstance(record, dict):
            raise AlignmentError("book JSONL records must be objects")
        kind = record.get("record_kind")
        if kind == "section":
            section_id = record.get("section_id")
            if isinstance(section_id, str) and section_id not in seen_sections:
                seen_sections.add(section_id)
                section_order.append(section_id)
        elif kind == "paragraph":
            paragraphs.append(record)
            section_id = record.get("section_id")
            if isinstance(section_id, str) and section_id not in seen_sections:
                seen_sections.add(section_id)
                section_order.append(section_id)
        elif kind == "direct_speech":
            paragraph_id = record.get("paragraph_id")
            section_id = record.get("section_id")
            if isinstance(paragraph_id, str) and paragraph_id:
                speech_by_paragraph[paragraph_id].append((record_index, record))
            if isinstance(section_id, str) and section_id not in seen_sections:
                seen_sections.add(section_id)
                section_order.append(section_id)

    if not section_order:
        raise AlignmentError("book JSONL contains no sections")

    if section_ids is None:
        selected_order = list(section_order)
    else:
        if isinstance(section_ids, str):
            requested = [section_ids]
        else:
            requested = list(section_ids)
        unknown = sorted({sid for sid in requested if sid not in seen_sections})
        if unknown:
            raise AlignmentError(
                "unknown section ID(s): " + ", ".join(unknown)
            )
        selected_set = set(requested)
        selected_order = [sid for sid in section_order if sid in selected_set]

    selected_set = set(selected_order)
    targets: list[_Target] = []
    for paragraph in paragraphs:
        section_id = paragraph.get("section_id")
        if section_id not in selected_set:
            continue
        paragraph_id = paragraph.get("paragraph_id")
        if not isinstance(paragraph_id, str) or not paragraph_id:
            raise AlignmentError("paragraph record has no paragraph_id")

        speech_entries = [
            (index, speech)
            for index, speech in speech_by_paragraph.get(paragraph_id, [])
            if _record_tokens(speech)
        ]
        # Parser spans provide evidence for single-speaker passages.  When a
        # paragraph is interrupted by narration it has multiple continuous
        # speech spans, and each span becomes its own target.  A single span
        # also replaces the paragraph when narration follows the line.
        if speech_entries and (
            len(speech_entries) >= 2
            or _speech_is_followed_by_narration(paragraph, speech_entries[0][1])
        ):
            speech_entries.sort(
                key=lambda item: (
                    item[1].get("speech_ordinal")
                    if isinstance(item[1].get("speech_ordinal"), int)
                    else 10**9,
                    item[0],
                )
            )
            for _, speech in speech_entries:
                speech_id = speech.get("speech_id")
                if not isinstance(speech_id, str) or not speech_id:
                    raise AlignmentError("direct_speech record has no speech_id")
                tokens = _record_tokens(speech)
                if tokens:
                    targets.append(
                        _Target(
                            target_id=speech_id,
                            target_kind="direct_speech",
                            section_id=str(section_id),
                            tokens=tokens,
                        )
                    )
            continue

        tokens = _record_tokens(paragraph)
        if tokens:
            targets.append(
                _Target(
                    target_id=paragraph_id,
                    target_kind="paragraph",
                    section_id=str(section_id),
                    tokens=tokens,
                )
            )

    return targets, selected_order


def _asr_tokens_from_documents(
    asr_documents: Sequence[dict[str, Any]],
) -> list[_AsrToken]:
    tokens: list[_AsrToken] = []
    for file_order, document in enumerate(asr_documents):
        if not isinstance(document, dict):
            raise AlignmentError("each ASR document must be a JSON object")
        source = document.get("source")
        if not isinstance(source, dict) or not isinstance(source.get("path"), str):
            raise AlignmentError("ASR document is missing source.path")
        audio_file = source["path"]
        if not audio_file:
            raise AlignmentError("ASR document has an empty source.path")

        file_end_sec: float | None = None
        probe = source.get("probe")
        if isinstance(probe, dict):
            for key in ("usable_duration_seconds", "container_duration_seconds"):
                value = probe.get(key)
                if (
                    isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and float(value) > 0.0
                ):
                    file_end_sec = float(value)
                    break

        result = document.get("result")
        if isinstance(result, dict):
            words = result.get("words")
        else:
            words = document.get("words")
        if not isinstance(words, list):
            raise AlignmentError(
                f"ASR document for {audio_file} has no result.words list"
            )

        for word_index, word in enumerate(words):
            if not isinstance(word, dict):
                raise AlignmentError(
                    f"ASR document for {audio_file}: word {word_index} is not an object"
                )
            raw_word = word.get("word")
            if not isinstance(raw_word, str):
                raise AlignmentError(
                    f"ASR document for {audio_file}: word {word_index} has no text"
                )
            normalized = normalize_tokens(raw_word)
            if not normalized:
                continue
            start = word.get("start")
            end = word.get("end")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                raise AlignmentError(
                    f"ASR document for {audio_file}: word {word_index} lacks numeric start/end"
                )
            start_sec = float(start)
            end_sec = float(end)
            if not math.isfinite(start_sec) or not math.isfinite(end_sec):
                raise AlignmentError(
                    f"ASR document for {audio_file}: word {word_index} has non-finite time"
                )
            if end_sec < start_sec:
                end_sec = start_sec
            for token in normalized:
                tokens.append(
                    _AsrToken(
                        text=token,
                        audio_file=audio_file,
                        file_order=file_order,
                        word_index=word_index,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        file_end_sec=file_end_sec,
                    )
                )
    return tokens
