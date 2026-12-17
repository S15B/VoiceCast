"""Repeatable synthetic fixtures for annotation-library tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zа-я]+(?:_[0-9a-zа-я]+)*", text.casefold().replace("ё", "е"))


def write_tiny_mp3(
    path: Path,
    *,
    seconds: float = 5.0,
    sample_rate: int = 16000,
    frequency: float = 220.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = int(seconds * sample_rate)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libmp3lame", rate=sample_rate)
        stream.cctx.layout = "mono"
        stream.cctx.bit_rate = 64000
        position = 0
        while position < total_samples:
            chunk = min(1600, total_samples - position)
            times = (np.arange(position, position + chunk, dtype=np.float64)) / sample_rate
            waveform = np.sin(2.0 * np.pi * frequency * times)
            samples = (waveform * 8000.0).astype(np.int16).reshape(1, chunk)
            frame = av.AudioFrame.from_ndarray(
                samples,
                format="s16",
                layout="mono",
            )
            frame.sample_rate = sample_rate
            frame.pts = position
            frame.time_base = Fraction(1, sample_rate)
            for packet in stream.encode(frame):
                container.mux(packet)
            position += chunk
        for packet in stream.encode():
            container.mux(packet)
    return path


def write_text_jsonl(path: Path, *, variant: str = "v1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    section_id = "sec-0001"
    p1_id = f"{section_id}-p0001"
    p2_id = f"{section_id}-p0002"
    p3_id = f"{section_id}-p0003"
    s1_id = f"{p2_id}-s001"
    s2_id = f"{p2_id}-s002"

    p1_text = f"Первый абзац варианта {variant}."
    p2_text = f"- Ладно, - сказал он. – Тогда начнём вариант {variant}."
    s1_text = "Ладно,"
    s2_text = f"Тогда начнём вариант {variant}."
    p3_text = f"Третий абзац варианта {variant}."
    s1_start = p2_text.index(s1_text)
    s1_end = s1_start + len(s1_text)
    s2_start = p2_text.index(s2_text)
    s2_end = s2_start + len(s2_text)

    fb2_sha = _sha(f"synthetic-fb2-{variant}")
    source_sha = _sha(f"synthetic-source-{variant}")
    provenance = {
        "archive_member": "synthetic.fb2",
        "fb2_bytes": 2048,
        "fb2_sha256": fb2_sha,
        "source_kind": "zip",
        "source_path": f"/synthetic/{variant}/book.fb2.zip",
        "source_sha256": source_sha,
    }
    schema = "speech-processing.fb2-jsonl.v1"

    def base(record_kind: str, text: str, *, section_ordinal: int | None = 1) -> dict[str, Any]:
        return {
            "schema": schema,
            "record_kind": record_kind,
            "section_id": section_id if record_kind != "document" else None,
            "section_ordinal": section_ordinal if record_kind != "document" else None,
            "section_kind": "story" if record_kind != "document" else None,
            "paragraph_id": None,
            "paragraph_ordinal": None,
            "speech_id": None,
            "speech_ordinal": None,
            "display_text": text,
            "tokens": [] if record_kind == "document" else _tokens(text),
            "provenance": dict(provenance),
        }

    records: list[dict[str, Any]] = []
    document = base("document", "")
    document["section_id"] = None
    document["section_ordinal"] = None
    document["section_kind"] = None
    document["parser"] = {
        "name": "parse_fb2.py",
        "version": "1.0.0",
        "normalization": "synthetic",
        "dialogue_heuristic": "synthetic_v1",
    }
    document["counts"] = {"sections": 1, "paragraphs": 3}
    records.append(document)

    section = base("section", f"Сцена {variant}")
    section.update(
        {
            "section_depth": 1,
            "parent_section_id": None,
            "title_present": True,
            "paragraph_count": 3,
            "child_section_ids": [],
            "inline_markup": [],
        }
    )
    records.append(section)

    p1 = base("paragraph", p1_text)
    p1.update({"paragraph_id": p1_id, "paragraph_ordinal": 1, "direct_speech_ids": [], "inline_markup": []})
    records.append(p1)

    p2 = base("paragraph", p2_text)
    p2.update(
        {
            "paragraph_id": p2_id,
            "paragraph_ordinal": 2,
            "direct_speech_ids": [s1_id, s2_id],
            "inline_markup": [],
        }
    )
    records.append(p2)

    for ordinal, (speech_id, speech_text, start, end) in enumerate(
        [(s1_id, s1_text, s1_start, s1_end), (s2_id, s2_text, s2_start, s2_end)],
        start=1,
    ):
        speech = base("direct_speech", speech_text)
        speech.update(
            {
                "paragraph_id": p2_id,
                "paragraph_ordinal": 2,
                "speech_id": speech_id,
                "speech_ordinal": ordinal,
                "status": "confident",
                "basis": ["leading_dialogue_dash"] if ordinal == 1 else ["resume_after_narrator"],
            }
        )
        speech["provenance"].update(
            {
                "paragraph_display_text_start": start,
                "paragraph_display_text_end": end,
                "offset_unit": "unicode_codepoints",
            }
        )
        records.append(speech)

    p3 = base("paragraph", p3_text)
    p3.update({"paragraph_id": p3_id, "paragraph_ordinal": 3, "direct_speech_ids": [], "inline_markup": []})
    records.append(p3)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return path


def write_two_section_text_jsonl(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = "speech-processing.fb2-jsonl.v1"
    provenance = {
        "archive_member": "two-sections.fb2",
        "fb2_bytes": 4096,
        "fb2_sha256": _sha("two-sections-fb2"),
        "source_kind": "zip",
        "source_path": "/synthetic/two-sections/book.fb2.zip",
        "source_sha256": _sha("two-sections-source"),
    }
    records: list[dict[str, Any]] = [
        {
            "schema": schema,
            "record_kind": "document",
            "display_text": "",
            "tokens": [],
            "parser": {"name": "parse_fb2.py", "version": "1.0.0"},
            "provenance": dict(provenance),
        }
    ]
    for section_ordinal, section_id, text in (
        (1, "sec-0001", "Первый раздел."),
        (2, "sec-0002", "Второй раздел."),
    ):
        records.append(
            {
                "schema": schema,
                "record_kind": "section",
                "section_id": section_id,
                "section_ordinal": section_ordinal,
                "section_kind": "story",
                "display_text": section_id,
                "tokens": [section_id],
                "paragraph_count": 1,
                "title_present": True,
                "provenance": dict(provenance),
            }
        )
        records.append(
            {
                "schema": schema,
                "record_kind": "paragraph",
                "section_id": section_id,
                "section_ordinal": section_ordinal,
                "section_kind": "story",
                "paragraph_id": f"{section_id}-p0001",
                "paragraph_ordinal": 1,
                "display_text": text,
                "tokens": _tokens(text),
                "direct_speech_ids": [],
                "inline_markup": [],
                "provenance": dict(provenance),
            }
        )
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return path


def alignment_rows(
    audio_a: Path,
    audio_b: Path,
    *,
    changed: bool = False,
    not_found_target: str | None = None,
    omit_target: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "target_id": "sec-0001-p0001",
            "target_kind": "paragraph",
            "status": "found",
            "segments": [
                {"audio_file": str(audio_a), "start_sec": 0.5, "end_sec": 2.0}
            ],
            "start_trimmed": True,
            "end_trimmed": False,
        },
        {
            "target_id": "sec-0001-p0002-s001",
            "target_kind": "direct_speech",
            "status": "found",
            "segments": [
                {"audio_file": str(audio_a), "start_sec": 3.0, "end_sec": 5.0},
                {"audio_file": str(audio_b), "start_sec": 0.2, "end_sec": 1.4},
            ],
            "start_trimmed": False,
            "end_trimmed": False,
        },
        {
            "target_id": "sec-0001-p0002-s002",
            "target_kind": "direct_speech",
            "status": "found",
            "segments": [
                {"audio_file": str(audio_b), "start_sec": 1.6, "end_sec": 3.2}
            ],
            "start_trimmed": False,
            "end_trimmed": False,
        },
        {
            "target_id": "sec-0001-p0003",
            "target_kind": "paragraph",
            "status": "not_found",
            "reason": "no_reliable_match",
            "segments": [],
            "start_trimmed": False,
            "end_trimmed": False,
        },
    ]
    if changed:
        for row in rows:
            if row["target_id"] == "sec-0001-p0002-s001":
                row["segments"][0]["end_sec"] = 4.6
                row["start_trimmed"] = True
    if not_found_target is not None:
        for row in rows:
            if row["target_id"] == not_found_target:
                row["status"] = "not_found"
                row["reason"] = "no_reliable_match"
                row["segments"] = []
                row["start_trimmed"] = False
                row["end_trimmed"] = False
    if omit_target is not None:
        rows = [row for row in rows if row["target_id"] != omit_target]
    return rows


def write_alignment_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return path


def write_cast_credits_csv(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        ["source_sheet", "excel_row", "item_index", "credited_person", "raw_item", "clean_label", "matching_key"],
        ["Лист1", "10", "1", "Анна Петрова", " староста деревни", "староста деревни", "староста деревни"],
        ["Лист1", "20", "1", "Борис Иванов", " староста деревни", "староста деревни", "староста деревни"],
        ["Лист1", "10", "2", "Анна Петрова", " матрос", "матрос", "матрос"],
        ["Лист2", "4", "3", "Виктор Сидоров", " Староста деревни (в «Лесу»)", "Староста деревни (в «Лесу»)", "староста деревни (в «лесу»)"],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)
    return path
