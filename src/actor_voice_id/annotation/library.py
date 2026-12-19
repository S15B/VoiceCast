"""SQLite-backed annotation library and alignment importer."""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Sequence

from ..alignment.pipeline import build_summary as build_alignment_summary
from ..artifacts import sha256_file, write_jsonl
from ..audio.source import AudioDecodeError, DependencyError, probe_source_live, source_identity
from ..text.fb2 import InputError
from ..text.parse import parse_fb2
from .models import (
    ANNOTATION_SCHEMA_ID,
    DEFAULT_MANIFESTS_DIR,
    DEFAULT_WORKSPACE,
    MAX_COLLECTION_VOLUMES,
    PREPARATION_RUN_SCHEMA_VERSION,
    QUALITY_FLAG_CATALOG,
    REVIEW_SEGMENT_SOURCES,
    AnnotationError,
    AnnotationImportError,
    AnnotationNotFoundError,
    canonical_json,
    normalize_label,
    normalize_quality_flags,
    normalize_required_text,
    proposal_hash as compute_proposal_hash,
    proposal_payload,
    require_finite_number,
    review_manifest_record,
    save_review_manifest_records,
    save_source_catalog_records,
    sha256_text,
    source_catalog_record,
    stable_actor_id,
    stable_alignment_run_id,
    stable_audio_source_id,
    stable_cast_credit_id,
    stable_cast_snapshot_id,
    stable_clip_id,
    stable_proposal_id,
    stable_preparation_run_id,
    stable_role_id,
    utc_now,
    validate_identifier,
)
from .playback import DEFAULT_CONTEXT_SECONDS, MAX_CONTEXT_SECONDS
from .schema import SCHEMA_VERSION, connect, initialize

try:  # pragma: no cover - platform-dependent file locking
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


_PUBLICATION_LOCKS: dict[str, threading.RLock] = {}
_PUBLICATION_LOCKS_GUARD = threading.Lock()
DEFAULT_PINNED_ROLE_KEYS = (
    "янгфанхофен",
    "бельзедор",
    "майно дегатти",
)
LABEL_COMPLETENESS_FILTERS = (
    "both_present",
    "missing_actor",
    "missing_role",
    "both_missing",
)
REVIEW_STATE_FILTERS = ("reviewed", "unreviewed")
MANUAL_LOCATOR_SECONDS = 20.0


@dataclass(frozen=True)
class QueueFilters:
    """Validated advanced queue filters shared by the library and web UI."""

    volume_id: str | None = None
    story_id: str | None = None
    recording_id: str | None = None
    source_audio_id: str | None = None
    duration_min: float | None = None
    duration_max: float | None = None
    actor_id: str | None = None
    role_id: str | None = None
    review_state: str | None = None
    label_completeness: str | None = None
    quality_flag: str | None = None
    segments_source: str | None = None
    start_trimmed: bool | None = None
    end_trimmed: bool | None = None
    cross_file: bool | None = None

    @property
    def active_count(self) -> int:
        count = sum(
            1
            for value in (
                self.volume_id,
                self.story_id,
                self.recording_id,
                self.source_audio_id,
                self.actor_id,
                self.role_id,
                self.review_state,
                self.label_completeness,
                self.quality_flag,
                self.segments_source,
                self.start_trimmed,
                self.end_trimmed,
                self.cross_file,
            )
            if value not in (None, "")
        )
        if self.duration_min is not None or self.duration_max is not None:
            count += 1
        return count

    def story_parts(self) -> tuple[str | None, str | None]:
        if not self.story_id:
            return None, None
        volume_id, section_id = self.story_id.split(":", 1)
        return volume_id, section_id

    def as_query_params(self) -> dict[str, str]:
        params: dict[str, str] = {}
        for key in (
            "volume_id",
            "story_id",
            "recording_id",
            "source_audio_id",
            "actor_id",
            "role_id",
            "review_state",
            "label_completeness",
            "quality_flag",
            "segments_source",
        ):
            value = getattr(self, key)
            if value:
                params[key] = str(value)
        if self.duration_min is not None:
            params["duration_min"] = format(self.duration_min, ".15g")
        if self.duration_max is not None:
            params["duration_max"] = format(self.duration_max, ".15g")
        if self.start_trimmed is not None:
            params["start_trimmed"] = "1" if self.start_trimmed else "0"
        if self.end_trimmed is not None:
            params["end_trimmed"] = "1" if self.end_trimmed else "0"
        if self.cross_file is not None:
            params["cross_file"] = "1" if self.cross_file else "0"
        return params


def _thread_lock_for(key: str) -> threading.RLock:
    with _PUBLICATION_LOCKS_GUARD:
        lock = _PUBLICATION_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PUBLICATION_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class _LoadedText:
    path: Path
    sha256: str
    size_bytes: int
    text_revision: str
    schema_id: str | None
    parser_name: str | None
    parser_version: str | None
    source_path: str | None
    source_sha256: str | None
    fb2_sha256: str | None
    fb2_bytes: int | None
    sections: dict[str, dict[str, Any]]
    paragraphs: dict[str, dict[str, Any]]
    targets: dict[tuple[str, str], dict[str, Any]]


def _load_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AnnotationImportError(f"input file not found: {path}")
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AnnotationImportError(
                        f"invalid JSON in {path} at line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(record, dict):
                    raise AnnotationImportError(
                        f"expected JSON object in {path} at line {line_number}"
                    )
                records.append(record)
    except OSError as exc:
        raise AnnotationImportError(f"cannot read {path}: {exc}") from exc
    return records


def _parse_text_jsonl(path_value: str | Path) -> _LoadedText:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise AnnotationImportError(f"FB2 JSONL not found: {path}")
    records = _load_json_lines(path)
    document = next(
        (record for record in records if record.get("record_kind") == "document"),
        None,
    )
    schema_id = None
    parser_name = None
    parser_version = None
    if document:
        schema_id = document.get("schema")
        parser = document.get("parser")
        if isinstance(parser, dict):
            parser_name = parser.get("name")
            parser_version = parser.get("version")
    if not schema_id:
        schema_id = next(
            (record.get("schema") for record in records if record.get("schema")),
            None,
        )

    provenance = dict(document.get("provenance") or {}) if document else {}
    if not provenance:
        provenance = next(
            (
                dict(record.get("provenance") or {})
                for record in records
                if record.get("provenance")
            ),
            {},
        )

    sections: dict[str, dict[str, Any]] = {}
    paragraphs: dict[str, dict[str, Any]] = {}
    targets: dict[tuple[str, str], dict[str, Any]] = {}
    speech_records: list[dict[str, Any]] = []
    canonical_records: list[dict[str, Any]] = []

    for record in records:
        kind = record.get("record_kind")
        if kind == "section":
            section_id = record.get("section_id")
            ordinal = record.get("section_ordinal")
            if not isinstance(section_id, str) or not section_id:
                raise AnnotationImportError("FB2 section record is missing section_id")
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise AnnotationImportError(
                    f"FB2 section {section_id} has invalid section_ordinal"
                )
            tokens = record.get("tokens") or []
            sections[section_id] = {
                "section_id": section_id,
                "section_ordinal": ordinal,
                "section_kind": record.get("section_kind"),
                "title": str(record.get("display_text") or ""),
                "title_present": 1 if record.get("title_present") else 0,
                "paragraph_count": int(record.get("paragraph_count") or 0),
                "tokens": tokens if isinstance(tokens, list) else [],
            }
            canonical_records.append(
                {
                    "record_kind": kind,
                    "section_id": section_id,
                    "section_ordinal": ordinal,
                    "section_kind": record.get("section_kind"),
                    "display_text": record.get("display_text") or "",
                    "tokens": tokens if isinstance(tokens, list) else [],
                }
            )
        elif kind == "paragraph":
            paragraph_id = record.get("paragraph_id")
            section_id = record.get("section_id")
            ordinal = record.get("paragraph_ordinal")
            if not isinstance(paragraph_id, str) or not paragraph_id:
                raise AnnotationImportError("FB2 paragraph is missing paragraph_id")
            if not isinstance(section_id, str) or not section_id:
                raise AnnotationImportError(
                    f"FB2 paragraph {paragraph_id} is missing section_id"
                )
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise AnnotationImportError(
                    f"FB2 paragraph {paragraph_id} has invalid paragraph_ordinal"
                )
            display_text = str(record.get("display_text") or "")
            tokens = record.get("tokens") or []
            paragraphs[paragraph_id] = {
                "paragraph_id": paragraph_id,
                "section_id": section_id,
                "paragraph_ordinal": ordinal,
                "display_text": display_text,
                "tokens": tokens if isinstance(tokens, list) else [],
            }
            canonical_records.append(
                {
                    "record_kind": kind,
                    "section_id": section_id,
                    "paragraph_id": paragraph_id,
                    "paragraph_ordinal": ordinal,
                    "display_text": display_text,
                    "tokens": tokens if isinstance(tokens, list) else [],
                }
            )
        elif kind == "direct_speech":
            speech_records.append(record)

    if not sections:
        raise AnnotationImportError(f"FB2 JSONL contains no sections: {path}")

    for section_id, section in sections.items():
        for paragraph in paragraphs.values():
            if paragraph["section_id"] == section_id:
                section["paragraph_count"] = max(
                    section["paragraph_count"], paragraph["paragraph_ordinal"]
                )

    for paragraph_id, paragraph in paragraphs.items():
        if paragraph["section_id"] not in sections:
            raise AnnotationImportError(
                f"FB2 paragraph {paragraph_id} references unknown section "
                f"{paragraph['section_id']}"
            )
        display_text = paragraph["display_text"]
        targets[("paragraph", paragraph_id)] = {
            "target_kind": "paragraph",
            "target_id": paragraph_id,
            "section_id": paragraph["section_id"],
            "paragraph_id": paragraph_id,
            "speech_id": None,
            "speech_ordinal": None,
            "display_text": display_text,
            "tokens": paragraph["tokens"],
            "offset_start": 0,
            "offset_end": len(display_text),
        }

    for record in speech_records:
        speech_id = record.get("speech_id")
        paragraph_id = record.get("paragraph_id")
        section_id = record.get("section_id")
        speech_ordinal = record.get("speech_ordinal")
        if not isinstance(speech_id, str) or not speech_id:
            raise AnnotationImportError("FB2 direct_speech record is missing speech_id")
        if not isinstance(paragraph_id, str) or paragraph_id not in paragraphs:
            raise AnnotationImportError(
                f"FB2 direct_speech {speech_id} references unknown paragraph {paragraph_id}"
            )
        paragraph = paragraphs[paragraph_id]
        if section_id != paragraph["section_id"]:
            raise AnnotationImportError(
                f"FB2 direct_speech {speech_id} has mismatched section_id"
            )
        if isinstance(speech_ordinal, bool) or not isinstance(speech_ordinal, int):
            raise AnnotationImportError(
                f"FB2 direct_speech {speech_id} has invalid speech_ordinal"
            )
        display_text = str(record.get("display_text") or "")
        prov = record.get("provenance") or {}
        start = prov.get("paragraph_display_text_start")
        end = prov.get("paragraph_display_text_end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            found_at = paragraph["display_text"].find(display_text)
            if found_at < 0:
                raise AnnotationImportError(
                    f"FB2 direct_speech {speech_id} has invalid paragraph text offsets"
                )
            start = found_at
            end = found_at + len(display_text)
        if start < 0 or end < start or end > len(paragraph["display_text"]):
            raise AnnotationImportError(
                f"FB2 direct_speech {speech_id} offsets fall outside paragraph text"
            )
        tokens = record.get("tokens") or []
        targets[("direct_speech", speech_id)] = {
            "target_kind": "direct_speech",
            "target_id": speech_id,
            "section_id": section_id,
            "paragraph_id": paragraph_id,
            "speech_id": speech_id,
            "speech_ordinal": speech_ordinal,
            "display_text": display_text,
            "tokens": tokens if isinstance(tokens, list) else [],
            "offset_start": start,
            "offset_end": end,
        }
        canonical_records.append(
            {
                "record_kind": "direct_speech",
                "section_id": section_id,
                "paragraph_id": paragraph_id,
                "speech_id": speech_id,
                "speech_ordinal": speech_ordinal,
                "display_text": display_text,
                "tokens": tokens if isinstance(tokens, list) else [],
                "offset_start": start,
                "offset_end": end,
            }
        )

    source_identity_payload = {
        "fb2_sha256": provenance.get("fb2_sha256"),
        "fb2_bytes": provenance.get("fb2_bytes"),
        "source_sha256": provenance.get("source_sha256"),
        "archive_member": provenance.get("archive_member"),
    }
    revision_payload = {
        "schema_id": schema_id,
        "parser_name": parser_name,
        "parser_version": parser_version,
        "source": source_identity_payload,
        "records": canonical_records,
    }
    text_revision = "txt-" + sha256_text(canonical_json(revision_payload))[:20]

    return _LoadedText(
        path=path,
        sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        text_revision=text_revision,
        schema_id=str(schema_id) if schema_id else None,
        parser_name=str(parser_name) if parser_name else None,
        parser_version=str(parser_version) if parser_version else None,
        source_path=provenance.get("source_path"),
        source_sha256=provenance.get("source_sha256"),
        fb2_sha256=provenance.get("fb2_sha256"),
        fb2_bytes=provenance.get("fb2_bytes"),
        sections=sections,
        paragraphs=paragraphs,
        targets=targets,
    )


def _bool_flag(value: Any, default: bool, field_name: str) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise AnnotationImportError(f"{field_name} must be boolean")
    return value


def _optional_queue_identifier(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return validate_identifier(cleaned, field_name)


def _optional_queue_duration(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        value = cleaned
    if isinstance(value, bool):
        raise AnnotationError(f"{field_name} must be a finite non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AnnotationError(
            f"{field_name} must be a finite non-negative number"
        ) from exc
    if not math.isfinite(number) or number < 0.0:
        raise AnnotationError(f"{field_name} must be a finite non-negative number")
    return number


def _optional_queue_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned in ("1", "true", "yes", "on"):
            return True
        if cleaned in ("0", "false", "no", "off"):
            return False
    raise AnnotationError(f"{field_name} must be boolean")


def normalize_queue_filters(
    *,
    volume_id: Any = None,
    story_id: Any = None,
    recording_id: Any = None,
    source_audio_id: Any = None,
    duration_min: Any = None,
    duration_max: Any = None,
    actor_id: Any = None,
    role_id: Any = None,
    review_state: Any = None,
    label_completeness: Any = None,
    quality_flag: Any = None,
    segments_source: Any = None,
    start_trimmed: Any = None,
    end_trimmed: Any = None,
    cross_file: Any = None,
) -> QueueFilters:
    """Validate and normalize advanced queue filter values."""
    volume_key = _optional_queue_identifier(volume_id, "volume_id")
    recording_key = _optional_queue_identifier(recording_id, "recording_id")
    source_key = _optional_queue_identifier(source_audio_id, "source_audio_id")
    actor_key = _optional_queue_identifier(actor_id, "actor_id")
    role_key = _optional_queue_identifier(role_id, "role_id")

    story_key: str | None = None
    if story_id is not None and str(story_id).strip():
        raw_story = str(story_id).strip()
        parts = raw_story.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise AnnotationError(
                "story_id must combine stable IDs as volume_id:section_id"
            )
        story_volume_id = validate_identifier(parts[0].strip(), "story volume_id")
        story_section_id = validate_identifier(parts[1].strip(), "story section_id")
        story_key = f"{story_volume_id}:{story_section_id}"

    minimum = _optional_queue_duration(duration_min, "duration_min")
    maximum = _optional_queue_duration(duration_max, "duration_max")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise AnnotationError("duration_min must not exceed duration_max")

    completeness: str | None = None
    if label_completeness is not None and str(label_completeness).strip():
        completeness = str(label_completeness).strip()
        if completeness not in LABEL_COMPLETENESS_FILTERS:
            raise AnnotationError(
                "label_completeness must be one of "
                + ", ".join(LABEL_COMPLETENESS_FILTERS)
            )

    review_state_value: str | None = None
    if review_state is not None and str(review_state).strip():
        review_state_value = str(review_state).strip()
        if review_state_value not in REVIEW_STATE_FILTERS:
            raise AnnotationError(
                "review_state must be one of " + ", ".join(REVIEW_STATE_FILTERS)
            )

    quality: str | None = None
    if quality_flag is not None and str(quality_flag).strip():
        quality = str(quality_flag).strip()
        if len(quality) > 128:
            raise AnnotationError("quality_flag is too long (max 128 characters)")

    segments_source_value: str | None = None
    if segments_source is not None and str(segments_source).strip():
        segments_source_value = str(segments_source).strip()
        if segments_source_value not in REVIEW_SEGMENT_SOURCES:
            raise AnnotationError(
                "segments_source must be one of "
                + ", ".join(REVIEW_SEGMENT_SOURCES)
            )

    return QueueFilters(
        volume_id=volume_key,
        story_id=story_key,
        recording_id=recording_key,
        source_audio_id=source_key,
        duration_min=minimum,
        duration_max=maximum,
        actor_id=actor_key,
        role_id=role_key,
        review_state=review_state_value,
        label_completeness=completeness,
        quality_flag=quality,
        segments_source=segments_source_value,
        start_trimmed=_optional_queue_bool(start_trimmed, "start_trimmed"),
        end_trimmed=_optional_queue_bool(end_trimmed, "end_trimmed"),
        cross_file=_optional_queue_bool(cross_file, "cross_file"),
    )


def _validate_alignment_rows(
    alignment_path: Path,
    rows: list[dict[str, Any]],
    loaded_text: _LoadedText,
) -> None:
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=1):
        target_kind = row.get("target_kind")
        target_id = row.get("target_id")
        status = row.get("status")
        if target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationImportError(
                f"{alignment_path}: row {index} has invalid target_kind {target_kind!r}"
            )
        if not isinstance(target_id, str) or not target_id:
            raise AnnotationImportError(
                f"{alignment_path}: row {index} is missing target_id"
            )
        if status not in ("found", "not_found"):
            raise AnnotationImportError(
                f"{alignment_path}: row {index} has invalid status {status!r}"
            )
        key = (target_kind, target_id)
        if key in seen:
            raise AnnotationImportError(
                f"{alignment_path}: duplicate target {target_kind}:{target_id}"
            )
        seen.add(key)
        if key not in loaded_text.targets:
            raise AnnotationImportError(
                f"{alignment_path}: target {target_kind}:{target_id} is not present "
                f"in FB2 revision {loaded_text.text_revision}"
            )
        _bool_flag(row.get("start_trimmed"), False, f"{alignment_path}: row {index} start_trimmed")
        _bool_flag(row.get("end_trimmed"), False, f"{alignment_path}: row {index} end_trimmed")
        if status == "found":
            segments = row.get("segments")
            if not isinstance(segments, list):
                raise AnnotationImportError(
                    f"{alignment_path}: row {index} segments must be a list"
                )
            for segment_index, segment in enumerate(segments, start=1):
                if not isinstance(segment, dict):
                    raise AnnotationImportError(
                        f"{alignment_path}: row {index} segment {segment_index} must be an object"
                    )
                audio_file = segment.get("audio_file")
                if not isinstance(audio_file, str) or not audio_file.strip():
                    raise AnnotationImportError(
                        f"{alignment_path}: row {index} segment {segment_index} is missing audio_file"
                    )
                start = require_finite_number(
                    segment.get("start_sec"),
                    f"{alignment_path}: row {index} segment {segment_index} start_sec",
                )
                end = require_finite_number(
                    segment.get("end_sec"),
                    f"{alignment_path}: row {index} segment {segment_index} end_sec",
                )
                if start < 0.0 or end <= start:
                    raise AnnotationImportError(
                        f"{alignment_path}: row {index} segment {segment_index} requires "
                        "0 <= start_sec < end_sec"
                    )
        elif not isinstance(row.get("reason"), str) or not row.get("reason", "").strip():
            raise AnnotationImportError(
                f"{alignment_path}: row {index} not_found requires a non-empty reason"
            )


def _resolve_audio_path(
    raw_reference: str,
    alignment_path: Path,
    search_dirs: Sequence[Path],
    explicit_by_name: dict[str, Path],
) -> Path:
    raw_path = Path(raw_reference).expanduser()
    candidates: list[Path] = []
    if raw_path.name in explicit_by_name:
        candidates.append(explicit_by_name[raw_path.name])
    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.append(Path.cwd() / raw_path)
        candidates.append(alignment_path.parent / raw_path)
        for directory in search_dirs:
            candidates.append(directory / raw_path)
    for directory in (alignment_path.parent, *search_dirs, Path.cwd()):
        candidates.append(directory / raw_path.name)

    seen: set[str] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate.absolute()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file():
            return resolved
    first = candidates[0] if candidates else (Path.cwd() / raw_path)
    return first.resolve()


def _load_alignment_metadata(
    alignment_path: Path,
    explicit_metadata: str | Path | None,
) -> dict[str, Any] | None:
    metadata_path: Path | None = None
    explicit = explicit_metadata is not None
    if explicit_metadata is not None:
        metadata_path = Path(explicit_metadata).expanduser().resolve()
        if not metadata_path.is_file():
            raise AnnotationImportError(f"alignment metadata not found: {metadata_path}")
    else:
        sidecar_candidates = (
            alignment_path.with_name(alignment_path.name + ".metadata.json"),
            alignment_path.with_suffix(".metadata.json"),
        )
        for candidate in sidecar_candidates:
            if candidate.is_file():
                metadata_path = candidate
                break
        if metadata_path is None:
            sibling = alignment_path.parent / "summary.json"
            metadata_path = sibling if sibling.is_file() else None

    if metadata_path is None:
        return None
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if explicit or metadata_path.name.endswith(".metadata.json"):
            raise AnnotationImportError(
                f"cannot read alignment metadata {metadata_path}: {exc}"
            ) from exc
        return None

    result: dict[str, Any] = {
        "path": str(metadata_path),
        "sha256": sha256_file(metadata_path),
    }
    if not isinstance(data, dict):
        if explicit:
            result["format"] = "explicit"
            result["data"] = data
            return result
        return None

    alignment_sha256 = sha256_file(alignment_path)
    runs = data.get("runs")
    if isinstance(runs, list):
        matching_runs = []
        for run in runs:
            if not isinstance(run, dict):
                continue
            output = run.get("output")
            if not isinstance(output, str):
                continue
            candidate = Path(output)
            if candidate.name != alignment_path.name:
                continue
            expected_sha256 = run.get("output_sha256")
            if isinstance(expected_sha256, str) and expected_sha256 != alignment_sha256:
                raise AnnotationImportError(
                    f"alignment metadata output_sha256 for {alignment_path.name} does not "
                    "match the alignment file"
                )
            matching_runs.append(run)
        if matching_runs:
            result["format"] = "summary"
            result["matching_runs"] = matching_runs
            result["alignment"] = data.get("alignment")
            result["generated_at_utc"] = data.get("generated_at_utc")
            return result
        if explicit:
            result["format"] = "explicit"
            result["data"] = data
            return result
        return None

    output = data.get("output")
    if isinstance(output, dict):
        expected_sha256 = output.get("sha256")
        if isinstance(expected_sha256, str) and expected_sha256 != alignment_sha256:
            raise AnnotationImportError(
                f"alignment metadata output sha256 does not match {alignment_path}"
            )
        result["format"] = "align_sidecar"
        for key in (
            "schema_version",
            "alignment",
            "book",
            "requested_sections",
            "selected_sections",
            "asr_inputs",
            "summary",
            "generated_at_utc",
            "output",
        ):
            if key in data:
                result[key] = data[key]
        return result

    if explicit:
        result["format"] = "explicit"
        result["data"] = data
        return result
    return result


class AnnotationLibrary:
    """Authoritative local annotation workspace backed by SQLite."""

    def __init__(
        self,
        workspace: str | Path = DEFAULT_WORKSPACE,
        manifests_dir: str | Path = DEFAULT_MANIFESTS_DIR,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.db_path = self.workspace / "library.sqlite3"
        self.manifests_dir = Path(manifests_dir).expanduser().resolve()
        self._publication_lock_path = self.workspace / ".publication.lock"
        self._publication_thread_lock = _thread_lock_for(str(self._publication_lock_path))
        role_id_map = initialize(self.db_path)
        self._ensure_default_role_pins()
        if role_id_map:
            self._rewrite_manifest_role_ids(role_id_map)

    def _rewrite_manifest_role_ids(self, role_id_map: dict[str, str]) -> None:
        reviews_dir = self.manifests_dir / "reviews"
        if not reviews_dir.is_dir():
            return
        with self._publication_lock():
            for path in sorted(reviews_dir.glob("*.jsonl")):
                try:
                    records = [
                        json.loads(line)
                        for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                except (OSError, json.JSONDecodeError):
                    continue
                changed = False
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    role_id = record.get("role_id")
                    if isinstance(role_id, str) and role_id in role_id_map:
                        record["role_id"] = role_id_map[role_id]
                        changed = True
                if changed:
                    write_jsonl(records, str(path))

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = connect(self.db_path)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @contextmanager
    def _publication_lock(self) -> Iterator[None]:
        with self._publication_thread_lock:
            lock_file = self._publication_lock_path.open("a+", encoding="utf-8")
            try:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    try:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                lock_file.close()

    def _ensure_default_role_pins(self) -> None:
        with self._connection() as connection:
            initialized = connection.execute(
                "SELECT 1 FROM metadata WHERE key = 'role_pins_initialized'"
            ).fetchone()
            if initialized is not None:
                return
            now = utc_now()
            for order, role_key in enumerate(DEFAULT_PINNED_ROLE_KEYS, start=1):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO pinned_roles(
                        normalized_key, sort_order, pinned_at
                    ) VALUES (?, ?, ?)
                    """,
                    (normalize_label(role_key), order, now),
                )
            connection.execute(
                "INSERT OR IGNORE INTO metadata(key, value) "
                "VALUES ('role_pins_initialized', '1')"
            )

    @staticmethod
    def _replace_segment_source_id(
        segments_json: str,
        old_source_id: str,
        new_source_id: str,
    ) -> tuple[list[dict[str, Any]], str, bool]:
        try:
            segments = json.loads(segments_json)
        except json.JSONDecodeError:
            return [], segments_json, False
        if not isinstance(segments, list):
            return [], segments_json, False
        changed = False
        for segment in segments:
            if (
                isinstance(segment, dict)
                and segment.get("source_audio_id") == old_source_id
            ):
                segment["source_audio_id"] = new_source_id
                changed = True
        return segments, canonical_json(segments), changed

    def _migrate_audio_source_references(
        self,
        connection: sqlite3.Connection,
        old_source_id: str,
        new_source_id: str,
    ) -> None:
        if old_source_id == new_source_id:
            return

        old_part_rows = connection.execute(
            "SELECT recording_id FROM recording_parts WHERE source_audio_id = ?",
            (old_source_id,),
        ).fetchall()
        for row in old_part_rows:
            recording_id = row["recording_id"]
            duplicate = connection.execute(
                "SELECT 1 FROM recording_parts "
                "WHERE recording_id = ? AND source_audio_id = ?",
                (recording_id, new_source_id),
            ).fetchone()
            if duplicate is not None:
                connection.execute(
                    "DELETE FROM recording_parts "
                    "WHERE recording_id = ? AND source_audio_id = ?",
                    (recording_id, old_source_id),
                )
            else:
                connection.execute(
                    "UPDATE recording_parts SET source_audio_id = ? "
                    "WHERE recording_id = ? AND source_audio_id = ?",
                    (new_source_id, recording_id, old_source_id),
                )

        proposal_rows = connection.execute(
            "SELECT * FROM proposals WHERE segments_json LIKE ?",
            (f"%{old_source_id}%",),
        ).fetchall()
        for proposal_row in proposal_rows:
            row = dict(proposal_row)
            segments, new_segments_json, changed = self._replace_segment_source_id(
                row["segments_json"], old_source_id, new_source_id
            )
            if not changed:
                continue
            payload = proposal_payload(
                status=row["status"],
                reason=row["reason"],
                segments=segments,
                start_trimmed=bool(row["start_trimmed"]),
                end_trimmed=bool(row["end_trimmed"]),
            )
            new_hash = compute_proposal_hash(payload)
            new_proposal_id = stable_proposal_id(row["clip_id"], new_hash)
            if new_proposal_id == row["proposal_id"]:
                continue
            existing_target = connection.execute(
                "SELECT 1 FROM proposals WHERE proposal_id = ?",
                (new_proposal_id,),
            ).fetchone()
            if existing_target is None:
                connection.execute(
                    """
                    INSERT INTO proposals(
                        proposal_id, clip_id, status, reason, segments_json,
                        raw_segments_json, start_trimmed, end_trimmed,
                        proposal_hash, first_alignment_run_id,
                        last_alignment_run_id, created_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_proposal_id,
                        row["clip_id"],
                        row["status"],
                        row["reason"],
                        new_segments_json,
                        row["raw_segments_json"],
                        row["start_trimmed"],
                        row["end_trimmed"],
                        new_hash,
                        row["first_alignment_run_id"],
                        row["last_alignment_run_id"],
                        row["created_at"],
                        row["last_seen_at"],
                    ),
                )
            connection.execute(
                "UPDATE alignment_items SET proposal_id = ? WHERE proposal_id = ?",
                (new_proposal_id, row["proposal_id"]),
            )
            connection.execute(
                "UPDATE clips SET current_proposal_id = ? WHERE current_proposal_id = ?",
                (new_proposal_id, row["proposal_id"]),
            )
            connection.execute(
                "UPDATE reviews SET basis_proposal_id = ?, basis_proposal_hash = ? "
                "WHERE basis_proposal_id = ?",
                (new_proposal_id, new_hash, row["proposal_id"]),
            )
            connection.execute(
                "DELETE FROM proposals WHERE proposal_id = ?", (row["proposal_id"],)
            )

        review_rows = connection.execute(
            "SELECT clip_id, segments_json FROM reviews WHERE segments_json LIKE ?",
            (f"%{old_source_id}%",),
        ).fetchall()
        for row in review_rows:
            _, new_segments_json, changed = self._replace_segment_source_id(
                row["segments_json"], old_source_id, new_source_id
            )
            if changed:
                connection.execute(
                    "UPDATE reviews SET segments_json = ? WHERE clip_id = ?",
                    (new_segments_json, row["clip_id"]),
                )

        connection.execute(
            "DELETE FROM audio_sources WHERE source_audio_id = ?",
            (old_source_id,),
        )

    def _resolve_audio_source(
        self,
        connection: sqlite3.Connection,
        raw_reference: str,
        resolved_path: Path,
        cache: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        cache_key = str(resolved_path)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        now = utc_now()
        existing_row = connection.execute(
            """
            SELECT * FROM audio_sources
            WHERE local_path = ?
            ORDER BY
                CASE WHEN content_sha256 IS NOT NULL THEN 0 ELSE 1 END,
                CASE WHEN availability = 'available' THEN 0 ELSE 1 END,
                updated_at DESC
            LIMIT 1
            """,
            (cache_key,),
        ).fetchone()
        existing_data = dict(existing_row) if existing_row is not None else None

        if resolved_path.is_file():
            stat = resolved_path.stat()
            if (
                existing_data is not None
                and existing_data["content_sha256"]
                and existing_data["availability"] != "probe_error"
                and existing_data["size_bytes"] == stat.st_size
                and existing_data["mtime_ns"] == stat.st_mtime_ns
            ):
                connection.execute(
                    "UPDATE audio_sources SET local_path = ?, reference_path = ?, "
                    "file_name = ?, availability = 'available', error_message = NULL, "
                    "updated_at = ? WHERE source_audio_id = ?",
                    (
                        cache_key,
                        raw_reference,
                        resolved_path.name,
                        now,
                        existing_data["source_audio_id"],
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM audio_sources WHERE source_audio_id = ?",
                    (existing_data["source_audio_id"],),
                ).fetchone()
                result = dict(row)
                cache[cache_key] = result
                return result

            identity = source_identity(resolved_path)
            probe = None
            error_message = None
            try:
                probe = probe_source_live(resolved_path)
            except (DependencyError, AudioDecodeError, OSError) as exc:
                error_message = str(exc)
            duration = None
            if probe is not None:
                duration = (
                    probe.usable_duration_seconds
                    if probe.usable_duration_seconds is not None
                    else probe.container_duration_seconds
                )
            availability = "available" if probe is not None else "probe_error"
            content_row = connection.execute(
                "SELECT * FROM audio_sources WHERE content_sha256 = ? LIMIT 1",
                (identity.sha256,),
            ).fetchone()
            content_data = dict(content_row) if content_row is not None else None
            source_audio_id = (
                content_data["source_audio_id"]
                if content_data is not None
                else stable_audio_source_id(identity.sha256, str(resolved_path))
            )
            if (
                existing_data is not None
                and existing_data["content_sha256"] is not None
                and existing_data["content_sha256"] != identity.sha256
            ):
                connection.execute(
                    "UPDATE audio_sources SET availability = 'missing', error_message = ?, "
                    "updated_at = ? WHERE source_audio_id = ?",
                    (
                        f"audio file content changed at {resolved_path}",
                        now,
                        existing_data["source_audio_id"],
                    ),
                )

            connection.execute(
                """
                INSERT INTO audio_sources(
                    source_audio_id, local_path, reference_path, file_name,
                    content_sha256, size_bytes, mtime_ns, duration_seconds,
                    codec_name, sample_rate, channels, layout, stream_time_base,
                    stream_start_time_seconds, origin_seconds,
                    container_duration_seconds, usable_duration_seconds,
                    availability, error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_audio_id) DO UPDATE SET
                    local_path = excluded.local_path,
                    reference_path = excluded.reference_path,
                    file_name = excluded.file_name,
                    content_sha256 = excluded.content_sha256,
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    duration_seconds = excluded.duration_seconds,
                    codec_name = excluded.codec_name,
                    sample_rate = excluded.sample_rate,
                    channels = excluded.channels,
                    layout = excluded.layout,
                    stream_time_base = excluded.stream_time_base,
                    stream_start_time_seconds = excluded.stream_start_time_seconds,
                    origin_seconds = excluded.origin_seconds,
                    container_duration_seconds = excluded.container_duration_seconds,
                    usable_duration_seconds = excluded.usable_duration_seconds,
                    availability = excluded.availability,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    source_audio_id,
                    str(resolved_path),
                    raw_reference,
                    resolved_path.name,
                    identity.sha256,
                    identity.size_bytes,
                    identity.mtime_ns,
                    duration,
                    probe.codec_name if probe else None,
                    probe.sample_rate if probe else None,
                    probe.channels if probe else None,
                    probe.layout if probe else None,
                    probe.stream_time_base if probe else None,
                    probe.stream_start_time_seconds if probe else None,
                    probe.origin_seconds if probe else None,
                    probe.container_duration_seconds if probe else None,
                    probe.usable_duration_seconds if probe else None,
                    availability,
                    error_message,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM audio_sources WHERE source_audio_id = ?",
                (source_audio_id,),
            ).fetchone()
            result = dict(row)

            migrate_old_id: str | None = None
            if existing_data is not None:
                if existing_data["source_audio_id"] != source_audio_id and (
                    existing_data["content_sha256"] is None
                    or existing_data["content_sha256"] == identity.sha256
                ):
                    migrate_old_id = existing_data["source_audio_id"]
            if migrate_old_id is not None:
                self._migrate_audio_source_references(
                    connection, migrate_old_id, source_audio_id
                )
                for cached_key, cached_value in list(cache.items()):
                    if cached_value.get("source_audio_id") == migrate_old_id:
                        cache[cached_key] = result
            cache[cache_key] = result
            return result

        previous = connection.execute(
            """
            SELECT * FROM audio_sources
            WHERE local_path = ? OR reference_path = ?
            ORDER BY
                CASE WHEN local_path = ? THEN 0 ELSE 1 END,
                CASE WHEN content_sha256 IS NOT NULL THEN 0 ELSE 1 END,
                CASE WHEN availability = 'available' THEN 0 ELSE 1 END,
                updated_at DESC
            LIMIT 1
            """,
            (cache_key, raw_reference, cache_key),
        ).fetchone()
        if previous is not None:
            connection.execute(
                "UPDATE audio_sources SET local_path = ?, reference_path = ?, "
                "file_name = ?, availability = 'missing', error_message = ?, "
                "updated_at = ? WHERE source_audio_id = ?",
                (
                    cache_key,
                    raw_reference,
                    resolved_path.name,
                    f"audio file not found: {resolved_path}",
                    now,
                    previous["source_audio_id"],
                ),
            )
            row = connection.execute(
                "SELECT * FROM audio_sources WHERE source_audio_id = ?",
                (previous["source_audio_id"],),
            ).fetchone()
            result = dict(row)
            cache[cache_key] = result
            return result

        source_audio_id = stable_audio_source_id(None, cache_key)
        connection.execute(
            """
            INSERT INTO audio_sources(
                source_audio_id, local_path, reference_path, file_name,
                content_sha256, size_bytes, mtime_ns, duration_seconds,
                availability, error_message, updated_at
            ) VALUES (?, ?, ?, ?, NULL, NULL, NULL, NULL, 'missing', ?, ?)
            ON CONFLICT(source_audio_id) DO UPDATE SET
                local_path = excluded.local_path,
                reference_path = excluded.reference_path,
                file_name = excluded.file_name,
                availability = excluded.availability,
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            (
                source_audio_id,
                cache_key,
                raw_reference,
                resolved_path.name,
                f"audio file not found: {resolved_path}",
                now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM audio_sources WHERE source_audio_id = ?",
            (source_audio_id,),
        ).fetchone()
        result = dict(row)
        cache[cache_key] = result
        return result

    def _current_alignment_part_order(
        self,
        connection: sqlite3.Connection,
        *,
        recording_id: str,
        volume_id: str,
        text_revision: str,
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """
            SELECT pr.segments_json, pr.raw_segments_json
            FROM clips c
            JOIN targets t
              ON t.volume_id = c.volume_id
             AND t.text_revision = c.text_revision
             AND t.target_kind = c.target_kind
             AND t.target_id = c.target_id
            JOIN paragraphs p
              ON p.volume_id = c.volume_id
             AND p.text_revision = c.text_revision
             AND p.paragraph_id = t.paragraph_id
            JOIN sections s
              ON s.volume_id = c.volume_id
             AND s.text_revision = c.text_revision
             AND s.section_id = t.section_id
            JOIN proposals pr ON pr.proposal_id = c.current_proposal_id
            WHERE c.recording_id = ?
              AND c.volume_id = ?
              AND c.text_revision = ?
            ORDER BY
                s.section_ordinal,
                p.paragraph_ordinal,
                CASE WHEN c.target_kind = 'direct_speech'
                     THEN COALESCE(t.speech_ordinal, 0)
                     ELSE 0 END,
                c.clip_id
            """,
            (recording_id, volume_id, text_revision),
        ).fetchall()
        ordered_ids: list[str] = []
        raw_references: dict[str, str] = {}
        for row in rows:
            segments = self._segment_list(row["segments_json"])
            raw_segments = self._segment_list(row["raw_segments_json"])
            for index, segment in enumerate(segments):
                source_audio_id = segment.get("source_audio_id")
                if not isinstance(source_audio_id, str) or not source_audio_id:
                    continue
                if source_audio_id not in raw_references:
                    raw_reference = ""
                    if (
                        index < len(raw_segments)
                        and isinstance(raw_segments[index], dict)
                    ):
                        raw_reference = str(
                            raw_segments[index].get("audio_file") or ""
                        )
                    raw_references[source_audio_id] = raw_reference
                    ordered_ids.append(source_audio_id)

        result: list[dict[str, Any]] = []
        for source_audio_id in ordered_ids:
            source = connection.execute(
                "SELECT * FROM audio_sources WHERE source_audio_id = ?",
                (source_audio_id,),
            ).fetchone()
            if source is None:
                continue
            result.append(
                {
                    "source_audio_id": source_audio_id,
                    "reference_path": raw_references.get(source_audio_id)
                    or source["reference_path"],
                    "local_path": source["local_path"],
                    "content_sha256": source["content_sha256"],
                }
            )
        return result

    @staticmethod
    def _optional_cast_int(
        value: Any,
        field_name: str,
        row_number: int,
    ) -> int | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        try:
            return int(cleaned)
        except ValueError as exc:
            raise AnnotationImportError(
                f"cast CSV row {row_number}: {field_name} must be an integer"
            ) from exc

    @staticmethod
    def _role_select_sql() -> str:
        return """
            SELECT
                r.role_id,
                r.display_name,
                r.normalized_name,
                r.origin,
                r.created_at,
                r.updated_at
            FROM roles r
        """

    def _role_view(self, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["name"] = item["display_name"]
        return item

    @staticmethod
    def _cast_credit_view(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["actor_name"] = item.get("actor_display_name") or item.get("credited_person", "")
        provenance_parts: list[str] = []
        if item.get("source_sheet"):
            provenance_parts.append(str(item["source_sheet"]))
        if item.get("excel_row") is not None:
            provenance_parts.append(f"строка {item['excel_row']}")
        if item.get("item_index") is not None:
            provenance_parts.append(f"п. {item['item_index']}")
        item["provenance"] = " · ".join(provenance_parts) or "—"
        item["is_active"] = bool(item.get("is_active", 0))
        return item

    def import_cast_credits(self, csv_path: str | Path) -> dict[str, Any]:
        path = Path(csv_path).expanduser().resolve()
        if not path.is_file():
            raise AnnotationImportError(f"cast CSV not found: {path}")
        try:
            snapshot_sha256 = sha256_file(path)
            size_bytes = path.stat().st_size
        except OSError as exc:
            raise AnnotationImportError(f"cannot read cast CSV {path}: {exc}") from exc

        prepared: list[dict[str, Any]] = []
        actors: dict[str, str] = {}
        columns: list[str] = []
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise AnnotationImportError("cast CSV has no header row")
                columns = [str(name).strip() for name in reader.fieldnames]
                if "credited_person" not in columns:
                    raise AnnotationImportError(
                        "cast CSV is missing required column: credited_person"
                    )
                if "clean_label" not in columns and "raw_item" not in columns:
                    raise AnnotationImportError(
                        "cast CSV is missing required column: clean_label"
                    )
                seen_credit_ids: set[str] = set()
                for row_number, raw_row in enumerate(reader, start=2):
                    if raw_row is None:
                        continue
                    values = {
                        str(key).strip(): value
                        for key, value in raw_row.items()
                        if key is not None
                    }
                    if not any(
                        isinstance(value, str) and value.strip()
                        for value in values.values()
                    ):
                        continue
                    credited_person = str(values.get("credited_person") or "")
                    normalized_actor = normalize_label(credited_person)
                    if not normalized_actor:
                        raise AnnotationImportError(
                            f"cast CSV row {row_number}: credited_person is required"
                        )
                    raw_item = str(values.get("raw_item") or "")
                    clean_label = str(
                        values.get("clean_label")
                        if values.get("clean_label") is not None
                        else raw_item
                    ).strip()
                    if not clean_label:
                        raise AnnotationImportError(
                            f"cast CSV row {row_number}: clean_label is required"
                        )
                    matching_key = str(values.get("matching_key") or "").strip()
                    if not matching_key:
                        matching_key = normalize_label(clean_label)
                    normalized_key = normalize_label(matching_key)
                    if not normalized_key:
                        raise AnnotationImportError(
                            f"cast CSV row {row_number}: role label cannot be normalized"
                        )
                    source_sheet = str(values.get("source_sheet") or "")
                    excel_row = self._optional_cast_int(
                        values.get("excel_row"), "excel_row", row_number
                    )
                    item_index = self._optional_cast_int(
                        values.get("item_index"), "item_index", row_number
                    )
                    actor_id = stable_actor_id(credited_person)
                    actors.setdefault(actor_id, credited_person)
                    cast_credit_id = stable_cast_credit_id(
                        source_sheet=source_sheet,
                        excel_row=excel_row,
                        item_index=item_index,
                        credited_person=credited_person,
                        raw_item=raw_item,
                    )
                    if cast_credit_id in seen_credit_ids:
                        continue
                    seen_credit_ids.add(cast_credit_id)
                    prepared.append(
                        {
                            "cast_credit_id": cast_credit_id,
                            "actor_id": actor_id,
                            "source_sheet": source_sheet,
                            "excel_row": excel_row,
                            "item_index": item_index,
                            "credited_person": credited_person,
                            "raw_item": raw_item,
                            "clean_label": clean_label,
                            "matching_key": matching_key,
                            "normalized_key": normalized_key,
                        }
                    )
        except AnnotationImportError:
            raise
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            raise AnnotationImportError(f"cannot parse cast CSV {path}: {exc}") from exc

        snapshot_id = stable_cast_snapshot_id(snapshot_sha256)
        now = utc_now()
        actors_created = 0
        actors_existing = 0
        credits_created = 0
        credits_existing = 0
        reimported = False
        import_count = 1
        connection = connect(self.db_path)
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing_snapshot = connection.execute(
                "SELECT import_count FROM cast_snapshots WHERE cast_snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if existing_snapshot is None:
                connection.execute(
                    """
                    INSERT INTO cast_snapshots(
                        cast_snapshot_id, source_path, source_sha256, size_bytes,
                        row_count, columns_json, first_imported_at,
                        last_imported_at, import_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        snapshot_id,
                        str(path),
                        snapshot_sha256,
                        size_bytes,
                        len(prepared),
                        canonical_json(columns),
                        now,
                        now,
                    ),
                )
            else:
                reimported = True
                import_count = int(existing_snapshot["import_count"]) + 1
                connection.execute(
                    """
                    UPDATE cast_snapshots SET
                        source_path = ?, size_bytes = ?, row_count = ?,
                        columns_json = ?, last_imported_at = ?, import_count = ?
                    WHERE cast_snapshot_id = ?
                    """,
                    (
                        str(path),
                        size_bytes,
                        len(prepared),
                        canonical_json(columns),
                        now,
                        import_count,
                        snapshot_id,
                    ),
                )

            for actor_id, display_name in actors.items():
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO actors(
                        actor_id, display_name, normalized_name, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        actor_id,
                        display_name,
                        normalize_label(display_name),
                        now,
                        now,
                    ),
                )
                if cursor.rowcount:
                    actors_created += 1
                else:
                    actors_existing += 1

            existing_credit_ids = {
                row["cast_credit_id"]
                for row in connection.execute(
                    "SELECT cast_credit_id FROM cast_credits"
                ).fetchall()
            }
            connection.execute("UPDATE cast_credits SET is_active = 0")
            for credit in prepared:
                if credit["cast_credit_id"] in existing_credit_ids:
                    credits_existing += 1
                else:
                    credits_created += 1
                connection.execute(
                    """
                    INSERT INTO cast_credits(
                        cast_credit_id, cast_snapshot_id, actor_id, source_sheet,
                        excel_row, item_index, credited_person, raw_item,
                        clean_label, matching_key, normalized_key, is_active,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(cast_credit_id) DO UPDATE SET
                        cast_snapshot_id = excluded.cast_snapshot_id,
                        actor_id = excluded.actor_id,
                        source_sheet = excluded.source_sheet,
                        excel_row = excluded.excel_row,
                        item_index = excluded.item_index,
                        credited_person = excluded.credited_person,
                        raw_item = excluded.raw_item,
                        clean_label = excluded.clean_label,
                        matching_key = excluded.matching_key,
                        normalized_key = excluded.normalized_key,
                        is_active = 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        credit["cast_credit_id"],
                        snapshot_id,
                        credit["actor_id"],
                        credit["source_sheet"],
                        credit["excel_row"],
                        credit["item_index"],
                        credit["credited_person"],
                        credit["raw_item"],
                        credit["clean_label"],
                        credit["matching_key"],
                        credit["normalized_key"],
                        now,
                        now,
                    ),
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        return {
            "snapshot_id": snapshot_id,
            "source_path": str(path),
            "source_sha256": snapshot_sha256,
            "size_bytes": size_bytes,
            "rows": len(prepared),
            "actors_created": actors_created,
            "actors_existing": actors_existing,
            "credits_created": credits_created,
            "credits_existing": credits_existing,
            "role_labels": len({item["normalized_key"] for item in prepared}),
            "reimported": reimported,
            "import_count": import_count,
        }

    def cast_summary(self) -> dict[str, Any]:
        with self._connection() as connection:
            snapshots = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM cast_snapshots ORDER BY last_imported_at DESC, cast_snapshot_id"
                ).fetchall()
            ]
            actor_count = int(
                connection.execute("SELECT COUNT(*) FROM actors").fetchone()[0]
            )
            credits_total = int(
                connection.execute("SELECT COUNT(*) FROM cast_credits").fetchone()[0]
            )
            credits_active = int(
                connection.execute(
                    "SELECT COUNT(*) FROM cast_credits WHERE is_active = 1"
                ).fetchone()[0]
            )
            role_labels = int(
                connection.execute(
                    "SELECT COUNT(DISTINCT normalized_key) FROM cast_credits WHERE is_active = 1"
                ).fetchone()[0]
            )
            roles_total = int(
                connection.execute("SELECT COUNT(*) FROM roles").fetchone()[0]
            )
            pinned_roles = [
                row["normalized_key"]
                for row in connection.execute(
                    "SELECT normalized_key FROM pinned_roles ORDER BY sort_order, normalized_key"
                ).fetchall()
            ]
        for snapshot in snapshots:
            snapshot["columns"] = json.loads(snapshot.pop("columns_json"))
        return {
            "snapshots": snapshots,
            "actors": actor_count,
            "credits_total": credits_total,
            "credits_active": credits_active,
            "role_labels": role_labels,
            "roles": roles_total,
            "pinned_roles": pinned_roles,
        }

    def list_pinned_role_keys(self) -> list[str]:
        with self._connection() as connection:
            return [
                row["normalized_key"]
                for row in connection.execute(
                    "SELECT normalized_key FROM pinned_roles ORDER BY sort_order, normalized_key"
                ).fetchall()
            ]

    def set_role_pin(self, role_key: str, pinned: bool) -> list[str]:
        normalized_key = normalize_label(role_key)
        if not normalized_key:
            raise AnnotationError("role_key is required")
        pinned_flag = _bool_flag(pinned, True, "pinned")
        with self._connection() as connection:
            if pinned_flag:
                exists = connection.execute(
                    "SELECT 1 FROM pinned_roles WHERE normalized_key = ?",
                    (normalized_key,),
                ).fetchone()
                if exists is None:
                    next_order = int(
                        connection.execute(
                            "SELECT COALESCE(MAX(sort_order), 0) + 1 FROM pinned_roles"
                        ).fetchone()[0]
                    )
                    connection.execute(
                        """
                        INSERT INTO pinned_roles(normalized_key, sort_order, pinned_at)
                        VALUES (?, ?, ?)
                        """,
                        (normalized_key, next_order, utc_now()),
                    )
            else:
                connection.execute(
                    "DELETE FROM pinned_roles WHERE normalized_key = ?",
                    (normalized_key,),
                )
            return [
                row["normalized_key"]
                for row in connection.execute(
                    "SELECT normalized_key FROM pinned_roles ORDER BY sort_order, normalized_key"
                ).fetchall()
            ]

    @staticmethod
    def _actor_surname_key(display_name: str) -> str:
        base = re.sub(r"\s*\([^)]*\)\s*$", "", display_name).strip()
        base = base.replace("«", " ").replace("»", " ").replace('"', " ")
        parts = [part for part in re.split(r"\s+", base) if part.strip(" ,")]
        return parts[-1].casefold().replace("ё", "е") if parts else ""

    def _source_priority_actor_ids(
        self,
        connection: sqlite3.Connection,
    ) -> list[str]:
        rows = connection.execute(
            """
            SELECT cc.actor_id, a.display_name,
                   MIN(cc.excel_row) AS first_row,
                   MIN(cc.item_index) AS first_item,
                   MIN(cc.cast_credit_id) AS first_credit
            FROM cast_credits cc
            JOIN actors a ON a.actor_id = cc.actor_id
            WHERE cc.is_active = 1
            GROUP BY cc.actor_id, a.display_name
            ORDER BY CASE WHEN MIN(cc.excel_row) IS NULL THEN 1 ELSE 0 END,
                     MIN(cc.excel_row), MIN(cc.item_index), MIN(cc.cast_credit_id)
            """
        ).fetchall()
        if len(rows) < 20:
            return []
        keys = [
            self._actor_surname_key(str(row["display_name"])) for row in rows
        ]
        best_length = 0
        best_start = 0
        run_start = 0
        for index in range(1, len(keys)):
            if keys[index] < keys[index - 1]:
                run_length = index - run_start
                if run_length > best_length:
                    best_length = run_length
                    best_start = run_start
                run_start = index
        final_length = len(keys) - run_start
        if final_length > best_length:
            best_length = final_length
            best_start = run_start
        if best_length < 10 or best_start == 0:
            return []
        return [str(row["actor_id"]) for row in rows[:best_start]]

    def list_actors(
        self,
        query: str = "",
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT a.actor_id, a.display_name, a.normalized_name,
                           a.created_at, a.updated_at,
                           COUNT(cc.cast_credit_id) AS credit_count
                    FROM actors a
                    LEFT JOIN cast_credits cc
                      ON cc.actor_id = a.actor_id AND cc.is_active = 1
                    GROUP BY a.actor_id
                    """
                ).fetchall()
            ]
            priority_ids = self._source_priority_actor_ids(connection)
        priority_order = {
            actor_id: index for index, actor_id in enumerate(priority_ids)
        }
        for row in rows:
            priority_index = priority_order.get(row["actor_id"])
            row["source_priority"] = priority_index is not None
            row["source_priority_order"] = priority_index
        query_key = normalize_label(query)
        if query_key:
            rows = [
                row
                for row in rows
                if query_key in row["normalized_name"]
            ]

        def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
            normalized = row["normalized_name"]
            priority_rank = 0 if row["source_priority"] else 1
            priority_index = (
                row["source_priority_order"]
                if row["source_priority_order"] is not None
                else 10**9
            )
            if query_key:
                if normalized == query_key:
                    match_rank = 0
                elif normalized.startswith(query_key):
                    match_rank = 1
                else:
                    match_rank = 2
                return (
                    match_rank,
                    priority_rank,
                    priority_index,
                    row["display_name"].casefold(),
                    row["actor_id"],
                )
            if row["source_priority"]:
                return (0, priority_index, "", row["actor_id"])
            return (1, 10**9, row["display_name"].casefold(), row["actor_id"])

        rows.sort(key=sort_key)
        if limit is not None:
            rows = rows[: max(0, int(limit))]
        return rows

    def _fetch_role_rows(self, connection: sqlite3.Connection) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in connection.execute(
                self._role_select_sql()
                + " ORDER BY r.display_name COLLATE NOCASE, r.role_id"
            ).fetchall()
        ]

    def _sort_roles(
        self,
        rows: list[dict[str, Any]],
        *,
        query: str = "",
        volume_id: str | None = None,
        section_id: str | None = None,
        scene_id: str | None = None,
    ) -> list[dict[str, Any]]:
        del volume_id, section_id, scene_id
        query_key = normalize_label(query)

        def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
            normalized = row["normalized_name"]
            if not query_key:
                match_rank = 0
            elif normalized == query_key:
                match_rank = 0
            elif normalized.startswith(query_key):
                match_rank = 1
            else:
                match_rank = 2
            return (
                match_rank,
                row["display_name"].casefold(),
                row["role_id"],
            )

        rows.sort(key=sort_key)
        return rows

    def list_roles(
        self,
        query: str = "",
        *,
        volume_id: str | None = None,
        section_id: str | None = None,
        scene_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = self._fetch_role_rows(connection)
        query_key = normalize_label(query)
        if query_key:
            rows = [row for row in rows if query_key in row["normalized_name"]]
        rows = self._sort_roles(
            rows,
            query=query,
        )
        views = [self._role_view(row) for row in rows]
        if limit is not None:
            views = views[: max(0, int(limit))]
        return views

    def create_role(
        self,
        name: str,
        *,
        scope_kind: str | None = None,
        volume_id: str | None = None,
        section_id: str | None = None,
        scene_id: str | None = None,
    ) -> dict[str, Any]:
        del scope_kind, volume_id, section_id, scene_id
        display_name = normalize_required_text(name, "role name")
        if len(display_name) > 256:
            raise AnnotationError("role name is too long (max 256 characters)")
        normalized_name = normalize_label(display_name)
        if not normalized_name:
            raise AnnotationError("role name cannot be normalized")
        role_id = stable_role_id(normalized_name=normalized_name)
        now = utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO roles(
                    role_id, display_name, normalized_name, origin,
                    created_at, updated_at
                ) VALUES (?, ?, ?, 'manual', ?, ?)
                """,
                (
                    role_id,
                    display_name,
                    normalized_name,
                    now,
                    now,
                ),
            )
            created = bool(cursor.rowcount)
            row = connection.execute(
                self._role_select_sql() + " WHERE r.normalized_name = ?",
                (normalized_name,),
            ).fetchone()
        if row is None:  # pragma: no cover - defensive after insert/select
            raise AnnotationError(f"failed to create role: {role_id}")
        result = self._role_view(row)
        result["created"] = created
        return result

    def _fetch_cast_role_labels(
        self,
        connection: sqlite3.Connection,
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """
            SELECT cc.normalized_key, cc.clean_label, cc.matching_key,
                   cc.cast_credit_id, cc.source_sheet, cc.excel_row,
                   cc.item_index, a.display_name AS actor_name
            FROM cast_credits cc
            JOIN actors a ON a.actor_id = cc.actor_id
            WHERE cc.is_active = 1
            ORDER BY cc.source_sheet, cc.excel_row, cc.item_index, cc.cast_credit_id
            """
        ).fetchall()
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = row["normalized_key"]
            item = grouped.get(key)
            if item is None:
                item = {
                    "normalized_key": key,
                    "name": row["clean_label"],
                    "matching_key": row["matching_key"],
                    "candidate_count": 0,
                    "actor_names": [],
                }
                grouped[key] = item
            item["candidate_count"] += 1
            actor_name = row["actor_name"]
            if actor_name not in item["actor_names"]:
                item["actor_names"].append(actor_name)
        labels = list(grouped.values())
        labels.sort(
            key=lambda item: (
                item["name"].casefold(),
                item["normalized_key"],
            )
        )
        return labels

    def list_cast_role_labels(
        self,
        query: str = "",
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._connection() as connection:
            labels = self._fetch_cast_role_labels(connection)
        query_key = normalize_label(query)
        if query_key:
            labels = [
                item
                for item in labels
                if query_key in item["normalized_key"]
            ]
        if limit is not None:
            labels = labels[: max(0, int(limit))]
        return labels

    def role_picker_options(
        self,
        *,
        volume_id: str | None = None,
        section_id: str | None = None,
        scene_id: str | None = None,
        query: str = "",
    ) -> list[dict[str, Any]]:
        del volume_id, section_id, scene_id
        with self._connection() as connection:
            role_rows = self._fetch_role_rows(connection)
            cast_labels = self._fetch_cast_role_labels(connection)
            pinned_keys = [
                row["normalized_key"]
                for row in connection.execute(
                    "SELECT normalized_key FROM pinned_roles ORDER BY sort_order, normalized_key"
                ).fetchall()
            ]

        query_key = normalize_label(query)
        if query_key:
            role_rows = [
                row for row in role_rows if query_key in row["normalized_name"]
            ]
        role_rows = self._sort_roles(role_rows, query=query)
        saved_views = [self._role_view(row) for row in role_rows]
        saved_keys = {role["normalized_name"] for role in saved_views}

        pinned_order = {
            role_key: index for index, role_key in enumerate(pinned_keys)
        }

        options: list[dict[str, Any]] = []
        for role in saved_views:
            options.append(
                {
                    "value": f"role:{role['role_id']}",
                    "role_id": role["role_id"],
                    "name": role["name"],
                    "normalized_name": role["normalized_name"],
                    "origin": role["origin"],
                    "candidate_count": None,
                }
            )
        for label in cast_labels:
            if label["normalized_key"] in saved_keys:
                continue
            if query_key and query_key not in label["normalized_key"]:
                continue
            options.append(
                {
                    "value": f"cast:{label['normalized_key']}",
                    "role_id": "",
                    "name": label["name"],
                    "normalized_name": label["normalized_key"],
                    "origin": "cast",
                    "candidate_count": label["candidate_count"],
                }
            )
        pinned_options = [
            option
            for option in options
            if option["normalized_name"] in pinned_order
        ]
        rest_options = [
            option
            for option in options
            if option["normalized_name"] not in pinned_order
        ]
        pinned_options.sort(
            key=lambda option: (
                pinned_order[option["normalized_name"]],
                option["name"].casefold(),
                option["value"],
            )
        )
        rest_options.sort(
            key=lambda option: (option["name"].casefold(), option["value"])
        )
        ordered_options = pinned_options + rest_options
        for option in ordered_options:
            option["pinned"] = option["normalized_name"] in pinned_order
            option["pin_order"] = pinned_order.get(option["normalized_name"])
        return ordered_options

    @staticmethod
    def _normalized_limit(limit: int | None, *, default: int | None = None) -> int | None:
        if limit is None:
            return default
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise AnnotationError("limit must be a non-negative integer")
        return limit

    def search_cast_credits(
        self,
        query: str = "",
        *,
        actor_id: str | None = None,
        active_only: bool = True,
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        limit_value = self._normalized_limit(limit)
        sql = """
            SELECT
                cc.cast_credit_id, cc.cast_snapshot_id, cc.actor_id,
                cc.source_sheet, cc.excel_row, cc.item_index,
                cc.credited_person, cc.raw_item, cc.clean_label,
                cc.matching_key, cc.normalized_key, cc.is_active,
                cc.created_at, cc.updated_at,
                a.display_name AS actor_display_name,
                cs.source_path, cs.source_sha256
            FROM cast_credits cc
            JOIN actors a ON a.actor_id = cc.actor_id
            JOIN cast_snapshots cs ON cs.cast_snapshot_id = cc.cast_snapshot_id
        """
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("cc.is_active = 1")
        if actor_id:
            actor_key = validate_identifier(actor_id, "actor_id")
            clauses.append("cc.actor_id = ?")
            params.append(actor_key)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY a.display_name COLLATE NOCASE, cc.excel_row, cc.item_index, cc.cast_credit_id"
        with self._connection() as connection:
            rows = [self._cast_credit_view(row) for row in connection.execute(sql, params).fetchall()]
        query_key = normalize_label(query)
        if query_key:
            rows = [
                row
                for row in rows
                if query_key in row["normalized_key"]
                or query_key in normalize_label(row["actor_name"])
                or query_key in normalize_label(row["raw_item"])
                or query_key in normalize_label(row["source_sheet"])
            ]
        if limit_value is not None:
            rows = rows[:limit_value]
        return rows

    def cast_candidates(
        self,
        *,
        role_id: str | None = None,
        role_name: str | None = None,
        role_key: str | None = None,
        limit: int | None = 100,
    ) -> list[dict[str, Any]]:
        limit_value = self._normalized_limit(limit)
        normalized_key = normalize_label(role_key or role_name or "")
        if role_id:
            role_id = validate_identifier(role_id, "role_id")
            with self._connection() as connection:
                role_row = connection.execute(
                    "SELECT normalized_name FROM roles WHERE role_id = ?",
                    (role_id,),
                ).fetchone()
            if role_row is None:
                raise AnnotationNotFoundError(f"role not found: {role_id}")
            normalized_key = role_row["normalized_name"]
        if not normalized_key:
            return []
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    cc.cast_credit_id, cc.cast_snapshot_id, cc.actor_id,
                    cc.source_sheet, cc.excel_row, cc.item_index,
                    cc.credited_person, cc.raw_item, cc.clean_label,
                    cc.matching_key, cc.normalized_key, cc.is_active,
                    cc.created_at, cc.updated_at,
                    a.display_name AS actor_display_name,
                    cs.source_path, cs.source_sha256
                FROM cast_credits cc
                JOIN actors a ON a.actor_id = cc.actor_id
                JOIN cast_snapshots cs ON cs.cast_snapshot_id = cc.cast_snapshot_id
                WHERE cc.is_active = 1 AND cc.normalized_key = ?
                ORDER BY a.display_name COLLATE NOCASE, cc.excel_row, cc.item_index, cc.cast_credit_id
                """,
                (normalized_key,),
            ).fetchall()
        candidates = [self._cast_credit_view(row) for row in rows]
        if limit_value is not None:
            candidates = candidates[:limit_value]
        return candidates

    @staticmethod
    def _store_loaded_text(
        connection: sqlite3.Connection,
        *,
        volume_id: str,
        collection_id: str,
        volume_number: int,
        volume_title: str,
        loaded_text: _LoadedText,
        now: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO volumes(
                volume_id, collection_id, display_number, title, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(volume_id) DO UPDATE SET
                collection_id = excluded.collection_id,
                display_number = excluded.display_number,
                title = excluded.title,
                updated_at = excluded.updated_at
            """,
            (
                volume_id,
                collection_id,
                volume_number,
                volume_title,
                now,
                now,
            ),
        )
        existing_revision = connection.execute(
            "SELECT * FROM text_revisions WHERE volume_id = ? AND text_revision = ?",
            (volume_id, loaded_text.text_revision),
        ).fetchone()
        if existing_revision is None:
            connection.execute(
                """
                INSERT INTO text_revisions(
                    volume_id, text_revision, is_current, text_jsonl_path,
                    text_jsonl_sha256, text_jsonl_size_bytes, fb2_source_path,
                    fb2_source_sha256, fb2_sha256, fb2_bytes, parser_name,
                    parser_version, schema_id, imported_at
                ) VALUES (?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    volume_id,
                    loaded_text.text_revision,
                    str(loaded_text.path),
                    loaded_text.sha256,
                    loaded_text.size_bytes,
                    loaded_text.source_path,
                    loaded_text.source_sha256,
                    loaded_text.fb2_sha256,
                    loaded_text.fb2_bytes,
                    loaded_text.parser_name,
                    loaded_text.parser_version,
                    loaded_text.schema_id,
                    now,
                ),
            )
        else:
            connection.execute(
                "UPDATE text_revisions SET text_jsonl_path = ?, text_jsonl_sha256 = ?, "
                "text_jsonl_size_bytes = ? WHERE volume_id = ? AND text_revision = ?",
                (
                    str(loaded_text.path),
                    loaded_text.sha256,
                    loaded_text.size_bytes,
                    volume_id,
                    loaded_text.text_revision,
                ),
            )
        connection.execute(
            "UPDATE text_revisions SET is_current = 0 WHERE volume_id = ?",
            (volume_id,),
        )
        connection.execute(
            "UPDATE text_revisions SET is_current = 1 "
            "WHERE volume_id = ? AND text_revision = ?",
            (volume_id, loaded_text.text_revision),
        )

        for section in loaded_text.sections.values():
            connection.execute(
                """
                INSERT OR IGNORE INTO sections(
                    volume_id, text_revision, section_id, section_ordinal,
                    section_kind, title, title_present, paragraph_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    volume_id,
                    loaded_text.text_revision,
                    section["section_id"],
                    section["section_ordinal"],
                    section["section_kind"],
                    section["title"],
                    section["title_present"],
                    section["paragraph_count"],
                ),
            )
        for paragraph in loaded_text.paragraphs.values():
            connection.execute(
                """
                INSERT OR IGNORE INTO paragraphs(
                    volume_id, text_revision, paragraph_id, section_id,
                    paragraph_ordinal, display_text, tokens_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    volume_id,
                    loaded_text.text_revision,
                    paragraph["paragraph_id"],
                    paragraph["section_id"],
                    paragraph["paragraph_ordinal"],
                    paragraph["display_text"],
                    canonical_json(paragraph["tokens"]),
                ),
            )
        for target in loaded_text.targets.values():
            connection.execute(
                """
                INSERT OR IGNORE INTO targets(
                    volume_id, text_revision, target_kind, target_id,
                    section_id, paragraph_id, speech_id, speech_ordinal,
                    display_text, tokens_json, offset_start, offset_end
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    volume_id,
                    loaded_text.text_revision,
                    target["target_kind"],
                    target["target_id"],
                    target["section_id"],
                    target["paragraph_id"],
                    target["speech_id"],
                    target["speech_ordinal"],
                    target["display_text"],
                    canonical_json(target["tokens"]),
                    target["offset_start"],
                    target["offset_end"],
                ),
            )

    def import_volume_text(
        self,
        *,
        volume_id: str,
        volume_number: int,
        volume_title: str | None = None,
        source_path: str | Path,
        member: str | None = None,
        collection_id: str = "pargoronskie_bajki",
    ) -> dict[str, Any]:
        """Parse one FB2 or ZIP source and persist a volume without alignment."""
        volume_id = validate_identifier(volume_id, "volume_id")
        collection_id = validate_identifier(collection_id, "collection_id")
        if isinstance(volume_number, bool) or not isinstance(volume_number, int):
            raise AnnotationError("volume_number must be an integer")
        if not 1 <= volume_number <= MAX_COLLECTION_VOLUMES:
            raise AnnotationError(
                f"volume_number must be between 1 and {MAX_COLLECTION_VOLUMES}"
            )
        volume_title_value = normalize_required_text(
            volume_title if volume_title is not None else volume_id, "volume_title"
        )
        source_path_obj = Path(source_path).expanduser().resolve()
        if not source_path_obj.is_file():
            raise AnnotationImportError(f"FB2 source not found: {source_path_obj}")
        try:
            records = parse_fb2(source_path_obj, member)
        except (InputError, OSError, ValueError) as exc:
            raise AnnotationImportError(f"cannot parse FB2 source {source_path_obj}: {exc}") from exc

        staging_dir = self.workspace / "text" / volume_id
        staging_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".parse-", suffix=".jsonl", dir=staging_dir, delete=False
        ) as staging_file:
            staging_path = Path(staging_file.name)
        try:
            write_jsonl(records, str(staging_path))
            loaded_text = _parse_text_jsonl(staging_path)
            final_path = staging_dir / f"{loaded_text.text_revision}.jsonl"
            if final_path.exists():
                staging_path.unlink(missing_ok=True)
            else:
                staging_path.replace(final_path)
            loaded_text = replace(
                loaded_text,
                path=final_path,
                sha256=sha256_file(final_path),
                size_bytes=final_path.stat().st_size,
            )
        finally:
            staging_path.unlink(missing_ok=True)

        with self._connection() as connection:
            now = utc_now()
            self._store_loaded_text(
                connection,
                volume_id=volume_id,
                collection_id=collection_id,
                volume_number=volume_number,
                volume_title=volume_title_value,
                loaded_text=loaded_text,
                now=now,
            )
            sections = self._section_rows(
                connection, volume_id=volume_id, text_revision=loaded_text.text_revision
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "volume_id": volume_id,
            "volume_number": volume_number,
            "volume_title": volume_title_value,
            "text_revision": loaded_text.text_revision,
            "text_jsonl_path": str(loaded_text.path),
            "text_jsonl_sha256": loaded_text.sha256,
            "sections": sections,
            "paragraphs": len(loaded_text.paragraphs),
            "targets": len(loaded_text.targets),
            "source": {
                "source_path": loaded_text.source_path,
                "source_sha256": loaded_text.source_sha256,
                "fb2_sha256": loaded_text.fb2_sha256,
                "fb2_bytes": loaded_text.fb2_bytes,
            },
        }

    @staticmethod
    def _section_rows(
        connection: sqlite3.Connection,
        *,
        volume_id: str | None = None,
        text_revision: str | None = None,
        current_only: bool = True,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT
                s.volume_id,
                v.display_number AS volume_number,
                v.title AS volume_title,
                s.text_revision,
                s.section_id,
                s.section_ordinal,
                s.section_kind,
                s.title,
                s.title_present,
                s.paragraph_count,
                (SELECT COUNT(*) FROM targets t
                 WHERE t.volume_id = s.volume_id
                   AND t.text_revision = s.text_revision
                   AND t.section_id = s.section_id) AS target_count
            FROM sections s
            JOIN volumes v ON v.volume_id = s.volume_id
            JOIN text_revisions tr
              ON tr.volume_id = s.volume_id
             AND tr.text_revision = s.text_revision
        """
        clauses: list[str] = []
        params: list[Any] = []
        if current_only:
            clauses.append("tr.is_current = 1")
        if volume_id is not None:
            clauses.append("s.volume_id = ?")
            params.append(volume_id)
        if text_revision is not None:
            clauses.append("s.text_revision = ?")
            params.append(text_revision)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY v.display_number, s.section_ordinal, s.volume_id, s.section_id"
        return [
            {
                "volume_id": row["volume_id"],
                "volume_number": row["volume_number"],
                "volume_title": row["volume_title"],
                "text_revision": row["text_revision"],
                "section_id": row["section_id"],
                "section_ordinal": row["section_ordinal"],
                "section_kind": row["section_kind"],
                "title": row["title"],
                "title_present": bool(row["title_present"]),
                "paragraph_count": row["paragraph_count"],
                "target_count": row["target_count"],
            }
            for row in connection.execute(query, params).fetchall()
        ]

    def list_sections(self, *, volume_id: str | None = None) -> list[dict[str, Any]]:
        if volume_id is not None:
            volume_id = validate_identifier(volume_id, "volume_id")
        with self._connection() as connection:
            return self._section_rows(connection, volume_id=volume_id)

    def import_alignment(
        self,
        *,
        volume_id: str,
        volume_number: int,
        text_jsonl: str | Path,
        recording_id: str,
        alignment_jsonl: str | Path | Sequence[str | Path],
        volume_title: str | None = None,
        recording_title: str | None = None,
        recording_sections: Sequence[str] | None = None,
        audio_parts: Sequence[str | Path] | None = None,
        audio_search_dirs: Sequence[str | Path] | None = None,
        alignment_metadata: str | Path | Sequence[str | Path] | None = None,
        collection_id: str = "pargoronskie_bajki",
    ) -> dict[str, Any]:
        volume_id = validate_identifier(volume_id, "volume_id")
        recording_id = validate_identifier(recording_id, "recording_id")
        collection_id = validate_identifier(collection_id, "collection_id")
        if isinstance(volume_number, bool) or not isinstance(volume_number, int):
            raise AnnotationError("volume_number must be an integer")
        if volume_number < 1:
            raise AnnotationError("volume_number must be positive")
        volume_title_value = normalize_required_text(
            volume_title if volume_title is not None else volume_id, "volume_title"
        )
        recording_title_value = normalize_required_text(
            recording_title if recording_title is not None else recording_id,
            "recording_title",
        )

        if isinstance(alignment_jsonl, (str, Path)):
            alignment_paths = [Path(alignment_jsonl)]
        else:
            alignment_paths = [Path(path) for path in alignment_jsonl]
        if not alignment_paths:
            raise AnnotationImportError("at least one alignment JSONL path is required")

        explicit_recording_sections: list[str] | None = None
        if recording_sections is not None:
            explicit_recording_sections = []
            for value in recording_sections:
                cleaned = value.strip()
                if cleaned and cleaned not in explicit_recording_sections:
                    explicit_recording_sections.append(cleaned)

        loaded_text = _parse_text_jsonl(text_jsonl)
        if explicit_recording_sections is not None:
            for section_id in explicit_recording_sections:
                if section_id not in loaded_text.sections:
                    raise AnnotationImportError(
                        f"recording section {section_id!r} is not present in FB2 revision "
                        f"{loaded_text.text_revision}"
                    )

        parsed_alignments: list[tuple[Path, str, int, list[dict[str, Any]]]] = []
        for raw_alignment_path in alignment_paths:
            alignment_path = raw_alignment_path.expanduser().resolve()
            if not alignment_path.is_file():
                raise AnnotationImportError(f"alignment JSONL not found: {alignment_path}")
            rows = _load_json_lines(alignment_path)
            _validate_alignment_rows(alignment_path, rows, loaded_text)
            parsed_alignments.append(
                (
                    alignment_path,
                    sha256_file(alignment_path),
                    alignment_path.stat().st_size,
                    rows,
                )
            )

        alignment_metadata_paths: list[str | Path | None] = [None] * len(parsed_alignments)
        if alignment_metadata is not None:
            if isinstance(alignment_metadata, str) and "\n" in alignment_metadata:
                metadata_items: list[str | Path] = [
                    line.strip()
                    for line in alignment_metadata.splitlines()
                    if line.strip()
                ]
            elif isinstance(alignment_metadata, (str, Path)):
                metadata_items = [alignment_metadata]
            else:
                metadata_items = [
                    item for item in alignment_metadata if str(item).strip()
                ]
            if len(metadata_items) != len(parsed_alignments):
                raise AnnotationImportError(
                    "alignment_metadata must provide one path per alignment file "
                    f"({len(metadata_items)} provided, {len(parsed_alignments)} alignment files)"
                )
            alignment_metadata_paths = metadata_items

        explicit_part_paths: list[tuple[str, Path]] = []
        explicit_by_name: dict[str, Path] = {}
        search_dirs: list[Path] = []
        if audio_search_dirs:
            search_dirs.extend(Path(value).expanduser().resolve() for value in audio_search_dirs)
        if audio_parts:
            for part in audio_parts:
                part_path = Path(part).expanduser()
                if not part_path.is_absolute():
                    part_path = (Path.cwd() / part_path).resolve()
                else:
                    part_path = part_path.resolve()
                explicit_part_paths.append((str(part), part_path))
                explicit_by_name[part_path.name] = part_path
                if part_path.parent not in search_dirs:
                    search_dirs.append(part_path.parent)

        processed_summaries: list[dict[str, Any]] = []
        total_rows = 0
        total_found = 0
        total_not_found = 0
        total_segments = 0
        clips_created = 0
        clips_existing = 0
        proposals_created = 0
        proposals_unchanged = 0
        changed_reviewed: set[str] = set()
        audio_cache: dict[str, dict[str, Any]] = {}
        inferred_section_ids: list[str] = []

        with self._connection() as connection:
            now = utc_now()
            self._store_loaded_text(
                connection,
                volume_id=volume_id,
                collection_id=collection_id,
                volume_number=volume_number,
                volume_title=volume_title_value,
                loaded_text=loaded_text,
                now=now,
            )

            existing_recording = connection.execute(
                "SELECT * FROM recordings WHERE recording_id = ?", (recording_id,)
            ).fetchone()
            if existing_recording is not None and existing_recording["volume_id"] != volume_id:
                raise AnnotationImportError(
                    f"recording {recording_id} is already associated with volume "
                    f"{existing_recording['volume_id']}"
                )
            if existing_recording is None:
                connection.execute(
                    "INSERT INTO recordings(recording_id, volume_id, title, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (recording_id, volume_id, recording_title_value, now, now),
                )
            else:
                connection.execute(
                    "UPDATE recordings SET title = ?, updated_at = ? WHERE recording_id = ?",
                    (recording_title_value, now, recording_id),
                )

            explicit_part_entries: list[tuple[str, str]] = []
            explicit_part_source_ids: set[str] = set()
            for raw_reference, resolved_path in explicit_part_paths:
                source_row = self._resolve_audio_source(
                    connection, raw_reference, resolved_path, audio_cache
                )
                if source_row["source_audio_id"] not in explicit_part_source_ids:
                    explicit_part_source_ids.add(source_row["source_audio_id"])
                    explicit_part_entries.append((source_row["source_audio_id"], raw_reference))

            for alignment_index, (
                alignment_path,
                alignment_sha256,
                alignment_size_bytes,
                rows,
            ) in enumerate(parsed_alignments):
                row_section_ids = sorted(
                    {
                        loaded_text.targets[(row["target_kind"], row["target_id"])][
                            "section_id"
                        ]
                        for row in rows
                    },
                    key=lambda section_id: loaded_text.sections[section_id]["section_ordinal"],
                )
                if explicit_recording_sections is not None:
                    unmapped_sections = [
                        section_id
                        for section_id in row_section_ids
                        if section_id not in explicit_recording_sections
                    ]
                    if unmapped_sections:
                        raise AnnotationImportError(
                            f"alignment contains section(s) not mapped to recording {recording_id}: "
                            + ", ".join(unmapped_sections)
                        )
                for section_id in row_section_ids:
                    if section_id not in inferred_section_ids:
                        inferred_section_ids.append(section_id)

                alignment_run_id = stable_alignment_run_id(
                    volume_id=volume_id,
                    text_revision=loaded_text.text_revision,
                    recording_id=recording_id,
                    selected_sections=row_section_ids,
                    alignment_sha256=alignment_sha256,
                )
                alignment_summary = build_alignment_summary(rows)
                alignment_summary["selected_sections"] = row_section_ids
                metadata_payload = _load_alignment_metadata(
                    alignment_path,
                    alignment_metadata_paths[alignment_index],
                )
                existing_run = connection.execute(
                    "SELECT * FROM alignment_runs WHERE alignment_run_id = ?",
                    (alignment_run_id,),
                ).fetchone()
                if existing_run is None:
                    connection.execute(
                        """
                        INSERT INTO alignment_runs(
                            alignment_run_id, volume_id, text_revision, recording_id,
                            alignment_file_path, alignment_sha256, alignment_size_bytes,
                            alignment_metadata_json, selected_section_ids_json,
                            summary_json, first_imported_at, last_imported_at, import_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                        """,
                        (
                            alignment_run_id,
                            volume_id,
                            loaded_text.text_revision,
                            recording_id,
                            str(alignment_path),
                            alignment_sha256,
                            alignment_size_bytes,
                            canonical_json(metadata_payload) if metadata_payload else None,
                            canonical_json(row_section_ids),
                            canonical_json(alignment_summary),
                            now,
                            now,
                        ),
                    )
                else:
                    connection.execute(
                        "UPDATE alignment_runs SET alignment_file_path = ?, "
                        "alignment_metadata_json = COALESCE(?, alignment_metadata_json), "
                        "last_imported_at = ?, "
                        "import_count = import_count + 1 WHERE alignment_run_id = ?",
                        (
                            str(alignment_path),
                            canonical_json(metadata_payload) if metadata_payload else None,
                            now,
                            alignment_run_id,
                        ),
                    )

                run_clip_ids: list[str] = []
                run_found = 0
                run_not_found = 0
                run_segments = 0
                for row_index, row in enumerate(rows):
                    target_kind = row["target_kind"]
                    target_id = row["target_id"]
                    target = loaded_text.targets[(target_kind, target_id)]
                    status = row["status"]
                    reason = row.get("reason") if status == "not_found" else None
                    start_trimmed = _bool_flag(
                        row.get("start_trimmed"), False, "start_trimmed"
                    )
                    end_trimmed = _bool_flag(row.get("end_trimmed"), False, "end_trimmed")
                    raw_segments = list(row.get("segments") or []) if status == "found" else []
                    normalized_segments: list[dict[str, Any]] = []
                    if status == "found":
                        run_found += 1
                        for segment in raw_segments:
                            raw_reference = segment["audio_file"]
                            resolved_path = _resolve_audio_path(
                                raw_reference,
                                alignment_path,
                                search_dirs,
                                explicit_by_name,
                            )
                            source_row = self._resolve_audio_source(
                                connection,
                                raw_reference,
                                resolved_path,
                                audio_cache,
                            )
                            normalized_segments.append(
                                {
                                    "source_audio_id": source_row["source_audio_id"],
                                    "start_sec": float(segment["start_sec"]),
                                    "end_sec": float(segment["end_sec"]),
                                }
                            )
                        run_segments += len(normalized_segments)
                    else:
                        run_not_found += 1

                    clip_id = stable_clip_id(
                        volume_id=volume_id,
                        text_revision=loaded_text.text_revision,
                        recording_id=recording_id,
                        target_kind=target_kind,
                        target_id=target_id,
                    )
                    payload = proposal_payload(
                        status=status,
                        reason=reason,
                        segments=normalized_segments,
                        start_trimmed=start_trimmed,
                        end_trimmed=end_trimmed,
                    )
                    p_hash = compute_proposal_hash(payload)
                    proposal_id = stable_proposal_id(clip_id, p_hash)
                    run_clip_ids.append(clip_id)

                    existing_clip = connection.execute(
                        "SELECT clip_id, current_proposal_id FROM clips WHERE clip_id = ?",
                        (clip_id,),
                    ).fetchone()
                    if existing_clip is None:
                        connection.execute(
                            """
                            INSERT INTO clips(
                                clip_id, volume_id, text_revision, recording_id,
                                target_kind, target_id, first_alignment_run_id,
                                last_alignment_run_id, current_proposal_id,
                                latest_state, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                            """,
                            (
                                clip_id,
                                volume_id,
                                loaded_text.text_revision,
                                recording_id,
                                target_kind,
                                target_id,
                                alignment_run_id,
                                alignment_run_id,
                                status,
                                now,
                                now,
                            ),
                        )
                        clips_created += 1
                    else:
                        clips_existing += 1

                    insert_proposal = connection.execute(
                        """
                        INSERT OR IGNORE INTO proposals(
                            proposal_id, clip_id, status, reason, segments_json,
                            raw_segments_json, start_trimmed, end_trimmed,
                            proposal_hash, first_alignment_run_id,
                            last_alignment_run_id, created_at, last_seen_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            proposal_id,
                            clip_id,
                            status,
                            reason,
                            canonical_json(normalized_segments),
                            canonical_json(raw_segments),
                            1 if start_trimmed else 0,
                            1 if end_trimmed else 0,
                            p_hash,
                            alignment_run_id,
                            alignment_run_id,
                            now,
                            now,
                        ),
                    )
                    if insert_proposal.rowcount:
                        proposals_created += 1
                    else:
                        proposals_unchanged += 1
                        connection.execute(
                            "UPDATE proposals SET last_alignment_run_id = ?, "
                            "last_seen_at = ? WHERE proposal_id = ?",
                            (alignment_run_id, now, proposal_id),
                        )
                    connection.execute(
                        """
                        INSERT INTO alignment_items(
                            alignment_run_id, clip_id, proposal_id, source_row_index
                        ) VALUES (?, ?, ?, ?)
                        ON CONFLICT(alignment_run_id, clip_id) DO UPDATE SET
                            proposal_id = excluded.proposal_id,
                            source_row_index = excluded.source_row_index
                        """,
                        (alignment_run_id, clip_id, proposal_id, row_index),
                    )
                    connection.execute(
                        "UPDATE clips SET current_proposal_id = ?, latest_state = ?, "
                        "last_alignment_run_id = ?, updated_at = ? WHERE clip_id = ?",
                        (proposal_id, status, alignment_run_id, now, clip_id),
                    )
                    review_row = connection.execute(
                        "SELECT basis_proposal_id FROM reviews WHERE clip_id = ?",
                        (clip_id,),
                    ).fetchone()
                    if review_row is not None and review_row["basis_proposal_id"] != proposal_id:
                        changed_reviewed.add(clip_id)

                if row_section_ids:
                    run_clip_set = set(run_clip_ids)
                    placeholders = ",".join("?" for _ in row_section_ids)
                    existing_scope_clips = connection.execute(
                        f"""
                        SELECT c.clip_id
                        FROM clips c
                        JOIN targets t
                          ON t.volume_id = c.volume_id
                         AND t.text_revision = c.text_revision
                         AND t.target_kind = c.target_kind
                         AND t.target_id = c.target_id
                        WHERE c.volume_id = ?
                          AND c.text_revision = ?
                          AND c.recording_id = ?
                          AND t.section_id IN ({placeholders})
                        """,
                        (volume_id, loaded_text.text_revision, recording_id, *row_section_ids),
                    ).fetchall()
                    for clip_row in existing_scope_clips:
                        if clip_row["clip_id"] in run_clip_set:
                            continue
                        connection.execute(
                            "UPDATE clips SET latest_state = 'absent', "
                            "last_alignment_run_id = ?, updated_at = ? WHERE clip_id = ?",
                            (alignment_run_id, now, clip_row["clip_id"]),
                        )

                total_rows += len(rows)
                total_found += run_found
                total_not_found += run_not_found
                total_segments += run_segments
                processed_summaries.append(
                    {
                        "alignment_run_id": alignment_run_id,
                        "alignment_file": str(alignment_path),
                        "alignment_sha256": alignment_sha256,
                        "rows": len(rows),
                        "found": run_found,
                        "not_found": run_not_found,
                        "segments": run_segments,
                        "selected_sections": row_section_ids,
                        "summary": alignment_summary,
                    }
                )

            if explicit_recording_sections is not None:
                recording_section_ids = list(explicit_recording_sections)
                connection.execute(
                    "DELETE FROM recording_sections WHERE recording_id = ? "
                    "AND volume_id = ? AND text_revision = ?",
                    (recording_id, volume_id, loaded_text.text_revision),
                )
            else:
                existing_sections = [
                    row["section_id"]
                    for row in connection.execute(
                        "SELECT section_id FROM recording_sections WHERE recording_id = ? "
                        "AND volume_id = ? AND text_revision = ? ORDER BY position",
                        (recording_id, volume_id, loaded_text.text_revision),
                    ).fetchall()
                ]
                recording_section_ids = list(existing_sections)
                for section_id in inferred_section_ids:
                    if section_id not in recording_section_ids:
                        recording_section_ids.append(section_id)
            recording_section_ids.sort(
                key=lambda section_id: loaded_text.sections[section_id]["section_ordinal"]
            )
            for position, section_id in enumerate(recording_section_ids, start=1):
                connection.execute(
                    """
                    INSERT INTO recording_sections(
                        recording_id, volume_id, text_revision, section_id, position
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(recording_id, volume_id, text_revision, section_id)
                    DO UPDATE SET position = excluded.position
                    """,
                    (
                        recording_id,
                        volume_id,
                        loaded_text.text_revision,
                        section_id,
                        position,
                    ),
                )

            alignment_parts = self._current_alignment_part_order(
                connection,
                recording_id=recording_id,
                volume_id=volume_id,
                text_revision=loaded_text.text_revision,
            )
            existing_parts: list[dict[str, Any]] = []
            for row in connection.execute(
                """
                SELECT rp.source_audio_id, rp.reference_path,
                       a.local_path, a.content_sha256
                FROM recording_parts rp
                LEFT JOIN audio_sources a
                  ON a.source_audio_id = rp.source_audio_id
                WHERE rp.recording_id = ?
                ORDER BY rp.position
                """,
                (recording_id,),
            ).fetchall():
                local_path = row["local_path"]
                if local_path:
                    refreshed = self._resolve_audio_source(
                        connection,
                        row["reference_path"],
                        Path(local_path),
                        audio_cache,
                    )
                    existing_parts.append(
                        {
                            "source_audio_id": refreshed["source_audio_id"],
                            "reference_path": row["reference_path"]
                            or refreshed["reference_path"],
                            "local_path": refreshed["local_path"],
                            "content_sha256": refreshed["content_sha256"],
                        }
                    )
                else:
                    existing_parts.append(
                        {
                            "source_audio_id": row["source_audio_id"],
                            "reference_path": row["reference_path"],
                            "local_path": None,
                            "content_sha256": row["content_sha256"],
                        }
                    )
            explicit_parts: list[dict[str, Any]] = []
            for source_audio_id, reference_path in explicit_part_entries:
                source = connection.execute(
                    "SELECT local_path, content_sha256 FROM audio_sources "
                    "WHERE source_audio_id = ?",
                    (source_audio_id,),
                ).fetchone()
                explicit_parts.append(
                    {
                        "source_audio_id": source_audio_id,
                        "reference_path": reference_path,
                        "local_path": source["local_path"] if source else None,
                        "content_sha256": source["content_sha256"] if source else None,
                    }
                )

            ordered_candidates = [
                *(explicit_parts if audio_parts else []),
                *alignment_parts,
                *existing_parts,
            ]
            desired_parts: list[dict[str, Any]] = []
            index_by_source: dict[str, int] = {}
            index_by_path: dict[str, int] = {}
            for candidate in ordered_candidates:
                source_audio_id = candidate["source_audio_id"]
                local_path = candidate.get("local_path")
                logical_path = str(Path(local_path).resolve()) if local_path else None
                index = index_by_source.get(source_audio_id)
                if index is None and logical_path is not None:
                    index = index_by_path.get(logical_path)
                if index is not None:
                    current = desired_parts[index]
                    if not current.get("content_sha256") and candidate.get("content_sha256"):
                        desired_parts[index] = candidate
                        index_by_source[source_audio_id] = index
                        if logical_path is not None:
                            index_by_path[logical_path] = index
                    continue
                index = len(desired_parts)
                desired_parts.append(candidate)
                index_by_source[source_audio_id] = index
                if logical_path is not None:
                    index_by_path[logical_path] = index
            connection.execute(
                "DELETE FROM recording_parts WHERE recording_id = ?", (recording_id,)
            )
            for position, part in enumerate(desired_parts, start=1):
                connection.execute(
                    "INSERT INTO recording_parts("
                    "recording_id, position, source_audio_id, reference_path) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        recording_id,
                        position,
                        part["source_audio_id"],
                        part["reference_path"],
                    ),
                )

        return {
            "schema_version": SCHEMA_VERSION,
            "volume_id": volume_id,
            "volume_number": volume_number,
            "text_revision": loaded_text.text_revision,
            "recording_id": recording_id,
            "alignment_runs": processed_summaries,
            "rows": total_rows,
            "found": total_found,
            "not_found": total_not_found,
            "segments": total_segments,
            "clips_created": clips_created,
            "clips_existing": clips_existing,
            "proposals_created": proposals_created,
            "proposals_unchanged": proposals_unchanged,
            "changed_reviewed_proposals": len(changed_reviewed),
            "audio_sources": list(audio_cache.values()),
        }

    def _configure_recording_locked(
        self,
        connection: sqlite3.Connection,
        *,
        volume_id: str,
        recording_id: str,
        recording_title: str | None,
        section_ids: Sequence[str],
        audio_parts: Sequence[str | Path],
        text_revision: str | None = None,
        protect_existing_parts: bool = True,
    ) -> dict[str, Any]:
        volume_id = validate_identifier(volume_id, "volume_id")
        recording_id = validate_identifier(recording_id, "recording_id")
        recording_title_value = normalize_required_text(
            recording_title if recording_title is not None else recording_id,
            "recording_title",
        )
        volume_row = connection.execute(
            "SELECT * FROM volumes WHERE volume_id = ?", (volume_id,)
        ).fetchone()
        if volume_row is None:
            raise AnnotationNotFoundError(f"volume not found: {volume_id}")
        if text_revision is None:
            revision_row = connection.execute(
                "SELECT text_revision, text_jsonl_path FROM text_revisions "
                "WHERE volume_id = ? AND is_current = 1",
                (volume_id,),
            ).fetchone()
        else:
            revision_row = connection.execute(
                "SELECT text_revision, text_jsonl_path FROM text_revisions "
                "WHERE volume_id = ? AND text_revision = ?",
                (volume_id, text_revision),
            ).fetchone()
        if revision_row is None:
            raise AnnotationNotFoundError(
                f"text revision not found for volume {volume_id}: {text_revision or 'current'}"
            )
        resolved_text_revision = str(revision_row["text_revision"])
        text_jsonl_path = str(revision_row["text_jsonl_path"])

        cleaned_sections: list[str] = []
        for raw_section in section_ids:
            if not isinstance(raw_section, str) or not raw_section.strip():
                continue
            cleaned = raw_section.strip()
            if cleaned not in cleaned_sections:
                cleaned_sections.append(cleaned)
        if not cleaned_sections:
            raise AnnotationError("at least one section must be mapped to the recording")
        section_rows = connection.execute(
            "SELECT section_id, section_ordinal, title, section_kind, paragraph_count "
            "FROM sections WHERE volume_id = ? AND text_revision = ?",
            (volume_id, resolved_text_revision),
        ).fetchall()
        sections_by_id = {row["section_id"]: dict(row) for row in section_rows}
        unknown_sections = [
            section_id for section_id in cleaned_sections if section_id not in sections_by_id
        ]
        if unknown_sections:
            raise AnnotationImportError(
                f"recording section(s) not present in FB2 revision "
                f"{resolved_text_revision}: {', '.join(unknown_sections)}"
            )
        ordered_section_ids = sorted(
            cleaned_sections,
            key=lambda section_id: sections_by_id[section_id]["section_ordinal"],
        )

        if isinstance(audio_parts, (str, bytes)) or not isinstance(audio_parts, Sequence):
            raise AnnotationError("audio_parts must be a list of local MP3 paths")
        raw_parts = [str(part).strip() for part in audio_parts if str(part).strip()]
        if not raw_parts:
            raise AnnotationError("at least one MP3 part is required")

        existing_recording = connection.execute(
            "SELECT * FROM recordings WHERE recording_id = ?", (recording_id,)
        ).fetchone()
        if existing_recording is not None and existing_recording["volume_id"] != volume_id:
            raise AnnotationImportError(
                f"recording {recording_id} is already associated with volume "
                f"{existing_recording['volume_id']}"
            )

        audio_cache: dict[str, dict[str, Any]] = {}
        resolved_parts: list[dict[str, Any]] = []
        seen_sources: set[str] = set()
        for position, raw_reference in enumerate(raw_parts, start=1):
            part_path = Path(raw_reference).expanduser()
            if not part_path.is_absolute():
                part_path = (Path.cwd() / part_path).resolve()
            else:
                part_path = part_path.resolve()
            if not part_path.is_file():
                raise AnnotationError(f"MP3 part not found: {part_path}")
            source = self._resolve_audio_source(
                connection, raw_reference, part_path, audio_cache
            )
            if source.get("availability") != "available":
                detail = source.get("error_message") or source.get("availability")
                raise AnnotationError(
                    f"cannot use MP3 part {part_path.name}: {detail}"
                )
            duration = self._part_duration(source)
            if duration is None:
                raise AnnotationError(
                    f"MP3 part {part_path.name} has no usable duration"
                )
            source_id = str(source["source_audio_id"])
            if source_id in seen_sources:
                raise AnnotationError(
                    f"MP3 part {part_path.name} duplicates source {source_id}"
                )
            seen_sources.add(source_id)
            resolved_parts.append(
                {
                    "position": position,
                    "path": str(part_path),
                    "reference_path": raw_reference,
                    "file_name": part_path.name,
                    "source_audio_id": source_id,
                    "content_sha256": source.get("content_sha256"),
                    "duration_seconds": duration,
                    "availability": source.get("availability"),
                }
            )

        if protect_existing_parts and existing_recording is not None:
            existing_part_rows = connection.execute(
                "SELECT source_audio_id FROM recording_parts WHERE recording_id = ? "
                "ORDER BY position",
                (recording_id,),
            ).fetchall()
            existing_part_ids = [row["source_audio_id"] for row in existing_part_rows]
            new_part_ids = [part["source_audio_id"] for part in resolved_parts]
            has_clips = connection.execute(
                "SELECT 1 FROM clips WHERE recording_id = ? LIMIT 1",
                (recording_id,),
            ).fetchone() is not None
            if has_clips and existing_part_ids and existing_part_ids != new_part_ids:
                raise AnnotationError(
                    f"recording {recording_id} already has aligned clips; "
                    "choose a new recording_id for another MP3 group"
                )

        now = utc_now()
        if existing_recording is None:
            connection.execute(
                "INSERT INTO recordings(recording_id, volume_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (recording_id, volume_id, recording_title_value, now, now),
            )
        else:
            connection.execute(
                "UPDATE recordings SET title = ?, updated_at = ? WHERE recording_id = ?",
                (recording_title_value, now, recording_id),
            )
        connection.execute(
            "DELETE FROM recording_sections WHERE recording_id = ?", (recording_id,)
        )
        for position, section_id in enumerate(ordered_section_ids, start=1):
            connection.execute(
                "INSERT INTO recording_sections("
                "recording_id, volume_id, text_revision, section_id, position) "
                "VALUES (?, ?, ?, ?, ?)",
                (recording_id, volume_id, resolved_text_revision, section_id, position),
            )
        connection.execute(
            "DELETE FROM recording_parts WHERE recording_id = ?", (recording_id,)
        )
        for part in resolved_parts:
            connection.execute(
                "INSERT INTO recording_parts(recording_id, position, source_audio_id, reference_path) "
                "VALUES (?, ?, ?, ?)",
                (
                    recording_id,
                    part["position"],
                    part["source_audio_id"],
                    part["reference_path"],
                ),
            )
        return {
            "volume_id": volume_id,
            "volume_number": int(volume_row["display_number"]),
            "volume_title": str(volume_row["title"]),
            "text_revision": resolved_text_revision,
            "text_jsonl_path": text_jsonl_path,
            "recording_id": recording_id,
            "recording_title": recording_title_value,
            "sections": [sections_by_id[section_id] for section_id in ordered_section_ids],
            "parts": resolved_parts,
        }

    def configure_recording(
        self,
        *,
        volume_id: str,
        recording_id: str,
        recording_title: str | None,
        section_ids: Sequence[str],
        audio_parts: Sequence[str | Path],
        text_revision: str | None = None,
    ) -> dict[str, Any]:
        """Persist an ordered MP3 recording and its section mapping before alignment."""
        with self._connection() as connection:
            return self._configure_recording_locked(
                connection,
                volume_id=volume_id,
                recording_id=recording_id,
                recording_title=recording_title,
                section_ids=section_ids,
                audio_parts=audio_parts,
                text_revision=text_revision,
            )

    @staticmethod
    def _json_value(raw: str | None, default: Any) -> Any:
        if not raw:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default

    def _preparation_run_view(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row | dict[str, Any],
    ) -> dict[str, Any]:
        item = dict(row)
        selected_section_ids = self._json_value(item["selected_sections_json"], [])
        if not isinstance(selected_section_ids, list):
            selected_section_ids = []
        section_by_id = {
            section["section_id"]: section
            for section in self._section_rows(
                connection,
                volume_id=item["volume_id"],
                text_revision=item["text_revision"],
                current_only=False,
            )
        }
        selected_sections = [
            section_by_id[section_id]
            for section_id in selected_section_ids
            if section_id in section_by_id
        ]
        part_rows = connection.execute(
            "SELECT * FROM preparation_run_parts WHERE run_id = ? ORDER BY position",
            (item["run_id"],),
        ).fetchall()
        parts: list[dict[str, Any]] = []
        for part_row in part_rows:
            part = dict(part_row)
            part["file_name"] = Path(str(part["local_path"])).name
            part["asr_coverage"] = None
            if part.get("asr_start_sec") is not None and part.get("asr_end_sec") is not None:
                start_sec = float(part["asr_start_sec"])
                end_sec = float(part["asr_end_sec"])
                part["asr_coverage"] = {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_seconds": max(0.0, end_sec - start_sec),
                }
            parts.append(part)
        alignment = None
        if (
            item.get("alignment_run_id")
            or item.get("alignment_output_path")
            or item.get("alignment_sha256")
        ):
            alignment = {
                "alignment_run_id": item.get("alignment_run_id"),
                "output_path": item.get("alignment_output_path"),
                "metadata_path": item.get("alignment_metadata_path"),
                "sha256": item.get("alignment_sha256"),
                "summary": self._json_value(item.get("summary_json"), None),
            }
        error = None
        if item.get("error_message"):
            error = {
                "stage": item.get("error_stage"),
                "source": item.get("error_source"),
                "message": item.get("error_message"),
            }
        return {
            "schema_version": PREPARATION_RUN_SCHEMA_VERSION,
            "run_id": item["run_id"],
            "status": item["status"],
            "stage": item["stage"],
            "progress": self._json_value(item.get("progress_json"), {}),
            "error": error,
            "attempt_count": item["attempt_count"],
            "created_at": item["created_at"],
            "updated_at": item["updated_at"],
            "started_at": item.get("started_at"),
            "finished_at": item.get("finished_at"),
            "volume_id": item["volume_id"],
            "volume_number": item["volume_number"],
            "volume_title": item["volume_title"],
            "text_revision": item["text_revision"],
            "text_jsonl_path": item["text_jsonl_path"],
            "recording_id": item["recording_id"],
            "recording_title": item["recording_title"],
            "selected_section_ids": selected_section_ids,
            "selected_sections": selected_sections,
            "parts": parts,
            "settings": self._json_value(item["settings_json"], {}),
            "asr_results": self._json_value(item.get("asr_results_json"), []),
            "alignment": alignment,
            "summary": self._json_value(item.get("summary_json"), None),
            "all_parts_completed": bool(parts)
            and all(part["status"] == "completed" for part in parts),
            "queue_query": {
                "volume_id": item["volume_id"],
                "recording_id": item["recording_id"],
            },
        }

    def create_preparation_run(
        self,
        *,
        volume_id: str,
        recording_id: str,
        recording_title: str | None,
        section_ids: Sequence[str],
        audio_parts: Sequence[str | Path],
        settings: dict[str, Any],
        text_revision: str | None = None,
        part_ranges: Sequence[dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Persist a preparation run and its confirmed ordered parts."""
        if not isinstance(settings, dict):
            raise AnnotationError("settings must be an object")
        try:
            json.dumps(settings, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise AnnotationError(f"settings must be finite JSON values: {exc}") from exc

        with self._connection() as connection:
            configured = self._configure_recording_locked(
                connection,
                volume_id=volume_id,
                recording_id=recording_id,
                recording_title=recording_title,
                section_ids=section_ids,
                audio_parts=audio_parts,
                text_revision=text_revision,
            )
            if part_ranges is not None and len(part_ranges) != len(configured["parts"]):
                raise AnnotationError(
                    "part_ranges must provide one optional range per MP3 part"
                )
            ordered_parts: list[dict[str, Any]] = []
            for index, part in enumerate(configured["parts"]):
                duration = float(part["duration_seconds"])
                raw_range = part_ranges[index] if part_ranges is not None else None
                start_sec = 0.0
                end_sec = duration
                if raw_range is not None:
                    if not isinstance(raw_range, dict):
                        raise AnnotationError(f"part range {index + 1} must be an object")
                    start_sec = require_finite_number(
                        raw_range.get("start_sec", 0.0), f"part range {index + 1} start_sec"
                    )
                    end_sec = require_finite_number(
                        raw_range.get("end_sec", duration), f"part range {index + 1} end_sec"
                    )
                if start_sec < 0.0 or end_sec <= start_sec:
                    raise AnnotationError(
                        f"part range {index + 1} requires 0 <= start_sec < end_sec"
                    )
                if end_sec > duration + 1e-6:
                    raise AnnotationError(
                        f"part range {index + 1} end_sec exceeds duration {duration}"
                    )
                ordered_parts.append(
                    {
                        "position": part["position"],
                        "source_audio_id": part["source_audio_id"],
                        "path": part["path"],
                        "reference_path": part["reference_path"],
                        "file_name": part["file_name"],
                        "content_sha256": part["content_sha256"],
                        "duration_seconds": duration,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                    }
                )
            run_id = stable_preparation_run_id(
                volume_id=configured["volume_id"],
                text_revision=configured["text_revision"],
                recording_id=configured["recording_id"],
                selected_sections=configured["sections"],
                parts=[
                    {
                        "source_audio_id": part["source_audio_id"],
                        "content_sha256": part["content_sha256"],
                        "start_sec": part["start_sec"],
                        "end_sec": part["end_sec"],
                    }
                    for part in ordered_parts
                ],
                settings=settings,
            )
            now = utc_now()
            connection.execute(
                """
                INSERT INTO preparation_runs(
                    run_id, volume_id, volume_number, volume_title, text_revision,
                    text_jsonl_path, recording_id, recording_title,
                    selected_sections_json, ordered_parts_json, settings_json,
                    status, stage, progress_json, asr_results_json, attempt_count,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', 'prepared', '{}', '[]', 0, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    volume_number = excluded.volume_number,
                    volume_title = excluded.volume_title,
                    text_jsonl_path = excluded.text_jsonl_path,
                    recording_title = excluded.recording_title,
                    selected_sections_json = excluded.selected_sections_json,
                    ordered_parts_json = excluded.ordered_parts_json,
                    settings_json = excluded.settings_json,
                    updated_at = excluded.updated_at
                """,
                (
                    run_id,
                    configured["volume_id"],
                    configured["volume_number"],
                    configured["volume_title"],
                    configured["text_revision"],
                    configured["text_jsonl_path"],
                    configured["recording_id"],
                    configured["recording_title"],
                    canonical_json([section["section_id"] for section in configured["sections"]]),
                    canonical_json(ordered_parts),
                    canonical_json(settings),
                    now,
                    now,
                ),
            )
            for part in ordered_parts:
                connection.execute(
                    """
                    INSERT INTO preparation_run_parts(
                        run_id, position, source_audio_id, reference_path, local_path,
                        content_sha256, duration_seconds, start_sec, end_sec,
                        status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    ON CONFLICT(run_id, position) DO UPDATE SET
                        source_audio_id = excluded.source_audio_id,
                        reference_path = excluded.reference_path,
                        local_path = excluded.local_path,
                        content_sha256 = excluded.content_sha256,
                        duration_seconds = excluded.duration_seconds,
                        start_sec = excluded.start_sec,
                        end_sec = excluded.end_sec,
                        updated_at = excluded.updated_at
                    """,
                    (
                        run_id,
                        part["position"],
                        part["source_audio_id"],
                        part["reference_path"],
                        part["path"],
                        part["content_sha256"],
                        part["duration_seconds"],
                        part["start_sec"],
                        part["end_sec"],
                        now,
                    ),
                )
            row = connection.execute(
                "SELECT * FROM preparation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            assert row is not None
            return self._preparation_run_view(connection, row)

    def get_preparation_run(self, run_id: str) -> dict[str, Any]:
        run_id = validate_identifier(run_id, "run_id")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM preparation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")
            return self._preparation_run_view(connection, row)

    def list_preparation_runs(
        self,
        *,
        volume_id: str | None = None,
        recording_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if max(1, min(limit, 200)) != limit:
            raise AnnotationError("limit must be between 1 and 200")
        clauses: list[str] = []
        params: list[Any] = []
        if volume_id is not None:
            clauses.append("volume_id = ?")
            params.append(validate_identifier(volume_id, "volume_id"))
        if recording_id is not None:
            clauses.append("recording_id = ?")
            params.append(validate_identifier(recording_id, "recording_id"))
        query = "SELECT * FROM preparation_runs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC, run_id DESC LIMIT ?"
        params.append(limit)
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
            return [self._preparation_run_view(connection, row) for row in rows]

    def start_preparation_run(
        self,
        run_id: str,
        *,
        initial_stage: str = "transcribe",
        allow_completed: bool = False,
    ) -> dict[str, Any]:
        run_id = validate_identifier(run_id, "run_id")
        if initial_stage not in ("transcribe", "align"):
            raise AnnotationError("initial_stage must be transcribe or align")
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM preparation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")
            if row["status"] == "running":
                raise AnnotationError("preparation run is already running")
            if row["status"] == "completed" and not allow_completed:
                raise AnnotationError("preparation run is already completed")
            now = utc_now()
            connection.execute(
                """
                UPDATE preparation_runs SET
                    status = 'running',
                    stage = ?,
                    progress_json = '{}',
                    error_stage = NULL,
                    error_source = NULL,
                    error_message = NULL,
                    attempt_count = attempt_count + 1,
                    started_at = ?,
                    finished_at = NULL,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (initial_stage, now, now, run_id),
            )
            updated = connection.execute(
                "SELECT * FROM preparation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            assert updated is not None
            return self._preparation_run_view(connection, updated)

    def update_preparation_progress(
        self,
        run_id: str,
        *,
        stage: str | None = None,
        progress: dict[str, Any] | None = None,
    ) -> None:
        run_id = validate_identifier(run_id, "run_id")
        if stage is not None and stage not in ("prepared", "transcribe", "align", "completed"):
            raise AnnotationError(f"unknown preparation stage: {stage}")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT status, stage, progress_json FROM preparation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")
            effective_stage = stage if stage is not None else row["stage"]
            effective_progress = (
                canonical_json(progress)
                if progress is not None
                else row["progress_json"]
            )
            connection.execute(
                "UPDATE preparation_runs SET stage = ?, progress_json = ?, updated_at = ? "
                "WHERE run_id = ?",
                (effective_stage, effective_progress, utc_now(), run_id),
            )

    def update_preparation_settings(
        self,
        run_id: str,
        settings: dict[str, Any],
    ) -> None:
        run_id = validate_identifier(run_id, "run_id")
        if not isinstance(settings, dict):
            raise AnnotationError("settings must be an object")
        try:
            encoded = canonical_json(settings)
        except (TypeError, ValueError) as exc:
            raise AnnotationError(f"settings must be finite JSON values: {exc}") from exc
        with self._connection() as connection:
            updated = connection.execute(
                "UPDATE preparation_runs SET settings_json = ?, updated_at = ? WHERE run_id = ?",
                (encoded, utc_now(), run_id),
            )
            if not updated.rowcount:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")

    def update_preparation_part(
        self,
        run_id: str,
        position: int,
        *,
        status: str,
        asr_output_path: str | None = None,
        asr_output_sha256: str | None = None,
        asr_start_sec: float | None = None,
        asr_end_sec: float | None = None,
        model_selector: str | None = None,
        resolved_revision: str | None = None,
        cache_hits: int | None = None,
        cache_misses: int | None = None,
        error_message: str | None = None,
    ) -> None:
        run_id = validate_identifier(run_id, "run_id")
        if status not in ("pending", "running", "completed", "failed"):
            raise AnnotationError(f"unknown preparation part status: {status}")
        with self._connection() as connection:
            updated = connection.execute(
                """
                UPDATE preparation_run_parts SET
                    status = ?,
                    asr_output_path = COALESCE(?, asr_output_path),
                    asr_output_sha256 = COALESCE(?, asr_output_sha256),
                    asr_start_sec = COALESCE(?, asr_start_sec),
                    asr_end_sec = COALESCE(?, asr_end_sec),
                    model_selector = COALESCE(?, model_selector),
                    resolved_revision = COALESCE(?, resolved_revision),
                    cache_hits = COALESCE(?, cache_hits),
                    cache_misses = COALESCE(?, cache_misses),
                    error_message = ?,
                    updated_at = ?
                WHERE run_id = ? AND position = ?
                """,
                (
                    status,
                    asr_output_path,
                    asr_output_sha256,
                    asr_start_sec,
                    asr_end_sec,
                    model_selector,
                    resolved_revision,
                    cache_hits,
                    cache_misses,
                    error_message,
                    utc_now(),
                    run_id,
                    position,
                ),
            )
            if not updated.rowcount:
                raise AnnotationNotFoundError(
                    f"preparation run part not found: {run_id} / {position}"
                )

    def fail_preparation_run(
        self,
        run_id: str,
        *,
        stage: str,
        source: str | None,
        message: str,
    ) -> None:
        run_id = validate_identifier(run_id, "run_id")
        if stage not in ("prepared", "transcribe", "align", "completed"):
            stage = "transcribe"
        now = utc_now()
        with self._connection() as connection:
            updated = connection.execute(
                """
                UPDATE preparation_runs SET
                    status = 'failed',
                    stage = ?,
                    error_stage = ?,
                    error_source = ?,
                    error_message = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (stage, stage, source, message, now, now, run_id),
            )
            if not updated.rowcount:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")

    def complete_preparation_run(
        self,
        run_id: str,
        *,
        alignment_run_id: str,
        alignment_output_path: str,
        alignment_metadata_path: str | None,
        alignment_sha256: str,
        summary: dict[str, Any],
    ) -> dict[str, Any]:
        run_id = validate_identifier(run_id, "run_id")
        now = utc_now()
        with self._connection() as connection:
            part_rows = connection.execute(
                "SELECT * FROM preparation_run_parts WHERE run_id = ? ORDER BY position",
                (run_id,),
            ).fetchall()
            asr_results = [
                {
                    "position": row["position"],
                    "source_audio_id": row["source_audio_id"],
                    "reference_path": row["reference_path"],
                    "file_name": Path(row["local_path"]).name,
                    "output_path": row["asr_output_path"],
                    "output_sha256": row["asr_output_sha256"],
                    "asr_start_sec": row["asr_start_sec"],
                    "asr_end_sec": row["asr_end_sec"],
                    "model_selector": row["model_selector"],
                    "resolved_revision": row["resolved_revision"],
                    "cache_hits": row["cache_hits"],
                    "cache_misses": row["cache_misses"],
                }
                for row in part_rows
            ]
            updated = connection.execute(
                """
                UPDATE preparation_runs SET
                    status = 'completed',
                    stage = 'completed',
                    progress_json = ?,
                    error_stage = NULL,
                    error_source = NULL,
                    error_message = NULL,
                    asr_results_json = ?,
                    alignment_run_id = ?,
                    alignment_output_path = ?,
                    alignment_metadata_path = ?,
                    alignment_sha256 = ?,
                    summary_json = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE run_id = ?
                """,
                (
                    canonical_json({"stage": "completed", "percent": 100}),
                    canonical_json(asr_results),
                    alignment_run_id,
                    alignment_output_path,
                    alignment_metadata_path,
                    alignment_sha256,
                    canonical_json(summary),
                    now,
                    now,
                    run_id,
                ),
            )
            if not updated.rowcount:
                raise AnnotationNotFoundError(f"preparation run not found: {run_id}")
            row = connection.execute(
                "SELECT * FROM preparation_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            assert row is not None
            return self._preparation_run_view(connection, row)

    def recover_interrupted_preparation_runs(self) -> int:
        now = utc_now()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT run_id, stage FROM preparation_runs WHERE status = 'running'"
            ).fetchall()
            for row in rows:
                connection.execute(
                    """
                    UPDATE preparation_runs SET
                        status = 'failed',
                        error_stage = ?,
                        error_source = NULL,
                        error_message = ?,
                        finished_at = ?,
                        updated_at = ?
                    WHERE run_id = ?
                    """,
                    (
                        row["stage"],
                        "The application restarted while this stage was running. "
                        "Retry to continue from completed artifacts.",
                        now,
                        now,
                        row["run_id"],
                    ),
                )
            return len(rows)

    def _build_source_catalog_records(
        self,
        connection: sqlite3.Connection,
    ) -> list[dict[str, Any]]:
        mapping_rows = connection.execute(
            """
            SELECT rp.source_audio_id, rp.position, r.recording_id, r.volume_id
            FROM recording_parts rp
            JOIN recordings r ON r.recording_id = rp.recording_id
            ORDER BY rp.source_audio_id, r.volume_id, r.recording_id, rp.position
            """
        ).fetchall()
        mappings: dict[str, list[dict[str, Any]]] = {}
        for row in mapping_rows:
            mappings.setdefault(row["source_audio_id"], []).append(
                {
                    "recording_id": row["recording_id"],
                    "volume_id": row["volume_id"],
                    "position": row["position"],
                }
            )
        source_rows = connection.execute(
            "SELECT * FROM audio_sources ORDER BY file_name, source_audio_id"
        ).fetchall()
        return [
            source_catalog_record(
                source=dict(row),
                recordings=mappings.get(row["source_audio_id"], []),
            )
            for row in source_rows
        ]

    def export_source_catalog(self) -> str:
        with self._publication_lock():
            with self._connection() as connection:
                records = self._build_source_catalog_records(connection)
            path = save_source_catalog_records(self.manifests_dir, records)
            return str(path)

    def _clip_join_sql(self) -> str:
        return """
            SELECT
                c.clip_id,
                c.volume_id,
                c.text_revision,
                c.recording_id,
                c.target_kind,
                c.target_id,
                c.first_alignment_run_id,
                c.last_alignment_run_id,
                c.current_proposal_id,
                c.latest_state,
                c.created_at,
                c.updated_at,
                v.collection_id,
                v.display_number,
                v.title AS volume_title,
                tr.is_current AS text_is_current,
                r.title AS recording_title,
                t.section_id,
                t.paragraph_id,
                t.speech_id,
                t.speech_ordinal,
                t.display_text AS target_display_text,
                t.offset_start,
                t.offset_end,
                p.paragraph_ordinal,
                p.display_text AS paragraph_display_text,
                s.section_ordinal,
                s.section_kind,
                s.title AS section_title,
                pr.status AS proposal_status,
                pr.reason AS proposal_reason,
                pr.segments_json AS proposal_segments_json,
                pr.raw_segments_json AS proposal_raw_segments_json,
                pr.start_trimmed AS proposal_start_trimmed,
                pr.end_trimmed AS proposal_end_trimmed,
                pr.proposal_hash AS proposal_hash,
                pr.created_at AS proposal_created_at,
                pr.last_seen_at AS proposal_last_seen_at,
                rv.review_revision,
                rv.review_status,
                rv.basis_proposal_id,
                rv.basis_proposal_hash,
                rv.segments_source AS review_segments_source,
                rv.segments_json AS review_segments_json,
                rv.start_trimmed AS review_start_trimmed,
                rv.end_trimmed AS review_end_trimmed,
                rv.role_id AS review_role_id,
                rv.actor_id AS review_actor_id,
                rv.cast_credit_id AS review_cast_credit_id,
                rv.quality_flags_json AS review_quality_flags_json,
                sk.skipped_at AS skipped_at,
                rv.updated_at AS review_updated_at
            FROM clips c
            JOIN volumes v ON v.volume_id = c.volume_id
            JOIN text_revisions tr
              ON tr.volume_id = c.volume_id AND tr.text_revision = c.text_revision
            JOIN recordings r ON r.recording_id = c.recording_id
            JOIN targets t
              ON t.volume_id = c.volume_id
             AND t.text_revision = c.text_revision
             AND t.target_kind = c.target_kind
             AND t.target_id = c.target_id
            JOIN paragraphs p
              ON p.volume_id = c.volume_id
             AND p.text_revision = c.text_revision
             AND p.paragraph_id = t.paragraph_id
            JOIN sections s
              ON s.volume_id = c.volume_id
             AND s.text_revision = c.text_revision
             AND s.section_id = t.section_id
            JOIN proposals pr ON pr.proposal_id = c.current_proposal_id
            LEFT JOIN reviews rv ON rv.clip_id = c.clip_id
            LEFT JOIN skipped_clips sk ON sk.clip_id = c.clip_id
        """

    @staticmethod
    def _clip_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        target_order = (
            row["speech_ordinal"]
            if row["target_kind"] == "direct_speech" and row["speech_ordinal"] is not None
            else 0
        )
        return (
            row["display_number"],
            row["section_ordinal"],
            row["paragraph_ordinal"],
            target_order,
            row["recording_id"],
            row["clip_id"],
        )

    @staticmethod
    def _highlight_target(row: dict[str, Any]) -> str:
        paragraph_text = str(row["paragraph_display_text"])
        start = max(0, min(int(row["offset_start"]), len(paragraph_text)))
        end = max(start, min(int(row["offset_end"]), len(paragraph_text)))
        highlighted = paragraph_text[start:end]
        return highlighted or str(row["target_display_text"])

    def _fetch_clip_rows(self, connection: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = [dict(row) for row in connection.execute(self._clip_join_sql()).fetchall()]
        rows.sort(key=self._clip_sort_key)
        return rows

    @staticmethod
    def _segment_list(json_value: str | None) -> list[dict[str, Any]]:
        if not json_value:
            return []
        parsed = json.loads(json_value)
        return parsed if isinstance(parsed, list) else []

    @staticmethod
    def _is_active(row: dict[str, Any]) -> bool:
        """Return whether the latest alignment found usable audio intervals."""
        return (
            row["latest_state"] == "found"
            and row["proposal_status"] == "found"
            and bool(json.loads(row["proposal_segments_json"]))
        )

    @classmethod
    def _is_manual_linked(cls, row: dict[str, Any]) -> bool:
        return (
            row.get("review_revision") is not None
            and cls._effective_segments_source(row) == "manual"
            and bool(cls._segment_list(row.get("review_segments_json")))
        )

    @classmethod
    def _is_queue_eligible(cls, row: dict[str, Any]) -> bool:
        """Return whether a clip has usable intervals for review and filters."""
        return cls._is_active(row) or cls._is_manual_linked(row)

    @classmethod
    def _needs_manual_link(cls, row: dict[str, Any]) -> bool:
        return (
            row.get("latest_state") in ("not_found", "absent")
            and not cls._is_manual_linked(row)
        )

    @staticmethod
    def _effective_segments_source(row: dict[str, Any]) -> str:
        if row.get("review_revision") is None:
            return "alignment"
        source = str(row.get("review_segments_source") or "alignment")
        return source if source in REVIEW_SEGMENT_SOURCES else "alignment"

    @staticmethod
    def _effective_trim_flags(row: dict[str, Any]) -> tuple[bool, bool]:
        reviewed = row.get("review_revision") is not None
        start = row.get("review_start_trimmed") if reviewed else None
        end = row.get("review_end_trimmed") if reviewed else None
        if start is None:
            start = row.get("proposal_start_trimmed", 0)
        if end is None:
            end = row.get("proposal_end_trimmed", 0)
        return bool(start), bool(end)

    def _effective_segments(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Use saved intervals for reviewed clips and proposed intervals otherwise."""
        if row.get("review_revision") is not None:
            return self._segment_list(row.get("review_segments_json"))
        return self._segment_list(row.get("proposal_segments_json"))

    def _queue_metrics(self, row: dict[str, Any]) -> dict[str, Any]:
        reviewed = row.get("review_revision") is not None
        segments = self._effective_segments(row)
        durations: list[float] = []
        source_audio_ids: list[str] = []
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            source_id = segment.get("source_audio_id")
            if (
                isinstance(source_id, str)
                and source_id
                and source_id not in source_audio_ids
            ):
                source_audio_ids.append(source_id)
            try:
                start = float(segment.get("start_sec"))
                end = float(segment.get("end_sec"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end) and end > start:
                durations.append(end - start)

        quality_flags: list[str] = []
        if reviewed and row.get("review_quality_flags_json"):
            try:
                raw_flags = json.loads(row["review_quality_flags_json"])
            except (TypeError, json.JSONDecodeError):
                raw_flags = []
            if isinstance(raw_flags, list):
                quality_flags = [str(flag) for flag in raw_flags if str(flag).strip()]

        actor_id = str(row.get("review_actor_id") or "") if reviewed else ""
        role_id = str(row.get("review_role_id") or "") if reviewed else ""
        if actor_id and role_id:
            label_completeness = "both_present"
        elif not actor_id and not role_id:
            label_completeness = "both_missing"
        elif not actor_id:
            label_completeness = "missing_actor"
        else:
            label_completeness = "missing_role"
        start_trimmed, end_trimmed = self._effective_trim_flags(row)
        return {
            "reviewed": reviewed,
            "duration_seconds": math.fsum(durations),
            "source_audio_ids": tuple(source_audio_ids),
            "actor_id": actor_id,
            "role_id": role_id,
            "quality_flags": quality_flags,
            "label_completeness": label_completeness,
            "start_trimmed": start_trimmed,
            "end_trimmed": end_trimmed,
            "cross_file": len(source_audio_ids) > 1,
            "segments_source": self._effective_segments_source(row),
            "manual_linked": self._is_manual_linked(row),
        }

    @staticmethod
    def _matches_queue_filters(
        row: dict[str, Any],
        metrics: dict[str, Any],
        filters: QueueFilters,
        *,
        target_kind: str | None = None,
    ) -> bool:
        story_volume_id, story_section_id = filters.story_parts()
        if target_kind is not None and row["target_kind"] != target_kind:
            return False
        if filters.volume_id and row["volume_id"] != filters.volume_id:
            return False
        if story_volume_id and (
            row["volume_id"] != story_volume_id
            or row["section_id"] != story_section_id
        ):
            return False
        if filters.recording_id and row["recording_id"] != filters.recording_id:
            return False
        if (
            filters.source_audio_id
            and filters.source_audio_id not in metrics["source_audio_ids"]
        ):
            return False
        if (
            filters.duration_min is not None
            and metrics["duration_seconds"] < filters.duration_min
        ):
            return False
        if (
            filters.duration_max is not None
            and metrics["duration_seconds"] > filters.duration_max
        ):
            return False
        if filters.actor_id and (
            not metrics["reviewed"] or metrics["actor_id"] != filters.actor_id
        ):
            return False
        if filters.role_id and (
            not metrics["reviewed"] or metrics["role_id"] != filters.role_id
        ):
            return False
        if filters.review_state == "reviewed" and not metrics["reviewed"]:
            return False
        if filters.review_state == "unreviewed" and metrics["reviewed"]:
            return False
        if filters.label_completeness:
            actor_present = bool(metrics["actor_id"])
            role_present = bool(metrics["role_id"])
            if filters.label_completeness == "both_present" and not (
                actor_present and role_present
            ):
                return False
            if filters.label_completeness == "missing_actor" and actor_present:
                return False
            if filters.label_completeness == "missing_role" and role_present:
                return False
            if filters.label_completeness == "both_missing" and (
                actor_present or role_present
            ):
                return False
        if filters.quality_flag and (
            not metrics["reviewed"]
            or filters.quality_flag not in metrics["quality_flags"]
        ):
            return False
        if (
            filters.segments_source
            and metrics["segments_source"] != filters.segments_source
        ):
            return False
        if (
            filters.start_trimmed is not None
            and metrics["start_trimmed"] != filters.start_trimmed
        ):
            return False
        if (
            filters.end_trimmed is not None
            and metrics["end_trimmed"] != filters.end_trimmed
        ):
            return False
        if (
            filters.cross_file is not None
            and metrics["cross_file"] != filters.cross_file
        ):
            return False
        return True

    def queue_filter_options(self) -> dict[str, Any]:
        """Return directories and stable IDs backing the queue filter controls."""
        with self._connection() as connection:
            volumes = [
                dict(row)
                for row in connection.execute(
                    "SELECT volume_id, display_number, title FROM volumes "
                    "ORDER BY display_number, volume_id"
                ).fetchall()
            ]
            sections = self._section_rows(connection, current_only=True)
            recordings = [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT
                        r.recording_id,
                        r.volume_id,
                        r.title,
                        v.display_number AS volume_number,
                        v.title AS volume_title
                    FROM recordings r
                    JOIN volumes v ON v.volume_id = r.volume_id
                    ORDER BY v.display_number, r.recording_id
                    """
                ).fetchall()
            ]
            audio_rows = [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT
                        a.source_audio_id,
                        a.file_name,
                        a.reference_path,
                        a.availability,
                        (
                            SELECT GROUP_CONCAT(DISTINCT rp.recording_id)
                            FROM recording_parts rp
                            WHERE rp.source_audio_id = a.source_audio_id
                        ) AS recording_ids
                    FROM audio_sources a
                    ORDER BY a.file_name, a.source_audio_id
                    """
                ).fetchall()
            ]
            review_rows = connection.execute(
                "SELECT quality_flags_json FROM reviews"
            ).fetchall()

        audio_sources: list[dict[str, Any]] = []
        for row in audio_rows:
            recording_ids = sorted(
                {
                    item.strip()
                    for item in str(row.get("recording_ids") or "").split(",")
                    if item.strip()
                }
            )
            row["recording_ids"] = recording_ids
            audio_sources.append(row)

        known_flags = {value for value, _ in QUALITY_FLAG_CATALOG}
        custom_flags: list[str] = []
        for row in review_rows:
            raw = row["quality_flags_json"]
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(parsed, list):
                continue
            for item in parsed:
                flag = str(item).strip()
                if flag and flag not in known_flags and flag not in custom_flags:
                    custom_flags.append(flag)

        quality_flags = [
            {"value": value, "label": label}
            for value, label in QUALITY_FLAG_CATALOG
        ]
        quality_flags.extend(
            {"value": flag, "label": flag} for flag in sorted(custom_flags)
        )
        return {
            "volumes": volumes,
            "sections": sections,
            "recordings": recordings,
            "audio_sources": audio_sources,
            "actors": self.list_actors(limit=None),
            "roles": self.list_roles(limit=None),
            "quality_flags": quality_flags,
        }

    @staticmethod
    def _part_duration(part: dict[str, Any]) -> float | None:
        value = part.get("duration_seconds")
        if value is None:
            value = part.get("container_duration_seconds")
        if value is None:
            return None
        duration = float(value)
        return duration if duration > 0.0 else None

    def _recording_parts(
        self,
        connection: sqlite3.Connection,
        recording_id: str,
    ) -> list[dict[str, Any]]:
        rows = connection.execute(
            """
            SELECT
                rp.position,
                rp.source_audio_id,
                rp.reference_path,
                a.local_path,
                a.file_name,
                a.content_sha256,
                a.duration_seconds,
                a.container_duration_seconds,
                a.availability
            FROM recording_parts rp
            JOIN audio_sources a ON a.source_audio_id = rp.source_audio_id
            WHERE rp.recording_id = ?
            ORDER BY rp.position
            """,
            (recording_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _normalize_review_segments(
        self,
        connection: sqlite3.Connection,
        *,
        recording_id: str,
        segments: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Validate segment bounds and playback order against recording parts."""
        if isinstance(segments, (str, bytes)) or not isinstance(segments, Sequence):
            raise AnnotationError("segments must be a list")
        parts = self._recording_parts(connection, recording_id)
        by_source = {part["source_audio_id"]: part for part in parts}
        normalized: list[dict[str, Any]] = []
        previous_position: int | None = None
        previous_source_id: str | None = None
        previous_end: float | None = None

        for index, raw_segment in enumerate(segments, start=1):
            if not isinstance(raw_segment, dict):
                raise AnnotationError(f"segment {index} must be an object")
            source_audio_id = raw_segment.get("source_audio_id")
            if not isinstance(source_audio_id, str) or not source_audio_id:
                raise AnnotationError(f"segment {index} is missing source_audio_id")
            part = by_source.get(source_audio_id)
            if part is None:
                raise AnnotationError(
                    f"segment {index} source_audio_id {source_audio_id} is not part of "
                    f"recording {recording_id}"
                )
            start = require_finite_number(
                raw_segment.get("start_sec"), f"segment {index} start_sec"
            )
            end = require_finite_number(
                raw_segment.get("end_sec"), f"segment {index} end_sec"
            )
            if start < 0.0 or end <= start:
                raise AnnotationError(
                    f"segment {index} requires 0 <= start_sec < end_sec"
                )
            duration = self._part_duration(part)
            if duration is not None and end > duration + 1e-6:
                raise AnnotationError(
                    f"segment {index} end_sec exceeds source duration {duration}"
                )

            position = int(part["position"])
            if previous_position is not None:
                if position < previous_position:
                    raise AnnotationError(
                        "segments must follow recording part order"
                    )
                if (
                    position == previous_position
                    and previous_source_id == source_audio_id
                    and previous_end is not None
                    and start < previous_end - 1e-9
                ):
                    raise AnnotationError(
                        "segments within the same source must be ordered and non-overlapping"
                    )

            normalized.append(
                {
                    "source_audio_id": source_audio_id,
                    "start_sec": start,
                    "end_sec": end,
                }
            )
            previous_position = position
            previous_source_id = source_audio_id
            previous_end = end

        if not normalized:
            raise AnnotationError("a review requires at least one audio segment")
        return normalized, by_source

    def _queue_context(
        self,
        all_rows: list[dict[str, Any]],
        clip_id: str,
        *,
        target_kind: str | None = None,
        filters: QueueFilters | None = None,
    ) -> dict[str, Any]:
        filters = filters or QueueFilters()
        matching_row = next(
            (row for row in all_rows if row["clip_id"] == clip_id),
            None,
        )
        alignment_active = bool(
            matching_row is not None
            and matching_row["text_is_current"]
            and self._is_active(matching_row)
        )
        manual_linked = bool(
            matching_row is not None and self._is_manual_linked(matching_row)
        )
        skipped = bool(matching_row and matching_row.get("skipped_at"))
        needs_manual_link = bool(
            matching_row is not None
            and matching_row["text_is_current"]
            and self._needs_manual_link(matching_row)
            and not skipped
        )
        active_rows: list[dict[str, Any]] = []
        for row in all_rows:
            if not (
                row["text_is_current"]
                and self._is_queue_eligible(row)
                and not row.get("skipped_at")
            ):
                continue
            metrics = self._queue_metrics(row)
            if self._matches_queue_filters(
                row,
                metrics,
                filters,
                target_kind=target_kind,
            ):
                active_rows.append(row)
        active_index = next(
            (
                index
                for index, row in enumerate(active_rows)
                if row["clip_id"] == clip_id
            ),
            None,
        )
        reviewed_total = sum(
            1 for row in active_rows if row["review_revision"] is not None
        )
        first_unreviewed = next(
            (
                row["clip_id"]
                for row in active_rows
                if row["review_revision"] is None
            ),
            None,
        )
        return {
            "eligible": active_index is not None,
            "alignment_active": alignment_active,
            "manual_linked": manual_linked,
            "needs_manual_link": needs_manual_link,
            "skipped": skipped,
            "position": active_index + 1 if active_index is not None else None,
            "total": len(active_rows),
            "reviewed": reviewed_total,
            "unreviewed": len(active_rows) - reviewed_total,
            "previous_clip_id": (
                active_rows[active_index - 1]["clip_id"]
                if active_index is not None and active_index > 0
                else None
            ),
            "next_clip_id": (
                active_rows[active_index + 1]["clip_id"]
                if active_index is not None and active_index + 1 < len(active_rows)
                else None
            ),
            "first_unreviewed_clip_id": first_unreviewed,
            "active_filters": filters.active_count,
        }

    def _row_to_queue_item(
        self,
        row: dict[str, Any],
        queue_position: int | None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metrics = metrics or self._queue_metrics(row)
        segments = self._segment_list(row["proposal_segments_json"])
        effective_segments = self._effective_segments(row)
        raw_segments = self._segment_list(row["proposal_raw_segments_json"])
        raw_audio_files = [
            str(segment.get("audio_file", ""))
            for segment in raw_segments
            if isinstance(segment, dict)
        ]
        reviewed = row["review_revision"] is not None
        proposal_changed = bool(
            reviewed and row["basis_proposal_id"] != row["current_proposal_id"]
        )
        alignment_active = bool(row["text_is_current"] and self._is_active(row))
        manual_linked = bool(self._is_manual_linked(row))
        needs_manual_link = bool(
            row["text_is_current"] and self._needs_manual_link(row)
        )
        skipped = bool(row.get("skipped_at"))
        queue_eligible = bool(
            row["text_is_current"]
            and (alignment_active or manual_linked)
            and not skipped
        )
        start_trimmed, end_trimmed = self._effective_trim_flags(row)
        target_text = self._highlight_target(row)
        snippet = target_text if len(target_text) <= 140 else target_text[:137] + "..."
        return {
            "clip_id": row["clip_id"],
            "volume_id": row["volume_id"],
            "volume_number": row["display_number"],
            "volume_title": row["volume_title"],
            "text_revision": row["text_revision"],
            "text_is_current": bool(row["text_is_current"]),
            "recording_id": row["recording_id"],
            "recording_title": row["recording_title"],
            "section_id": row["section_id"],
            "section_ordinal": row["section_ordinal"],
            "section_title": row["section_title"],
            "section_kind": row["section_kind"],
            "paragraph_id": row["paragraph_id"],
            "paragraph_ordinal": row["paragraph_ordinal"],
            "target_id": row["target_id"],
            "target_kind": row["target_kind"],
            "target_order": (
                row["speech_ordinal"]
                if row["target_kind"] == "direct_speech"
                else 0
            ),
            "target_text": target_text,
            "snippet": snippet,
            "latest_state": row["latest_state"],
            "proposal_id": row["current_proposal_id"],
            "proposal_status": row["proposal_status"],
            "proposal_reason": row["proposal_reason"],
            "segments": segments,
            "effective_segments": effective_segments,
            "audio_files": raw_audio_files,
            "segment_count": len(effective_segments),
            "segments_source": metrics["segments_source"],
            "source_audio_ids": list(metrics["source_audio_ids"]),
            "duration_seconds": metrics["duration_seconds"],
            "start_trimmed": start_trimmed,
            "end_trimmed": end_trimmed,
            "cross_file": metrics["cross_file"],
            "actor_id": metrics["actor_id"],
            "role_id": metrics["role_id"],
            "quality_flags": list(metrics["quality_flags"]),
            "label_completeness": metrics["label_completeness"],
            "reviewed": reviewed,
            "review_status": row["review_status"] or "unreviewed",
            "review_revision": row["review_revision"],
            "proposal_changed": proposal_changed,
            "queue_position": queue_position,
            "alignment_active": alignment_active,
            "manual_linked": manual_linked,
            "needs_manual_link": needs_manual_link,
            "skipped": skipped,
            "skipped_at": row.get("skipped_at"),
            "queue_eligible": queue_eligible,
        }

    def list_queue(
        self,
        *,
        scope: str = "active",
        volume_id: Any = None,
        recording_id: Any = None,
        target_kind: str | None = None,
        story_id: Any = None,
        source_audio_id: Any = None,
        duration_min: Any = None,
        duration_max: Any = None,
        actor_id: Any = None,
        role_id: Any = None,
        review_state: Any = None,
        label_completeness: Any = None,
        quality_flag: Any = None,
        segments_source: Any = None,
        start_trimmed: Any = None,
        end_trimmed: Any = None,
        cross_file: Any = None,
        filters: QueueFilters | None = None,
        limit: int | None = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if scope not in {
            "active",
            "needs_manual",
            "manual",
            "skipped",
            "retained",
            "changed",
            "reviewed",
            "all",
        }:
            raise AnnotationError(f"unknown queue scope: {scope}")
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        if limit is not None and (limit < 1 or limit > 1000):
            raise AnnotationError("limit must be between 1 and 1000")
        if offset < 0:
            raise AnnotationError("offset must be non-negative")
        if filters is None:
            filters = normalize_queue_filters(
                volume_id=volume_id,
                story_id=story_id,
                recording_id=recording_id,
                source_audio_id=source_audio_id,
                duration_min=duration_min,
                duration_max=duration_max,
                actor_id=actor_id,
                role_id=role_id,
                review_state=review_state,
                label_completeness=label_completeness,
                quality_flag=quality_flag,
                segments_source=segments_source,
                start_trimmed=start_trimmed,
                end_trimmed=end_trimmed,
                cross_file=cross_file,
            )
        elif not isinstance(filters, QueueFilters):
            raise AnnotationError("filters must be QueueFilters")

        with self._connection() as connection:
            all_rows = self._fetch_clip_rows(connection)
        matched_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for row in all_rows:
            metrics = self._queue_metrics(row)
            if self._matches_queue_filters(
                row,
                metrics,
                filters,
                target_kind=target_kind,
            ):
                matched_rows.append((row, metrics))

        position_by_clip: dict[str, int] = {}
        active_counter = 0
        for row, _metrics in matched_rows:
            if (
                row["text_is_current"]
                and self._is_queue_eligible(row)
                and not row.get("skipped_at")
            ):
                active_counter += 1
                position_by_clip[row["clip_id"]] = active_counter

        items = []
        active_total_after_filters = 0
        active_reviewed_after_filters = 0
        skipped_total_after_filters = 0
        manual_total_after_filters = 0
        needs_manual_total_after_filters = 0
        for row, metrics in matched_rows:
            alignment_active = bool(
                row["text_is_current"] and self._is_active(row)
            )
            manual_linked = bool(
                row["text_is_current"] and self._is_manual_linked(row)
            )
            skipped = bool(row.get("skipped_at"))
            active = bool(
                row["text_is_current"]
                and (alignment_active or manual_linked)
                and not skipped
            )
            needs_manual = bool(
                row["text_is_current"]
                and self._needs_manual_link(row)
                and not skipped
            )
            reviewed = row["review_revision"] is not None
            item = self._row_to_queue_item(
                row,
                position_by_clip.get(row["clip_id"]),
                metrics,
            )
            if skipped:
                skipped_total_after_filters += 1
            if manual_linked:
                manual_total_after_filters += 1
            if needs_manual:
                needs_manual_total_after_filters += 1
            if active:
                active_total_after_filters += 1
                if reviewed:
                    active_reviewed_after_filters += 1
            if scope == "active" and not active:
                continue
            if scope == "needs_manual" and not needs_manual:
                continue
            if scope == "manual" and not manual_linked:
                continue
            if scope == "skipped" and not skipped:
                continue
            if scope == "retained" and (active or skipped):
                continue
            if scope == "changed" and not item["proposal_changed"]:
                continue
            if scope == "reviewed" and not reviewed:
                continue
            items.append(item)

        total = len(items)
        if limit is None:
            page_items = items[offset:]
        else:
            page_items = items[offset : offset + limit]
        return {
            "scope": scope,
            "total": total,
            "limit": limit,
            "offset": offset,
            "active_total": active_total_after_filters,
            "reviewed_total": active_reviewed_after_filters,
            "unreviewed_total": active_total_after_filters - active_reviewed_after_filters,
            "skipped_total": skipped_total_after_filters,
            "manual_total": manual_total_after_filters,
            "needs_manual_total": needs_manual_total_after_filters,
            "active_filters": filters.active_count,
            "items": page_items,
        }

    def _get_proposal_row(
        self, connection: sqlite3.Connection, proposal_id: str
    ) -> dict[str, Any] | None:
        row = connection.execute(
            "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def _enrich_segments(
        self,
        connection: sqlite3.Connection,
        segments: list[dict[str, Any]],
        raw_segments: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for index, segment in enumerate(segments):
            source_audio_id = segment.get("source_audio_id")
            source_row = connection.execute(
                "SELECT * FROM audio_sources WHERE source_audio_id = ?",
                (source_audio_id,),
            ).fetchone()
            source = dict(source_row) if source_row is not None else {}
            raw = (
                raw_segments[index]
                if raw_segments is not None
                and index < len(raw_segments)
                and isinstance(raw_segments[index], dict)
                else {}
            )
            enriched.append(
                {
                    "source_audio_id": source_audio_id,
                    "start_sec": segment.get("start_sec"),
                    "end_sec": segment.get("end_sec"),
                    "audio_file": raw.get("audio_file") or source.get("reference_path"),
                    "local_path": source.get("local_path"),
                    "file_name": source.get("file_name"),
                    "duration_seconds": source.get("duration_seconds"),
                    "availability": source.get("availability", "missing"),
                    "content_sha256": source.get("content_sha256"),
                }
            )
        return enriched

    def _proposal_view(
        self,
        connection: sqlite3.Connection,
        proposal_row: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if proposal_row is None:
            return None
        segments = self._segment_list(proposal_row["segments_json"])
        raw_segments = self._segment_list(proposal_row["raw_segments_json"])
        return {
            "proposal_id": proposal_row["proposal_id"],
            "clip_id": proposal_row["clip_id"],
            "status": proposal_row["status"],
            "reason": proposal_row["reason"],
            "segments": segments,
            "segment_details": self._enrich_segments(connection, segments, raw_segments),
            "raw_segments": raw_segments,
            "start_trimmed": bool(proposal_row["start_trimmed"]),
            "end_trimmed": bool(proposal_row["end_trimmed"]),
            "proposal_hash": proposal_row["proposal_hash"],
            "first_alignment_run_id": proposal_row["first_alignment_run_id"],
            "last_alignment_run_id": proposal_row["last_alignment_run_id"],
            "created_at": proposal_row["created_at"],
            "last_seen_at": proposal_row["last_seen_at"],
        }

    @staticmethod
    def _changed_fields(
        basis_proposal: dict[str, Any] | None,
        current_proposal: dict[str, Any] | None,
    ) -> list[str]:
        if basis_proposal is None or current_proposal is None:
            return ["proposal"]
        changed: list[str] = []
        for field in ("status", "reason", "segments", "start_trimmed", "end_trimmed"):
            if basis_proposal.get(field) != current_proposal.get(field):
                changed.append(field)
        return changed or ["proposal"]

    def _label_options(
        self,
        connection: sqlite3.Connection,
        clip_row: dict[str, Any],
        review: dict[str, Any] | None,
        *,
        selected_role_id_override: str | None = None,
    ) -> dict[str, Any]:
        selected_role_id = (
            selected_role_id_override
            if selected_role_id_override is not None
            else (str(review.get("role_id") or "") if review else "")
        )
        selected_scene_id = str(review.get("scene_id") or "") if review else ""
        role_options = self.role_picker_options(
            volume_id=clip_row["volume_id"],
            section_id=clip_row["section_id"],
            scene_id=selected_scene_id or None,
        )
        actors = self.list_actors(limit=None)
        cast_candidates: list[dict[str, Any]] = []
        if selected_role_id:
            try:
                cast_candidates = self.cast_candidates(
                    role_id=selected_role_id,
                    limit=None,
                )
            except AnnotationNotFoundError:
                cast_candidates = []
        scene_rows = connection.execute(
            """
            SELECT rv.scene_id, MAX(rv.updated_at) AS last_used_at
            FROM reviews rv
            JOIN clips c ON c.clip_id = rv.clip_id
            WHERE c.volume_id = ? AND rv.scene_id <> ''
            GROUP BY rv.scene_id
            ORDER BY MAX(rv.updated_at) DESC, rv.scene_id
            LIMIT 50
            """,
            (clip_row["volume_id"],),
        ).fetchall()
        pinned_roles = [
            row["normalized_key"]
            for row in connection.execute(
                "SELECT normalized_key FROM pinned_roles ORDER BY sort_order, normalized_key"
            ).fetchall()
        ]
        cast_links = [
            dict(row)
            for row in connection.execute(
                """
                SELECT DISTINCT actor_id, normalized_key AS role_key
                FROM cast_credits
                WHERE is_active = 1
                ORDER BY actor_id, normalized_key
                """
            ).fetchall()
        ]
        return {
            "roles": role_options,
            "actors": actors,
            "cast_candidates": cast_candidates,
            "cast_candidates_role_id": selected_role_id,
            "pinned_roles": pinned_roles,
            "cast_links": cast_links,
            "scene_suggestions": [dict(row) for row in scene_rows],
            "quality_flags": [
                {"value": value, "label": label}
                for value, label in QUALITY_FLAG_CATALOG
            ],
        }

    def _previous_paragraph_label_defaults(
        self,
        all_rows: list[dict[str, Any]],
        clip_row: dict[str, Any],
        review: dict[str, Any] | None,
    ) -> dict[str, str]:
        """Carry verified labels from the preceding non-speech paragraph."""
        if review is not None or clip_row["target_kind"] == "direct_speech":
            return {}
        current_index = next(
            (
                index
                for index, row in enumerate(all_rows)
                if row["clip_id"] == clip_row["clip_id"]
            ),
            None,
        )
        if current_index is None:
            return {}
        for row in reversed(all_rows[:current_index]):
            if (
                row["volume_id"] != clip_row["volume_id"]
                or row["recording_id"] != clip_row["recording_id"]
                or row["section_id"] != clip_row["section_id"]
                or row["target_kind"] == "direct_speech"
            ):
                continue
            if row["review_revision"] is None:
                return {}
            actor_id = str(row.get("review_actor_id") or "").strip()
            role_id = str(row.get("review_role_id") or "").strip()
            if not actor_id and not role_id:
                return {}
            return {
                "actor_id": actor_id,
                "role_id": role_id,
                "cast_credit_id": str(row.get("review_cast_credit_id") or "").strip(),
                "source_clip_id": str(row["clip_id"]),
            }
        return {}

    def _manual_locator_context(
        self,
        connection: sqlite3.Connection,
        all_rows: list[dict[str, Any]],
        clip_row: dict[str, Any],
    ) -> dict[str, Any]:
        """Return recording parts and a listening window around linked neighbours."""
        recording_id = str(clip_row["recording_id"])
        raw_parts = self._recording_parts(connection, recording_id)
        parts: list[dict[str, Any]] = []
        duration_by_source: dict[str, float] = {}
        for part in raw_parts:
            duration = self._part_duration(part)
            source_id = str(part["source_audio_id"])
            duration_by_source[source_id] = float(duration) if duration is not None else 0.0
            parts.append(
                {
                    "source_audio_id": source_id,
                    "position": int(part["position"]),
                    "file_name": part.get("file_name") or part.get("reference_path"),
                    "duration_seconds": duration,
                    "availability": part.get("availability"),
                }
            )

        recording_rows = [
            row
            for row in all_rows
            if row["recording_id"] == recording_id and row["text_is_current"]
        ]
        current_index = next(
            (
                index
                for index, row in enumerate(recording_rows)
                if row["clip_id"] == clip_row["clip_id"]
            ),
            None,
        )

        def linked_segments(row: dict[str, Any]) -> list[dict[str, Any]]:
            if row["clip_id"] == clip_row["clip_id"] or row.get("skipped_at"):
                return []
            if not (self._is_active(row) or self._is_manual_linked(row)):
                return []
            return self._effective_segments(row)

        previous_row: dict[str, Any] | None = None
        previous_segments: list[dict[str, Any]] = []
        next_row: dict[str, Any] | None = None
        next_segments: list[dict[str, Any]] = []
        if current_index is not None:
            for row in reversed(recording_rows[:current_index]):
                segments = linked_segments(row)
                if segments:
                    previous_row = row
                    previous_segments = segments
                    break
            for row in recording_rows[current_index + 1 :]:
                segments = linked_segments(row)
                if segments:
                    next_row = row
                    next_segments = segments
                    break

        previous_segment = previous_segments[-1] if previous_segments else None
        next_segment = next_segments[0] if next_segments else None

        def segment_view(
            row: dict[str, Any] | None,
            segment: dict[str, Any] | None,
        ) -> dict[str, Any] | None:
            if row is None or segment is None:
                return None
            return {
                "clip_id": row["clip_id"],
                "target_id": row["target_id"],
                "source_audio_id": segment.get("source_audio_id"),
                "start_sec": segment.get("start_sec"),
                "end_sec": segment.get("end_sec"),
            }

        def clamped_window(
            source_id: str,
            start_sec: float,
            end_sec: float | None = None,
        ) -> dict[str, Any] | None:
            duration = duration_by_source.get(source_id, 0.0)
            if duration <= 0.0:
                return None
            start = max(0.0, min(float(start_sec), max(0.0, duration - 0.05)))
            if end_sec is None:
                end = min(duration, start + MANUAL_LOCATOR_SECONDS)
            else:
                end = min(duration, max(start + 0.05, float(end_sec)))
            if end - start > 30.0:
                end = min(duration, start + 30.0)
            if end <= start + 0.05 and duration > 0.1:
                start = max(0.0, duration - min(MANUAL_LOCATOR_SECONDS, duration))
                end = duration
            if end <= start:
                return None
            return {
                "source_audio_id": source_id,
                "start_sec": start,
                "end_sec": end,
            }

        suggested: dict[str, Any] | None = None
        if (
            previous_segment is not None
            and next_segment is not None
            and previous_segment.get("source_audio_id")
            == next_segment.get("source_audio_id")
        ):
            source_id = str(previous_segment["source_audio_id"])
            gap_start = float(previous_segment["end_sec"])
            gap_end = float(next_segment["start_sec"])
            if gap_end > gap_start:
                suggested = clamped_window(
                    source_id,
                    max(0.0, gap_start - 1.0),
                    gap_end + 1.0,
                )
            else:
                suggested = clamped_window(
                    source_id,
                    max(0.0, gap_start - 1.0),
                )
        elif previous_segment is not None and previous_segment.get("source_audio_id"):
            suggested = clamped_window(
                str(previous_segment["source_audio_id"]),
                max(0.0, float(previous_segment["end_sec"]) - 1.0),
            )
        elif next_segment is not None and next_segment.get("source_audio_id"):
            suggested = clamped_window(
                str(next_segment["source_audio_id"]),
                max(0.0, float(next_segment["start_sec"]) - MANUAL_LOCATOR_SECONDS),
            )

        if suggested is None:
            for part in parts:
                if duration_by_source.get(str(part["source_audio_id"]), 0.0) > 0.0:
                    suggested = clamped_window(str(part["source_audio_id"]), 0.0)
                    break

        if suggested is not None:
            suggested_part = next(
                (
                    part
                    for part in parts
                    if part["source_audio_id"] == suggested["source_audio_id"]
                ),
                None,
            )
            if suggested_part is not None and suggested_part.get("availability") != "available":
                fallback = next(
                    (
                        part
                        for part in parts
                        if part.get("availability") == "available"
                        and duration_by_source.get(str(part["source_audio_id"]), 0.0) > 0.0
                    ),
                    None,
                )
                if fallback is not None:
                    suggested = clamped_window(str(fallback["source_audio_id"]), 0.0)

        return {
            "parts": parts,
            "suggested_window": suggested,
            "previous": segment_view(previous_row, previous_segment),
            "next": segment_view(next_row, next_segment),
        }

    def get_clip(
        self,
        clip_id: str,
        *,
        target_kind: str | None = None,
        queue_filters: QueueFilters | None = None,
    ) -> dict[str, Any]:
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        if queue_filters is not None and not isinstance(queue_filters, QueueFilters):
            raise AnnotationError("queue_filters must be QueueFilters")
        with self._connection() as connection:
            row = connection.execute(
                self._clip_join_sql() + " WHERE c.clip_id = ?", (clip_id,)
            ).fetchone()
            if row is None:
                raise AnnotationNotFoundError(f"clip not found: {clip_id}")
            clip_row = dict(row)

            all_clip_rows = self._fetch_clip_rows(connection)
            queue_context = self._queue_context(
                all_clip_rows,
                clip_id,
                target_kind=target_kind,
                filters=queue_filters,
            )

            current_proposal = self._proposal_view(connection, self._get_proposal_row(
                connection, clip_row["current_proposal_id"]
            ))

            neighbors: dict[str, dict[str, Any] | None] = {"previous": None, "next": None}
            for label, comparator, direction in (
                ("previous", "<=", "DESC"),
                ("next", ">=", "ASC"),
            ):
                if label == "previous":
                    neighbor = connection.execute(
                        "SELECT * FROM paragraphs WHERE volume_id = ? AND text_revision = ? "
                        "AND section_id = ? AND paragraph_ordinal < ? "
                        "ORDER BY paragraph_ordinal DESC LIMIT 1",
                        (
                            clip_row["volume_id"],
                            clip_row["text_revision"],
                            clip_row["section_id"],
                            clip_row["paragraph_ordinal"],
                        ),
                    ).fetchone()
                else:
                    neighbor = connection.execute(
                        "SELECT * FROM paragraphs WHERE volume_id = ? AND text_revision = ? "
                        "AND section_id = ? AND paragraph_ordinal > ? "
                        "ORDER BY paragraph_ordinal ASC LIMIT 1",
                        (
                            clip_row["volume_id"],
                            clip_row["text_revision"],
                            clip_row["section_id"],
                            clip_row["paragraph_ordinal"],
                        ),
                    ).fetchone()
                if neighbor is not None:
                    neighbors[label] = {
                        "paragraph_id": neighbor["paragraph_id"],
                        "paragraph_ordinal": neighbor["paragraph_ordinal"],
                        "display_text": neighbor["display_text"],
                    }

            paragraph_text = str(clip_row["paragraph_display_text"])
            start = max(0, min(int(clip_row["offset_start"]), len(paragraph_text)))
            end = max(start, min(int(clip_row["offset_end"]), len(paragraph_text)))

            review_row = connection.execute(
                "SELECT * FROM reviews WHERE clip_id = ?", (clip_id,)
            ).fetchone()
            review: dict[str, Any] | None = None
            basis_proposal: dict[str, Any] | None = None
            proposal_changed = False
            changed_fields: list[str] = []
            if review_row is not None:
                review_data = dict(review_row)
                review_segments = self._segment_list(review_data["segments_json"])
                basis_proposal = self._proposal_view(
                    connection,
                    self._get_proposal_row(connection, review_data["basis_proposal_id"]),
                )
                proposal_changed = (
                    review_data["basis_proposal_id"] != clip_row["current_proposal_id"]
                )
                if proposal_changed:
                    changed_fields = self._changed_fields(basis_proposal, current_proposal)
                review_start_trimmed = review_data.get("start_trimmed")
                review_end_trimmed = review_data.get("end_trimmed")
                fallback_proposal = basis_proposal or current_proposal
                if review_start_trimmed is None:
                    review_start_trimmed = bool(
                        fallback_proposal and fallback_proposal.get("start_trimmed")
                    )
                if review_end_trimmed is None:
                    review_end_trimmed = bool(
                        fallback_proposal and fallback_proposal.get("end_trimmed")
                    )
                review = {
                    "clip_id": clip_id,
                    "review_revision": review_data["review_revision"],
                    "review_status": review_data["review_status"],
                    "basis_proposal_id": review_data["basis_proposal_id"],
                    "basis_proposal_hash": review_data["basis_proposal_hash"],
                    "segments_source": review_data.get("segments_source") or "alignment",
                    "segments": review_segments,
                    "segment_details": self._enrich_segments(
                        connection,
                        review_segments,
                        basis_proposal["raw_segments"] if basis_proposal else None,
                    ),
                    "start_trimmed": bool(review_start_trimmed),
                    "end_trimmed": bool(review_end_trimmed),
                    "role_id": review_data["role_id"],
                    "actor_id": review_data["actor_id"],
                    "role_evidence": review_data["role_evidence"],
                    "cast_credit_id": review_data["cast_credit_id"],
                    "scene_id": review_data["scene_id"],
                    "quality_flags": json.loads(review_data["quality_flags_json"]),
                    "notes": review_data["notes"],
                    "file": review_data["file"],
                    "created_at": review_data["created_at"],
                    "updated_at": review_data["updated_at"],
                }
                if review_data["role_id"]:
                    role_row = connection.execute(
                        self._role_select_sql() + " WHERE r.role_id = ?",
                        (review_data["role_id"],),
                    ).fetchone()
                    review["role"] = (
                        self._role_view(role_row) if role_row is not None else None
                    )
                else:
                    review["role"] = None
                if review_data["actor_id"]:
                    actor_row = connection.execute(
                        "SELECT * FROM actors WHERE actor_id = ?",
                        (review_data["actor_id"],),
                    ).fetchone()
                    review["actor"] = dict(actor_row) if actor_row is not None else None
                else:
                    review["actor"] = None
                if review_data["cast_credit_id"]:
                    credit_row = connection.execute(
                        """
                        SELECT
                            cc.cast_credit_id, cc.cast_snapshot_id, cc.actor_id,
                            cc.source_sheet, cc.excel_row, cc.item_index,
                            cc.credited_person, cc.raw_item, cc.clean_label,
                            cc.matching_key, cc.normalized_key, cc.is_active,
                            cc.created_at, cc.updated_at,
                            a.display_name AS actor_display_name,
                            cs.source_path, cs.source_sha256
                        FROM cast_credits cc
                        JOIN actors a ON a.actor_id = cc.actor_id
                        JOIN cast_snapshots cs
                          ON cs.cast_snapshot_id = cc.cast_snapshot_id
                        WHERE cc.cast_credit_id = ?
                        """,
                        (review_data["cast_credit_id"],),
                    ).fetchone()
                    review["cast_credit"] = (
                        self._cast_credit_view(credit_row)
                        if credit_row is not None
                        else None
                    )
                else:
                    review["cast_credit"] = None

            history_rows = connection.execute(
                "SELECT * FROM proposals WHERE clip_id = ? ORDER BY created_at, proposal_id",
                (clip_id,),
            ).fetchall()
            history = [
                self._proposal_view(connection, dict(item)) for item in history_rows
            ]

            label_defaults = self._previous_paragraph_label_defaults(
                all_clip_rows,
                clip_row,
                review,
            )
            label_options = self._label_options(
                connection,
                clip_row,
                review,
                selected_role_id_override=(
                    str(label_defaults.get("role_id") or "")
                    if review is None and label_defaults
                    else None
                ),
            )
            manual_locator = self._manual_locator_context(
                connection,
                all_clip_rows,
                clip_row,
            )

            active = bool(queue_context["eligible"])
            return {
                "clip": {
                    "clip_id": clip_row["clip_id"],
                    "volume_id": clip_row["volume_id"],
                    "volume_number": clip_row["display_number"],
                    "volume_title": clip_row["volume_title"],
                    "text_revision": clip_row["text_revision"],
                    "text_is_current": bool(clip_row["text_is_current"]),
                    "recording_id": clip_row["recording_id"],
                    "recording_title": clip_row["recording_title"],
                    "target_id": clip_row["target_id"],
                    "target_kind": clip_row["target_kind"],
                    "latest_state": clip_row["latest_state"],
                    "current_proposal_id": clip_row["current_proposal_id"],
                    "first_alignment_run_id": clip_row["first_alignment_run_id"],
                    "last_alignment_run_id": clip_row["last_alignment_run_id"],
                    "created_at": clip_row["created_at"],
                    "updated_at": clip_row["updated_at"],
                },
                "section": {
                    "section_id": clip_row["section_id"],
                    "section_ordinal": clip_row["section_ordinal"],
                    "section_kind": clip_row["section_kind"],
                    "title": clip_row["section_title"],
                },
                "target": {
                    "target_id": clip_row["target_id"],
                    "target_kind": clip_row["target_kind"],
                    "paragraph_id": clip_row["paragraph_id"],
                    "speech_id": clip_row["speech_id"],
                    "speech_ordinal": clip_row["speech_ordinal"],
                    "display_text": clip_row["target_display_text"],
                    "offset_start": start,
                    "offset_end": end,
                    "text_before": paragraph_text[:start],
                    "highlighted_text": paragraph_text[start:end],
                    "text_after": paragraph_text[end:],
                },
                "paragraph": {
                    "paragraph_id": clip_row["paragraph_id"],
                    "paragraph_ordinal": clip_row["paragraph_ordinal"],
                    "display_text": paragraph_text,
                },
                "neighbors": neighbors,
                "current_proposal": current_proposal,
                "review": review,
                "basis_proposal": basis_proposal,
                "proposal_changed": proposal_changed,
                "changed_fields": changed_fields,
                "proposal_history": history,
                "queue": queue_context,
                "label_options": label_options,
                "label_defaults": label_defaults,
                "manual_locator": manual_locator,
            }

    def review_resume(
        self,
        *,
        volume_id: str | None = None,
        recording_id: str | None = None,
        target_kind: str | None = None,
        queue_filters: QueueFilters | None = None,
    ) -> dict[str, Any]:
        """Return the first unreviewed active item, falling back to the first active item."""
        queue = self.list_queue(
            scope="active",
            volume_id=volume_id,
            recording_id=recording_id,
            target_kind=target_kind,
            filters=queue_filters,
            limit=None,
        )
        items = queue["items"]
        first_unreviewed = next(
            (item for item in items if not item["reviewed"]), None
        )
        chosen = first_unreviewed or (items[0] if items else None)
        return {
            "clip_id": chosen["clip_id"] if chosen is not None else None,
            "first_unreviewed_clip_id": (
                first_unreviewed["clip_id"] if first_unreviewed is not None else None
            ),
            "all_reviewed": bool(items and first_unreviewed is None),
            "active_total": queue["active_total"],
            "reviewed_total": queue["reviewed_total"],
            "unreviewed_total": queue["unreviewed_total"],
        }

    def next_unreviewed_clip_id(
        self,
        after_clip_id: str,
        *,
        volume_id: str | None = None,
        recording_id: str | None = None,
        target_kind: str | None = None,
        queue_filters: QueueFilters | None = None,
    ) -> str | None:
        """Return the next active unreviewed clip after a clip in reading order."""
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        if queue_filters is None:
            filters = normalize_queue_filters(
                volume_id=volume_id,
                recording_id=recording_id,
            )
        elif isinstance(queue_filters, QueueFilters):
            filters = queue_filters
        else:
            raise AnnotationError("queue_filters must be QueueFilters")

        with self._connection() as connection:
            all_rows = self._fetch_clip_rows(connection)
        current_row = next(
            (row for row in all_rows if row["clip_id"] == after_clip_id),
            None,
        )
        current_key = self._clip_sort_key(current_row) if current_row is not None else None
        for row in all_rows:
            if not (
                row["text_is_current"]
                and self._is_queue_eligible(row)
                and not row.get("skipped_at")
                and row["review_revision"] is None
            ):
                continue
            if current_key is not None and self._clip_sort_key(row) <= current_key:
                continue
            metrics = self._queue_metrics(row)
            if self._matches_queue_filters(
                row,
                metrics,
                filters,
                target_kind=target_kind,
            ):
                return str(row["clip_id"])
        return None

    def next_needs_manual_clip_id(
        self,
        after_clip_id: str,
        *,
        target_kind: str | None = None,
        queue_filters: QueueFilters | None = None,
    ) -> str | None:
        """Return the next book target that still needs a manual link."""
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        filters = queue_filters or QueueFilters()
        if not isinstance(filters, QueueFilters):
            raise AnnotationError("queue_filters must be QueueFilters")

        with self._connection() as connection:
            all_rows = self._fetch_clip_rows(connection)
        current_row = next(
            (row for row in all_rows if row["clip_id"] == after_clip_id),
            None,
        )
        current_key = self._clip_sort_key(current_row) if current_row is not None else None
        for row in all_rows:
            if not (
                row["text_is_current"]
                and self._needs_manual_link(row)
                and not row.get("skipped_at")
            ):
                continue
            if current_key is not None and self._clip_sort_key(row) <= current_key:
                continue
            metrics = self._queue_metrics(row)
            if self._matches_queue_filters(
                row,
                metrics,
                filters,
                target_kind=target_kind,
            ):
                return str(row["clip_id"])
        return None

    def skip_clip(self, clip_id: str) -> dict[str, Any]:
        detail = self.get_clip(clip_id)
        if not detail["queue"].get("alignment_active"):
            raise AnnotationError("only active alignment targets can be skipped")
        skipped_at = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO skipped_clips(clip_id, skipped_at)
                VALUES (?, ?)
                ON CONFLICT(clip_id) DO UPDATE SET skipped_at = excluded.skipped_at
                """,
                (clip_id, skipped_at),
            )
        return {"clip_id": clip_id, "skipped": True, "skipped_at": skipped_at}

    def unskip_clip(self, clip_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            clip_row = connection.execute(
                "SELECT 1 FROM clips WHERE clip_id = ?", (clip_id,)
            ).fetchone()
            if clip_row is None:
                raise AnnotationNotFoundError(f"clip not found: {clip_id}")
            connection.execute(
                "DELETE FROM skipped_clips WHERE clip_id = ?", (clip_id,)
            )
        return {"clip_id": clip_id, "skipped": False}

    def build_playback_plan(
        self,
        clip_id: str,
        *,
        segments: Sequence[dict[str, Any]] | None = None,
        mode: str = "clip",
        context_sec: float = DEFAULT_CONTEXT_SECONDS,
    ) -> dict[str, Any]:
        """Validate edited boundaries and build an ordered clip/context preview plan."""
        if mode not in ("clip", "context"):
            raise AnnotationError("playback mode must be 'clip' or 'context'")
        context = require_finite_number(context_sec, "context_sec")
        if context < 0.0 or context > MAX_CONTEXT_SECONDS:
            raise AnnotationError(
                f"context_sec must satisfy 0 <= context_sec <= {MAX_CONTEXT_SECONDS:g}"
            )

        detail = self.get_clip(clip_id)
        recording_id = detail["clip"]["recording_id"]
        chosen_segments = segments
        if chosen_segments is None:
            review = detail.get("review")
            proposal = detail.get("current_proposal")
            if isinstance(review, dict) and review.get("segments"):
                chosen_segments = review["segments"]
            elif isinstance(proposal, dict) and proposal.get("segments"):
                chosen_segments = proposal["segments"]
        if not chosen_segments:
            raise AnnotationError("clip has no audio intervals to play")

        with self._connection() as connection:
            normalized, by_source = self._normalize_review_segments(
                connection,
                recording_id=recording_id,
                segments=chosen_segments,
            )

        parts_by_position = {
            int(part["position"]): part for part in by_source.values()
        }

        def audio_available(part: dict[str, Any]) -> bool:
            local_path = part.get("local_path")
            return (
                part.get("availability") == "available"
                and isinstance(local_path, str)
                and bool(local_path)
                and Path(local_path).is_file()
            )

        def make_item(
            part: dict[str, Any],
            start: float,
            end: float,
            role: str,
        ) -> dict[str, Any]:
            duration = self._part_duration(part)
            local_path = part.get("local_path")
            file_name = part.get("file_name") or (
                Path(str(local_path)).name if local_path else None
            )
            return {
                "source_audio_id": part["source_audio_id"],
                "file_name": file_name,
                "local_path": local_path,
                "availability": part.get("availability"),
                "duration_seconds": duration,
                "start_sec": float(start),
                "end_sec": float(end),
                "role": role,
            }

        clip_items: list[dict[str, Any]] = []
        clamped_segments: list[dict[str, Any]] = []
        for index, segment in enumerate(normalized, start=1):
            part = by_source[segment["source_audio_id"]]
            if not audio_available(part):
                raise AnnotationError(
                    f"audio source is unavailable for playback segment {index}: "
                    f"{part.get('file_name') or part['source_audio_id']}"
                )
            duration = self._part_duration(part)
            if duration is None:
                raise AnnotationError(
                    f"source duration is unavailable for playback segment {index}"
                )
            start = max(0.0, min(float(segment["start_sec"]), duration))
            end = max(start, min(float(segment["end_sec"]), duration))
            if end <= start:
                raise AnnotationError(
                    f"playback segment {index} has no audio inside the source duration"
                )
            clip_items.append(make_item(part, start, end, "clip"))
            clamped_segments.append(
                {
                    "source_audio_id": segment["source_audio_id"],
                    "start_sec": start,
                    "end_sec": end,
                }
            )

        before: list[dict[str, Any]] = []
        after: list[dict[str, Any]] = []
        warnings: list[str] = []
        applied_context = context if mode == "context" else 0.0
        if applied_context > 0.0:
            first_segment = clamped_segments[0]
            first_part = by_source[first_segment["source_audio_id"]]
            first_duration = self._part_duration(first_part)
            if first_duration is None:
                raise AnnotationError("source duration is unavailable for context playback")
            remaining = applied_context
            first_start = float(first_segment["start_sec"])
            same_source_take = min(max(0.0, first_start), remaining)
            if same_source_take > 0.0:
                before_reversed = [
                    make_item(
                        first_part,
                        first_start - same_source_take,
                        first_start,
                        "context_before",
                    )
                ]
                remaining -= same_source_take
            else:
                before_reversed = []

            cursor = int(first_part["position"]) - 1
            while remaining > 1e-9 and cursor in parts_by_position:
                previous_part = parts_by_position[cursor]
                if not audio_available(previous_part):
                    warnings.append(
                        "Context before stopped before unavailable part "
                        f"{previous_part.get('file_name') or previous_part['source_audio_id']}."
                    )
                    break
                previous_duration = self._part_duration(previous_part)
                if previous_duration is None:
                    warnings.append(
                        "Context before stopped before part without a known duration."
                    )
                    break
                take = min(previous_duration, remaining)
                before_reversed.append(
                    make_item(
                        previous_part,
                        previous_duration - take,
                        previous_duration,
                        "context_before",
                    )
                )
                remaining -= take
                cursor -= 1
            before = list(reversed(before_reversed))

            last_segment = clamped_segments[-1]
            last_part = by_source[last_segment["source_audio_id"]]
            last_duration = self._part_duration(last_part)
            if last_duration is None:
                raise AnnotationError("source duration is unavailable for context playback")
            remaining = applied_context
            last_end = float(last_segment["end_sec"])
            same_source_take = min(max(0.0, last_duration - last_end), remaining)
            if same_source_take > 0.0:
                after.append(
                    make_item(
                        last_part,
                        last_end,
                        last_end + same_source_take,
                        "context_after",
                    )
                )
                remaining -= same_source_take

            cursor = int(last_part["position"]) + 1
            while remaining > 1e-9 and cursor in parts_by_position:
                next_part = parts_by_position[cursor]
                if not audio_available(next_part):
                    warnings.append(
                        "Context after stopped before unavailable part "
                        f"{next_part.get('file_name') or next_part['source_audio_id']}."
                    )
                    break
                next_duration = self._part_duration(next_part)
                if next_duration is None:
                    warnings.append(
                        "Context after stopped before part without a known duration."
                    )
                    break
                take = min(next_duration, remaining)
                after.append(
                    make_item(next_part, 0.0, take, "context_after")
                )
                remaining -= take
                cursor += 1

        playback_segments = [*before, *clip_items, *after]
        duration_sec = sum(
            float(item["end_sec"]) - float(item["start_sec"])
            for item in playback_segments
        )
        return {
            "clip_id": clip_id,
            "mode": mode,
            "context_sec": applied_context,
            "source_segments": normalized,
            "segments": playback_segments,
            "duration_sec": round(duration_sec, 6),
            "warnings": warnings,
        }

    def resolve_target(
        self,
        *,
        volume_id: str,
        target_id: str,
        target_kind: str | None = None,
        recording_id: str | None = None,
        current_text_only: bool = False,
    ) -> dict[str, Any]:
        volume_id = validate_identifier(volume_id, "volume_id")
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        if recording_id is not None:
            recording_id = validate_identifier(recording_id, "recording_id")
        with self._connection() as connection:
            rows = self._fetch_clip_rows(connection)
        matches = []
        for row in rows:
            if current_text_only and not row["text_is_current"]:
                continue
            if row["volume_id"] != volume_id or row["target_id"] != target_id:
                continue
            if target_kind is not None and row["target_kind"] != target_kind:
                continue
            if recording_id is not None and row["recording_id"] != recording_id:
                continue
            matches.append(
                {
                    "clip_id": row["clip_id"],
                    "volume_id": row["volume_id"],
                    "recording_id": row["recording_id"],
                    "text_revision": row["text_revision"],
                    "text_is_current": bool(row["text_is_current"]),
                    "target_kind": row["target_kind"],
                    "target_id": row["target_id"],
                    "latest_state": row["latest_state"],
                    "proposal_id": row["current_proposal_id"],
                    "reviewed": row["review_revision"] is not None,
                }
            )
        return {
            "volume_id": volume_id,
            "target_id": target_id,
            "count": len(matches),
            "clip_id": matches[0]["clip_id"] if len(matches) == 1 else None,
            "matches": matches,
        }

    def _manifest_target_path(self, volume_id: str) -> Path:
        return self.manifests_dir / "reviews" / f"{volume_id}.jsonl"

    def _build_review_manifest_batches(
        self,
        connection: sqlite3.Connection,
        volume_id: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        query = """
            SELECT
                rv.*,
                c.volume_id,
                c.text_revision,
                c.recording_id,
                c.target_id,
                c.target_kind,
                c.latest_state,
                t.section_id,
                p.paragraph_ordinal,
                t.speech_ordinal,
                v.display_number,
                s.section_ordinal,
                pr.status AS proposal_status,
                pr.reason AS proposal_reason,
                bp.status AS basis_proposal_status,
                bp.reason AS basis_proposal_reason
            FROM reviews rv
            JOIN clips c ON c.clip_id = rv.clip_id
            LEFT JOIN proposals pr ON pr.proposal_id = c.current_proposal_id
            LEFT JOIN proposals bp ON bp.proposal_id = rv.basis_proposal_id
            JOIN volumes v ON v.volume_id = c.volume_id
            JOIN targets t
              ON t.volume_id = c.volume_id
             AND t.text_revision = c.text_revision
             AND t.target_kind = c.target_kind
             AND t.target_id = c.target_id
            JOIN paragraphs p
              ON p.volume_id = c.volume_id
             AND p.text_revision = c.text_revision
             AND p.paragraph_id = t.paragraph_id
            JOIN sections s
              ON s.volume_id = c.volume_id
             AND s.text_revision = c.text_revision
             AND s.section_id = t.section_id
        """
        params: list[Any] = []
        if volume_id is not None:
            query += " WHERE c.volume_id = ?"
            params.append(volume_id)
        rows = [dict(row) for row in connection.execute(query, params).fetchall()]
        rows.sort(
            key=lambda row: (
                row["display_number"],
                row["section_ordinal"],
                row["paragraph_ordinal"],
                row["speech_ordinal"] if row["speech_ordinal"] is not None else 0,
                row["recording_id"],
                row["clip_id"],
            )
        )
        by_volume: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            review = {
                "basis_proposal_id": row["basis_proposal_id"],
                "segments_source": row.get("segments_source") or "alignment",
                "segments": self._segment_list(row["segments_json"]),
                "start_trimmed": bool(row.get("start_trimmed")),
                "end_trimmed": bool(row.get("end_trimmed")),
                "role_id": row["role_id"],
                "actor_id": row["actor_id"],
                "role_evidence": row["role_evidence"],
                "cast_credit_id": row["cast_credit_id"],
                "scene_id": row["scene_id"],
                "review_status": row["review_status"],
                "quality_flags": json.loads(row["quality_flags_json"]),
                "notes": row["notes"],
                "review_revision": row["review_revision"],
                "file": row["file"],
                "updated_at": row["updated_at"],
            }
            by_volume.setdefault(row["volume_id"], []).append(
                review_manifest_record(review=review, clip=row)
            )
        return by_volume

    def _restore_manifest_backups(
        self,
        backups: Sequence[tuple[Path, bool, bytes | None]],
    ) -> None:
        for path, existed, previous_bytes in backups:
            try:
                if not existed:
                    path.unlink(missing_ok=True)
                elif previous_bytes is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(previous_bytes)
            except OSError:
                pass

    def _publish_manifest_batches(
        self,
        batches: dict[str, list[dict[str, Any]]],
        *,
        source_records: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[str], list[tuple[Path, bool, bytes | None]]]:
        files: list[str] = []
        backups: list[tuple[Path, bool, bytes | None]] = []
        try:
            for volume_key, records in sorted(batches.items()):
                output_path = self._manifest_target_path(volume_key)
                existed = output_path.exists() or output_path.is_symlink()
                previous_bytes = (
                    output_path.read_bytes() if existed and output_path.is_file() else None
                )
                backups.append((output_path, existed, previous_bytes))
                save_review_manifest_records(self.manifests_dir, volume_key, records)
                files.append(str(output_path))
            if source_records is not None:
                output_path = self.manifests_dir / "sources.jsonl"
                existed = output_path.exists() or output_path.is_symlink()
                previous_bytes = (
                    output_path.read_bytes() if existed and output_path.is_file() else None
                )
                backups.append((output_path, existed, previous_bytes))
                save_source_catalog_records(self.manifests_dir, source_records)
        except Exception:
            self._restore_manifest_backups(backups)
            raise
        return files, backups

    def save_review(
        self,
        clip_id: str,
        *,
        segments: Sequence[dict[str, Any]] | None = None,
        segments_source: str | None = None,
        start_trimmed: bool | None = None,
        end_trimmed: bool | None = None,
        role_id: str | None = None,
        actor_id: str | None = None,
        role_evidence: str | None = None,
        cast_credit_id: str | None = None,
        scene_id: str | None = None,
        quality_flags: Sequence[str] | None = None,
        notes: str | None = None,
        review_status: str = "reviewed",
        file: str | None = None,
    ) -> dict[str, Any]:
        with self._publication_lock():
            return self._save_review_locked(
                clip_id,
                segments=segments,
                segments_source=segments_source,
                start_trimmed=start_trimmed,
                end_trimmed=end_trimmed,
                role_id=role_id,
                actor_id=actor_id,
                role_evidence=role_evidence,
                cast_credit_id=cast_credit_id,
                scene_id=scene_id,
                quality_flags=quality_flags,
                notes=notes,
                review_status=review_status,
                file=file,
            )

    def _save_review_locked(
        self,
        clip_id: str,
        *,
        segments: Sequence[dict[str, Any]] | None = None,
        segments_source: str | None = None,
        start_trimmed: bool | None = None,
        end_trimmed: bool | None = None,
        role_id: str | None = None,
        actor_id: str | None = None,
        role_evidence: str | None = None,
        cast_credit_id: str | None = None,
        scene_id: str | None = None,
        quality_flags: Sequence[str] | None = None,
        notes: str | None = None,
        review_status: str = "reviewed",
        file: str | None = None,
    ) -> dict[str, Any]:
        detail = self.get_clip(clip_id)
        current_proposal = detail["current_proposal"]
        existing_review = detail.get("review")
        if current_proposal is None:
            raise AnnotationError("clip has no alignment proposal")

        if segments_source is None:
            if isinstance(existing_review, dict):
                effective_segments_source = str(
                    existing_review.get("segments_source") or "alignment"
                )
            elif current_proposal["status"] == "found" and current_proposal["segments"]:
                effective_segments_source = "alignment"
            elif segments is not None:
                effective_segments_source = "manual"
            else:
                effective_segments_source = "alignment"
        else:
            if not isinstance(segments_source, str) or segments_source.strip() not in REVIEW_SEGMENT_SOURCES:
                raise AnnotationError(
                    "segments_source must be one of "
                    + ", ".join(REVIEW_SEGMENT_SOURCES)
                )
            effective_segments_source = segments_source.strip()

        if segments is not None:
            requested_segments = segments
        elif (
            segments_source == "alignment"
            and current_proposal["status"] == "found"
            and current_proposal["segments"]
        ):
            requested_segments = current_proposal["segments"]
        elif isinstance(existing_review, dict):
            requested_segments = existing_review["segments"]
        elif current_proposal["status"] == "found" and current_proposal["segments"]:
            requested_segments = current_proposal["segments"]
        else:
            raise AnnotationError("manual link requires at least one audio segment")

        if effective_segments_source == "alignment" and (
            current_proposal["status"] != "found"
            or not current_proposal["segments"]
        ):
            raise AnnotationError(
                "alignment segments require a found proposal with audio intervals"
            )
        requested_start_trimmed = (
            None
            if start_trimmed is None
            else _bool_flag(start_trimmed, False, "start_trimmed")
        )
        requested_end_trimmed = (
            None
            if end_trimmed is None
            else _bool_flag(end_trimmed, False, "end_trimmed")
        )

        requested_role_id = (
            None if role_id is None else str(role_id).strip()
        )
        requested_actor_id = (
            None if actor_id is None else str(actor_id).strip()
        )
        requested_role_evidence = (
            None if role_evidence is None else str(role_evidence).strip()
        )
        requested_cast_credit_id = (
            None if cast_credit_id is None else str(cast_credit_id).strip()
        )
        requested_scene_id = (
            None if scene_id is None else str(scene_id).strip()
        )
        requested_quality_flags = (
            None
            if quality_flags is None
            else normalize_quality_flags(quality_flags)
        )
        requested_notes = None if notes is None else str(notes)
        now = utc_now()
        manifest_files: list[str] = []
        manifest_backups: list[tuple[Path, bool, bytes | None]] = []
        connection = connect(self.db_path)
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM reviews WHERE clip_id = ?", (clip_id,)
            ).fetchone()
            clip_row = connection.execute(
                "SELECT volume_id, recording_id, current_proposal_id "
                "FROM clips WHERE clip_id = ?",
                (clip_id,),
            ).fetchone()
            if clip_row is None:
                raise AnnotationNotFoundError(f"clip not found: {clip_id}")
            if clip_row["current_proposal_id"] != current_proposal["proposal_id"]:
                raise AnnotationError(
                    "clip proposal changed while saving the review; retry the operation"
                )
            normalized_segments, _ = self._normalize_review_segments(
                connection,
                recording_id=clip_row["recording_id"],
                segments=requested_segments,
            )
            existing_data = dict(existing) if existing is not None else None
            existing_segments_source = (
                str(existing_data.get("segments_source") or "alignment")
                if existing_data is not None
                else ""
            )
            if (
                existing_data is not None
                and effective_segments_source == "manual"
                and existing_segments_source == "manual"
            ):
                basis_proposal_id = str(existing_data["basis_proposal_id"])
                basis_proposal_hash = str(existing_data["basis_proposal_hash"])
            else:
                basis_proposal_id = str(current_proposal["proposal_id"])
                basis_proposal_hash = str(current_proposal["proposal_hash"])
            inherited = (
                detail.get("label_defaults") or {}
                if existing is None
                and detail["clip"]["target_kind"] != "direct_speech"
                else {}
            )
            default_actor_id = str(inherited.get("actor_id") or "")
            default_role_id = str(inherited.get("role_id") or "")
            default_cast_credit_id = str(inherited.get("cast_credit_id") or "")
            effective_role_id = (
                requested_role_id
                if requested_role_id is not None
                else (
                    existing_data["role_id"]
                    if existing_data
                    else default_role_id
                )
            )
            effective_actor_id = (
                requested_actor_id
                if requested_actor_id is not None
                else (
                    existing_data["actor_id"]
                    if existing_data
                    else default_actor_id
                )
            )
            effective_role_evidence = (
                requested_role_evidence
                if requested_role_evidence is not None
                else (existing_data["role_evidence"] if existing_data else "")
            )
            effective_cast_credit_id = (
                requested_cast_credit_id
                if requested_cast_credit_id is not None
                else (
                    existing_data["cast_credit_id"]
                    if existing_data
                    else (
                        default_cast_credit_id
                        if default_cast_credit_id
                        and effective_actor_id == default_actor_id
                        and effective_role_id == default_role_id
                        else ""
                    )
                )
            )
            effective_scene_id = (
                requested_scene_id
                if requested_scene_id is not None
                else (existing_data["scene_id"] if existing_data else "")
            )
            if requested_quality_flags is not None:
                effective_quality_flags = requested_quality_flags
            elif existing_data is not None:
                effective_quality_flags = json.loads(
                    existing_data["quality_flags_json"]
                )
            else:
                effective_quality_flags = []

            if effective_role_id:
                effective_role_id = validate_identifier(effective_role_id, "role_id")
                if connection.execute(
                    "SELECT 1 FROM roles WHERE role_id = ?", (effective_role_id,)
                ).fetchone() is None:
                    raise AnnotationError(f"unknown role_id: {effective_role_id}")
            if effective_actor_id:
                effective_actor_id = validate_identifier(
                    effective_actor_id, "actor_id"
                )
                if connection.execute(
                    "SELECT 1 FROM actors WHERE actor_id = ?", (effective_actor_id,)
                ).fetchone() is None:
                    raise AnnotationError(f"unknown actor_id: {effective_actor_id}")
            if effective_cast_credit_id:
                effective_cast_credit_id = validate_identifier(
                    effective_cast_credit_id, "cast_credit_id"
                )
                credit_row = connection.execute(
                    "SELECT actor_id FROM cast_credits WHERE cast_credit_id = ?",
                    (effective_cast_credit_id,),
                ).fetchone()
                if credit_row is None:
                    raise AnnotationError(
                        f"unknown cast_credit_id: {effective_cast_credit_id}"
                    )
                if (
                    effective_actor_id
                    and credit_row["actor_id"] != effective_actor_id
                ):
                    raise AnnotationError(
                        "cast_credit_id does not belong to actor_id"
                    )
            if effective_scene_id:
                effective_scene_id = validate_identifier(effective_scene_id, "scene_id")

            if existing is None:
                effective_start_trimmed = (
                    bool(current_proposal["start_trimmed"])
                    if requested_start_trimmed is None
                    else requested_start_trimmed
                )
                effective_end_trimmed = (
                    bool(current_proposal["end_trimmed"])
                    if requested_end_trimmed is None
                    else requested_end_trimmed
                )
                connection.execute(
                    """
                    INSERT INTO reviews(
                        clip_id, review_revision, review_status, basis_proposal_id,
                        basis_proposal_hash, segments_source, segments_json,
                        start_trimmed, end_trimmed,
                        role_id, actor_id, role_evidence, cast_credit_id, scene_id,
                        quality_flags_json, notes, file, created_at, updated_at
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip_id,
                        review_status,
                        basis_proposal_id,
                        basis_proposal_hash,
                        effective_segments_source,
                        canonical_json(normalized_segments),
                        1 if effective_start_trimmed else 0,
                        1 if effective_end_trimmed else 0,
                        effective_role_id or "",
                        effective_actor_id or "",
                        effective_role_evidence or "",
                        effective_cast_credit_id or "",
                        effective_scene_id or "",
                        canonical_json(effective_quality_flags),
                        requested_notes or "",
                        file or "",
                        now,
                        now,
                    ),
                )
            else:
                assert existing_data is not None
                fallback_proposal = detail.get("basis_proposal") or current_proposal
                existing_start_trimmed = existing_data.get("start_trimmed")
                if existing_start_trimmed is None:
                    existing_start_trimmed = bool(
                        fallback_proposal.get("start_trimmed")
                    )
                existing_end_trimmed = existing_data.get("end_trimmed")
                if existing_end_trimmed is None:
                    existing_end_trimmed = bool(
                        fallback_proposal.get("end_trimmed")
                    )
                effective_start_trimmed = (
                    bool(existing_start_trimmed)
                    if requested_start_trimmed is None
                    else requested_start_trimmed
                )
                effective_end_trimmed = (
                    bool(existing_end_trimmed)
                    if requested_end_trimmed is None
                    else requested_end_trimmed
                )
                connection.execute(
                    """
                    UPDATE reviews SET
                        review_revision = review_revision + 1,
                        review_status = ?,
                        basis_proposal_id = ?,
                        basis_proposal_hash = ?,
                        segments_source = ?,
                        segments_json = ?,
                        start_trimmed = ?,
                        end_trimmed = ?,
                        role_id = ?,
                        actor_id = ?,
                        role_evidence = ?,
                        cast_credit_id = ?,
                        scene_id = ?,
                        quality_flags_json = ?,
                        notes = ?,
                        file = ?,
                        updated_at = ?
                    WHERE clip_id = ?
                    """,
                    (
                        review_status if review_status is not None else existing_data["review_status"],
                        basis_proposal_id,
                        basis_proposal_hash,
                        effective_segments_source,
                        canonical_json(normalized_segments),
                        1 if effective_start_trimmed else 0,
                        1 if effective_end_trimmed else 0,
                        effective_role_id or "",
                        effective_actor_id or "",
                        effective_role_evidence or "",
                        effective_cast_credit_id or "",
                        effective_scene_id or "",
                        canonical_json(effective_quality_flags),
                        requested_notes
                        if requested_notes is not None
                        else existing_data["notes"],
                        file if file is not None else existing_data["file"],
                        now,
                        clip_id,
                    ),
                )
            connection.execute(
                "DELETE FROM skipped_clips WHERE clip_id = ?", (clip_id,)
            )
            manifest_batches = self._build_review_manifest_batches(
                connection, volume_id=clip_row["volume_id"]
            )
            source_records = self._build_source_catalog_records(connection)
            manifest_files, manifest_backups = self._publish_manifest_batches(
                manifest_batches,
                source_records=source_records,
            )
            try:
                connection.commit()
            except Exception:
                self._restore_manifest_backups(manifest_backups)
                raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        updated_detail = self.get_clip(clip_id)
        return {
            "clip_id": clip_id,
            "review": updated_detail["review"],
            "proposal_changed": updated_detail["proposal_changed"],
            "manifest_files": manifest_files,
            "source_catalog_file": str(self.manifests_dir / "sources.jsonl"),
        }

    def export_reviews(self, volume_id: str | None = None) -> list[str]:
        if volume_id is not None:
            volume_id = validate_identifier(volume_id, "volume_id")
        with self._publication_lock():
            with self._connection() as connection:
                by_volume = self._build_review_manifest_batches(
                    connection, volume_id=volume_id
                )
                source_records = self._build_source_catalog_records(connection)
            files, _ = self._publish_manifest_batches(
                by_volume,
                source_records=source_records,
            )
            return files

    def summary(self) -> dict[str, Any]:
        with self._connection() as connection:
            all_rows = self._fetch_clip_rows(connection)
            current_rows = [row for row in all_rows if row["text_is_current"]]
            volumes_rows = [dict(row) for row in connection.execute("SELECT * FROM volumes").fetchall()]
            recordings_rows = [dict(row) for row in connection.execute("SELECT * FROM recordings").fetchall()]
            runs_rows = connection.execute(
                "SELECT * FROM alignment_runs ORDER BY last_imported_at DESC LIMIT 20"
            ).fetchall()
            parts_rows = connection.execute(
                """
                SELECT rp.recording_id, rp.position, rp.source_audio_id,
                       rp.reference_path, a.local_path, a.file_name,
                       a.duration_seconds, a.availability, a.content_sha256
                FROM recording_parts rp
                JOIN audio_sources a ON a.source_audio_id = rp.source_audio_id
                ORDER BY rp.recording_id, rp.position
                """
            ).fetchall()
            section_rows = connection.execute(
                """
                SELECT rs.recording_id, rs.section_id, rs.position
                FROM recording_sections rs
                JOIN recordings r ON r.recording_id = rs.recording_id
                JOIN text_revisions tr
                  ON tr.volume_id = rs.volume_id
                 AND tr.text_revision = rs.text_revision
                 AND tr.is_current = 1
                ORDER BY rs.recording_id, rs.position
                """
            ).fetchall()
        cast_info = self.cast_summary()

        active_rows = [
            row
            for row in current_rows
            if self._is_queue_eligible(row) and not row.get("skipped_at")
        ]
        skipped_rows = [
            row
            for row in current_rows
            if self._is_queue_eligible(row) and row.get("skipped_at")
        ]
        manual_linked_rows = [
            row for row in current_rows if self._is_manual_linked(row)
        ]
        needs_manual_rows = [
            row
            for row in current_rows
            if self._needs_manual_link(row) and not row.get("skipped_at")
        ]
        not_found_reasons: Counter[str] = Counter()
        not_found_count = 0
        absent_count = 0
        found_without_segments = 0
        for row in current_rows:
            if row["latest_state"] == "not_found":
                not_found_count += 1
                not_found_reasons[str(row["proposal_reason"] or "unspecified")] += 1
            elif row["latest_state"] == "absent":
                absent_count += 1
            elif row["latest_state"] == "found":
                if not json.loads(row["proposal_segments_json"]):
                    found_without_segments += 1

        reviewed_all = [row for row in all_rows if row["review_revision"] is not None]
        active_reviewed = [row for row in active_rows if row["review_revision"] is not None]
        changed_reviews = [
            row
            for row in all_rows
            if row["review_revision"] is not None
            and row["basis_proposal_id"] != row["current_proposal_id"]
        ]
        active_ids = {row["clip_id"] for row in active_rows}
        retained_reviews = [
            row
            for row in reviewed_all
            if not row["text_is_current"] or row["clip_id"] not in active_ids
        ]

        parts_by_recording: dict[str, list[dict[str, Any]]] = {}
        for row in parts_rows:
            item = dict(row)
            parts_by_recording.setdefault(item.pop("recording_id"), []).append(item)
        sections_by_recording: dict[str, list[str]] = {}
        for row in section_rows:
            sections_by_recording.setdefault(row["recording_id"], []).append(row["section_id"])

        volume_views: list[dict[str, Any]] = []
        for volume in sorted(volumes_rows, key=lambda row: (row["display_number"], row["volume_id"])):
            volume_current_rows = [
                row for row in current_rows if row["volume_id"] == volume["volume_id"]
            ]
            volume_active = [row for row in active_rows if row["volume_id"] == volume["volume_id"]]
            volume_views.append(
                {
                    "volume_id": volume["volume_id"],
                    "collection_id": volume["collection_id"],
                    "display_number": volume["display_number"],
                    "title": volume["title"],
                    "targets": len(volume_current_rows),
                    "queue_items": len(volume_active),
                    "reviewed": sum(
                        1 for row in volume_active if row["review_revision"] is not None
                    ),
                    "recordings": sorted(
                        {
                            row["recording_id"]
                            for row in volume_current_rows
                        }
                    ),
                }
            )

        recording_views: list[dict[str, Any]] = []
        for recording in sorted(recordings_rows, key=lambda row: (row["volume_id"], row["recording_id"])):
            recording_active = [
                row for row in active_rows if row["recording_id"] == recording["recording_id"]
            ]
            recording_views.append(
                {
                    "recording_id": recording["recording_id"],
                    "volume_id": recording["volume_id"],
                    "title": recording["title"],
                    "section_ids": sections_by_recording.get(recording["recording_id"], []),
                    "parts": parts_by_recording.get(recording["recording_id"], []),
                    "queue_items": len(recording_active),
                    "reviewed": sum(
                        1 for row in recording_active if row["review_revision"] is not None
                    ),
                }
            )

        latest_runs = []
        for row in runs_rows:
            item = dict(row)
            item["alignment_metadata"] = (
                json.loads(item["alignment_metadata_json"])
                if item.get("alignment_metadata_json")
                else None
            )
            item.pop("alignment_metadata_json", None)
            item["selected_sections"] = json.loads(item.pop("selected_section_ids_json"))
            item["summary"] = json.loads(item.pop("summary_json"))
            latest_runs.append(item)

        return {
            "schema_id": ANNOTATION_SCHEMA_ID,
            "schema_version": SCHEMA_VERSION,
            "workspace": str(self.workspace),
            "manifests_dir": str(self.manifests_dir),
            "volumes": volume_views,
            "recordings": recording_views,
            "alignment_runs": latest_runs,
            "cast": cast_info,
            "counts": {
                "current_targets": len(current_rows),
                "queue_items": len(active_rows),
                "skipped": len(skipped_rows),
                "found": sum(1 for row in current_rows if row["latest_state"] == "found"),
                "found_without_segments": found_without_segments,
                "not_found": not_found_count,
                "absent": absent_count,
                "not_found_reasons": dict(sorted(not_found_reasons.items())),
                "manual_linked": len(manual_linked_rows),
                "needs_manual": len(needs_manual_rows),
                "segments": sum(
                    len(self._effective_segments(row)) for row in active_rows
                ),
                "trimmed": sum(
                    1
                    for row in active_rows
                    if any(self._effective_trim_flags(row))
                ),
                "cross_file": sum(
                    1
                    for row in active_rows
                    if self._queue_metrics(row)["cross_file"]
                ),
                "reviewed": len(reviewed_all),
                "active_reviewed": len(active_reviewed),
                "active_unreviewed": len(active_rows) - len(active_reviewed),
                "proposal_changed": len(changed_reviews),
                "retained_reviews": len(retained_reviews),
                "actors": cast_info["actors"],
                "roles": cast_info["roles"],
                "cast_credits": cast_info["credits_active"],
            },
        }
