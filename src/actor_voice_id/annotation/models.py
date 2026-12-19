"""Shared identifiers, validation, and JSON helpers for the annotation app."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ANNOTATION_SCHEMA_ID = "speech-processing.annotation-library.v1"
REVIEW_MANIFEST_SCHEMA_VERSION = 2
REVIEW_SEGMENT_SOURCES = ("alignment", "manual")
SOURCE_CATALOG_SCHEMA_VERSION = 1
PREPARATION_RUN_SCHEMA_VERSION = 1
MAX_COLLECTION_VOLUMES = 6
DEFAULT_WORKSPACE = Path("data/annotation")
DEFAULT_MANIFESTS_DIR = Path("manifests")
DEFAULT_CAST_CREDITS = Path("data/cast/cast_credits.csv")
QUALITY_FLAG_CATALOG: tuple[tuple[str, str], ...] = (
    ("overlapping_speakers", "Несколько голосов / перекрытие"),
    ("music", "Музыка"),
    ("strong_effects", "Сильные эффекты"),
    ("incomplete_words", "Неполные слова"),
    ("text_mismatch", "Расхождение с текстом"),
    ("uncertain_role", "Неуверенная роль"),
    ("uncertain_actor", "Неуверенный актёр"),
)

_IDENTIFIER_RE = re.compile(r"^\w[\w.-]{0,127}$", re.UNICODE)


class AnnotationError(ValueError):
    """Base error for annotation library and web-application failures."""


class AnnotationImportError(AnnotationError):
    """Raised when imported pipeline artifacts are invalid or inconsistent."""


class AnnotationNotFoundError(AnnotationError):
    """Raised when a requested clip, volume, or target is absent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_path(value: str) -> str:
    return sha256_text(str(Path(value)))


def normalize_label(value: Any) -> str:
    """Normalize a role, actor, or credit label for matching."""
    if value is None:
        return ""
    normalized = (
        unicodedata.normalize("NFKC", str(value)).casefold().replace("ё", "е")
    )
    return " ".join(normalized.split())


def validate_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise AnnotationError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned or not _IDENTIFIER_RE.fullmatch(cleaned):
        raise AnnotationError(
            f"{field_name} must start with a letter, digit, or underscore and "
            "contain only letters, digits, underscore, dot, or hyphen (max 128 characters)"
        )
    return cleaned


def normalize_required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnnotationError(f"{field_name} is required")
    return value.strip()


def require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnotationImportError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise AnnotationImportError(f"{field_name} must be finite")
    return number


def stable_clip_id(
    *,
    volume_id: str,
    text_revision: str,
    recording_id: str,
    target_kind: str,
    target_id: str,
) -> str:
    payload = canonical_json(
        [volume_id, text_revision, recording_id, target_kind, target_id]
    )
    return "clip-" + sha256_text(payload)[:20]


def stable_proposal_id(clip_id: str, proposal_hash: str) -> str:
    return "prop-" + sha256_text(f"{clip_id}\0{proposal_hash}")[:20]


def stable_alignment_run_id(
    *,
    volume_id: str,
    text_revision: str,
    recording_id: str,
    selected_sections: Iterable[str],
    alignment_sha256: str,
) -> str:
    payload = canonical_json(
        [
            volume_id,
            text_revision,
            recording_id,
            sorted(set(selected_sections)),
            alignment_sha256,
        ]
    )
    return "run-" + sha256_text(payload)[:20]


def stable_preparation_run_id(
    *,
    volume_id: str,
    text_revision: str,
    recording_id: str,
    selected_sections: Iterable[str],
    parts: Iterable[dict[str, Any]],
    settings: dict[str, Any],
) -> str:
    payload = canonical_json(
        {
            "volume_id": volume_id,
            "text_revision": text_revision,
            "recording_id": recording_id,
            "selected_sections": list(selected_sections),
            "parts": list(parts),
            "settings": settings,
        }
    )
    return "prep-" + sha256_text(payload)[:20]


def stable_audio_source_id(content_sha256: str | None, fallback_path: str) -> str:
    if content_sha256:
        return "aud-" + content_sha256[:16]
    return "aud-ref-" + sha256_path(fallback_path)[:16]


def stable_actor_id(display_name: str) -> str:
    normalized = normalize_label(display_name)
    if not normalized:
        raise AnnotationError("actor display_name is required")
    return "actor-" + sha256_text(normalized)[:16]


def stable_role_id(
    *,
    normalized_name: str,
    scope_kind: str | None = None,
    volume_id: str = "",
    section_id: str = "",
    scene_id: str = "",
) -> str:
    """Return a global role ID; legacy scope arguments are intentionally ignored."""
    del scope_kind, volume_id, section_id, scene_id
    return "role-" + sha256_text(normalized_name)[:20]


def stable_cast_snapshot_id(content_sha256: str) -> str:
    return "cast-snap-" + sha256_text(content_sha256)[:16]


def stable_cast_credit_id(
    *,
    source_sheet: str,
    excel_row: int | None,
    item_index: int | None,
    credited_person: str,
    raw_item: str,
) -> str:
    payload = canonical_json(
        [
            source_sheet,
            excel_row,
            item_index,
            normalize_label(credited_person),
            raw_item,
        ]
    )
    return "credit-" + sha256_text(payload)[:20]


def normalize_quality_flags(flags: Iterable[Any]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    if isinstance(flags, str):
        flags = [flags]
    for value in flags:
        if value is None:
            continue
        flag = str(value).strip()
        if not flag or flag in seen:
            continue
        if len(flag) > 128:
            raise AnnotationError("quality flag is too long (max 128 characters)")
        normalized.append(flag)
        seen.add(flag)
    return normalized


def proposal_payload(
    *,
    status: str,
    reason: str | None,
    segments: list[dict[str, Any]],
    start_trimmed: bool,
    end_trimmed: bool,
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "segments": segments,
        "start_trimmed": bool(start_trimmed),
        "end_trimmed": bool(end_trimmed),
    }


def proposal_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def review_manifest_record(
    *,
    review: dict[str, Any],
    clip: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": REVIEW_MANIFEST_SCHEMA_VERSION,
        "source_catalog_file": "../sources.jsonl",
        "clip_id": clip["clip_id"],
        "target_id": clip["target_id"],
        "target_kind": clip["target_kind"],
        "volume_id": clip["volume_id"],
        "text_revision": clip["text_revision"],
        "recording_id": clip["recording_id"],
        "section_id": clip.get("section_id"),
        "section_ordinal": clip.get("section_ordinal"),
        "proposal_id": review["basis_proposal_id"],
        "segments_source": review.get("segments_source") or "alignment",
        "alignment_status_at_review": (
            clip.get("basis_proposal_status")
            or review.get("basis_alignment_status")
            or clip.get("latest_state")
        ),
        "alignment_reason_at_review": (
            clip.get("basis_proposal_reason")
            if clip.get("basis_proposal_reason") is not None
            else review.get("basis_alignment_reason")
        ),
        "current_alignment_status": clip.get("latest_state"),
        "segments": review["segments"],
        "start_trimmed": bool(review.get("start_trimmed", False)),
        "end_trimmed": bool(review.get("end_trimmed", False)),
        "role_id": review["role_id"],
        "actor_id": review["actor_id"],
        "role_evidence": review["role_evidence"],
        "cast_credit_id": review["cast_credit_id"],
        "scene_id": review["scene_id"],
        "review_status": review["review_status"],
        "quality_flags": review["quality_flags"],
        "notes": review["notes"],
        "review_revision": review["review_revision"],
        "file": review["file"],
        "updated_at": review["updated_at"],
    }


def save_review_manifest_records(
    manifests_dir: str | Path,
    volume_id: str,
    records: Iterable[dict[str, Any]],
) -> Path:
    """Atomically publish one volume's review JSONL snapshot.

    ``write_jsonl`` performs the temporary-file replacement so a failure never
    truncates the previous snapshot.
    """
    from ..artifacts import write_jsonl

    output_path = Path(manifests_dir) / "reviews" / f"{volume_id}.jsonl"
    write_jsonl(records, str(output_path))
    return output_path


def source_catalog_record(
    *,
    source: dict[str, Any],
    recordings: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build a metadata-only catalog record for one original audio source."""
    local_path = source.get("local_path")
    relative_path: str | None = None
    if isinstance(local_path, str) and local_path:
        try:
            relative_path = Path(local_path).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            relative_path = None
    return {
        "schema_version": SOURCE_CATALOG_SCHEMA_VERSION,
        "source_audio_id": source["source_audio_id"],
        "content_sha256": source.get("content_sha256"),
        "file_name": source.get("file_name"),
        "reference_path": source.get("reference_path"),
        "relative_path": relative_path,
        "size_bytes": source.get("size_bytes"),
        "duration_seconds": source.get("duration_seconds"),
        "container_duration_seconds": source.get("container_duration_seconds"),
        "codec_name": source.get("codec_name"),
        "sample_rate": source.get("sample_rate"),
        "channels": source.get("channels"),
        "layout": source.get("layout"),
        "availability": source.get("availability"),
        "recordings": list(recordings),
    }


def save_source_catalog_records(
    manifests_dir: str | Path,
    records: Iterable[dict[str, Any]],
) -> Path:
    """Atomically publish the metadata-only source catalog."""
    from ..artifacts import write_jsonl

    output_path = Path(manifests_dir) / "sources.jsonl"
    write_jsonl(records, str(output_path))
    return output_path
