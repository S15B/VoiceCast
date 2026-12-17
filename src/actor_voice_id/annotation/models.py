"""Shared identifiers, validation, and JSON helpers for the annotation app."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ANNOTATION_SCHEMA_ID = "speech-processing.annotation-library.v1"
REVIEW_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_WORKSPACE = Path("data/annotation")
DEFAULT_MANIFESTS_DIR = Path("manifests")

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


def stable_audio_source_id(content_sha256: str | None, fallback_path: str) -> str:
    if content_sha256:
        return "aud-" + content_sha256[:16]
    return "aud-ref-" + sha256_path(fallback_path)[:16]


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
        "clip_id": clip["clip_id"],
        "target_id": clip["target_id"],
        "target_kind": clip["target_kind"],
        "volume_id": clip["volume_id"],
        "text_revision": clip["text_revision"],
        "recording_id": clip["recording_id"],
        "proposal_id": review["basis_proposal_id"],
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
