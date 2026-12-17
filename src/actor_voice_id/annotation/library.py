"""SQLite-backed annotation library and alignment importer."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from ..alignment.pipeline import build_summary as build_alignment_summary
from ..artifacts import sha256_file
from ..audio.source import AudioDecodeError, DependencyError, probe_source_live, source_identity
from .models import (
    ANNOTATION_SCHEMA_ID,
    DEFAULT_MANIFESTS_DIR,
    DEFAULT_WORKSPACE,
    AnnotationError,
    AnnotationImportError,
    AnnotationNotFoundError,
    canonical_json,
    normalize_required_text,
    proposal_hash as compute_proposal_hash,
    proposal_payload,
    require_finite_number,
    review_manifest_record,
    save_review_manifest_records,
    sha256_text,
    stable_alignment_run_id,
    stable_audio_source_id,
    stable_clip_id,
    stable_proposal_id,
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
        initialize(self.db_path)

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
                    volume_title_value,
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
                rv.segments_json AS review_segments_json,
                rv.start_trimmed AS review_start_trimmed,
                rv.end_trimmed AS review_end_trimmed,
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
        return (
            row["latest_state"] == "found"
            and row["proposal_status"] == "found"
            and bool(json.loads(row["proposal_segments_json"]))
        )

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
    ) -> dict[str, Any]:
        matching_row = next(
            (row for row in all_rows if row["clip_id"] == clip_id),
            None,
        )
        alignment_active = bool(
            matching_row is not None
            and matching_row["text_is_current"]
            and self._is_active(matching_row)
        )
        skipped = bool(matching_row and matching_row.get("skipped_at"))
        active_rows = [
            row
            for row in all_rows
            if row["text_is_current"]
            and self._is_active(row)
            and not row.get("skipped_at")
            and (target_kind is None or row["target_kind"] == target_kind)
        ]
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
        }

    def _row_to_queue_item(
        self,
        row: dict[str, Any],
        queue_position: int | None,
    ) -> dict[str, Any]:
        segments = self._segment_list(row["proposal_segments_json"])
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
        skipped = bool(row.get("skipped_at"))
        queue_eligible = alignment_active and not skipped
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
            "audio_files": raw_audio_files,
            "segment_count": len(segments),
            "start_trimmed": start_trimmed,
            "end_trimmed": end_trimmed,
            "cross_file": len(segments) > 1,
            "reviewed": reviewed,
            "review_status": row["review_status"] or "unreviewed",
            "review_revision": row["review_revision"],
            "proposal_changed": proposal_changed,
            "queue_position": queue_position,
            "alignment_active": alignment_active,
            "skipped": skipped,
            "skipped_at": row.get("skipped_at"),
            "queue_eligible": queue_eligible,
        }

    def list_queue(
        self,
        *,
        scope: str = "active",
        volume_id: str | None = None,
        recording_id: str | None = None,
        target_kind: str | None = None,
        limit: int | None = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if scope not in {"active", "skipped", "retained", "changed", "reviewed", "all"}:
            raise AnnotationError(f"unknown queue scope: {scope}")
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        if limit is not None and (limit < 1 or limit > 1000):
            raise AnnotationError("limit must be between 1 and 1000")
        if offset < 0:
            raise AnnotationError("offset must be non-negative")
        if volume_id is not None:
            volume_id = validate_identifier(volume_id, "volume_id")
        if recording_id is not None:
            recording_id = validate_identifier(recording_id, "recording_id")

        with self._connection() as connection:
            all_rows = self._fetch_clip_rows(connection)
        position_by_clip: dict[str, int] = {}
        active_counter = 0
        for row in all_rows:
            if (
                row["text_is_current"]
                and self._is_active(row)
                and not row.get("skipped_at")
            ):
                active_counter += 1
                position_by_clip[row["clip_id"]] = active_counter

        items = []
        active_total_after_filters = 0
        active_reviewed_after_filters = 0
        skipped_total_after_filters = 0
        for row in all_rows:
            if volume_id is not None and row["volume_id"] != volume_id:
                continue
            if recording_id is not None and row["recording_id"] != recording_id:
                continue
            if target_kind is not None and row["target_kind"] != target_kind:
                continue
            alignment_active = bool(
                row["text_is_current"] and self._is_active(row)
            )
            skipped = bool(row.get("skipped_at"))
            active = alignment_active and not skipped
            reviewed = row["review_revision"] is not None
            item = self._row_to_queue_item(row, position_by_clip.get(row["clip_id"]))
            if skipped:
                skipped_total_after_filters += 1
            if active:
                active_total_after_filters += 1
                if reviewed:
                    active_reviewed_after_filters += 1
            if scope == "active" and not active:
                continue
            if scope == "skipped" and not skipped:
                continue
            if scope == "retained" and alignment_active:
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

    def get_clip(
        self,
        clip_id: str,
        *,
        target_kind: str | None = None,
    ) -> dict[str, Any]:
        if target_kind is not None and target_kind not in ("paragraph", "direct_speech"):
            raise AnnotationError("target_kind must be paragraph or direct_speech")
        with self._connection() as connection:
            row = connection.execute(
                self._clip_join_sql() + " WHERE c.clip_id = ?", (clip_id,)
            ).fetchone()
            if row is None:
                raise AnnotationNotFoundError(f"clip not found: {clip_id}")
            clip_row = dict(row)

            all_clip_rows = self._fetch_clip_rows(connection)
            queue_context = self._queue_context(
                all_clip_rows, clip_id, target_kind=target_kind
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

            history_rows = connection.execute(
                "SELECT * FROM proposals WHERE clip_id = ? ORDER BY created_at, proposal_id",
                (clip_id,),
            ).fetchall()
            history = [
                self._proposal_view(connection, dict(item)) for item in history_rows
            ]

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
            }

    def review_resume(
        self,
        *,
        volume_id: str | None = None,
        recording_id: str | None = None,
        target_kind: str | None = None,
    ) -> dict[str, Any]:
        """Return the first unreviewed active item, falling back to the first active item."""
        queue = self.list_queue(
            scope="active",
            volume_id=volume_id,
            recording_id=recording_id,
            target_kind=target_kind,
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
    ) -> str | None:
        """Return the next active unreviewed clip after a clip, wrapping once."""
        queue = self.list_queue(
            scope="active",
            volume_id=volume_id,
            recording_id=recording_id,
            target_kind=target_kind,
            limit=None,
        )
        items = queue["items"]
        current_index = next(
            (
                index
                for index, item in enumerate(items)
                if item["clip_id"] == after_clip_id
            ),
            None,
        )
        if current_index is None:
            ordered = items
        else:
            ordered = items[current_index + 1 :] + items[: current_index + 1]
        return next(
            (item["clip_id"] for item in ordered if not item["reviewed"]),
            None,
        )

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
                t.section_id,
                p.paragraph_ordinal,
                t.speech_ordinal,
                v.display_number,
                s.section_ordinal
            FROM reviews rv
            JOIN clips c ON c.clip_id = rv.clip_id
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
        except Exception:
            self._restore_manifest_backups(backups)
            raise
        return files, backups

    def save_review(
        self,
        clip_id: str,
        *,
        segments: Sequence[dict[str, Any]] | None = None,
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
        if current_proposal is None:
            raise AnnotationError("clip has no alignment proposal")
        if current_proposal["status"] != "found" or not current_proposal["segments"]:
            raise AnnotationError("current proposal has no audio intervals to review")

        requested_segments = (
            current_proposal["segments"] if segments is None else segments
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

        flags = [str(flag).strip() for flag in quality_flags or [] if str(flag).strip()]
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
                        basis_proposal_hash, segments_json, start_trimmed, end_trimmed,
                        role_id, actor_id, role_evidence, cast_credit_id, scene_id,
                        quality_flags_json, notes, file, created_at, updated_at
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip_id,
                        review_status,
                        current_proposal["proposal_id"],
                        current_proposal["proposal_hash"],
                        canonical_json(normalized_segments),
                        1 if effective_start_trimmed else 0,
                        1 if effective_end_trimmed else 0,
                        role_id or "",
                        actor_id or "",
                        role_evidence or "",
                        cast_credit_id or "",
                        scene_id or "",
                        canonical_json(flags),
                        notes or "",
                        file or "",
                        now,
                        now,
                    ),
                )
            else:
                existing_data = dict(existing)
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
                        current_proposal["proposal_id"],
                        current_proposal["proposal_hash"],
                        canonical_json(normalized_segments),
                        1 if effective_start_trimmed else 0,
                        1 if effective_end_trimmed else 0,
                        role_id if role_id is not None else existing_data["role_id"],
                        actor_id if actor_id is not None else existing_data["actor_id"],
                        role_evidence
                        if role_evidence is not None
                        else existing_data["role_evidence"],
                        cast_credit_id
                        if cast_credit_id is not None
                        else existing_data["cast_credit_id"],
                        scene_id if scene_id is not None else existing_data["scene_id"],
                        canonical_json(flags)
                        if quality_flags is not None
                        else existing_data["quality_flags_json"],
                        notes if notes is not None else existing_data["notes"],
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
            manifest_files, manifest_backups = self._publish_manifest_batches(
                manifest_batches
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
        }

    def export_reviews(self, volume_id: str | None = None) -> list[str]:
        if volume_id is not None:
            volume_id = validate_identifier(volume_id, "volume_id")
        with self._publication_lock():
            with self._connection() as connection:
                by_volume = self._build_review_manifest_batches(
                    connection, volume_id=volume_id
                )
            files, _ = self._publish_manifest_batches(by_volume)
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

        alignment_active_rows = [row for row in current_rows if self._is_active(row)]
        skipped_rows = [row for row in alignment_active_rows if row.get("skipped_at")]
        active_rows = [row for row in alignment_active_rows if not row.get("skipped_at")]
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
            "counts": {
                "current_targets": len(current_rows),
                "queue_items": len(active_rows),
                "skipped": len(skipped_rows),
                "found": sum(1 for row in current_rows if row["latest_state"] == "found"),
                "found_without_segments": found_without_segments,
                "not_found": not_found_count,
                "absent": absent_count,
                "not_found_reasons": dict(sorted(not_found_reasons.items())),
                "segments": sum(
                    len(json.loads(row["proposal_segments_json"])) for row in active_rows
                ),
                "trimmed": sum(
                    1
                    for row in active_rows
                    if any(self._effective_trim_flags(row))
                ),
                "cross_file": sum(
                    1
                    for row in active_rows
                    if len(json.loads(row["proposal_segments_json"])) > 1
                ),
                "reviewed": len(reviewed_all),
                "active_reviewed": len(active_reviewed),
                "active_unreviewed": len(active_rows) - len(active_reviewed),
                "proposal_changed": len(changed_reviews),
                "retained_reviews": len(retained_reviews),
            },
        }
