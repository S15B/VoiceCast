"""SQLite schema and connection helpers for the local annotation library."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .models import (
    ANNOTATION_SCHEMA_ID,
    AnnotationError,
    normalize_label,
    stable_role_id,
    utc_now,
)


SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS volumes (
    volume_id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL,
    display_number INTEGER NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS text_revisions (
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 0,
    text_jsonl_path TEXT NOT NULL,
    text_jsonl_sha256 TEXT NOT NULL,
    text_jsonl_size_bytes INTEGER NOT NULL,
    fb2_source_path TEXT,
    fb2_source_sha256 TEXT,
    fb2_sha256 TEXT,
    fb2_bytes INTEGER,
    parser_name TEXT,
    parser_version TEXT,
    schema_id TEXT,
    imported_at TEXT NOT NULL,
    PRIMARY KEY (volume_id, text_revision),
    FOREIGN KEY (volume_id) REFERENCES volumes(volume_id)
);

CREATE TABLE IF NOT EXISTS sections (
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    section_id TEXT NOT NULL,
    section_ordinal INTEGER NOT NULL,
    section_kind TEXT,
    title TEXT NOT NULL DEFAULT '',
    title_present INTEGER NOT NULL DEFAULT 0,
    paragraph_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (volume_id, text_revision, section_id),
    FOREIGN KEY (volume_id, text_revision)
        REFERENCES text_revisions(volume_id, text_revision)
);

CREATE TABLE IF NOT EXISTS paragraphs (
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    paragraph_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    paragraph_ordinal INTEGER NOT NULL,
    display_text TEXT NOT NULL,
    tokens_json TEXT NOT NULL,
    PRIMARY KEY (volume_id, text_revision, paragraph_id),
    FOREIGN KEY (volume_id, text_revision, section_id)
        REFERENCES sections(volume_id, text_revision, section_id)
);

CREATE TABLE IF NOT EXISTS targets (
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    target_kind TEXT NOT NULL CHECK (target_kind IN ('paragraph', 'direct_speech')),
    target_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    paragraph_id TEXT NOT NULL,
    speech_id TEXT,
    speech_ordinal INTEGER,
    display_text TEXT NOT NULL,
    tokens_json TEXT NOT NULL,
    offset_start INTEGER NOT NULL,
    offset_end INTEGER NOT NULL,
    PRIMARY KEY (volume_id, text_revision, target_kind, target_id),
    FOREIGN KEY (volume_id, text_revision, paragraph_id)
        REFERENCES paragraphs(volume_id, text_revision, paragraph_id)
);

CREATE TABLE IF NOT EXISTS audio_sources (
    source_audio_id TEXT PRIMARY KEY,
    local_path TEXT NOT NULL,
    reference_path TEXT NOT NULL,
    file_name TEXT NOT NULL,
    content_sha256 TEXT UNIQUE,
    size_bytes INTEGER,
    mtime_ns INTEGER,
    duration_seconds REAL,
    codec_name TEXT,
    sample_rate INTEGER,
    channels INTEGER,
    layout TEXT,
    stream_time_base TEXT,
    stream_start_time_seconds REAL,
    origin_seconds REAL,
    container_duration_seconds REAL,
    usable_duration_seconds REAL,
    availability TEXT NOT NULL,
    error_message TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    volume_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (volume_id) REFERENCES volumes(volume_id)
);

CREATE TABLE IF NOT EXISTS recording_sections (
    recording_id TEXT NOT NULL,
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    section_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    PRIMARY KEY (recording_id, volume_id, text_revision, section_id),
    FOREIGN KEY (recording_id) REFERENCES recordings(recording_id),
    FOREIGN KEY (volume_id, text_revision, section_id)
        REFERENCES sections(volume_id, text_revision, section_id)
);

CREATE TABLE IF NOT EXISTS recording_parts (
    recording_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    source_audio_id TEXT NOT NULL,
    reference_path TEXT NOT NULL,
    PRIMARY KEY (recording_id, position),
    UNIQUE (recording_id, source_audio_id),
    FOREIGN KEY (recording_id) REFERENCES recordings(recording_id),
    FOREIGN KEY (source_audio_id) REFERENCES audio_sources(source_audio_id)
);

CREATE TABLE IF NOT EXISTS alignment_runs (
    alignment_run_id TEXT PRIMARY KEY,
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    alignment_file_path TEXT NOT NULL,
    alignment_sha256 TEXT NOT NULL,
    alignment_size_bytes INTEGER NOT NULL,
    alignment_metadata_json TEXT,
    selected_section_ids_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    first_imported_at TEXT NOT NULL,
    last_imported_at TEXT NOT NULL,
    import_count INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (volume_id, text_revision)
        REFERENCES text_revisions(volume_id, text_revision),
    FOREIGN KEY (recording_id) REFERENCES recordings(recording_id)
);

CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    volume_id TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    target_kind TEXT NOT NULL,
    target_id TEXT NOT NULL,
    first_alignment_run_id TEXT NOT NULL,
    last_alignment_run_id TEXT NOT NULL,
    current_proposal_id TEXT,
    latest_state TEXT NOT NULL CHECK (latest_state IN ('found', 'not_found', 'absent')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (volume_id, text_revision, recording_id, target_kind, target_id),
    FOREIGN KEY (volume_id, text_revision, target_kind, target_id)
        REFERENCES targets(volume_id, text_revision, target_kind, target_id),
    FOREIGN KEY (recording_id) REFERENCES recordings(recording_id),
    FOREIGN KEY (first_alignment_run_id) REFERENCES alignment_runs(alignment_run_id),
    FOREIGN KEY (last_alignment_run_id) REFERENCES alignment_runs(alignment_run_id)
);

CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('found', 'not_found')),
    reason TEXT,
    segments_json TEXT NOT NULL,
    raw_segments_json TEXT NOT NULL,
    start_trimmed INTEGER NOT NULL DEFAULT 0,
    end_trimmed INTEGER NOT NULL DEFAULT 0,
    proposal_hash TEXT NOT NULL,
    first_alignment_run_id TEXT NOT NULL,
    last_alignment_run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id),
    FOREIGN KEY (first_alignment_run_id) REFERENCES alignment_runs(alignment_run_id),
    FOREIGN KEY (last_alignment_run_id) REFERENCES alignment_runs(alignment_run_id)
);

CREATE TABLE IF NOT EXISTS alignment_items (
    alignment_run_id TEXT NOT NULL,
    clip_id TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    source_row_index INTEGER NOT NULL,
    PRIMARY KEY (alignment_run_id, clip_id),
    FOREIGN KEY (alignment_run_id) REFERENCES alignment_runs(alignment_run_id),
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id),
    FOREIGN KEY (proposal_id) REFERENCES proposals(proposal_id)
);

CREATE TABLE IF NOT EXISTS preparation_runs (
    run_id TEXT PRIMARY KEY,
    volume_id TEXT NOT NULL,
    volume_number INTEGER NOT NULL,
    volume_title TEXT NOT NULL,
    text_revision TEXT NOT NULL,
    text_jsonl_path TEXT NOT NULL,
    recording_id TEXT NOT NULL,
    recording_title TEXT NOT NULL,
    selected_sections_json TEXT NOT NULL,
    ordered_parts_json TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'prepared'
        CHECK (status IN ('prepared', 'running', 'completed', 'failed')),
    stage TEXT NOT NULL DEFAULT 'prepared'
        CHECK (stage IN ('prepared', 'transcribe', 'align', 'completed')),
    progress_json TEXT NOT NULL DEFAULT '{}',
    error_stage TEXT,
    error_source TEXT,
    error_message TEXT,
    asr_results_json TEXT NOT NULL DEFAULT '[]',
    alignment_run_id TEXT,
    alignment_output_path TEXT,
    alignment_metadata_path TEXT,
    alignment_sha256 TEXT,
    summary_json TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (volume_id, text_revision)
        REFERENCES text_revisions(volume_id, text_revision),
    FOREIGN KEY (recording_id) REFERENCES recordings(recording_id)
);

CREATE TABLE IF NOT EXISTS preparation_run_parts (
    run_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    source_audio_id TEXT NOT NULL,
    reference_path TEXT NOT NULL,
    local_path TEXT NOT NULL,
    content_sha256 TEXT,
    duration_seconds REAL,
    start_sec REAL NOT NULL DEFAULT 0.0,
    end_sec REAL,
    asr_start_sec REAL,
    asr_end_sec REAL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    asr_output_path TEXT,
    asr_output_sha256 TEXT,
    model_selector TEXT,
    resolved_revision TEXT,
    cache_hits INTEGER,
    cache_misses INTEGER,
    error_message TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, position),
    FOREIGN KEY (run_id) REFERENCES preparation_runs(run_id),
    FOREIGN KEY (source_audio_id) REFERENCES audio_sources(source_audio_id)
);

CREATE TABLE IF NOT EXISTS reviews (
    clip_id TEXT PRIMARY KEY,
    review_revision INTEGER NOT NULL DEFAULT 1,
    review_status TEXT NOT NULL DEFAULT 'reviewed',
    basis_proposal_id TEXT NOT NULL,
    basis_proposal_hash TEXT NOT NULL,
    segments_source TEXT NOT NULL DEFAULT 'alignment'
        CHECK (segments_source IN ('alignment', 'manual')),
    segments_json TEXT NOT NULL,
    start_trimmed INTEGER,
    end_trimmed INTEGER,
    role_id TEXT NOT NULL DEFAULT '',
    actor_id TEXT NOT NULL DEFAULT '',
    role_evidence TEXT NOT NULL DEFAULT '',
    cast_credit_id TEXT NOT NULL DEFAULT '',
    scene_id TEXT NOT NULL DEFAULT '',
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    file TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id),
    FOREIGN KEY (basis_proposal_id) REFERENCES proposals(proposal_id)
);

CREATE TABLE IF NOT EXISTS skipped_clips (
    clip_id TEXT PRIMARY KEY,
    skipped_at TEXT NOT NULL,
    FOREIGN KEY (clip_id) REFERENCES clips(clip_id)
);

CREATE TABLE IF NOT EXISTS actors (
    actor_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roles (
    role_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL UNIQUE,
    origin TEXT NOT NULL DEFAULT 'manual' CHECK (origin IN ('cast', 'manual')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pinned_roles (
    normalized_key TEXT PRIMARY KEY,
    sort_order INTEGER NOT NULL,
    pinned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cast_snapshots (
    cast_snapshot_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    first_imported_at TEXT NOT NULL,
    last_imported_at TEXT NOT NULL,
    import_count INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS cast_credits (
    cast_credit_id TEXT PRIMARY KEY,
    cast_snapshot_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    source_sheet TEXT NOT NULL DEFAULT '',
    excel_row INTEGER,
    item_index INTEGER,
    credited_person TEXT NOT NULL,
    raw_item TEXT NOT NULL DEFAULT '',
    clean_label TEXT NOT NULL,
    matching_key TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (cast_snapshot_id) REFERENCES cast_snapshots(cast_snapshot_id),
    FOREIGN KEY (actor_id) REFERENCES actors(actor_id)
);

CREATE INDEX IF NOT EXISTS idx_text_revisions_current
    ON text_revisions(volume_id, is_current);
CREATE INDEX IF NOT EXISTS idx_sections_order
    ON sections(volume_id, text_revision, section_ordinal);
CREATE INDEX IF NOT EXISTS idx_paragraphs_section_order
    ON paragraphs(volume_id, text_revision, section_id, paragraph_ordinal);
CREATE INDEX IF NOT EXISTS idx_targets_paragraph
    ON targets(volume_id, text_revision, paragraph_id);
CREATE INDEX IF NOT EXISTS idx_clips_recording
    ON clips(recording_id, volume_id, text_revision);
CREATE INDEX IF NOT EXISTS idx_proposals_clip
    ON proposals(clip_id, created_at);
CREATE INDEX IF NOT EXISTS idx_alignment_items_run
    ON alignment_items(alignment_run_id);
CREATE INDEX IF NOT EXISTS idx_preparation_runs_recording
    ON preparation_runs(recording_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_preparation_runs_volume
    ON preparation_runs(volume_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_preparation_run_parts_run
    ON preparation_run_parts(run_id, position);
CREATE INDEX IF NOT EXISTS idx_reviews_basis
    ON reviews(basis_proposal_id);
CREATE INDEX IF NOT EXISTS idx_pinned_roles_order
    ON pinned_roles(sort_order, normalized_key);
CREATE INDEX IF NOT EXISTS idx_cast_credits_role
    ON cast_credits(normalized_key, is_active);
CREATE INDEX IF NOT EXISTS idx_cast_credits_actor
    ON cast_credits(actor_id, is_active);
CREATE INDEX IF NOT EXISTS idx_cast_credits_snapshot
    ON cast_credits(cast_snapshot_id);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


def _migrate_roles_to_global(connection: sqlite3.Connection) -> dict[str, str]:
    """Merge legacy section-scoped roles into one global role per normalized name."""
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(roles)").fetchall()
    }
    if "scope_kind" not in columns:
        return {}

    rows = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM roles ORDER BY created_at, role_id"
        ).fetchall()
    ]
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        normalized = str(
            row.get("normalized_name")
            or normalize_label(row.get("display_name") or "")
        ).strip()
        if normalized:
            grouped.setdefault(normalized, []).append(row)

    connection.execute("DROP TABLE IF EXISTS roles_global_migration")
    connection.execute(
        """
        CREATE TABLE roles_global_migration (
            role_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            normalized_name TEXT NOT NULL UNIQUE,
            origin TEXT NOT NULL DEFAULT 'manual'
                CHECK (origin IN ('cast', 'manual')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    now = utc_now()
    role_id_map: dict[str, str] = {}
    for normalized, group in grouped.items():
        target_role_id = stable_role_id(normalized_name=normalized)
        old_role_ids = sorted(
            {
                str(row["role_id"])
                for row in group
                if row.get("role_id")
            }
        )
        if old_role_ids:
            placeholders = ",".join("?" for _ in old_role_ids)
            connection.execute(
                f"UPDATE reviews SET role_id = ? WHERE role_id IN ({placeholders})",
                [target_role_id, *old_role_ids],
            )
            for old_role_id in old_role_ids:
                if old_role_id != target_role_id:
                    role_id_map[old_role_id] = target_role_id
        representative = sorted(
            group,
            key=lambda row: (
                str(row.get("created_at") or ""),
                str(row.get("role_id") or ""),
            ),
        )[0]
        display_name = str(
            representative.get("display_name") or normalized
        )
        origin = (
            "cast"
            if any(str(row.get("origin") or "") == "cast" for row in group)
            else "manual"
        )
        created_values = [
            str(row["created_at"])
            for row in group
            if row.get("created_at")
        ]
        updated_values = [
            str(row["updated_at"])
            for row in group
            if row.get("updated_at")
        ]
        connection.execute(
            """
            INSERT INTO roles_global_migration(
                role_id, display_name, normalized_name, origin,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                target_role_id,
                display_name,
                normalized,
                origin,
                min(created_values) if created_values else now,
                max(updated_values) if updated_values else now,
            ),
        )

    connection.execute("DROP TABLE roles")
    connection.execute("ALTER TABLE roles_global_migration RENAME TO roles")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_roles_global_name "
        "ON roles(normalized_name)"
    )
    return role_id_map


def initialize(db_path: str | Path) -> dict[str, str]:
    connection = connect(db_path)
    try:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA_SQL)
        role_id_map = _migrate_roles_to_global(connection)
        review_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(reviews)").fetchall()
        }
        if "start_trimmed" not in review_columns:
            connection.execute("ALTER TABLE reviews ADD COLUMN start_trimmed INTEGER")
        if "end_trimmed" not in review_columns:
            connection.execute("ALTER TABLE reviews ADD COLUMN end_trimmed INTEGER")
        if "segments_source" not in review_columns:
            connection.execute(
                "ALTER TABLE reviews ADD COLUMN segments_source TEXT NOT NULL "
                "DEFAULT 'alignment' "
                "CHECK (segments_source IN ('alignment', 'manual'))"
            )
        connection.execute(
            """
            UPDATE reviews SET
                start_trimmed = COALESCE(
                    start_trimmed,
                    (SELECT p.start_trimmed FROM proposals p
                     WHERE p.proposal_id = reviews.basis_proposal_id),
                    0
                ),
                end_trimmed = COALESCE(
                    end_trimmed,
                    (SELECT p.end_trimmed FROM proposals p
                     WHERE p.proposal_id = reviews.basis_proposal_id),
                    0
                )
            WHERE start_trimmed IS NULL OR end_trimmed IS NULL
            """
        )
        row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()
        if row is not None and str(row["value"]) != ANNOTATION_SCHEMA_ID:
            raise AnnotationError(
                "unsupported annotation library schema: "
                f"{row['value']} (expected {ANNOTATION_SCHEMA_ID})"
            )
        connection.execute(
            "INSERT OR IGNORE INTO metadata(key, value) VALUES ('schema_version', ?)",
            (ANNOTATION_SCHEMA_ID,),
        )
        connection.commit()
        return role_id_map
    finally:
        connection.close()
