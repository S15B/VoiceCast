"""Preparation workflow: FB2 sections, MP3 groups, and background pipeline runs."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..alignment import (
    ALIGNER_NAME,
    ALIGNER_VERSION,
    align_files,
    alignment_metadata_path,
)
from ..artifacts import sha256_file
from ..asr.engine import (
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    MAX_CPU_THREADS,
    MODEL_REPO_IDS,
    ModelResolutionError,
    resolve_model_live,
)
from ..asr.overlap import (
    DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
)
from ..asr.transcribe import DEFAULT_MODEL_CACHE_DIR, run_transcription
from ..asr.windows import (
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    MAX_WINDOW_SECONDS,
)
from .library import AnnotationLibrary
from .models import AnnotationError


_LEADING_NUMBER_RE = re.compile(r"^\s*(\d+(?:[-_. ]\d+)*)")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_DIGITS_RE = re.compile(r"\d+")


def _natural_key(value: str) -> list[tuple[int, int | str]]:
    return [
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in _NATURAL_SPLIT_RE.split(value)
        if part
    ]


def _leading_number_parts(file_name: str) -> tuple[str | None, tuple[int, ...]]:
    stem = Path(file_name).stem
    match = _LEADING_NUMBER_RE.match(stem)
    if match is None:
        return None, ()
    numbers = tuple(int(value) for value in _DIGITS_RE.findall(match.group(1)))
    if not numbers:
        return None, ()
    return str(numbers[0]), numbers


def suggest_audio_groups(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Group local audio parts by leading filename number and sort numerically."""
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Sequence):
        raise AnnotationError("audio_paths must be a list of local file paths")
    seen: set[str] = set()
    grouped: dict[str, list[dict[str, Any]]] = {}
    input_count = 0
    for raw_path in paths:
        cleaned = str(raw_path).strip()
        if not cleaned:
            continue
        input_count += 1
        part_path = Path(cleaned).expanduser()
        if not part_path.is_absolute():
            part_path = (Path.cwd() / part_path).resolve()
        else:
            part_path = part_path.resolve()
        if str(part_path) in seen:
            continue
        seen.add(str(part_path))
        if not part_path.is_file():
            raise AnnotationError(f"audio part not found: {part_path}")
        group_key, numeric_order = _leading_number_parts(part_path.name)
        grouped.setdefault(group_key or "", []).append(
            {
                "provided_path": cleaned,
                "path": str(part_path),
                "file_name": part_path.name,
                "group_key": group_key,
                "numeric_order": list(numeric_order),
            }
        )

    groups: list[dict[str, Any]] = []
    for group_key, parts in grouped.items():
        parts.sort(
            key=lambda part: (
                (0, tuple(part["numeric_order"]))
                if part["numeric_order"]
                else (1, ()),
                _natural_key(part["file_name"]),
                part["path"],
            )
        )
        for position, part in enumerate(parts, start=1):
            part["position"] = position
        groups.append(
            {
                "group_key": group_key,
                "leading_number": int(group_key) if group_key.isdigit() else None,
                "label": (
                    f"Группа {group_key}"
                    if group_key
                    else "Без ведущего номера"
                ),
                "parts": parts,
            }
        )
    groups.sort(
        key=lambda group: (
            (0, group["leading_number"], group["group_key"])
            if group["leading_number"] is not None
            else (1, 0, "")
        )
    )
    return {
        "schema_version": 1,
        "input_count": input_count,
        "unique_count": len(seen),
        "groups": groups,
    }


def _as_bool(value: Any, default: bool, field_name: str) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
    raise AnnotationError(f"{field_name} must be boolean")


def _resolve_setting_path(value: Any, default: Path, field_name: str) -> Path:
    if value is None or str(value).strip() == "":
        return default.resolve()
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _cached_model_available(
    selector: str,
    cache_dir: str | Path,
    revision: str,
) -> bool:
    path = Path(cache_dir).expanduser()
    if not path.is_dir():
        return False
    try:
        resolve_model_live(selector, path, None, revision, False)
    except (ModelResolutionError, OSError, ImportError):
        return False
    return True


def default_model_cache_dir(
    selector: str,
    revision: str,
    workspace: str | Path,
) -> Path:
    """Prefer a valid workspace cache, then an existing project model cache."""
    workspace_path = Path(workspace).expanduser().resolve()
    workspace_cache = (workspace_path / "asr" / "models").resolve()
    if _cached_model_available(selector, workspace_cache, revision):
        return workspace_cache
    project_cache = Path(DEFAULT_MODEL_CACHE_DIR).expanduser().resolve()
    if project_cache != workspace_cache and _cached_model_available(
        selector, project_cache, revision
    ):
        return project_cache
    return workspace_cache


def normalize_preparation_settings(
    raw: dict[str, Any] | None,
    workspace: str | Path,
) -> dict[str, Any]:
    """Validate app settings and resolve storage paths for reproducibility."""
    values = dict(raw or {})
    workspace_path = Path(workspace).expanduser().resolve()
    model_selector = str(
        values.get("model_selector") or values.get("model") or DEFAULT_MODEL
    ).strip()
    if model_selector not in MODEL_REPO_IDS:
        raise AnnotationError(
            f"model must be one of {', '.join(sorted(MODEL_REPO_IDS))}"
        )
    model_revision = str(values.get("model_revision") or "main").strip()
    if not model_revision:
        raise AnnotationError("model_revision must not be empty")
    allow_download = _as_bool(values.get("allow_download"), False, "allow_download")
    try:
        cpu_threads = int(values.get("cpu_threads", DEFAULT_CPU_THREADS))
    except (TypeError, ValueError) as exc:
        raise AnnotationError("cpu_threads must be an integer") from exc
    if isinstance(values.get("cpu_threads"), bool) or not 1 <= cpu_threads <= MAX_CPU_THREADS:
        raise AnnotationError(
            f"cpu_threads must be between 1 and {MAX_CPU_THREADS}"
        )

    def positive_number(key: str, default: float) -> float:
        raw_value = values.get(key, default)
        try:
            number = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise AnnotationError(f"{key} must be a number") from exc
        if not math.isfinite(number) or number <= 0.0:
            raise AnnotationError(f"{key} must be finite and positive")
        return number

    window_seconds = positive_number("window_seconds", DEFAULT_WINDOW_SECONDS)
    if window_seconds > MAX_WINDOW_SECONDS + 1e-9:
        raise AnnotationError(f"window_seconds must not exceed {MAX_WINDOW_SECONDS}")
    overlap_seconds = float(values.get("overlap_seconds", DEFAULT_OVERLAP_SECONDS))
    if (
        not math.isfinite(overlap_seconds)
        or overlap_seconds < 0.0
        or overlap_seconds >= window_seconds
    ):
        raise AnnotationError(
            "overlap_seconds must satisfy 0 <= overlap_seconds < window_seconds"
        )
    match_tolerance = positive_number(
        "match_tolerance_seconds", DEFAULT_WORD_MATCH_TOLERANCE_SECONDS
    )
    conflict_tolerance = positive_number(
        "conflict_tolerance_seconds", DEFAULT_CONFLICT_TOLERANCE_SECONDS
    )
    cache_dir = _resolve_setting_path(
        values.get("cache_dir"), workspace_path / "asr" / "cache", "cache_dir"
    )
    raw_model_cache_dir = values.get("model_cache_dir")
    if raw_model_cache_dir is None or str(raw_model_cache_dir).strip() == "":
        model_cache_dir = default_model_cache_dir(
            model_selector, model_revision, workspace_path
        )
    else:
        model_cache_dir = _resolve_setting_path(
            raw_model_cache_dir,
            workspace_path / "asr" / "models",
            "model_cache_dir",
        )
    model_dir_value = values.get("model_dir")
    model_dir = None
    if model_dir_value is not None and str(model_dir_value).strip():
        model_dir = str(
            _resolve_setting_path(model_dir_value, workspace_path / "asr" / "models", "model_dir")
        )
    return {
        "model_selector": model_selector,
        "model_revision": model_revision,
        "allow_download": allow_download,
        "cpu_threads": cpu_threads,
        "window_seconds": window_seconds,
        "overlap_seconds": overlap_seconds,
        "match_tolerance_seconds": match_tolerance,
        "conflict_tolerance_seconds": conflict_tolerance,
        "cache_dir": str(cache_dir),
        "model_cache_dir": str(model_cache_dir),
        "model_dir": model_dir,
        "aligner_name": ALIGNER_NAME,
        "aligner_version": ALIGNER_VERSION,
    }


def build_preparation_summary(
    records: Sequence[dict[str, Any]],
    *,
    selected_sections: Sequence[dict[str, Any]],
    parts: Sequence[dict[str, Any]],
    settings: dict[str, Any],
    alignment_run_id: str | None = None,
) -> dict[str, Any]:
    """Summarize alignment counts and explain selected-section/ASR scope."""
    found = 0
    trimmed = 0
    start_trimmed = 0
    end_trimmed = 0
    cross_file = 0
    not_found = 0
    not_found_reasons: Counter[str] = Counter()
    for record in records:
        status = record.get("status")
        if status == "found":
            found += 1
            start_flag = bool(record.get("start_trimmed"))
            end_flag = bool(record.get("end_trimmed"))
            if start_flag:
                start_trimmed += 1
            if end_flag:
                end_trimmed += 1
            if start_flag or end_flag:
                trimmed += 1
            segments = record.get("segments") or []
            audio_files = {
                str(segment.get("audio_file"))
                for segment in segments
                if isinstance(segment, dict) and segment.get("audio_file")
            }
            if len(audio_files) > 1:
                cross_file += 1
        elif status == "not_found":
            not_found += 1
            not_found_reasons[str(record.get("reason") or "unspecified")] += 1

    coverage: list[dict[str, Any]] = []
    for part in parts:
        asr_coverage = part.get("asr_coverage")
        if isinstance(asr_coverage, dict):
            start_sec = float(asr_coverage["start_sec"])
            end_sec = float(asr_coverage["end_sec"])
        else:
            start_sec = float(part.get("start_sec") or 0.0)
            end_sec = float(part.get("end_sec") or part.get("duration_seconds") or 0.0)
        coverage.append(
            {
                "position": part["position"],
                "source_audio_id": part["source_audio_id"],
                "file_name": part.get("file_name") or Path(part["local_path"]).name,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_seconds": max(0.0, end_sec - start_sec),
                "cache_hits": part.get("cache_hits"),
                "cache_misses": part.get("cache_misses"),
                "model_selector": part.get("model_selector"),
                "resolved_revision": part.get("resolved_revision"),
            }
        )
    return {
        "schema_version": 1,
        "targets": len(records),
        "found": found,
        "trimmed": trimmed,
        "start_trimmed": start_trimmed,
        "end_trimmed": end_trimmed,
        "cross_file": cross_file,
        "not_found": not_found,
        "not_found_reasons": dict(sorted(not_found_reasons.items())),
        "selected_sections": [
            {
                "volume_id": section.get("volume_id"),
                "section_id": section.get("section_id"),
                "section_ordinal": section.get("section_ordinal"),
                "section_kind": section.get("section_kind"),
                "title": section.get("title"),
            }
            for section in selected_sections
        ],
        "asr_coverage": coverage,
        "total_asr_seconds": sum(item["duration_seconds"] for item in coverage),
        "model": {
            "selector": settings.get("model_selector"),
            "requested_revision": settings.get("model_revision"),
            "resolved_revisions": sorted(
                {
                    str(item["resolved_revision"])
                    for item in coverage
                    if item.get("resolved_revision")
                }
            ),
        },
        "alignment_run_id": alignment_run_id,
        "counts_note": (
            "trimmed and cross_file are subsets of found and may overlap each other"
        ),
    }


class PreparationPipeline:
    """Persistent, retryable background orchestration for transcription and alignment."""

    def __init__(
        self,
        library: AnnotationLibrary,
        *,
        transcribe_runner: Callable[..., dict[str, Any]] | None = None,
        align_runner: Callable[..., list[dict[str, Any]]] | None = None,
        background: bool = True,
        recover_interrupted: bool = True,
    ) -> None:
        self.library = library
        self.transcribe_runner = transcribe_runner or run_transcription
        self.align_runner = align_runner or align_files
        self.background = background
        self._lock = threading.Lock()
        self._active: dict[str, threading.Thread] = {}
        if recover_interrupted:
            self.library.recover_interrupted_preparation_runs()

    def prepare_run(
        self,
        *,
        volume_id: str,
        recording_id: str,
        recording_title: str | None,
        section_ids: Sequence[str],
        audio_parts: Sequence[str | Path],
        settings: dict[str, Any] | None = None,
        part_ranges: Sequence[dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        normalized = normalize_preparation_settings(settings, self.library.workspace)
        return self.library.create_preparation_run(
            volume_id=volume_id,
            recording_id=recording_id,
            recording_title=recording_title,
            section_ids=section_ids,
            audio_parts=audio_parts,
            settings=normalized,
            part_ranges=part_ranges,
        )

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            thread = self._active.get(run_id)
            return thread is not None and thread.is_alive()

    def start(
        self,
        run_id: str,
        *,
        background: bool | None = None,
        rerun_alignment: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            thread = self._active.get(run_id)
            if thread is not None and thread.is_alive():
                raise AnnotationError("preparation run is already executing")

        current = self.library.get_preparation_run(run_id)
        initial_stage = "align" if current["all_parts_completed"] else "transcribe"
        self.library.start_preparation_run(
            run_id,
            initial_stage=initial_stage,
            allow_completed=rerun_alignment,
        )
        use_background = self.background if background is None else background
        if not use_background:
            return self._execute(run_id)
        thread = threading.Thread(
            target=self._execute_thread,
            args=(run_id,),
            name=f"preparation-{run_id}",
            daemon=True,
        )
        with self._lock:
            self._active[run_id] = thread
        thread.start()
        return self.library.get_preparation_run(run_id)

    def retry(self, run_id: str, *, background: bool | None = None) -> dict[str, Any]:
        return self.start(run_id, background=background, rerun_alignment=False)

    def rerun_alignment(
        self,
        run_id: str,
        *,
        background: bool | None = None,
    ) -> dict[str, Any]:
        return self.start(run_id, background=background, rerun_alignment=True)

    def _execute_thread(self, run_id: str) -> None:
        try:
            self._execute(run_id)
        finally:
            with self._lock:
                self._active.pop(run_id, None)

    @staticmethod
    def _error_message(exc: Exception) -> str:
        message = str(exc).strip()
        return message or type(exc).__name__

    def _effective_run_settings(self, run: dict[str, Any]) -> dict[str, Any]:
        settings = dict(run["settings"])
        if settings.get("model_dir"):
            return settings
        selector = str(settings.get("model_selector") or DEFAULT_MODEL)
        revision = str(settings.get("model_revision") or "main")
        configured = Path(
            str(
                settings.get("model_cache_dir")
                or (self.library.workspace / "asr" / "models")
            )
        ).expanduser().resolve()
        if _cached_model_available(selector, configured, revision):
            settings["model_cache_dir"] = str(configured)
            return settings
        default_workspace_cache = (self.library.workspace / "asr" / "models").resolve()
        if configured != default_workspace_cache:
            return settings
        fallback = default_model_cache_dir(selector, revision, self.library.workspace)
        if fallback != configured and _cached_model_available(selector, fallback, revision):
            settings["model_cache_dir"] = str(fallback)
            self.library.update_preparation_settings(run["run_id"], settings)
        return settings

    def _execute(self, run_id: str) -> dict[str, Any]:
        run = self.library.get_preparation_run(run_id)
        run_settings = self._effective_run_settings(run)
        run["settings"] = run_settings
        parts = list(run["parts"])
        total_parts = max(1, len(parts))
        completed_before = sum(
            1
            for part in parts
            if part["status"] == "completed" and self._valid_part_artifact(part)
        )
        progress_state_lock = threading.Lock()
        last_progress_percent = 0.0

        def write_progress(stage: str, percent: float, **payload: Any) -> None:
            nonlocal last_progress_percent
            with progress_state_lock:
                bounded = max(0.0, min(100.0, float(percent)))
                last_progress_percent = max(last_progress_percent, bounded)
                progress = {
                    "percent": round(last_progress_percent, 2),
                    "model_cache_dir": run_settings.get("model_cache_dir"),
                    **{key: value for key, value in payload.items() if value is not None},
                }
                self.library.update_preparation_progress(
                    run_id,
                    stage=stage,
                    progress=progress,
                )

        if completed_before < len(parts):
            try:
                for part_index, part in enumerate(parts, start=1):
                    if part["status"] == "completed" and self._valid_part_artifact(part):
                        completed_now = sum(
                            1
                            for item in self.library.get_preparation_run(run_id)["parts"]
                            if item["status"] == "completed"
                        )
                        write_progress(
                            "transcribe",
                            5.0 + 85.0 * completed_now / total_parts,
                            parts_total=len(parts),
                            parts_completed=completed_now,
                            current_part_position=part["position"],
                            current_part_file=part["file_name"],
                            phase="part_completed",
                        )
                        continue

                    self.library.update_preparation_part(
                        run_id,
                        part["position"],
                        status="running",
                        error_message="",
                    )
                    output_path = (
                        self.library.workspace
                        / "preparation"
                        / run_id
                        / "asr"
                        / f"part-{part['position']:03d}.json"
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)

                    def transcribe_progress(event: dict[str, Any]) -> None:
                        phase = str(event.get("phase") or "")
                        pre_window_phases = {
                            "planned",
                            "source_hashing",
                            "source_probing",
                            "model_cache_check",
                            "model_cache_reused",
                            "model_resolving",
                            "model_download_started",
                            "model_download",
                            "model_download_complete",
                            "model_loading",
                            "model_resolved",
                            "model_ready",
                            "cache_ready",
                        }
                        if phase in pre_window_phases:
                            percent = 0.5
                            if phase == "model_download":
                                bytes_done = event.get("bytes_done")
                                bytes_total = event.get("bytes_total")
                                if (
                                    isinstance(bytes_done, (int, float))
                                    and isinstance(bytes_total, (int, float))
                                    and bytes_total > 0
                                ):
                                    fraction = max(
                                        0.0, min(1.0, float(bytes_done) / float(bytes_total))
                                    )
                                    percent = 0.5 + 4.0 * fraction
                                else:
                                    percent = 0.75
                            elif phase in {
                                "model_download_started",
                                "model_download_complete",
                                "model_loading",
                                "model_resolved",
                                "model_ready",
                                "cache_ready",
                            }:
                                percent = 4.5
                        else:
                            windows_total = max(
                                1, int(event.get("windows_total") or 1)
                            )
                            windows_completed = int(
                                event.get("windows_completed") or 0
                            )
                            within_part = min(1.0, windows_completed / windows_total)
                            percent = 5.0 + 85.0 * (
                                ((part_index - 1) + within_part) / total_parts
                            )
                        payload: dict[str, Any] = {
                            "parts_total": len(parts),
                            "parts_completed": part_index - 1,
                            "current_part_position": part["position"],
                            "current_part_file": part["file_name"],
                            "phase": phase,
                            "windows_total": event.get("windows_total"),
                            "windows_completed": event.get("windows_completed"),
                            "cache_hits": event.get("cache_hits"),
                            "cache_misses": event.get("cache_misses"),
                        }
                        if phase == "model_download":
                            payload["model_download"] = {
                                "description": event.get("description"),
                                "bytes_done": event.get("bytes_done"),
                                "bytes_total": event.get("bytes_total"),
                                "items_done": event.get("items_done"),
                                "items_total": event.get("items_total"),
                            }
                        write_progress("transcribe", percent, **payload)

                    try:
                        result = self.transcribe_runner(
                            Path(part["local_path"]),
                            float(part["start_sec"]),
                            float(part["end_sec"]),
                            model_selector=run["settings"]["model_selector"],
                            model_cache_dir=Path(run["settings"]["model_cache_dir"]),
                            model_dir=(
                                Path(run["settings"]["model_dir"])
                                if run["settings"].get("model_dir")
                                else None
                            ),
                            model_revision=run["settings"]["model_revision"],
                            allow_download=bool(run["settings"]["allow_download"]),
                            cache_dir=Path(run["settings"]["cache_dir"]),
                            output_path=output_path,
                            cpu_threads=int(run["settings"]["cpu_threads"]),
                            window_seconds=float(run["settings"]["window_seconds"]),
                            overlap_seconds=float(run["settings"]["overlap_seconds"]),
                            match_tolerance_seconds=float(
                                run["settings"]["match_tolerance_seconds"]
                            ),
                            conflict_tolerance_seconds=float(
                                run["settings"]["conflict_tolerance_seconds"]
                            ),
                            force_refresh=False,
                            progress_callback=transcribe_progress,
                        )
                    except Exception as exc:
                        message = self._error_message(exc)
                        self.library.update_preparation_part(
                            run_id,
                            part["position"],
                            status="failed",
                            error_message=message,
                        )
                        self.library.fail_preparation_run(
                            run_id,
                            stage="transcribe",
                            source=part["file_name"],
                            message=message,
                        )
                        write_progress(
                            "transcribe",
                            0.0,
                            parts_total=len(parts),
                            parts_completed=part_index - 1,
                            current_part_position=part["position"],
                            current_part_file=part["file_name"],
                            phase="failed",
                            error=message,
                        )
                        return self.library.get_preparation_run(run_id)

                    result_path_raw = result.get("output") if isinstance(result, dict) else None
                    result_path = (
                        Path(str(result_path_raw)).expanduser().resolve()
                        if result_path_raw
                        else output_path.resolve()
                    )
                    if not result_path.is_file():
                        message = f"ASR output file was not written: {result_path}"
                        self.library.update_preparation_part(
                            run_id,
                            part["position"],
                            status="failed",
                            error_message=message,
                        )
                        self.library.fail_preparation_run(
                            run_id,
                            stage="transcribe",
                            source=part["file_name"],
                            message=message,
                        )
                        return self.library.get_preparation_run(run_id)
                    interval = result.get("interval_seconds") if isinstance(result, dict) else None
                    asr_start = float(interval[0]) if isinstance(interval, list) and len(interval) == 2 else float(part["start_sec"])
                    asr_end = float(interval[1]) if isinstance(interval, list) and len(interval) == 2 else float(part["end_sec"])
                    self.library.update_preparation_part(
                        run_id,
                        part["position"],
                        status="completed",
                        asr_output_path=str(result_path),
                        asr_output_sha256=sha256_file(result_path),
                        asr_start_sec=asr_start,
                        asr_end_sec=asr_end,
                        model_selector=str(result.get("model") or run["settings"]["model_selector"]),
                        resolved_revision=(
                            str(result.get("resolved_revision"))
                            if result.get("resolved_revision")
                            else None
                        ),
                        cache_hits=result.get("cache_hits"),
                        cache_misses=result.get("cache_misses"),
                        error_message="",
                    )
                    write_progress(
                        "transcribe",
                        5.0 + 85.0 * part_index / total_parts,
                        parts_total=len(parts),
                        parts_completed=part_index,
                        current_part_position=part["position"],
                        current_part_file=part["file_name"],
                        phase="part_completed",
                    )
            except Exception as exc:
                message = self._error_message(exc)
                self.library.fail_preparation_run(
                    run_id,
                    stage="transcribe",
                    source=None,
                    message=message,
                )
                return self.library.get_preparation_run(run_id)

        run = self.library.get_preparation_run(run_id)
        asr_paths = [
            path
            for path in (part.get("asr_output_path") for part in run["parts"])
            if path
        ]
        if len(asr_paths) != len(run["parts"]):
            message = "not all MP3 parts have completed ASR results"
            self.library.fail_preparation_run(
                run_id, stage="align", source=None, message=message
            )
            return self.library.get_preparation_run(run_id)

        alignment_output = (
            self.library.workspace
            / "preparation"
            / run_id
            / f"{run['recording_id']}.alignment.jsonl"
        )
        alignment_output.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = alignment_metadata_path(alignment_output)
        write_progress(
            "align",
            90.0,
            parts_total=len(parts),
            parts_completed=len(parts),
            phase="starting",
        )

        def align_progress(event: dict[str, Any]) -> None:
            phase = event.get("phase")
            targets_total = max(1, int(event.get("targets_total") or 0))
            completed_targets = int(event.get("completed_targets") or 0)
            if phase == "writing" or phase == "completed":
                percent = 98.0
            elif targets_total:
                percent = 90.0 + 8.0 * min(1.0, completed_targets / targets_total)
            else:
                percent = 90.0
            write_progress(
                "align",
                percent,
                parts_total=len(parts),
                parts_completed=len(parts),
                phase=phase,
                targets_total=event.get("targets_total"),
                completed_targets=completed_targets,
            )

        try:
            records = self.align_runner(
                Path(run["text_jsonl_path"]),
                asr_paths,
                output_path=alignment_output,
                section_ids=run["selected_section_ids"],
                metadata_output_path=metadata_path,
                progress_callback=align_progress,
            )
            if not alignment_output.is_file():
                raise AnnotationError(
                    f"alignment output file was not written: {alignment_output}"
                )
            effective_metadata = metadata_path if metadata_path and metadata_path.is_file() else None
            imported = self.library.import_alignment(
                volume_id=run["volume_id"],
                volume_number=int(run["volume_number"]),
                volume_title=run["volume_title"],
                text_jsonl=run["text_jsonl_path"],
                recording_id=run["recording_id"],
                recording_title=run["recording_title"],
                alignment_jsonl=alignment_output,
                recording_sections=run["selected_section_ids"],
                audio_parts=[part["reference_path"] for part in run["parts"]],
                alignment_metadata=str(effective_metadata) if effective_metadata else None,
            )
            alignment_run_id = (
                imported["alignment_runs"][0]["alignment_run_id"]
                if imported.get("alignment_runs")
                else None
            )
            if not isinstance(records, list):
                records = []
            refreshed = self.library.get_preparation_run(run_id)
            summary = build_preparation_summary(
                records,
                selected_sections=refreshed["selected_sections"],
                parts=refreshed["parts"],
                settings=refreshed["settings"],
                alignment_run_id=alignment_run_id,
            )
            completed = self.library.complete_preparation_run(
                run_id,
                alignment_run_id=alignment_run_id,
                alignment_output_path=str(alignment_output.resolve()),
                alignment_metadata_path=(
                    str(effective_metadata.resolve()) if effective_metadata else None
                ),
                alignment_sha256=sha256_file(alignment_output),
                summary=summary,
            )
            self.library.export_source_catalog()
            return completed
        except Exception as exc:
            message = self._error_message(exc)
            self.library.fail_preparation_run(
                run_id,
                stage="align",
                source=alignment_output.name,
                message=message,
            )
            write_progress(
                "align",
                90.0,
                parts_total=len(parts),
                parts_completed=len(parts),
                phase="failed",
                error=message,
            )
            return self.library.get_preparation_run(run_id)

    @staticmethod
    def _valid_part_artifact(part: dict[str, Any]) -> bool:
        output_path = part.get("asr_output_path")
        expected_sha = part.get("asr_output_sha256")
        if not output_path or not expected_sha:
            return False
        path = Path(str(output_path))
        try:
            return path.is_file() and sha256_file(path) == expected_sha
        except OSError:
            return False

