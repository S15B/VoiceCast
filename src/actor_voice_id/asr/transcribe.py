"""End-to-end bounded ASR transcription, serialization, and summary output."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..audio.decode import (
    CHANNELS,
    DECODE_STOP_GUARD_SECONDS,
    MAX_UNDERRUN_SECONDS,
    SAMPLE_FORMAT,
    SAMPLE_RATE,
    SEEK_PREROLL_SECONDS,
    _decode_window_live,
    _frame_abs_seconds,
    _seek_stream,
    decode_window_live,
    frame_abs_seconds,
    seek_stream,
)
from ..audio.source import (
    AudioDecodeError,
    DependencyError,
    SourceIdentity,
    SourceProbe,
    _probe_source_live,
    _sha256_file,
    _source_identity,
    _stream_origin_seconds,
    probe_source_live,
    sha256_file,
    source_identity,
    stream_origin_seconds,
)
from .cache import (
    CACHE_SCHEMA_VERSION,
    _atomic_write_json,
    _load_cache_entry,
    atomic_write_json,
    build_cache_key_payload,
    cache_file_path,
    compute_cache_key,
    load_cache_entry,
)
from .engine import (
    ASR_SETTINGS,
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    MAX_CPU_THREADS,
    MODEL_REPO_IDS,
    REQUIRED_DISTRIBUTIONS,
    ModelResolutionError,
    ModelSnapshot,
    RuntimeHooks,
    _build_production_runtime,
    _configure_native_threads,
    _load_model_live,
    _require_runtime_packages,
    _resolve_model_live,
    _safe_package_versions,
    _snapshot_revision,
    _transcribe_window_live,
    _validate_model_dir,
    build_production_runtime,
    configure_native_threads,
    load_model_live,
    package_versions,
    require_runtime_packages,
    resolve_model_live,
    snapshot_revision,
    transcribe_window_live,
    validate_model_dir,
)
from .overlap import (
    DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
    RawWord,
    WindowInference,
    _normalize_token,
    _round_time,
    _word_midpoint,
    _word_quality,
    _word_tokens_equal,
    merge_window_words,
    normalize_token,
    normalize_window_words,
    reconcile_overlap,
    round_time,
    word_midpoint,
    word_quality,
    word_tokens_equal,
)
from .windows import (
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    MAX_WINDOW_SECONDS,
    WindowSpec,
    _finite_nonnegative,
    plan_windows,
)


def _find_repository_root(start: Path | None = None) -> Path | None:
    """Locate the repository root via project metadata, independent of cwd or depth."""
    start_path = (start or Path(__file__)).resolve()
    for candidate in (start_path, *start_path.parents):
        pyproject = candidate / "pyproject.toml"
        if not pyproject.is_file():
            continue
        if (candidate / "src" / "actor_voice_id").is_dir():
            return candidate
        try:
            with pyproject.open("rb") as handle:
                project = tomllib.load(handle).get("project")
        except (OSError, tomllib.TOMLDecodeError):
            project = None
        if isinstance(project, dict) and project.get("name") == "actor-voice-id":
            return candidate
    return None


# An installed package uses paths relative to the working directory at invocation.
PROJECT_ROOT = _find_repository_root() or Path(".")
DEFAULT_ASR_ROOT = PROJECT_ROOT / "data" / "pilot" / "asr"
DEFAULT_CACHE_DIR = DEFAULT_ASR_ROOT / "cache"
DEFAULT_MODEL_CACHE_DIR = DEFAULT_ASR_ROOT / "models"
DEFAULT_RESULTS_DIR = DEFAULT_ASR_ROOT / "results"
SCHEMA_VERSION = 1
RESULT_FINGERPRINT_VERSION = 1
RECONCILIATION_ALGORITHM = "dp_bijective_word_alignment_v1"
DURATION_TOLERANCE_SECONDS = 0.10


def _peak_rss_mb() -> float | None:
    try:
        import resource
        import sys as _sys

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024 * 1024 if _sys.platform == "darwin" else 1024
        return round(float(usage) / divisor, 3)
    except Exception:
        return None


def _result_fingerprint_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def default_result_path(
    source_path: Path,
    start_seconds: float,
    end_seconds: float,
    model_selector: str,
    *,
    source: SourceIdentity | None = None,
    windows: Sequence[WindowSpec] | None = None,
    snapshot: ModelSnapshot | None = None,
    package_versions: dict[str, str | None] | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    match_tolerance_seconds: float = DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
    conflict_tolerance_seconds: float = DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    asr_settings: dict[str, Any] | None = None,
) -> Path:
    requested_start = float(start_seconds)
    requested_end = float(end_seconds)
    if windows:
        effective_start_sample = int(windows[0].start_sample)
        effective_end_sample = int(windows[-1].end_sample)
        effective_start = float(windows[0].start_seconds)
        effective_end = float(windows[-1].end_seconds)
        planned_windows = [
            [int(window.start_sample), int(window.end_sample)] for window in windows
        ]
    else:
        effective_start_sample = int(round(requested_start * SAMPLE_RATE))
        effective_end_sample = int(round(requested_end * SAMPLE_RATE))
        effective_start = effective_start_sample / SAMPLE_RATE
        effective_end = effective_end_sample / SAMPLE_RATE
        planned_windows = []

    source_payload: dict[str, Any]
    if source is not None:
        source_payload = {
            "path": source.path,
            "size_bytes": source.size_bytes,
            "sha256": source.sha256,
        }
    else:
        source_payload = {"path": str(Path(source_path).resolve())}

    range_payload: dict[str, Any] = {
        "effective": {
            "start_sample": effective_start_sample,
            "end_sample": effective_end_sample,
            "sample_rate": SAMPLE_RATE,
            "start_seconds": effective_start,
            "end_seconds": effective_end,
        }
    }
    if requested_start != effective_start or requested_end != effective_end:
        range_payload["requested"] = {
            "start_seconds": requested_start,
            "end_seconds": requested_end,
        }

    model_payload: dict[str, Any]
    if snapshot is not None:
        model_payload = {
            "selector": snapshot.selector,
            "repo_id": snapshot.repo_id,
            "resolved_revision": snapshot.resolved_revision,
        }
    else:
        model_payload = {"selector": model_selector}

    fingerprint_payload = {
        "fingerprint_version": RESULT_FINGERPRINT_VERSION,
        "source": source_payload,
        "range": range_payload,
        "model": model_payload,
        "windowing": {
            "window_seconds": float(window_seconds),
            "overlap_seconds": float(overlap_seconds),
            "sample_rate": SAMPLE_RATE,
            "windows": planned_windows,
        },
        "runtime": {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": int(cpu_threads),
            "num_workers": 1,
            "packages": dict(package_versions or {}),
            "decoder": {
                "sample_rate": SAMPLE_RATE,
                "channels": CHANNELS,
                "sample_format": SAMPLE_FORMAT,
                "seek_preroll_seconds": SEEK_PREROLL_SECONDS,
                "decode_stop_guard_seconds": DECODE_STOP_GUARD_SECONDS,
                "max_underrun_seconds": MAX_UNDERRUN_SECONDS,
            },
        },
        "reconciliation": {
            "algorithm": RECONCILIATION_ALGORITHM,
            "word_match_tolerance_seconds": float(match_tolerance_seconds),
            "conflict_tolerance_seconds": float(conflict_tolerance_seconds),
        },
        "asr_settings": (
            asr_settings if asr_settings is not None else ASR_SETTINGS
        ),
    }
    fingerprint = _result_fingerprint_digest(fingerprint_payload)[:16]
    stem = source_path.stem or "source"
    return (
        DEFAULT_RESULTS_DIR
        / (
            f"{stem}__{effective_start:.3f}-{effective_end:.3f}s"
            f"__{model_selector}__{fingerprint}.json"
        )
    )


def run_transcription(
    source_path: Path,
    start_seconds: float,
    end_seconds: float,
    *,
    model_selector: str = DEFAULT_MODEL,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR,
    model_dir: Path | None = None,
    model_revision: str = "main",
    allow_download: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    output_path: Path | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
    match_tolerance_seconds: float = DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
    conflict_tolerance_seconds: float = DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    force_refresh: bool = False,
    runtime: RuntimeHooks | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    source_path = Path(source_path)
    if not source_path.is_file():
        raise ValueError(f"Source audio file not found: {source_path}")
    if model_selector not in MODEL_REPO_IDS:
        raise ValueError(f"model must be one of {sorted(MODEL_REPO_IDS)}")
    if not (1 <= cpu_threads <= MAX_CPU_THREADS):
        raise ValueError(f"cpu_threads must be between 1 and {MAX_CPU_THREADS}")
    if not (math.isfinite(match_tolerance_seconds) and match_tolerance_seconds > 0.0):
        raise ValueError("match_tolerance_seconds must be finite and positive")
    if not (math.isfinite(conflict_tolerance_seconds) and conflict_tolerance_seconds > 0.0):
        raise ValueError("conflict_tolerance_seconds must be finite and positive")
    windows = plan_windows(start_seconds, end_seconds, window_seconds, overlap_seconds)
    requested_start_seconds = start_seconds
    requested_end_seconds = end_seconds
    effective_start_seconds = windows[0].start_seconds
    effective_end_seconds = windows[-1].end_seconds

    def report(**payload: Any) -> None:
        if progress_callback is not None:
            progress_callback(dict(payload))

    report(
        phase="planned",
        window_seconds=window_seconds,
        overlap_seconds=overlap_seconds,
        windows_total=len(windows),
        start_sec=effective_start_seconds,
        end_sec=effective_end_seconds,
        windows_completed=0,
    )
    resolved_source_path = source_path.resolve()
    cache_dir = Path(cache_dir)
    model_cache_dir = Path(model_cache_dir)
    resolved_output_path: Path | None = None
    if output_path is not None:
        resolved_output_path = Path(output_path).resolve()
        if resolved_output_path == resolved_source_path:
            raise ValueError("Output path must differ from the source audio path")

    if runtime is None:
        runtime = _build_production_runtime(
            cpu_threads,
            progress_callback=progress_callback,
        )

    t = time.perf_counter()
    report(phase="source_hashing", windows_total=len(windows), windows_completed=0)
    source = _source_identity(source_path)
    source_hash_seconds = time.perf_counter() - t

    t = time.perf_counter()
    report(phase="source_probing", windows_total=len(windows), windows_completed=0)
    probe = runtime.probe_source(source_path)
    source_probe_seconds = time.perf_counter() - t
    if probe.usable_duration_seconds is not None:
        usable = probe.usable_duration_seconds
        if start_seconds >= usable + DURATION_TOLERANCE_SECONDS:
            raise ValueError(
                f"start {start_seconds:.3f}s is beyond audio duration {usable:.3f}s"
            )
        if end_seconds > usable + DURATION_TOLERANCE_SECONDS:
            if usable <= start_seconds:
                raise ValueError(
                    f"start {start_seconds:.3f}s is beyond audio duration {usable:.3f}s"
                )
            end_seconds = usable
            windows = plan_windows(
                start_seconds,
                end_seconds,
                window_seconds,
                overlap_seconds,
            )
            effective_start_seconds = windows[0].start_seconds
            effective_end_seconds = windows[-1].end_seconds
            report(
                phase="planned",
                window_seconds=window_seconds,
                overlap_seconds=overlap_seconds,
                windows_total=len(windows),
                start_sec=effective_start_seconds,
                end_sec=effective_end_seconds,
                windows_completed=0,
                clamped_end_sec=usable,
            )

    t = time.perf_counter()
    report(phase="model_resolving", windows_total=len(windows), windows_completed=0)
    snapshot = runtime.resolve_model(
        model_selector, model_cache_dir, model_dir, model_revision, allow_download
    )
    model_resolution_seconds = time.perf_counter() - t
    report(
        phase="model_resolved",
        windows_total=len(windows),
        windows_completed=0,
        resolved_revision=snapshot.resolved_revision,
        snapshot_dir=snapshot.snapshot_dir,
    )
    package_versions = runtime.package_versions()

    if resolved_output_path is None:
        resolved_output_path = default_result_path(
            source_path,
            start_seconds,
            end_seconds,
            model_selector,
            source=source,
            windows=windows,
            snapshot=snapshot,
            package_versions=package_versions,
            cpu_threads=cpu_threads,
            window_seconds=window_seconds,
            overlap_seconds=overlap_seconds,
            match_tolerance_seconds=match_tolerance_seconds,
            conflict_tolerance_seconds=conflict_tolerance_seconds,
            asr_settings=ASR_SETTINGS,
        ).resolve()
    if resolved_output_path == resolved_source_path:
        raise ValueError("Output path must differ from the source audio path")
    output_path = resolved_output_path

    cache_plans: list[tuple[WindowSpec, dict[str, Any], str, Path]] = []
    for window in windows:
        key_payload = build_cache_key_payload(
            source, window, snapshot, package_versions, cpu_threads, ASR_SETTINGS
        )
        key = compute_cache_key(key_payload)
        cache_plans.append((window, key_payload, key, cache_file_path(cache_dir, key)))

    t_cache_read = 0.0
    loaded_entries: dict[int, dict[str, Any] | None] = {}
    for window, _, key, _ in cache_plans:
        if force_refresh:
            loaded_entries[window.index] = None
            continue
        t = time.perf_counter()
        loaded_entries[window.index] = _load_cache_entry(cache_dir, key, window)
        t_cache_read += time.perf_counter() - t

    cache_hits = sum(1 for entry in loaded_entries.values() if entry is not None)
    cache_misses = len(windows) - cache_hits
    report(
        phase="cache_ready",
        windows_total=len(windows),
        windows_completed=0,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
    )
    model_loaded = False
    model = None
    model_load_seconds = 0.0
    if cache_misses > 0:
        t = time.perf_counter()
        report(
            phase="model_loading",
            windows_total=len(windows),
            windows_completed=0,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )
        model = runtime.load_model(snapshot, cpu_threads)
        model_load_seconds = time.perf_counter() - t
        model_loaded = True

    window_results: list[dict[str, Any]] = []
    window_metadata: list[dict[str, Any]] = []
    decode_seconds = 0.0
    inference_seconds = 0.0
    cache_write_seconds = 0.0
    decoded_audio_seconds = 0.0
    cached_decode_seconds = 0.0
    cached_inference_seconds = 0.0
    windows_completed = 0
    cache_hits_so_far = 0
    cache_misses_so_far = 0

    for window, key_payload, key, cache_path in cache_plans:
        entry = loaded_entries[window.index]
        if entry is not None:
            words = list(entry["words"])
            inference_info = dict(entry["inference"])
            raw_word_stats = entry.get("word_stats", {})
            word_stats = dict(raw_word_stats) if isinstance(raw_word_stats, dict) else {}
            stored_timings = entry.get("timings", {})
            if not isinstance(stored_timings, dict):
                stored_timings = {}
            cached_decode_window = float(stored_timings.get("decode_seconds", 0.0))
            cached_inference_window = float(
                stored_timings.get("inference_seconds", 0.0)
            )
            cached_decode_seconds += cached_decode_window
            cached_inference_seconds += cached_inference_window
            window_results.append(
                {
                    "window": window,
                    "words": words,
                    "inference": inference_info,
                    "word_stats": word_stats,
                    "cache_hit": True,
                }
            )
            window_metadata.append(
                {
                    "index": window.index,
                    "start_seconds": window.start_seconds,
                    "end_seconds": window.end_seconds,
                    "samples": window.samples,
                    "cache_key": key,
                    "cache_hit": True,
                    "word_count": len(words),
                    "run_decode_seconds": 0.0,
                    "run_inference_seconds": 0.0,
                    "cached_decode_seconds": cached_decode_window,
                    "cached_inference_seconds": cached_inference_window,
                }
            )
            windows_completed += 1
            cache_hits_so_far += 1
            report(
                phase="window_completed",
                window_index=window.index + 1,
                windows_total=len(windows),
                windows_completed=windows_completed,
                cache_hit=True,
                cache_hits=cache_hits_so_far,
                cache_misses=cache_misses_so_far,
            )
            continue

        report(
            phase="window_started",
            window_index=window.index + 1,
            windows_total=len(windows),
            windows_completed=windows_completed,
            cache_hit=False,
            cache_hits=cache_hits_so_far,
            cache_misses=cache_misses_so_far,
        )
        t = time.perf_counter()
        audio = runtime.decode_window(source_path, window)
        decode_seconds_window = time.perf_counter() - t
        decode_seconds += decode_seconds_window
        decoded_audio_seconds += window.duration_seconds

        t = time.perf_counter()
        inference = runtime.transcribe_window(model, audio, dict(ASR_SETTINGS), window)
        inference_seconds_window = time.perf_counter() - t
        inference_seconds += inference_seconds_window

        # Each cache entry contains only words normalized to that window's grid
        # bounds, so requests that quantize to the same grid share cached words.
        words, word_stats = normalize_window_words(
            inference.words,
            window,
            window.start_seconds,
            window.end_seconds,
        )
        inference_dict = {
            "language": inference.language,
            "language_probability": inference.language_probability,
            "duration": inference.duration,
            "duration_after_vad": inference.duration_after_vad,
            "raw_word_count": word_stats["raw_word_count"],
            "accepted_word_count": word_stats["accepted_word_count"],
        }
        cache_entry = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": key,
            "cache_key_payload": key_payload,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source": asdict(source),
            "window": {
                "index": window.index,
                "start_seconds": window.start_seconds,
                "end_seconds": window.end_seconds,
                "start_sample": window.start_sample,
                "end_sample": window.end_sample,
                "samples": window.samples,
            },
            "model": asdict(snapshot),
            "packages": package_versions,
            "asr_settings": dict(ASR_SETTINGS),
            "inference": inference_dict,
            "word_stats": word_stats,
            "words": words,
            "timings": {
                "decode_seconds": decode_seconds_window,
                "inference_seconds": inference_seconds_window,
            },
        }
        t = time.perf_counter()
        _atomic_write_json(cache_path, cache_entry)
        cache_write_seconds_window = time.perf_counter() - t
        cache_write_seconds += cache_write_seconds_window
        window_results.append(
            {
                "window": window,
                "words": words,
                "inference": inference_dict,
                "word_stats": word_stats,
                "cache_hit": False,
            }
        )
        window_metadata.append(
            {
                "index": window.index,
                "start_seconds": window.start_seconds,
                "end_seconds": window.end_seconds,
                "samples": window.samples,
                "cache_key": key,
                "cache_hit": False,
                "word_count": len(words),
                "run_decode_seconds": decode_seconds_window,
                "run_inference_seconds": inference_seconds_window,
                "cached_decode_seconds": 0.0,
                "cached_inference_seconds": 0.0,
                "cache_write_seconds": cache_write_seconds_window,
            }
        )
        windows_completed += 1
        cache_misses_so_far += 1
        report(
            phase="window_completed",
            window_index=window.index + 1,
            windows_total=len(windows),
            windows_completed=windows_completed,
            cache_hit=False,
            cache_hits=cache_hits_so_far,
            cache_misses=cache_misses_so_far,
        )

    t = time.perf_counter()
    report(
        phase="reconciling",
        windows_total=len(windows),
        windows_completed=len(windows),
        cache_hits=cache_hits_so_far,
        cache_misses=cache_misses_so_far,
    )
    merged_words, merge_stats = merge_window_words(
        window_results,
        effective_start_seconds,
        effective_end_seconds,
        match_tolerance_seconds=match_tolerance_seconds,
        conflict_tolerance_seconds=conflict_tolerance_seconds,
    )
    reconciliation_seconds = time.perf_counter() - t
    combined_text = "".join(word["word"] for word in merged_words).strip()
    total_seconds = time.perf_counter() - t_start
    selected_duration = windows[-1].end_seconds - windows[0].start_seconds
    window_audio_seconds = sum(window.duration_seconds for window in windows)
    seconds_per_audio_minute = (
        total_seconds / (selected_duration / 60.0) if selected_duration > 0 else None
    )
    compute_decode_seconds = decode_seconds + cached_decode_seconds
    compute_inference_seconds = inference_seconds + cached_inference_seconds
    compute_seconds = compute_decode_seconds + compute_inference_seconds
    compute_seconds_per_audio_minute = (
        compute_seconds / (window_audio_seconds / 60.0)
        if window_audio_seconds > 0
        else None
    )
    peak_rss_mb = _peak_rss_mb()

    document = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "completed",
        "source": {
            **asdict(source),
            "probe": asdict(probe),
        },
        "selection": {
            "requested_start_seconds": requested_start_seconds,
            "requested_end_seconds": requested_end_seconds,
            "effective_start_seconds": windows[0].start_seconds,
            "effective_end_seconds": windows[-1].end_seconds,
            "duration_seconds": selected_duration,
        },
        "windowing": {
            "window_seconds": window_seconds,
            "overlap_seconds": overlap_seconds,
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "sample_format": SAMPLE_FORMAT,
            "seek_preroll_seconds": SEEK_PREROLL_SECONDS,
            "window_count": len(windows),
            "windows": window_metadata,
        },
        "model": asdict(snapshot),
        "runtime": {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": cpu_threads,
            "num_workers": 1,
            "model_loaded": model_loaded,
        },
        "asr_settings": dict(ASR_SETTINGS),
        "packages": package_versions,
        "reconciliation": {
            "algorithm": RECONCILIATION_ALGORITHM,
            "word_match_tolerance_seconds": match_tolerance_seconds,
            "conflict_tolerance_seconds": conflict_tolerance_seconds,
            **merge_stats,
        },
        "timings": {
            "run_total_seconds": total_seconds,
            "source_hash_seconds": source_hash_seconds,
            "source_probe_seconds": source_probe_seconds,
            "model_resolution_seconds": model_resolution_seconds,
            "model_load_seconds": model_load_seconds,
            "cache_read_seconds": t_cache_read,
            "run_decode_seconds": decode_seconds,
            "run_inference_seconds": inference_seconds,
            "cached_decode_seconds": cached_decode_seconds,
            "cached_inference_seconds": cached_inference_seconds,
            "compute_decode_seconds": compute_decode_seconds,
            "compute_inference_seconds": compute_inference_seconds,
            "compute_seconds": compute_seconds,
            "cache_write_seconds": cache_write_seconds,
            "reconciliation_seconds": reconciliation_seconds,
            "selected_audio_seconds": selected_duration,
            "window_audio_seconds": window_audio_seconds,
            "decoded_audio_seconds": decoded_audio_seconds,
            "seconds_per_audio_minute": seconds_per_audio_minute,
            "compute_seconds_per_window_audio_minute": compute_seconds_per_audio_minute,
            "peak_rss_mb": peak_rss_mb,
        },
        "cache": {
            "cache_dir": str(cache_dir.resolve()),
            "hits": cache_hits,
            "misses": cache_misses,
            "forced_refresh": force_refresh,
        },
        "result": {
            "language": ASR_SETTINGS["language"],
            "text": combined_text,
            "words": merged_words,
        },
    }
    _atomic_write_json(output_path, document)
    report(
        phase="completed",
        windows_total=len(windows),
        windows_completed=len(windows),
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        words=len(merged_words),
    )

    return {
        "status": "completed",
        "source": str(source_path),
        "interval_seconds": [windows[0].start_seconds, windows[-1].end_seconds],
        "model": model_selector,
        "resolved_revision": snapshot.resolved_revision,
        "windows": len(windows),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "raw_window_words": merge_stats["raw_window_word_count"],
        "words": merge_stats["reconciled_word_count"],
        "duplicates_matched": merge_stats["duplicates_matched"],
        "conflicts_resolved": merge_stats["conflicts_resolved"],
        "decoded_audio_seconds": round(decoded_audio_seconds, 3),
        "window_audio_seconds": round(window_audio_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "compute_inference_seconds": round(compute_inference_seconds, 3),
        "compute_seconds": round(compute_seconds, 3),
        "elapsed_seconds": round(total_seconds, 3),
        "seconds_per_audio_minute": (
            round(seconds_per_audio_minute, 3)
            if seconds_per_audio_minute is not None
            else None
        ),
        "compute_seconds_per_audio_minute": (
            round(compute_seconds_per_audio_minute, 3)
            if compute_seconds_per_audio_minute is not None
            else None
        ),
        "peak_rss_mb": peak_rss_mb,
        "output": str(output_path),
    }
