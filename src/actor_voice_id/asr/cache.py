"""Per-window ASR cache payloads, keys, paths, and validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from ..audio.decode import (
    CHANNELS,
    SAMPLE_FORMAT,
    SAMPLE_RATE,
    SEEK_PREROLL_SECONDS,
)
from ..audio.source import SourceIdentity
from .engine import ASR_SETTINGS, ModelSnapshot
from .windows import WindowSpec


CACHE_SCHEMA_VERSION = 2
_MISSING = object()
_WORD_STAT_COUNT_FIELDS = (
    "raw_word_count",
    "accepted_word_count",
    "invalid_words_skipped",
    "outside_window_words_skipped",
    "timestamp_adjusted_words",
)
_TIMING_SECONDS_FIELDS = ("decode_seconds", "inference_seconds")
_WINDOW_BOUND_TOLERANCE_SECONDS = 1e-5


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_cache_key_payload(
    source: SourceIdentity,
    window: WindowSpec,
    snapshot: ModelSnapshot,
    package_versions: dict[str, str | None],
    cpu_threads: int,
    asr_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "source": {
            "sha256": source.sha256,
            "size_bytes": source.size_bytes,
        },
        "window": {
            "start_sample": window.start_sample,
            "end_sample": window.end_sample,
            "samples": window.samples,
            "sample_rate": SAMPLE_RATE,
        },
        "model": {
            "selector": snapshot.selector,
            "repo_id": snapshot.repo_id,
            "resolved_revision": snapshot.resolved_revision,
            "model_bin_size_bytes": snapshot.model_bin_size_bytes,
            "model_bin_mtime_ns": snapshot.model_bin_mtime_ns,
        },
        "runtime": {
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": cpu_threads,
            "num_workers": 1,
        },
        "decoder": {
            "library": "pyav",
            "package_version": package_versions.get("av"),
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "sample_format": SAMPLE_FORMAT,
            "seek_preroll_seconds": SEEK_PREROLL_SECONDS,
        },
        "asr_settings": asr_settings if asr_settings is not None else ASR_SETTINGS,
        "packages": package_versions,
    }


def compute_cache_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def cache_file_path(cache_dir: Path, cache_key: str) -> Path:
    return cache_dir / "windows" / cache_key[:2] / f"{cache_key}.json"


def _is_finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _valid_cached_word(word: Any, window: WindowSpec) -> bool:
    if not isinstance(word, dict):
        return False
    text = word.get("word")
    if not isinstance(text, str) or not text:
        return False
    start = word.get("start")
    end = word.get("end")
    probability = word.get("probability")
    if not (
        _is_finite_number(start)
        and _is_finite_number(end)
        and _is_finite_number(probability)
    ):
        return False
    start_value = float(start)
    end_value = float(end)
    probability_value = float(probability)
    if end_value < start_value or not 0.0 <= probability_value <= 1.0:
        return False
    if (
        start_value < window.start_seconds - _WINDOW_BOUND_TOLERANCE_SECONDS
        or end_value > window.end_seconds + _WINDOW_BOUND_TOLERANCE_SECONDS
    ):
        return False
    return True


def _valid_optional_cache_fields(entry: dict[str, Any]) -> bool:
    word_stats = entry.get("word_stats", _MISSING)
    if word_stats is not _MISSING:
        if not isinstance(word_stats, dict):
            return False
        for field in _WORD_STAT_COUNT_FIELDS:
            if field in word_stats and not _is_nonnegative_int(word_stats[field]):
                return False

    timings = entry.get("timings", _MISSING)
    if timings is not _MISSING:
        if not isinstance(timings, dict):
            return False
        for field in _TIMING_SECONDS_FIELDS:
            if field not in timings:
                continue
            value = timings[field]
            if not _is_finite_number(value) or float(value) < 0.0:
                return False
    return True


def _load_cache_entry(cache_dir: Path, cache_key: str, window: WindowSpec) -> dict[str, Any] | None:
    path = cache_file_path(cache_dir, cache_key)
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            entry = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(entry, dict):
        return None
    if entry.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    if entry.get("cache_key") != cache_key:
        return None
    stored_window = entry.get("window")
    if not isinstance(stored_window, dict):
        return None
    for field in ("start_sample", "end_sample", "samples"):
        stored_value = stored_window.get(field)
        if (
            not _is_nonnegative_int(stored_value)
            or stored_value != getattr(window, field)
        ):
            return None
    words = entry.get("words")
    if not isinstance(words, list):
        return None
    previous_end = window.start_seconds - _WINDOW_BOUND_TOLERANCE_SECONDS
    for word in words:
        if not _valid_cached_word(word, window) or word["start"] < previous_end:
            return None
        previous_end = word["end"]
    if not isinstance(entry.get("inference"), dict):
        return None
    if not _valid_optional_cache_fields(entry):
        return None
    return entry


atomic_write_json = _atomic_write_json
load_cache_entry = _load_cache_entry
