"""Raw inference types, timestamp normalization, and overlap reconciliation."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .windows import WindowSpec


DEFAULT_WORD_MATCH_TOLERANCE_SECONDS = 0.60
DEFAULT_CONFLICT_TOLERANCE_SECONDS = 0.30


@dataclass(frozen=True)
class RawWord:
    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class WindowInference:
    words: list[RawWord]
    language: str | None
    language_probability: float | None
    duration: float | None
    duration_after_vad: float | None


def _round_time(value: float) -> float:
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0.0 else rounded


def _normalize_token(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normalized if ch.isalnum() or ch == "_")


def normalize_window_words(
    raw_words: Sequence[RawWord],
    window: WindowSpec,
    interval_start: float,
    interval_end: float,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Convert window-relative word times to monotonic seconds in the MP3."""
    lo = max(window.start_seconds, interval_start)
    hi = min(window.end_seconds, interval_end)
    duration = max(0.0, window.end_seconds - window.start_seconds)
    accepted: list[dict[str, Any]] = []
    prev_end = _round_time(lo)
    stats = {
        "raw_word_count": len(raw_words),
        "accepted_word_count": 0,
        "invalid_words_skipped": 0,
        "outside_window_words_skipped": 0,
        "timestamp_adjusted_words": 0,
    }
    for raw in raw_words:
        if not raw.word or not (math.isfinite(raw.start) and math.isfinite(raw.end)):
            stats["invalid_words_skipped"] += 1
            continue
        if raw.end <= 0.0 or raw.start >= duration:
            stats["outside_window_words_skipped"] += 1
            continue
        raw_abs_start = window.start_seconds + raw.start
        raw_abs_end = window.start_seconds + raw.end
        start = min(max(raw_abs_start, lo), hi)
        end = min(max(raw_abs_end, lo), hi)
        if end < start:
            end = start
        start = max(start, prev_end)
        if start > hi:
            start = hi
        if end < start:
            end = start
        start_r = _round_time(start)
        end_r = _round_time(end)
        if start_r < prev_end:
            start_r = prev_end
        if end_r < start_r:
            end_r = start_r
        if (
            abs(start_r - raw_abs_start) > 1e-6
            or abs(end_r - raw_abs_end) > 1e-6
        ):
            stats["timestamp_adjusted_words"] += 1
        prob = raw.probability if math.isfinite(raw.probability) else 0.0
        prob = min(max(float(prob), 0.0), 1.0)
        accepted.append(
            {
                "word": raw.word,
                "start": start_r,
                "end": end_r,
                "probability": round(prob, 6),
            }
        )
        prev_end = end_r
    stats["accepted_word_count"] = len(accepted)
    return accepted, stats


def _word_midpoint(word: dict[str, Any]) -> float:
    return 0.5 * (float(word["start"]) + float(word["end"]))


def _word_tokens_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_norm = _normalize_token(str(left["word"]))
    right_norm = _normalize_token(str(right["word"]))
    if left_norm or right_norm:
        return left_norm == right_norm
    return str(left["word"]).strip() == str(right["word"]).strip()


def _word_quality(word: dict[str, Any]) -> float:
    margin = min(
        float(word["start"]) - float(word["_window_start"]),
        float(word["_window_end"]) - float(word["end"]),
    )
    margin = min(max(margin, 0.0), 1.0)
    return margin + 0.5 * float(word.get("probability", 0.0))


def reconcile_overlap(
    existing: Sequence[dict[str, Any]],
    incoming: Sequence[dict[str, Any]],
    match_tolerance_seconds: float = DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
    conflict_tolerance_seconds: float = DEFAULT_CONFLICT_TOLERANCE_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One-to-one alignment of overlap words; keep genuine repetitions."""
    left = [dict(word) for word in existing]
    right = [dict(word) for word in incoming]
    n, m = len(left), len(right)
    if n == 0:
        return right, {"duplicates_matched": 0, "conflicts_resolved": 0}
    if m == 0:
        return left, {"duplicates_matched": 0, "conflicts_resolved": 0}

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    choice = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = dp[i - 1][j]
            pick = "up"
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                pick = "left"
            diff = abs(_word_midpoint(left[i - 1]) - _word_midpoint(right[j - 1]))
            if (
                diff <= match_tolerance_seconds
                and _word_tokens_equal(left[i - 1], right[j - 1])
            ):
                proximity = int(
                    round((1.0 - diff / match_tolerance_seconds) * 1_000_000)
                )
                candidate = dp[i - 1][j - 1] + 1_000_000 + max(proximity, 0)
                if candidate >= best:
                    best = candidate
                    pick = "diag"
            dp[i][j] = best
            choice[i][j] = pick

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i == 0:
            ops.append(("incoming", None, j - 1))
            j -= 1
            continue
        if j == 0:
            ops.append(("existing", i - 1, None))
            i -= 1
            continue
        pick = choice[i][j]
        if pick == "diag":
            ops.append(("match", i - 1, j - 1))
            i -= 1
            j -= 1
        elif pick == "up":
            ops.append(("existing", i - 1, None))
            i -= 1
        elif pick == "left":
            ops.append(("incoming", None, j - 1))
            j -= 1
        else:
            raise RuntimeError(f"missing alignment choice at ({i}, {j})")
    ops.reverse()

    unmatched_left = [ei for kind, ei, _ in ops if kind == "existing" and ei is not None]
    unmatched_right = [ii for kind, _, ii in ops if kind == "incoming" and ii is not None]
    conflict_candidates: list[tuple[float, int, int]] = []
    for ei in unmatched_left:
        lw = left[ei]
        for ii in unmatched_right:
            rw = right[ii]
            if _word_tokens_equal(lw, rw):
                continue
            diff = abs(_word_midpoint(lw) - _word_midpoint(rw))
            overlap = min(float(lw["end"]), float(rw["end"])) - max(
                float(lw["start"]), float(rw["start"])
            )
            if diff <= conflict_tolerance_seconds and overlap >= -0.05:
                conflict_candidates.append((diff, ei, ii))
    conflict_candidates.sort()

    suppressed_left: set[int] = set()
    suppressed_right: set[int] = set()
    used_left: set[int] = set()
    used_right: set[int] = set()
    conflicts_resolved = 0
    for _, ei, ii in conflict_candidates:
        if ei in used_left or ii in used_right:
            continue
        used_left.add(ei)
        used_right.add(ii)
        if _word_quality(left[ei]) >= _word_quality(right[ii]):
            suppressed_right.add(ii)
        else:
            suppressed_left.add(ei)
        conflicts_resolved += 1

    result: list[dict[str, Any]] = []
    duplicates_matched = 0
    for kind, ei, ii in ops:
        if kind == "match":
            assert ei is not None and ii is not None
            duplicates_matched += 1
            if _word_quality(right[ii]) > _word_quality(left[ei]):
                result.append(right[ii])
            else:
                result.append(left[ei])
        elif kind == "existing":
            assert ei is not None
            if ei not in suppressed_left:
                result.append(left[ei])
        else:
            assert ii is not None
            if ii in suppressed_right:
                continue
            result.append(right[ii])

    # Alignment paths can emit unmatched words from the two windows out of
    # chronological order. Restore chronological order before these candidates
    # are fed into the next overlapping window or final timestamp clamping.
    # Python's stable sort preserves order for equal start/end ties.
    result.sort(key=lambda word: (float(word["start"]), float(word["end"])))
    return result, {
        "duplicates_matched": duplicates_matched,
        "conflicts_resolved": conflicts_resolved,
    }


def merge_window_words(
    window_results: Sequence[dict[str, Any]],
    interval_start: float,
    interval_end: float,
    match_tolerance_seconds: float = DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
    conflict_tolerance_seconds: float = DEFAULT_CONFLICT_TOLERANCE_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge per-window words in order, resolving overlap duplicates."""
    merged: list[dict[str, Any]] = []
    coverage_end: float | None = None
    total_duplicates = 0
    total_conflicts = 0
    total_window_words = 0
    boundary_margin = match_tolerance_seconds

    for entry in window_results:
        window: WindowSpec = entry["window"]
        words: list[dict[str, Any]] = entry["words"]
        total_window_words += len(words)
        annotated: list[dict[str, Any]] = []
        for word in words:
            item = dict(word)
            item["_window_index"] = window.index
            item["_window_start"] = window.start_seconds
            item["_window_end"] = window.end_seconds
            annotated.append(item)

        if coverage_end is None or coverage_end <= window.start_seconds:
            merged.extend(annotated)
            coverage_end = window.end_seconds
            continue

        prior_before: list[dict[str, Any]] = []
        prior_overlap: list[dict[str, Any]] = []
        for word in merged:
            if float(word["end"]) >= window.start_seconds - boundary_margin:
                prior_overlap.append(word)
            else:
                prior_before.append(word)
        incoming_overlap: list[dict[str, Any]] = []
        incoming_after: list[dict[str, Any]] = []
        overlap_limit = coverage_end + boundary_margin
        for word in annotated:
            if float(word["start"]) <= overlap_limit:
                incoming_overlap.append(word)
            else:
                incoming_after.append(word)
        overlap_merged, stats = reconcile_overlap(
            prior_overlap,
            incoming_overlap,
            match_tolerance_seconds=match_tolerance_seconds,
            conflict_tolerance_seconds=conflict_tolerance_seconds,
        )
        total_duplicates += stats["duplicates_matched"]
        total_conflicts += stats["conflicts_resolved"]
        merged = prior_before + overlap_merged + incoming_after
        # Partitioning by end time can move a longer word past a shorter one.
        merged.sort(key=lambda word: (float(word["start"]), float(word["end"])))
        coverage_end = max(coverage_end, window.end_seconds)

    final: list[dict[str, Any]] = []
    prev_end = _round_time(interval_start)
    for word in merged:
        start = min(max(float(word["start"]), interval_start), interval_end)
        end = min(max(float(word["end"]), start), interval_end)
        start = max(start, prev_end)
        if start > interval_end:
            start = interval_end
        if end < start:
            end = start
        start_r = _round_time(start)
        end_r = _round_time(end)
        if start_r < prev_end:
            start_r = prev_end
        if end_r < start_r:
            end_r = start_r
        prob = word.get("probability", 0.0)
        prob = min(max(float(prob) if math.isfinite(float(prob)) else 0.0, 0.0), 1.0)
        final.append(
            {
                "word": str(word["word"]),
                "start": start_r,
                "end": end_r,
                "probability": round(prob, 6),
                "window_index": int(word.get("_window_index", 0)),
            }
        )
        prev_end = end_r
    stats = {
        "raw_window_word_count": total_window_words,
        "reconciled_word_count": len(final),
        "duplicates_matched": total_duplicates,
        "conflicts_resolved": total_conflicts,
    }
    return final, stats


round_time = _round_time
normalize_token = _normalize_token
word_midpoint = _word_midpoint
word_tokens_equal = _word_tokens_equal
word_quality = _word_quality
