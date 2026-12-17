"""Token similarity scores and monotonic word-level edit alignment."""

from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache
from typing import Sequence

from .models import (
    _GAP_ASR,
    _GAP_BOOK,
    _GROUP_EXTRA_TOKEN_PENALTY,
    _NEG_INF,
    _RawMatch,
)


def _length_score(length: int) -> float:
    if length <= 1:
        return 0.8
    if length == 2:
        return 1.0
    if length == 3:
        return 1.3
    if length == 4:
        return 1.6
    return min(2.3, 1.9 + 0.08 * (length - 5))


@lru_cache(maxsize=200_000)
def _char_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@lru_cache(maxsize=200_000)
def _pair_score(left: str, right: str) -> tuple[float, float] | None:
    if left == right:
        return _length_score(len(left)), 1.0
    min_length = min(len(left), len(right))
    if min_length <= 2:
        return None
    similarity = _char_similarity(left, right)
    if min_length == 3:
        if similarity < 0.67:
            return None
    elif similarity < 0.58:
        return None
    score = _length_score(max(len(left), len(right))) * similarity - 0.45
    if score <= 0.15:
        return None
    return score, similarity


@lru_cache(maxsize=200_000)
def _group_score(
    book_group: tuple[str, ...],
    asr_group: tuple[str, ...],
) -> tuple[float, float] | None:
    """Score a one-to-two/three or two/three-to-one split/merge."""
    left = "".join(book_group)
    right = "".join(asr_group)
    extra_tokens = len(book_group) + len(asr_group) - 2
    if left == right:
        score = 2.2 - _GROUP_EXTRA_TOKEN_PENALTY * extra_tokens
        return (score, 1.0) if score > 0.15 else None
    min_length = min(len(left), len(right))
    if min_length <= 2:
        return None
    similarity = _char_similarity(left, right)
    if similarity < 0.65:
        return None
    score = (
        2.1 * similarity
        - 0.55
        - _GROUP_EXTRA_TOKEN_PENALTY * extra_tokens
    )
    if score <= 0.15:
        return None
    return score, similarity


def _lengths_plausible_for_group(book_length: int, asr_length: int) -> bool:
    if book_length <= 0 or asr_length <= 0:
        return False
    low = min(book_length, asr_length)
    high = max(book_length, asr_length)
    return high <= low * 2.2 + 2


def _align_dp(
    book_tokens: Sequence[str],
    asr_tokens: Sequence[str],
    *,
    mode: str = "global",
) -> list[_RawMatch]:
    if mode not in ("global", "local", "free_start", "free_end"):
        raise ValueError(f"unknown alignment mode: {mode}")
    local = mode == "local"
    m = len(book_tokens)
    n = len(asr_tokens)
    if m == 0 or n == 0:
        return []

    scores = [[0.0] * (n + 1) for _ in range(m + 1)]
    trace: list[list[tuple[str, int, int, float, float] | None]] = [
        [None] * (n + 1) for _ in range(m + 1)
    ]

    best_local_score = 0.0
    best_local_i = 0
    best_local_j = 0

    if mode in ("global", "free_end"):
        for i in range(1, m + 1):
            scores[i][0] = i * _GAP_BOOK
            trace[i][0] = ("del", 1, 0, 0.0, _GAP_BOOK)
        for j in range(1, n + 1):
            scores[0][j] = j * _GAP_ASR
            trace[0][j] = ("ins", 0, 1, 0.0, _GAP_ASR)
    # local and free_start both initialize row/column zero as zero;
    # free_start keeps negative interior scores instead of resetting to zero.

    for i in range(1, m + 1):
        book_token = book_tokens[i - 1]
        for j in range(1, n + 1):
            if local:
                best_score = 0.0
                best_trace: tuple[str, int, int, float, float] | None = None
            else:
                best_score = _NEG_INF
                best_trace = None

            pair = _pair_score(book_token, asr_tokens[j - 1])
            if pair is not None:
                score = scores[i - 1][j - 1] + pair[0]
                if score > best_score:
                    best_score = score
                    best_trace = ("sub", 1, 1, pair[1], pair[0])

            # One book token against two/three ASR words (split ASR words).
            for group_size in (2, 3):
                if j < group_size:
                    continue
                asr_group = asr_tokens[j - group_size : j]
                asr_length = sum(len(token) for token in asr_group)
                if not _lengths_plausible_for_group(len(book_token), asr_length):
                    continue
                grouped = _group_score((book_token,), tuple(asr_group))
                if grouped is None:
                    continue
                score = scores[i - 1][j - group_size] + grouped[0]
                if score > best_score:
                    best_score = score
                    best_trace = (
                        "split",
                        1,
                        group_size,
                        grouped[1],
                        grouped[0],
                    )

            # Two/three book tokens against one ASR word (merged ASR word).
            for group_size in (2, 3):
                if i < group_size:
                    continue
                book_group = book_tokens[i - group_size : i]
                book_length = sum(len(token) for token in book_group)
                if not _lengths_plausible_for_group(book_length, len(asr_tokens[j - 1])):
                    continue
                grouped = _group_score(tuple(book_group), (asr_tokens[j - 1],))
                if grouped is None:
                    continue
                score = scores[i - group_size][j - 1] + grouped[0]
                if score > best_score:
                    best_score = score
                    best_trace = (
                        "merge",
                        group_size,
                        1,
                        grouped[1],
                        grouped[0],
                    )

            if mode == "local":
                if scores[i - 1][j] > 0.0:
                    score = scores[i - 1][j] + _GAP_BOOK
                    if score > best_score:
                        best_score = score
                        best_trace = ("del", 1, 0, 0.0, _GAP_BOOK)
                if scores[i][j - 1] > 0.0:
                    score = scores[i][j - 1] + _GAP_ASR
                    if score > best_score:
                        best_score = score
                        best_trace = ("ins", 0, 1, 0.0, _GAP_ASR)
            else:
                score = scores[i - 1][j] + _GAP_BOOK
                if score > best_score:
                    best_score = score
                    best_trace = ("del", 1, 0, 0.0, _GAP_BOOK)
                score = scores[i][j - 1] + _GAP_ASR
                if score > best_score:
                    best_score = score
                    best_trace = ("ins", 0, 1, 0.0, _GAP_ASR)

            scores[i][j] = max(0.0, best_score) if local else best_score
            trace[i][j] = best_trace

            if local and scores[i][j] > best_local_score:
                best_local_score = scores[i][j]
                best_local_i = i
                best_local_j = j

    if mode == "local":
        i, j = best_local_i, best_local_j
    elif mode == "free_end":
        best_score = scores[m][0]
        i, j = m, 0
        for candidate_j in range(1, n + 1):
            if scores[m][candidate_j] > best_score:
                best_score = scores[m][candidate_j]
                i, j = m, candidate_j
        for candidate_i in range(1, m + 1):
            if scores[candidate_i][n] > best_score:
                best_score = scores[candidate_i][n]
                i, j = candidate_i, n
        if best_score <= 0.0:
            return []
    else:
        i, j = m, n

    matches: list[_RawMatch] = []
    while i > 0 or j > 0:
        if mode == "local" and (i == 0 or j == 0 or scores[i][j] <= 0.0):
            break
        if mode == "free_start" and (i == 0 or j == 0):
            break
        operation = trace[i][j]
        if operation is None:
            break
        kind, step_book, step_asr, similarity, operation_score = operation
        if kind in ("sub", "split", "merge"):
            matches.append(
                _RawMatch(
                    book_start=i - step_book,
                    book_end=i,
                    asr_start=j - step_asr,
                    asr_end=j,
                    similarity=similarity,
                    score=operation_score,
                )
            )
        i -= step_book
        j -= step_asr
    matches.reverse()
    return matches
