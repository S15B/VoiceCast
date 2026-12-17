"""Bounded local alignment of gaps between monotonic anchors."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from typing import Sequence

from .models import (
    _BOUNDED_EDGE_ASR_TOKENS,
    _BOUNDED_EDGE_BOOK_TOKENS,
    _BOUNDED_EDGE_SCORE,
    _MAX_LOCAL_GAP_CELLS,
    _MAX_LOCAL_GAP_TOKENS,
    _SLIDING_ASR_WINDOW_TOKENS,
    _RawMatch,
)
from .scoring import _align_dp, _length_score


def _align_large_gap_internal(
    book_tokens: Sequence[str],
    asr_texts: Sequence[str],
) -> list[_RawMatch]:
    """Recover distinctive exact tokens inside a large omitted/rewritten gap."""
    if not book_tokens or not asr_texts:
        return []
    book_counts = Counter(book_tokens)
    asr_counts = Counter(asr_texts)
    rare_book = {
        token: index
        for index, token in enumerate(book_tokens)
        if len(token) >= 4 and book_counts[token] <= 2 and asr_counts[token] <= 3
    }
    if not rare_book:
        return []

    pairs: list[tuple[int, int]] = []
    for asr_index, token in enumerate(asr_texts):
        book_index = rare_book.get(token)
        if book_index is not None:
            pairs.append((book_index, asr_index))
    if not pairs:
        return []

    pairs.sort()
    # Longest increasing subsequence in ASR index for a monotonic split.
    tails: list[int] = []
    tail_indices: list[int] = []
    previous = [-1] * len(pairs)
    for pair_index, (_, asr_index) in enumerate(pairs):
        position = bisect_right(tails, asr_index)
        if position == len(tails):
            tails.append(asr_index)
            tail_indices.append(pair_index)
        else:
            tails[position] = asr_index
            tail_indices[position] = pair_index
        if position > 0:
            previous[pair_index] = tail_indices[position - 1]

    split_points: list[tuple[int, int]] = []
    cursor = tail_indices[-1] if tail_indices else -1
    while cursor != -1:
        book_index, asr_index = pairs[cursor]
        split_points.append((book_index, asr_index))
        cursor = previous[cursor]
    split_points.reverse()

    results: list[_RawMatch] = []
    book_cursor = 0
    asr_cursor = 0
    for book_index, asr_index in split_points:
        if book_index > book_cursor and asr_index > asr_cursor:
            sub_b = book_tokens[book_cursor:book_index]
            sub_a = asr_texts[asr_cursor:asr_index]
            if (
                len(sub_b) <= _MAX_LOCAL_GAP_TOKENS
                and len(sub_a) <= _MAX_LOCAL_GAP_TOKENS
                and len(sub_b) * len(sub_a) <= _MAX_LOCAL_GAP_CELLS
            ):
                for raw in _align_dp(sub_b, sub_a, mode="global"):
                    results.append(
                        _RawMatch(
                            book_start=book_cursor + raw.book_start,
                            book_end=book_cursor + raw.book_end,
                            asr_start=asr_cursor + raw.asr_start,
                            asr_end=asr_cursor + raw.asr_end,
                            similarity=raw.similarity,
                            score=raw.score,
                        )
                    )
        results.append(
            _RawMatch(
                book_start=book_index,
                book_end=book_index + 1,
                asr_start=asr_index,
                asr_end=asr_index + 1,
                similarity=1.0,
                score=_length_score(len(book_tokens[book_index])),
            )
        )
        book_cursor = book_index + 1
        asr_cursor = asr_index + 1

    if book_cursor < len(book_tokens) and asr_cursor < len(asr_texts):
        sub_b = book_tokens[book_cursor:]
        sub_a = asr_texts[asr_cursor:]
        if (
            len(sub_b) <= _MAX_LOCAL_GAP_TOKENS
            and len(sub_a) <= _MAX_LOCAL_GAP_TOKENS
            and len(sub_b) * len(sub_a) <= _MAX_LOCAL_GAP_CELLS
        ):
            for raw in _align_dp(sub_b, sub_a, mode="global"):
                results.append(
                    _RawMatch(
                        book_start=book_cursor + raw.book_start,
                        book_end=book_cursor + raw.book_end,
                        asr_start=asr_cursor + raw.asr_start,
                        asr_end=asr_cursor + raw.asr_end,
                        similarity=raw.similarity,
                        score=raw.score,
                    )
                )
    return results


def _align_gap_bounded(
    book_tokens: Sequence[str],
    asr_texts: Sequence[str],
) -> list[_RawMatch]:
    """Align the gap between consecutive monotonic anchors.

    Small gaps use full monotonic edit alignment.  Large gaps are aligned
    locally only next to the two anchors (bounded lookahead) and at
    distinctive internal exact matches, so common words in an omitted or
    rewritten stretch cannot pull the pointer far away.
    """
    book_length = len(book_tokens)
    asr_length = len(asr_texts)
    if book_length == 0 or asr_length == 0:
        return []

    if (
        book_length <= _MAX_LOCAL_GAP_TOKENS
        and asr_length <= _MAX_LOCAL_GAP_TOKENS
        and book_length * asr_length <= _MAX_LOCAL_GAP_CELLS
    ):
        return _align_dp(book_tokens, asr_texts, mode="global")

    candidates: list[tuple[float, list[_RawMatch]]] = []

    # Bounded lookahead immediately after the left anchor.
    left_book = book_tokens[: min(book_length, _BOUNDED_EDGE_BOOK_TOKENS)]
    left_asr = asr_texts[: min(asr_length, _BOUNDED_EDGE_ASR_TOKENS)]
    left_matches = _align_dp(left_book, left_asr, mode="free_end")
    if left_matches:
        left_score = sum(item.score for item in left_matches)
        first_book = left_matches[0].book_start
        first_asr = left_matches[0].asr_start
        if left_score >= _BOUNDED_EDGE_SCORE and first_book <= 20 and first_asr <= 8:
            candidates.append((left_score, left_matches))

    # Bounded lookahead immediately before the right anchor.
    right_book_offset = max(0, book_length - _BOUNDED_EDGE_BOOK_TOKENS)
    right_asr_offset = max(0, asr_length - _BOUNDED_EDGE_ASR_TOKENS)
    right_book = book_tokens[right_book_offset:]
    right_asr = asr_texts[right_asr_offset:]
    right_matches = _align_dp(right_book, right_asr, mode="free_start")
    if right_matches:
        right_score = sum(item.score for item in right_matches)
        last_book_end = right_book_offset + right_matches[-1].book_end
        last_asr_end = right_asr_offset + right_matches[-1].asr_end
        if (
            right_score >= _BOUNDED_EDGE_SCORE
            and last_book_end >= book_length - 20
            and last_asr_end >= asr_length - 8
        ):
            shifted = [
                _RawMatch(
                    book_start=right_book_offset + item.book_start,
                    book_end=right_book_offset + item.book_end,
                    asr_start=right_asr_offset + item.asr_start,
                    asr_end=right_asr_offset + item.asr_end,
                    similarity=item.similarity,
                    score=item.score,
                )
                for item in right_matches
            ]
            candidates.append((right_score, shifted))

    # A small book gap can sit in the middle of a long music/laughter stretch.
    if book_length <= 80 and asr_length > _SLIDING_ASR_WINDOW_TOKENS:
        window = _SLIDING_ASR_WINDOW_TOKENS
        step = max(40, window // 2)
        best_window: tuple[float, list[_RawMatch]] | None = None
        for offset in range(0, max(1, asr_length - window + 1), step):
            asr_window = asr_texts[offset : offset + window]
            raw = _align_dp(book_tokens, asr_window, mode="local")
            score = sum(item.score for item in raw)
            if raw and (best_window is None or score > best_window[0]):
                shifted = [
                    _RawMatch(
                        book_start=item.book_start,
                        book_end=item.book_end,
                        asr_start=offset + item.asr_start,
                        asr_end=offset + item.asr_end,
                        similarity=item.similarity,
                        score=item.score,
                    )
                    for item in raw
                ]
                best_window = (score, shifted)
        if best_window is not None and best_window[0] >= _BOUNDED_EDGE_SCORE:
            candidates.append(best_window)

    # Distinctive exact tokens bridge internal stretches without letting common
    # words select an arbitrary position in a huge omitted passage.
    internal_matches = _align_large_gap_internal(book_tokens, asr_texts)
    for item in internal_matches:
        candidates.append((item.score, [item]))

    if not candidates:
        return []

    # Prefer stronger alignment islands and keep only a monotonic set.
    candidates.sort(key=lambda item: item[0], reverse=True)
    accepted: list[_RawMatch] = []
    for _, raw_matches in candidates:
        for raw in sorted(raw_matches, key=lambda item: (item.book_start, item.asr_start)):
            conflict = False
            for existing in accepted:
                book_overlap = raw.book_start < existing.book_end and existing.book_start < raw.book_end
                asr_overlap = raw.asr_start < existing.asr_end and existing.asr_start < raw.asr_end
                crossing = (
                    (raw.book_start < existing.book_start and raw.asr_start > existing.asr_start)
                    or (raw.book_start > existing.book_start and raw.asr_start < existing.asr_start)
                )
                if book_overlap or asr_overlap or crossing:
                    conflict = True
                    break
            if not conflict:
                accepted.append(raw)
    accepted.sort(key=lambda item: (item.book_start, item.asr_start))
    return accepted
