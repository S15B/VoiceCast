"""Monotonic n-gram anchor-chain construction."""

from __future__ import annotations

import heapq
from bisect import bisect_right
from collections import defaultdict
from typing import Sequence

from .models import (
    _MAX_BOOK_OCCURRENCES,
    _NEG_INF,
    _NGRAM_SIZES,
    _Anchor,
    _AsrToken,
    _Target,
)
from .scoring import _pair_score


def _context_score(
    book_tokens: Sequence[str],
    asr_tokens: Sequence[_AsrToken],
    book_start: int,
    asr_start: int,
    size: int,
    *,
    book_low: int,
    book_high: int,
) -> float:
    total = 0.0
    for distance in (1, 2):
        book_left = book_start - distance
        asr_left = asr_start - distance
        if book_left >= book_low and asr_left >= 0:
            pair = _pair_score(book_tokens[book_left], asr_tokens[asr_left].text)
            if pair is not None:
                total += pair[0]
        book_right = book_start + size + distance - 1
        asr_right = asr_start + size + distance - 1
        if book_right < book_high and asr_right < len(asr_tokens):
            pair = _pair_score(book_tokens[book_right], asr_tokens[asr_right].text)
            if pair is not None:
                total += pair[0]
    return total


def _build_anchors(
    targets: Sequence[_Target],
    book_tokens: Sequence[str],
    asr_tokens: Sequence[_AsrToken],
) -> list[_Anchor]:
    if not book_tokens or not asr_tokens:
        return []

    asr_texts = [token.text for token in asr_tokens]
    candidates: list[_Anchor] = []
    target_starts = [target.token_start for target in targets]

    for size in _NGRAM_SIZES:
        if len(asr_texts) < size:
            continue
        asr_ngrams = {tuple(asr_texts[i : i + size]) for i in range(len(asr_texts) - size + 1)}
        max_occurrences = _MAX_BOOK_OCCURRENCES[size]
        positions: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for target in targets:
            if len(target.tokens) < size:
                continue
            for i in range(target.token_start, target.token_end - size + 1):
                key = tuple(book_tokens[i : i + size])
                if key not in asr_ngrams:
                    continue
                bucket = positions[key]
                if len(bucket) <= max_occurrences:
                    bucket.append(i)

        for asr_start in range(len(asr_texts) - size + 1):
            key = tuple(asr_texts[asr_start : asr_start + size])
            book_positions = positions.get(key)
            if not book_positions or len(book_positions) > max_occurrences:
                continue
            if size == 2 and min(len(token) for token in key) < 4:
                continue
            if size == 1 and len(key[0]) < 7:
                continue

            for book_start in book_positions:
                target_index = bisect_right(target_starts, book_start) - 1
                target = targets[target_index]
                context = _context_score(
                    book_tokens,
                    asr_tokens,
                    book_start,
                    asr_start,
                    size,
                    book_low=target.token_start,
                    book_high=target.token_end,
                )
                if len(book_positions) > 1 and context < 0.9:
                    continue
                uniqueness_bonus = 0.5 if len(book_positions) == 1 else 0.0
                weight = float(size) + 0.5 * min(context, 4.0) + uniqueness_bonus
                candidates.append(
                    _Anchor(
                        book_start=book_start,
                        book_end=book_start + size,
                        asr_start=asr_start,
                        asr_end=asr_start + size,
                        weight=weight,
                        context_score=context,
                        occurrences=len(book_positions),
                    )
                )

    if not candidates:
        return []

    candidates.sort(key=lambda item: (item.asr_start, item.book_start, -item.size))
    book_size = len(book_tokens)
    fenwick_size = book_size + 2
    tree_scores = [_NEG_INF] * (fenwick_size + 1)
    tree_indices = [-1] * (fenwick_size + 1)

    def query(index: int) -> tuple[float, int]:
        best_score = _NEG_INF
        best_index = -1
        index = max(0, min(index + 1, fenwick_size))
        while index > 0:
            if tree_scores[index] > best_score:
                best_score = tree_scores[index]
                best_index = tree_indices[index]
            index -= index & -index
        return best_score, best_index

    def update(index: int, score: float, candidate_index: int) -> None:
        index = index + 1
        while index <= fenwick_size:
            if score > tree_scores[index]:
                tree_scores[index] = score
                tree_indices[index] = candidate_index
            index += index & -index

    pending: list[tuple[int, int]] = []
    dp_scores = [0.0] * len(candidates)
    dp_book_ends = [0] * len(candidates)
    dp_previous = [-1] * len(candidates)

    for candidate_index, anchor in enumerate(candidates):
        while pending and pending[0][0] <= anchor.asr_start:
            _, ready_index = heapq.heappop(pending)
            update(
                dp_book_ends[ready_index],
                dp_scores[ready_index],
                ready_index,
            )
        previous_score, previous_index = query(anchor.book_start)
        if previous_score < 0.0:
            previous_score = 0.0
            previous_index = -1
        dp_scores[candidate_index] = previous_score + anchor.weight
        dp_book_ends[candidate_index] = anchor.book_end
        dp_previous[candidate_index] = previous_index
        heapq.heappush(pending, (anchor.asr_end, candidate_index))

    while pending:
        _, ready_index = heapq.heappop(pending)
        update(dp_book_ends[ready_index], dp_scores[ready_index], ready_index)

    _, best_index = query(book_size)
    chain: list[_Anchor] = []
    while best_index != -1:
        chain.append(candidates[best_index])
        best_index = dp_previous[best_index]
    chain.reverse()

    supported: list[_Anchor] = []
    for index, anchor in enumerate(chain):
        is_supported = (
            anchor.size >= 3
            or (anchor.size == 2 and anchor.occurrences == 1)
            or anchor.context_score >= 0.9
        )
        if not is_supported:
            neighbors = chain[max(0, index - 1) : min(len(chain), index + 2)]
            for neighbor in neighbors:
                if neighbor is anchor:
                    continue
                if (
                    abs(neighbor.book_start - anchor.book_start) <= 20
                    and abs(neighbor.asr_start - anchor.asr_start) <= 20
                ):
                    is_supported = True
                    break
        if is_supported:
            supported.append(anchor)
    return supported
