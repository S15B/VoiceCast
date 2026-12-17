"""Assembly of per-token matches across the book and ASR streams."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .anchors import _build_anchors
from .gap_alignment import _align_gap_bounded
from .models import (
    _EDGE_WINDOW_TOKENS,
    _MAX_INTERNAL_TIME_GAP_SECONDS,
    _Anchor,
    _AsrToken,
    _BookMatch,
    _RawMatch,
    _Target,
    _TimedSlice,
)
from .scoring import _align_dp, _length_score


@dataclass(frozen=True, slots=True)
class _FallbackCandidate:
    target_index: int
    asr_offset: int
    raw_matches: tuple[_RawMatch, ...]
    asr_start: int
    asr_end: int
    score: float


def _time_slices_for_asr_group(
    asr_tokens: Sequence[_AsrToken],
) -> tuple[_TimedSlice, ...]:
    if not asr_tokens:
        return ()
    first = asr_tokens[0]
    slices: list[_TimedSlice] = []
    current = _TimedSlice(
        audio_file=first.audio_file,
        file_order=first.file_order,
        start_sec=first.start_sec,
        end_sec=first.end_sec,
    )
    for token in asr_tokens[1:]:
        if (
            token.audio_file == current.audio_file
            and token.start_sec - current.end_sec <= _MAX_INTERNAL_TIME_GAP_SECONDS
        ):
            current = _TimedSlice(
                audio_file=current.audio_file,
                file_order=current.file_order,
                start_sec=min(current.start_sec, token.start_sec),
                end_sec=max(current.end_sec, token.end_sec),
            )
            continue
        slices.append(current)
        current = _TimedSlice(
            audio_file=token.audio_file,
            file_order=token.file_order,
            start_sec=token.start_sec,
            end_sec=token.end_sec,
        )
    slices.append(current)
    return tuple(slices)


def _raw_match_has_internal_time_gap(
    raw: _RawMatch,
    asr_tokens: Sequence[_AsrToken],
    asr_offset: int,
) -> bool:
    segment = asr_tokens[asr_offset + raw.asr_start : asr_offset + raw.asr_end]
    for previous, following in zip(segment, segment[1:]):
        if (
            previous.audio_file == following.audio_file
            and following.start_sec - previous.end_sec > _MAX_INTERNAL_TIME_GAP_SECONDS
        ):
            return True
    return False


def _add_raw_matches(
    matches_by_book: dict[int, list[_BookMatch]],
    book_offset: int,
    asr_offset: int,
    raw_matches: Sequence[_RawMatch],
    asr_tokens: Sequence[_AsrToken],
    *,
    source: str,
) -> None:
    for raw in raw_matches:
        if _raw_match_has_internal_time_gap(raw, asr_tokens, asr_offset):
            continue
        asr_start = asr_offset + raw.asr_start
        asr_end = asr_offset + raw.asr_end
        slices = _time_slices_for_asr_group(asr_tokens[asr_start:asr_end])
        if not slices:
            continue
        book_match = _BookMatch(
            asr_start=asr_start,
            asr_end=asr_end,
            similarity=raw.similarity,
            score=raw.score,
            source=source,
            time_slices=slices,
        )
        for book_index in range(book_offset + raw.book_start, book_offset + raw.book_end):
            matches_by_book[book_index].append(book_match)


def _fallback_matches_without_anchors(
    targets: Sequence[_Target],
    asr_tokens: Sequence[_AsrToken],
) -> dict[int, list[_BookMatch]]:
    matches_by_book: dict[int, list[_BookMatch]] = defaultdict(list)
    if not targets or not asr_tokens:
        return matches_by_book

    asr_texts = [token.text for token in asr_tokens]
    asr_token_positions: dict[str, list[int]] = defaultdict(list)
    shingle_positions: dict[str, list[int]] = defaultdict(list)
    for index, text in enumerate(asr_texts):
        asr_token_positions[text].append(index)
        seen_shingles: set[str] = set()
        for offset in range(max(0, len(text) - 2)):
            shingle = text[offset : offset + 3]
            if shingle not in seen_shingles:
                seen_shingles.add(shingle)
                shingle_positions[shingle].append(index)

    candidates_by_target: list[list[_FallbackCandidate]] = []
    for target_index, target in enumerate(targets):
        has_overlap = any(token in asr_token_positions for token in target.tokens)
        if not has_overlap:
            for token in target.tokens:
                for offset in range(max(0, len(token) - 2)):
                    if token[offset : offset + 3] in shingle_positions:
                        has_overlap = True
                        break
                if has_overlap:
                    break
        if not has_overlap:
            candidates_by_target.append([])
            continue

        if len(asr_texts) <= 240:
            windows = [(0, len(asr_texts))]
        else:
            positions = sorted(
                {
                    position
                    for token in target.tokens
                    for position in asr_token_positions.get(token, [])
                }
            )
            if not positions:
                shingle_candidates: set[int] = set()
                for token in target.tokens:
                    for offset in range(max(0, len(token) - 2)):
                        shingle_candidates.update(
                            shingle_positions.get(token[offset : offset + 3], [])
                        )
                        if len(shingle_candidates) >= 24:
                            break
                    if len(shingle_candidates) >= 24:
                        break
                positions = sorted(shingle_candidates)[:24]
            windows = []
            for position in positions[:24]:
                low = max(0, position - 80)
                high = min(len(asr_texts), position + 80)
                if windows and low <= windows[-1][1]:
                    windows[-1] = (windows[-1][0], max(high, windows[-1][1]))
                else:
                    windows.append((low, high))
            if not windows:
                candidates_by_target.append([])
                continue

        target_candidates: list[_FallbackCandidate] = []
        seen_candidates: set[tuple[tuple[int, int, int, int], ...]] = set()
        for low, high in windows:
            raw = _align_dp(target.tokens, asr_texts[low:high], mode="global")
            valid_raw = tuple(
                item
                for item in raw
                if not _raw_match_has_internal_time_gap(item, asr_tokens, low)
            )
            if not valid_raw:
                continue
            key = tuple(
                (
                    item.book_start,
                    item.book_end,
                    low + item.asr_start,
                    low + item.asr_end,
                )
                for item in valid_raw
            )
            if key in seen_candidates:
                continue
            seen_candidates.add(key)
            target_candidates.append(
                _FallbackCandidate(
                    target_index=target_index,
                    asr_offset=low,
                    raw_matches=valid_raw,
                    asr_start=low + min(item.asr_start for item in valid_raw),
                    asr_end=low + max(item.asr_end for item in valid_raw),
                    score=sum(item.score for item in valid_raw),
                )
            )
        candidates_by_target.append(target_candidates)

    state_candidates: list[_FallbackCandidate] = []
    state_previous: list[int] = []
    fenwick_size = len(asr_texts) + 2
    tree_scores = [-1.0] * (fenwick_size + 1)
    tree_states = [-1] * (fenwick_size + 1)

    def state_key(score: float, state_index: int) -> tuple[float, int, int]:
        candidate = state_candidates[state_index]
        return (score, -candidate.target_index, -state_index)

    def query(end_limit: int) -> tuple[float, int]:
        best_score = -1.0
        best_state = -1
        best_key = (-1.0, 0, 0)
        index = max(0, min(end_limit + 1, fenwick_size))
        while index > 0:
            candidate_state = tree_states[index]
            if candidate_state != -1:
                key = state_key(tree_scores[index], candidate_state)
                if key > best_key:
                    best_score = tree_scores[index]
                    best_state = candidate_state
                    best_key = key
            index -= index & -index
        return best_score, best_state

    def update(end_pos: int, score: float, state_index: int) -> None:
        index = max(1, min(end_pos + 1, fenwick_size))
        candidate_key = state_key(score, state_index)
        while index <= fenwick_size:
            existing_state = tree_states[index]
            if (
                existing_state == -1
                or candidate_key > state_key(tree_scores[index], existing_state)
            ):
                tree_scores[index] = score
                tree_states[index] = state_index
            index += index & -index

    for target_candidates in candidates_by_target:
        pending_updates: list[tuple[int, float, int]] = []
        for candidate in target_candidates:
            previous_score, previous_state = query(candidate.asr_start)
            if previous_score < 0.0:
                previous_score = 0.0
                previous_state = -1
            state_index = len(state_candidates)
            state_candidates.append(candidate)
            state_previous.append(previous_state)
            score = previous_score + candidate.score
            pending_updates.append((candidate.asr_end, score, state_index))
        for end_pos, score, state_index in pending_updates:
            update(end_pos, score, state_index)

    _, best_state = query(len(asr_texts))
    if best_state == -1:
        return matches_by_book

    selected: list[_FallbackCandidate] = []
    while best_state != -1:
        selected.append(state_candidates[best_state])
        best_state = state_previous[best_state]
    selected.reverse()

    for candidate in selected:
        target = targets[candidate.target_index]
        _add_raw_matches(
            matches_by_book,
            target.token_start,
            candidate.asr_offset,
            candidate.raw_matches,
            asr_tokens,
            source="local",
        )
    return matches_by_book


def _align_streams(
    targets: Sequence[_Target],
    book_tokens: Sequence[str],
    asr_tokens: Sequence[_AsrToken],
) -> tuple[dict[int, list[_BookMatch]], list[_Anchor]]:
    matches_by_book: dict[int, list[_BookMatch]] = defaultdict(list)
    anchors = _build_anchors(targets, book_tokens, asr_tokens)
    if not anchors:
        return _fallback_matches_without_anchors(targets, asr_tokens), []

    asr_texts = [token.text for token in asr_tokens]

    for anchor in anchors:
        for offset in range(anchor.size):
            book_index = anchor.book_start + offset
            asr_index = anchor.asr_start + offset
            token = asr_tokens[asr_index]
            matches_by_book[book_index].append(
                _BookMatch(
                    asr_start=asr_index,
                    asr_end=asr_index + 1,
                    similarity=1.0,
                    score=_length_score(len(book_tokens[book_index])),
                    source="anchor",
                    time_slices=(
                        _TimedSlice(
                            audio_file=token.audio_file,
                            file_order=token.file_order,
                            start_sec=token.start_sec,
                            end_sec=token.end_sec,
                        ),
                    ),
                )
            )

    first = anchors[0]
    if first.book_start > 0 and first.asr_start > 0:
        head_book_start = max(0, first.book_start - _EDGE_WINDOW_TOKENS)
        head_asr_start = max(0, first.asr_start - _EDGE_WINDOW_TOKENS)
        raw = _align_dp(
            book_tokens[head_book_start : first.book_start],
            asr_texts[head_asr_start : first.asr_start],
            mode="free_start",
        )
        _add_raw_matches(
            matches_by_book,
            head_book_start,
            head_asr_start,
            raw,
            asr_tokens,
            source="edge",
        )

    for previous, current in zip(anchors, anchors[1:]):
        if previous.book_end >= current.book_start or previous.asr_end >= current.asr_start:
            continue
        book_gap = book_tokens[previous.book_end : current.book_start]
        asr_gap = asr_texts[previous.asr_end : current.asr_start]
        if not book_gap or not asr_gap:
            continue
        raw = _align_gap_bounded(book_gap, asr_gap)
        _add_raw_matches(
            matches_by_book,
            previous.book_end,
            previous.asr_end,
            raw,
            asr_tokens,
            source="local",
        )

    last = anchors[-1]
    if last.book_end < len(book_tokens) and last.asr_end < len(asr_tokens):
        tail_book_end = min(len(book_tokens), last.book_end + _EDGE_WINDOW_TOKENS)
        tail_asr_end = min(len(asr_tokens), last.asr_end + _EDGE_WINDOW_TOKENS)
        raw = _align_dp(
            book_tokens[last.book_end : tail_book_end],
            asr_texts[last.asr_end : tail_asr_end],
            mode="free_end",
        )
        _add_raw_matches(
            matches_by_book,
            last.book_end,
            last.asr_end,
            raw,
            asr_tokens,
            source="edge",
        )

    return matches_by_book, anchors
