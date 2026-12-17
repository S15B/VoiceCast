"""Target-level match evaluation, edge trimming, and segment assembly."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Any, Sequence

from .models import (
    _ANCHOR_ASR_WINDOW,
    _ANCHOR_CONTEXT_WINDOW,
    _MAX_INTERNAL_ASR_HOLE,
    _MAX_INTERNAL_TIME_GAP_SECONDS,
    _SEAM_BOUNDARY_TOLERANCE_SECONDS,
    _Anchor,
    _AsrToken,
    _BookMatch,
    _MatchedToken,
    _Target,
    _TimedSlice,
)
from .scoring import _char_similarity, _length_score


def _pattern_counts(
    stream: Sequence[str],
    patterns_by_size: dict[int, set[tuple[str, ...]]],
) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for size, patterns in patterns_by_size.items():
        if size <= 0 or size > len(stream) or not patterns:
            continue
        for index in range(len(stream) - size + 1):
            key = tuple(stream[index : index + size])
            if key in patterns:
                counts[key] += 1
    return counts


def _full_sequence_counts(
    stream: Sequence[str],
    patterns: Sequence[tuple[str, ...]],
) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    by_first: dict[str, list[tuple[int, tuple[str, ...]]]] = defaultdict(list)
    for pattern in set(patterns):
        if pattern:
            by_first[pattern[0]].append((len(pattern), pattern))
    for index, token in enumerate(stream):
        for size, pattern in by_first.get(token, ()):
            if (
                index + size <= len(stream)
                and tuple(stream[index : index + size]) == pattern
            ):
                counts[pattern] += 1
    return counts


class _OccurrenceIndex:
    """Index short token prefixes and verify full patterns on lookup."""

    __slots__ = (
        "_target_tokens",
        "_target_starts",
        "_target_prefixes",
        "_asr_texts",
        "_asr_prefixes",
        "_cache",
    )

    def __init__(
        self,
        targets: Sequence[_Target],
        asr_tokens: Sequence[_AsrToken],
    ) -> None:
        self._target_tokens = tuple(target.tokens for target in targets)
        self._target_starts = tuple(target.token_start for target in targets)
        target_prefixes: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
        for target_index, tokens in enumerate(self._target_tokens):
            for offset in range(len(tokens)):
                for size in (1, 2, 3):
                    if offset + size <= len(tokens):
                        target_prefixes[tokens[offset : offset + size]].append(
                            (target_index, offset)
                        )
        self._target_prefixes = target_prefixes

        self._asr_texts = tuple(token.text for token in asr_tokens)
        asr_prefixes: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for offset in range(len(self._asr_texts)):
            for size in (1, 2, 3):
                if offset + size <= len(self._asr_texts):
                    asr_prefixes[self._asr_texts[offset : offset + size]].append(offset)
        self._asr_prefixes = asr_prefixes
        self._cache: dict[
            tuple[str, ...],
            tuple[tuple[tuple[int, int], ...], tuple[int, ...]],
        ] = {}

    def _lookup(
        self,
        pattern: tuple[str, ...],
    ) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
        if not pattern:
            return (), ()
        cached = self._cache.get(pattern)
        if cached is not None:
            return cached
        prefix_size = min(3, len(pattern))
        prefix = pattern[:prefix_size]
        book_positions = tuple(
            (target_index, offset)
            for target_index, offset in self._target_prefixes.get(prefix, ())
            if offset + len(pattern) <= len(self._target_tokens[target_index])
            and self._target_tokens[target_index][offset : offset + len(pattern)]
            == pattern
        )
        asr_positions = tuple(
            offset
            for offset in self._asr_prefixes.get(prefix, ())
            if offset + len(pattern) <= len(self._asr_texts)
            and self._asr_texts[offset : offset + len(pattern)] == pattern
        )
        result = (book_positions, asr_positions)
        self._cache[pattern] = result
        return result

    def book_occurrences(self, pattern: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
        return self._lookup(pattern)[0]

    def asr_occurrences(self, pattern: tuple[str, ...]) -> tuple[int, ...]:
        return self._lookup(pattern)[1]

    def target_book_start(self, target_index: int, offset: int) -> int:
        return self._target_starts[target_index] + offset


def _best_match_for_token(matches: Sequence[_BookMatch]) -> _BookMatch:
    return max(matches, key=lambda item: (item.similarity, item.score))


def _boundary_is_strong(token: str, match: _BookMatch) -> bool:
    if match.similarity >= 0.999:
        return True
    return len(token) >= 4 and match.similarity >= 0.75


def _file_end_bounds(asr_tokens: Sequence[_AsrToken]) -> dict[str, float | None]:
    bounds: dict[str, float | None] = {}
    for token in asr_tokens:
        current = bounds.get(token.audio_file)
        if token.audio_file not in bounds or current is None:
            bounds[token.audio_file] = token.file_end_sec
    return bounds


def _time_slices_are_continuous(
    previous: _TimedSlice,
    following: _TimedSlice,
    file_end_by_name: dict[str, float | None],
) -> bool:
    if previous.audio_file == following.audio_file:
        return (
            following.start_sec - previous.end_sec
            <= _MAX_INTERNAL_TIME_GAP_SECONDS
        )
    if following.file_order != previous.file_order + 1:
        return False
    if following.start_sec > _SEAM_BOUNDARY_TOLERANCE_SECONDS:
        return False
    file_end = file_end_by_name.get(previous.audio_file)
    if file_end is not None:
        if previous.end_sec > file_end + _SEAM_BOUNDARY_TOLERANCE_SECONDS:
            return False
        if file_end - previous.end_sec > _SEAM_BOUNDARY_TOLERANCE_SECONDS:
            return False
    return True


def _match_is_temporally_continuous(
    match: _BookMatch,
    file_end_by_name: dict[str, float | None],
) -> bool:
    slices = match.time_slices
    if not slices:
        return False
    return all(
        _time_slices_are_continuous(previous, following, file_end_by_name)
        for previous, following in zip(slices, slices[1:])
    )


def _duplicate_core_is_disambiguated(
    *,
    target_index: int | None,
    run_start: int,
    run: Sequence[_MatchedToken],
    core_tokens: tuple[str, ...],
    occurrence_index: _OccurrenceIndex | None,
    unique_anchors: Sequence[_Anchor],
    bracketed: bool,
) -> bool:
    if occurrence_index is None or target_index is None:
        return bracketed
    core_asr_start = min(item.match.asr_start for item in run)
    core_asr_end = max(item.match.asr_end for item in run)
    for occurrence_target_index, offset in occurrence_index.book_occurrences(
        core_tokens
    ):
        if occurrence_target_index == target_index and offset == run_start:
            continue
        occurrence_start = occurrence_index.target_book_start(
            occurrence_target_index,
            offset,
        )
        occurrence_end = occurrence_start + len(core_tokens)
        ruled_out = any(
            (
                anchor.asr_end <= core_asr_start
                and anchor.book_end > occurrence_start
            )
            or (
                anchor.asr_start >= core_asr_end
                and anchor.book_start < occurrence_end
            )
            for anchor in unique_anchors
        )
        if not ruled_out:
            return False
    if len(occurrence_index.asr_occurrences(core_tokens)) > 1 and not bracketed:
        return False
    return True


def _build_bracket_context(
    targets: Sequence[_Target],
    matches_by_book: dict[int, list[_BookMatch]],
    anchors: Sequence[_Anchor],
) -> list[tuple[bool, bool]]:
    contexts: list[tuple[bool, bool]] = []
    anchor_starts = [anchor.book_start for anchor in anchors]
    anchor_ends = [anchor.book_end for anchor in anchors]
    for target in targets:
        left_index = bisect_right(anchor_ends, target.token_start) - 1
        previous_anchor = anchors[left_index] if left_index >= 0 else None
        right_index = bisect_left(anchor_starts, target.token_end)
        next_anchor = anchors[right_index] if right_index < len(anchors) else None

        target_asr_starts = [
            item.asr_start
            for token_index in range(target.token_start, target.token_end)
            for item in matches_by_book.get(token_index, [])
        ]
        target_asr_ends = [
            item.asr_end
            for token_index in range(target.token_start, target.token_end)
            for item in matches_by_book.get(token_index, [])
        ]

        left_ok = False
        if previous_anchor is not None:
            book_distance = max(0, target.token_start - previous_anchor.book_end)
            asr_distance = (
                max(0, min(target_asr_starts) - previous_anchor.asr_end)
                if target_asr_starts
                else 0
            )
            left_ok = (
                book_distance <= _ANCHOR_CONTEXT_WINDOW
                and asr_distance <= _ANCHOR_ASR_WINDOW
            )

        right_ok = False
        if next_anchor is not None:
            book_distance = max(0, next_anchor.book_start - target.token_end)
            asr_distance = (
                max(0, next_anchor.asr_start - max(target_asr_ends))
                if target_asr_ends
                else 0
            )
            right_ok = (
                book_distance <= _ANCHOR_CONTEXT_WINDOW
                and asr_distance <= _ANCHOR_ASR_WINDOW
            )

        contexts.append((left_ok, right_ok))
    return contexts


def _segments_from_run(run: Sequence[_MatchedToken]) -> list[dict[str, Any]]:
    by_file: dict[str, list[float | int]] = {}
    order: list[str] = []
    for item in run:
        for time_slice in item.match.time_slices:
            start_sec = max(0.0, float(time_slice.start_sec))
            end_sec = float(time_slice.end_sec)
            # Whisper occasionally emits start == end for a word (often a
            # duplicated short interjection).  Never turn such a match into a
            # zero-duration clip: retain other valid slices for the target and
            # let the target become not_found when no positive interval remains.
            if not (math.isfinite(start_sec) and math.isfinite(end_sec)):
                continue
            if end_sec <= start_sec:
                continue
            if time_slice.audio_file not in by_file:
                order.append(time_slice.audio_file)
                by_file[time_slice.audio_file] = [
                    time_slice.file_order,
                    start_sec,
                    end_sec,
                ]
            else:
                entry = by_file[time_slice.audio_file]
                entry[0] = min(int(entry[0]), time_slice.file_order)
                entry[1] = min(float(entry[1]), start_sec)
                entry[2] = max(float(entry[2]), end_sec)

    first_seen = {audio_file: index for index, audio_file in enumerate(order)}
    ordered_files = sorted(
        order,
        key=lambda audio_file: (int(by_file[audio_file][0]), first_seen[audio_file]),
    )
    return [
        {
            "audio_file": audio_file,
            "start_sec": float(by_file[audio_file][1]),
            "end_sec": float(by_file[audio_file][2]),
        }
        for audio_file in ordered_files
    ]


def _not_found(target: _Target, reason: str) -> dict[str, Any]:
    return {
        "target_id": target.target_id,
        "target_kind": target.target_kind,
        "status": "not_found",
        "segments": [],
        "reason": reason,
    }


def _evaluate_target(
    target: _Target,
    matches_by_book: dict[int, list[_BookMatch]],
    *,
    asr_tokens: Sequence[_AsrToken],
    bracketed: bool,
    self_anchored: bool,
    book_pattern_counts: dict[tuple[str, ...], int],
    asr_pattern_counts: dict[tuple[str, ...], int],
    target_index: int | None = None,
    occurrence_index: _OccurrenceIndex | None = None,
    unique_anchors: Sequence[_Anchor] = (),
) -> dict[str, Any]:
    total = len(target.tokens)
    file_end_by_name = _file_end_bounds(asr_tokens)
    matched: list[_MatchedToken] = []
    for rel_pos in range(total):
        book_index = target.token_start + rel_pos
        candidates = matches_by_book.get(book_index)
        if candidates:
            valid_candidates = [
                candidate
                for candidate in candidates
                if _match_is_temporally_continuous(candidate, file_end_by_name)
            ]
            if valid_candidates:
                matched.append(
                    _MatchedToken(
                        rel_pos=rel_pos,
                        book_index=book_index,
                        match=_best_match_for_token(valid_candidates),
                    )
                )

    if not matched:
        if (
            total <= 2
            and not bracketed
            and (
                book_pattern_counts.get(target.tokens, 0) > 1
                or asr_pattern_counts.get(target.tokens, 0) > 1
            )
        ):
            return _not_found(target, "too_short_to_disambiguate")
        for size in range(min(5, total), 2, -1):
            for offset in range(total - size + 1):
                key = target.tokens[offset : offset + size]
                if (
                    book_pattern_counts.get(key, 0) > 1
                    and asr_pattern_counts.get(key, 0) > 0
                ):
                    return _not_found(target, "ambiguous_match")
        probe = target.tokens if total <= 5 else target.tokens[:5]
        if (
            book_pattern_counts.get(probe, 0) > 1
            and asr_pattern_counts.get(probe, 0) > 0
        ):
            reason = "ambiguous_match"
        else:
            reason = "no_reliable_match"
        return _not_found(target, reason)

    # Build contiguous matched runs.  Omitted book words do not interrupt the
    # audio, but a substantial inserted ASR stretch (laughter, another speaker,
    # rewritten dialogue) or a long time gap does.  The book-hole bound keeps
    # local omissions within the bounded-skip budget.
    max_book_hole = min(15, max(3, total // 3))
    runs: list[list[_MatchedToken]] = []
    current: list[_MatchedToken] = []
    for item in matched:
        if current:
            previous = current[-1]
            book_missing = item.rel_pos - previous.rel_pos - 1
            asr_gap = max(0, item.match.asr_start - previous.match.asr_end)
            time_gap_ok = True
            previous_by_file: dict[str, float] = {}
            for time_slice in previous.match.time_slices:
                previous_by_file[time_slice.audio_file] = max(
                    previous_by_file.get(time_slice.audio_file, -math.inf),
                    time_slice.end_sec,
                )
            for time_slice in item.match.time_slices:
                previous_end = previous_by_file.get(time_slice.audio_file)
                if previous_end is not None:
                    gap = time_slice.start_sec - previous_end
                    if gap > _MAX_INTERNAL_TIME_GAP_SECONDS:
                        time_gap_ok = False
                        break
            if time_gap_ok:
                previous_last_order = max(
                    time_slice.file_order for time_slice in previous.match.time_slices
                )
                item_first_order = min(
                    time_slice.file_order for time_slice in item.match.time_slices
                )
                if item_first_order < previous_last_order:
                    time_gap_ok = False
                elif item_first_order > previous_last_order:
                    previous_slice = max(
                        (
                            time_slice
                            for time_slice in previous.match.time_slices
                            if time_slice.file_order == previous_last_order
                        ),
                        key=lambda time_slice: time_slice.end_sec,
                    )
                    item_slice = min(
                        (
                            time_slice
                            for time_slice in item.match.time_slices
                            if time_slice.file_order == item_first_order
                        ),
                        key=lambda time_slice: time_slice.start_sec,
                    )
                    time_gap_ok = _time_slices_are_continuous(
                        previous_slice,
                        item_slice,
                        file_end_by_name,
                    )
            if (
                book_missing > max_book_hole
                or asr_gap > _MAX_INTERNAL_ASR_HOLE
                or not time_gap_ok
            ):
                runs.append(current)
                current = []
        current.append(item)
    if current:
        runs.append(current)

    def run_score(run: Sequence[_MatchedToken]) -> float:
        return sum(item.match.score for item in run) + 0.25 * (len(run) - 1)

    run = max(runs, key=run_score)

    # Drop weak, isolated boundary matches so the clip does not widen into
    # adjacent noise.  A fuzzy word that is directly contiguous with a strong
    # neighbor is kept: it is a plausible ASR misspelling, not edge noise.
    def can_trim_left_edge() -> bool:
        edge = run[0]
        neighbor = run[1]
        token = target.tokens[edge.rel_pos]
        if _boundary_is_strong(token, edge.match):
            return False
        if (
            len(token) >= 4
            and edge.match.similarity >= 0.58
            and neighbor.rel_pos == edge.rel_pos + 1
            and neighbor.match.asr_start == edge.match.asr_end
        ):
            return False
        return True

    def can_trim_right_edge() -> bool:
        edge = run[-1]
        neighbor = run[-2]
        token = target.tokens[edge.rel_pos]
        if _boundary_is_strong(token, edge.match):
            return False
        if (
            len(token) >= 4
            and edge.match.similarity >= 0.58
            and edge.rel_pos == neighbor.rel_pos + 1
            and edge.match.asr_start == neighbor.match.asr_end
        ):
            return False
        return True

    while len(run) > 1 and can_trim_left_edge():
        run = run[1:]
    while len(run) > 1 and can_trim_right_edge():
        run = run[:-1]

    def relaxed_edge_similarity(book_token: str, asr_token: str) -> float:
        if book_token == asr_token:
            return 1.0
        if min(len(book_token), len(asr_token)) < 4 or max(len(book_token), len(asr_token)) < 6:
            return 0.0
        similarity = _char_similarity(book_token, asr_token)
        return similarity if similarity >= 0.5 else 0.0

    def extension_match(book_index: int, asr_index: int, similarity: float) -> _BookMatch:
        asr_token = asr_tokens[asr_index]
        token = target.tokens[book_index - target.token_start]
        return _BookMatch(
            asr_start=asr_index,
            asr_end=asr_index + 1,
            similarity=similarity,
            score=max(0.2, _length_score(len(token)) * similarity - 0.65),
            source="extension",
            time_slices=(
                _TimedSlice(
                    audio_file=asr_token.audio_file,
                    file_order=asr_token.file_order,
                    start_sec=asr_token.start_sec,
                    end_sec=asr_token.end_sec,
                ),
            ),
        )

    def leading_slice(match: _BookMatch) -> _TimedSlice:
        return min(
            match.time_slices,
            key=lambda item: (item.file_order, item.start_sec),
        )

    def trailing_slice(match: _BookMatch) -> _TimedSlice:
        return max(
            match.time_slices,
            key=lambda item: (item.file_order, item.end_sec),
        )

    # A proper name at the edge of a strong matched run may have a poor ASR
    # spelling (for example "сидзука" -> "сезу").  Extend only when the edge
    # neighbor is already strong and both book and ASR are directly adjacent.
    for _ in range(2):
        left_edge = run[0]
        previous_rel = left_edge.rel_pos - 1
        previous_asr = left_edge.match.asr_start - 1
        if (
            previous_rel < 0
            or previous_asr < 0
            or target.token_start + previous_rel in matches_by_book
            or not _boundary_is_strong(target.tokens[left_edge.rel_pos], left_edge.match)
        ):
            break
        previous_book_matches = matches_by_book.get(target.token_start + previous_rel - 1, [])
        if any(
            item.asr_start <= previous_asr < item.asr_end
            for item in previous_book_matches
        ):
            break
        similarity = relaxed_edge_similarity(
            target.tokens[previous_rel],
            asr_tokens[previous_asr].text,
        )
        if similarity < 0.5:
            break
        candidate_match = extension_match(
            target.token_start + previous_rel,
            previous_asr,
            similarity,
        )
        if not _time_slices_are_continuous(
            trailing_slice(candidate_match),
            leading_slice(run[0].match),
            file_end_by_name,
        ):
            break
        run.insert(
            0,
            _MatchedToken(
                rel_pos=previous_rel,
                book_index=target.token_start + previous_rel,
                match=candidate_match,
            ),
        )

    for _ in range(2):
        right_edge = run[-1]
        next_rel = right_edge.rel_pos + 1
        next_asr = right_edge.match.asr_end
        if (
            next_rel >= total
            or next_asr >= len(asr_tokens)
            or target.token_start + next_rel in matches_by_book
            or not _boundary_is_strong(target.tokens[right_edge.rel_pos], right_edge.match)
        ):
            break
        next_book_matches = matches_by_book.get(target.token_end, [])
        if any(
            item.asr_start <= next_asr < item.asr_end
            for item in next_book_matches
        ):
            break
        similarity = relaxed_edge_similarity(
            target.tokens[next_rel],
            asr_tokens[next_asr].text,
        )
        if similarity < 0.5:
            break
        candidate_match = extension_match(
            target.token_start + next_rel,
            next_asr,
            similarity,
        )
        if not _time_slices_are_continuous(
            trailing_slice(run[-1].match),
            leading_slice(candidate_match),
            file_end_by_name,
        ):
            break
        run.append(
            _MatchedToken(
                rel_pos=next_rel,
                book_index=target.token_start + next_rel,
                match=candidate_match,
            )
        )

    run_start = run[0].rel_pos
    run_end = run[-1].rel_pos
    start_trimmed = run_start > 0
    end_trimmed = run_end < total - 1

    matched_count = len(run)
    coverage = matched_count / total
    total_match_score = sum(item.match.score for item in run)
    strong_count = sum(
        1
        for item in run
        if item.match.similarity >= 0.999
        or (len(target.tokens[item.rel_pos]) >= 4 and item.match.similarity >= 0.75)
    )
    has_distinctive = any(
        len(target.tokens[item.rel_pos]) >= 4 and item.match.similarity >= 0.75
        for item in run
    )
    has_strong_distinctive = any(
        len(target.tokens[item.rel_pos]) >= 6 and item.match.similarity >= 0.75
        for item in run
    )

    core_tokens = target.tokens[run_start : run_end + 1]
    if occurrence_index is not None:
        book_core_count = len(occurrence_index.book_occurrences(core_tokens))
        asr_core_count = len(occurrence_index.asr_occurrences(core_tokens))
    else:
        book_core_count = book_pattern_counts.get(core_tokens, 0)
        asr_core_count = asr_pattern_counts.get(core_tokens, 0)
    full_duplicate = (
        book_pattern_counts.get(target.tokens, 0) > 1
        or asr_pattern_counts.get(target.tokens, 0) > 1
    )
    duplicate_core = (
        book_core_count > 1
        or asr_core_count > 1
        or (full_duplicate and len(core_tokens) >= 3)
    )

    if total <= 2:
        sequence_key = target.tokens
        sequence_book_count = book_pattern_counts.get(sequence_key, 0)
        sequence_asr_count = asr_pattern_counts.get(sequence_key, 0)
        if sequence_book_count > 1 or sequence_asr_count > 1:
            if not bracketed:
                return _not_found(target, "too_short_to_disambiguate")
        if not bracketed and not self_anchored:
            all_exact = all(item.match.similarity >= 0.999 for item in run)
            unique_sequence = sequence_book_count == 1 and sequence_asr_count == 1
            unique_distinctive = any(
                len(token) >= 5 and book_pattern_counts.get((token,), 0) == 1
                for token in target.tokens
            )
            if not (
                matched_count == total
                and all_exact
                and (unique_sequence or unique_distinctive)
            ):
                return _not_found(target, "too_short_to_disambiguate")
        reliable = True
    else:
        if matched_count == 1:
            only = run[0]
            token = target.tokens[only.rel_pos]
            sequence_key = target.tokens
            sequence_unique = (
                book_pattern_counts.get(sequence_key, 0) == 1
                and asr_pattern_counts.get(sequence_key, 0) == 1
            )
            reliable = (
                len(token) >= 7
                and only.match.similarity >= 0.8
                and (bracketed or self_anchored or sequence_unique)
            )
        elif total >= 8:
            reliable = (
                matched_count >= 3
                and (
                    coverage >= 0.2
                    or total_match_score >= 4.0
                    or (bracketed and has_distinctive)
                )
            ) or (
                matched_count == 2
                and has_distinctive
                and strong_count == 2
                and total_match_score >= 3.2
            )
        else:
            contextual = bracketed or self_anchored
            reliable = (
                matched_count >= 2
                and total_match_score >= 2.4
                and strong_count >= 1
                and (has_distinctive or contextual)
                and (coverage >= 0.5 or has_strong_distinctive or contextual)
            )

        if not reliable:
            return _not_found(target, "no_reliable_match")

        if duplicate_core:
            if len(core_tokens) <= 2:
                return _not_found(target, "too_short_to_disambiguate")
            if not _duplicate_core_is_disambiguated(
                target_index=target_index,
                run_start=run_start,
                run=run,
                core_tokens=core_tokens,
                occurrence_index=occurrence_index,
                unique_anchors=unique_anchors,
                bracketed=bracketed,
            ):
                return _not_found(target, "ambiguous_match")

    segments = _segments_from_run(run)
    if not segments or any(
        float(segment["start_sec"]) < 0.0
        or float(segment["end_sec"]) <= float(segment["start_sec"])
        for segment in segments
    ):
        return _not_found(target, "no_reliable_match")

    return {
        "target_id": target.target_id,
        "target_kind": target.target_kind,
        "status": "found",
        "segments": segments,
        "start_trimmed": start_trimmed,
        "end_trimmed": end_trimmed,
    }
