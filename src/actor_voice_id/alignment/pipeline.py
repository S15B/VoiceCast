"""Public alignment pipeline, file I/O, and summary reporting."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..artifacts import write_jsonl
from .evaluation import (
    _OccurrenceIndex,
    _build_bracket_context,
    _evaluate_target,
    _full_sequence_counts,
    _not_found,
    _pattern_counts,
)
from .inputs import (
    _asr_tokens_from_documents,
    _load_asr_documents,
    _load_jsonl,
    _select_targets,
)
from .models import AlignmentError
from .streams import _align_streams


def align_records(
    book_records: Sequence[dict[str, Any]],
    asr_documents: Sequence[dict[str, Any]] | dict[str, Any],
    section_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Align selected book targets against ordered ASR documents.

    ``asr_documents`` must be in book/audio order.  Word timestamps are used
    exactly as provided (file-relative seconds), including for partial runs.
    """
    if isinstance(asr_documents, dict):
        asr_documents = [asr_documents]
    targets, _ = _select_targets(book_records, section_ids)
    if not targets:
        return []

    asr_tokens = _asr_tokens_from_documents(asr_documents)
    if not asr_tokens:
        return [_not_found(target, "no_reliable_match") for target in targets]

    book_tokens: list[str] = []
    for target in targets:
        target.token_start = len(book_tokens)
        book_tokens.extend(target.tokens)
        target.token_end = len(book_tokens)

    matches_by_book, anchors = _align_streams(targets, book_tokens, asr_tokens)

    patterns_by_size: dict[int, set[tuple[str, ...]]] = defaultdict(set)
    for target in targets:
        for size in range(1, min(5, len(target.tokens)) + 1):
            for offset in range(len(target.tokens) - size + 1):
                patterns_by_size[size].add(target.tokens[offset : offset + size])
    book_pattern_counts: dict[tuple[str, ...], int] = defaultdict(int)
    for target in targets:
        for size, patterns in patterns_by_size.items():
            if size > len(target.tokens):
                continue
            for offset in range(len(target.tokens) - size + 1):
                key = target.tokens[offset : offset + size]
                if key in patterns:
                    book_pattern_counts[key] += 1
    asr_texts = [token.text for token in asr_tokens]
    long_patterns: list[tuple[str, ...]] = []
    for target in targets:
        if len(target.tokens) > 5:
            long_patterns.append(target.tokens)
            book_pattern_counts[target.tokens] += 1
    asr_pattern_counts = _pattern_counts(asr_texts, patterns_by_size)
    if long_patterns:
        asr_pattern_counts.update(_full_sequence_counts(asr_texts, long_patterns))

    occurrence_index = _OccurrenceIndex(targets, asr_tokens)
    unique_anchors = [anchor for anchor in anchors if anchor.occurrences == 1]
    bracket_contexts = _build_bracket_context(targets, matches_by_book, anchors)
    results: list[dict[str, Any]] = []
    for target_index, (target, (left_ok, right_ok)) in enumerate(
        zip(targets, bracket_contexts)
    ):
        self_anchored = any(
            anchor.book_start < target.token_end
            and anchor.book_end > target.token_start
            and anchor.size >= 3
            for anchor in anchors
        )
        results.append(
            _evaluate_target(
                target,
                matches_by_book,
                asr_tokens=asr_tokens,
                bracketed=left_ok and right_ok,
                self_anchored=self_anchored,
                book_pattern_counts=book_pattern_counts,
                asr_pattern_counts=asr_pattern_counts,
                target_index=target_index,
                occurrence_index=occurrence_index,
                unique_anchors=unique_anchors,
            )
        )
    return results


def align_files(
    book_path: str | Path,
    asr_paths: Iterable[str | Path] | str | Path,
    output_path: str | Path = "-",
    section_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    book_path_obj = Path(book_path)
    if isinstance(asr_paths, (str, Path)):
        asr_path_objs = [Path(asr_paths)]
    else:
        asr_path_objs = [Path(path) for path in asr_paths]

    output_path_str = str(output_path)
    if output_path_str != "-":
        resolved_output = Path(output_path_str).resolve()
        input_paths = [book_path_obj, *asr_path_objs]
        if any(resolved_output == path.resolve() for path in input_paths):
            raise AlignmentError("output path must differ from every input path")

    book_records = _load_jsonl(book_path_obj)
    asr_documents: list[dict[str, Any]] = []
    for asr_path in asr_path_objs:
        asr_documents.extend(_load_asr_documents(asr_path))
    records = align_records(book_records, asr_documents, section_ids=section_ids)
    write_jsonl(records, output_path_str)
    return records


def build_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_status: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    segment_count = 0
    for record in records:
        by_status[str(record.get("status"))] += 1
        by_kind[str(record.get("target_kind"))] += 1
        segment_count += len(record.get("segments", []))
        if record.get("status") == "not_found":
            reasons[str(record.get("reason"))] += 1
    return {
        "targets": len(records),
        "found": by_status.get("found", 0),
        "not_found": by_status.get("not_found", 0),
        "target_kinds": dict(sorted(by_kind.items())),
        "not_found_reasons": dict(sorted(reasons.items())),
        "segments": segment_count,
    }
