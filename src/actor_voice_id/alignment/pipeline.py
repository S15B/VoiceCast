"""Public alignment pipeline, file I/O, and summary reporting."""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..artifacts import sha256_file, write_json, write_jsonl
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
from .models import ALIGNER_NAME, ALIGNER_VERSION, ALIGNMENT_ALGORITHM, AlignmentError
from .streams import _align_streams


def align_records(
    book_records: Sequence[dict[str, Any]],
    asr_documents: Sequence[dict[str, Any]] | dict[str, Any],
    section_ids: Sequence[str] | None = None,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Align selected book targets against ordered ASR documents.

    ``asr_documents`` must be in book/audio order.  Word timestamps are used
    exactly as provided (file-relative seconds), including for partial runs.
    """
    if isinstance(asr_documents, dict):
        asr_documents = [asr_documents]

    def report(**payload: Any) -> None:
        if progress_callback is not None:
            progress_callback(dict(payload))

    targets, _ = _select_targets(book_records, section_ids)
    report(
        phase="targets_selected",
        targets_total=len(targets),
        completed_targets=0,
    )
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
    report(
        phase="streams_aligned",
        targets_total=len(targets),
        completed_targets=0,
    )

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
        completed_targets = target_index + 1
        if completed_targets % 100 == 0 or completed_targets == len(targets):
            report(
                phase="evaluating_targets",
                targets_total=len(targets),
                completed_targets=completed_targets,
            )
    return results


def alignment_metadata_path(output_path: str | Path) -> Path | None:
    """Return the default per-output metadata sidecar path."""
    if str(output_path) == "-":
        return None
    path = Path(output_path)
    return path.with_name(path.name + ".metadata.json")


def _selected_section_order(
    book_records: Sequence[dict[str, Any]],
    section_ids: Sequence[str] | str | None,
) -> tuple[list[str], list[str] | None]:
    discovered: list[str] = []
    for record in book_records:
        if not isinstance(record, dict):
            continue
        if record.get("record_kind") not in ("section", "paragraph", "direct_speech"):
            continue
        section_id = record.get("section_id")
        if isinstance(section_id, str) and section_id not in discovered:
            discovered.append(section_id)
    if section_ids is None:
        requested = None
    elif isinstance(section_ids, str):
        requested = [section_ids]
    else:
        requested = list(section_ids)
    if requested is None:
        return list(discovered), None
    requested_set = set(requested)
    return [section_id for section_id in discovered if section_id in requested_set], requested


def _book_provenance(book_path: Path, book_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    document = next(
        (
            record
            for record in book_records
            if isinstance(record, dict) and record.get("record_kind") == "document"
        ),
        None,
    )
    first_record = next(
        (record for record in book_records if isinstance(record, dict) and record),
        {},
    )
    parser = document.get("parser") if isinstance(document, dict) else None
    schema = document.get("schema") if isinstance(document, dict) else None
    provenance = document.get("provenance") if isinstance(document, dict) else None
    if parser is None:
        parser = first_record.get("parser")
    if schema is None:
        schema = first_record.get("schema")
    if provenance is None:
        provenance = first_record.get("provenance")
    resolved = book_path.resolve()
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
        "schema": schema,
        "parser": parser,
        "source_provenance": provenance if isinstance(provenance, dict) else None,
    }


def _asr_document_provenance(document: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "schema_version",
        "created_at_utc",
        "status",
        "source",
        "selection",
        "model",
        "runtime",
        "asr_settings",
        "packages",
        "reconciliation",
    )
    result = {key: document[key] for key in keys if key in document}
    windowing = document.get("windowing")
    if isinstance(windowing, dict):
        window_result = {
            key: value for key, value in windowing.items() if key != "windows"
        }
        windows = windowing.get("windows")
        if isinstance(windows, list):
            window_result["windows_recorded"] = len(windows)
        result["windowing"] = window_result
    result_payload = document.get("result")
    if isinstance(result_payload, dict):
        words = result_payload.get("words")
        result["result_summary"] = {
            "language": result_payload.get("language"),
            "word_count": len(words) if isinstance(words, list) else None,
        }
    else:
        words = document.get("words")
        if isinstance(words, list):
            result["result_summary"] = {"word_count": len(words)}
    return result


def _asr_input_provenance(path: Path, documents: Sequence[dict[str, Any]]) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
        "document_count": len(documents),
        "documents": [_asr_document_provenance(document) for document in documents],
    }


def _build_alignment_metadata(
    *,
    book_path: Path,
    book_records: Sequence[dict[str, Any]],
    asr_inputs: Sequence[dict[str, Any]],
    selected_sections: Sequence[str],
    requested_sections: Sequence[str] | None,
    summary: dict[str, Any],
    output_path: str,
) -> dict[str, Any]:
    output_metadata: dict[str, Any] = {"path": output_path}
    if output_path != "-":
        resolved_output = Path(output_path).resolve()
        output_metadata.update(
            {
                "path": str(resolved_output),
                "sha256": sha256_file(resolved_output),
                "size_bytes": resolved_output.stat().st_size,
            }
        )
    return {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "alignment": {
            "aligner": ALIGNER_NAME,
            "version": ALIGNER_VERSION,
            "algorithm": ALIGNMENT_ALGORITHM,
        },
        "book": _book_provenance(book_path, book_records),
        "requested_sections": list(requested_sections) if requested_sections is not None else None,
        "selected_sections": list(selected_sections),
        "asr_inputs": list(asr_inputs),
        "summary": summary,
        "output": output_metadata,
    }


def align_files(
    book_path: str | Path,
    asr_paths: Iterable[str | Path] | str | Path,
    output_path: str | Path = "-",
    section_ids: Sequence[str] | None = None,
    metadata_output_path: str | Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    def report(**payload: Any) -> None:
        if progress_callback is not None:
            progress_callback(dict(payload))

    book_path_obj = Path(book_path)
    if isinstance(asr_paths, (str, Path)):
        asr_path_objs = [Path(asr_paths)]
    else:
        asr_path_objs = [Path(path) for path in asr_paths]

    output_path_str = str(output_path)
    output_resolved: Path | None = None
    if output_path_str != "-":
        output_resolved = Path(output_path_str).resolve()
        input_paths = [book_path_obj, *asr_path_objs]
        if any(output_resolved == path.resolve() for path in input_paths):
            raise AlignmentError("output path must differ from every input path")

    metadata_path = (
        Path(metadata_output_path)
        if metadata_output_path is not None
        else alignment_metadata_path(output_path_str)
    )
    if metadata_path is not None:
        resolved_metadata = metadata_path.resolve()
        forbidden_paths = [book_path_obj.resolve(), *(path.resolve() for path in asr_path_objs)]
        if output_resolved is not None:
            forbidden_paths.append(output_resolved)
        if any(resolved_metadata == path for path in forbidden_paths):
            raise AlignmentError(
                "metadata output path must differ from every input and alignment output path"
            )

    report(phase="loading_book")
    book_records = _load_jsonl(book_path_obj)
    asr_documents: list[dict[str, Any]] = []
    asr_inputs: list[dict[str, Any]] = []
    for asr_index, asr_path in enumerate(asr_path_objs, start=1):
        report(
            phase="loading_asr",
            asr_index=asr_index,
            asr_total=len(asr_path_objs),
            path=str(asr_path),
        )
        documents = _load_asr_documents(asr_path)
        asr_documents.extend(documents)
        asr_inputs.append(_asr_input_provenance(asr_path, documents))
    records = align_records(
        book_records,
        asr_documents,
        section_ids=section_ids,
        progress_callback=progress_callback,
    )
    report(phase="writing")
    write_jsonl(records, output_path_str)
    if metadata_path is not None:
        selected_sections, requested_sections = _selected_section_order(book_records, section_ids)
        metadata = _build_alignment_metadata(
            book_path=book_path_obj,
            book_records=book_records,
            asr_inputs=asr_inputs,
            selected_sections=selected_sections,
            requested_sections=requested_sections,
            summary=build_summary(records),
            output_path=output_path_str,
        )
        write_json(metadata, str(metadata_path))
    report(phase="completed", targets_total=len(records))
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
