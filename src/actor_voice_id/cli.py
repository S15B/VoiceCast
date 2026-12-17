"""Command-line interface for the actor voice identification pipeline."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from .asr.engine import (
    DEFAULT_CPU_THREADS,
    DEFAULT_MODEL,
    MAX_CPU_THREADS,
    MODEL_REPO_IDS,
    ModelResolutionError,
)
from .asr.overlap import (
    DEFAULT_CONFLICT_TOLERANCE_SECONDS,
    DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
)
from .asr.transcribe import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_CACHE_DIR,
    run_transcription,
)
from .asr.windows import (
    DEFAULT_OVERLAP_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    MAX_WINDOW_SECONDS,
)
from .alignment import (
    ALIGNER_NAME,
    ALIGNER_VERSION,
    AlignmentError,
    align_files,
    build_summary as build_alignment_summary,
)
from .annotation.models import DEFAULT_CAST_CREDITS, DEFAULT_MANIFESTS_DIR, DEFAULT_WORKSPACE
from .audio.source import AudioDecodeError, DependencyError
from .text.fb2 import InputError
from .text.parse import (
    PARSER_NAME,
    PARSER_VERSION,
    parse_fb2_to_jsonl,
    summary_json,
)


_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def _natural_path_key(path: Path) -> list[tuple[int, int | str]]:
    return [
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in _NATURAL_SPLIT_RE.split(path.name)
        if part
    ]


def _split_section_values(values: Sequence[str]) -> list[str]:
    section_ids: list[str] = []
    for value in values:
        section_ids.extend(
            item
            for item in re.split(r"[\s,]+", value.strip())
            if item
        )
    return section_ids


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="actor-voice-id",
        description="Actor voice identification research pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    parse_parser = subparsers.add_parser(
        "parse-fb2",
        description=(
            "Parse a FictionBook FB2 file (direct XML or ZIP) into deterministic JSONL. "
            "No network access or third-party dependencies are used."
        ),
        epilog=(
            "SCHEMA: first line is a document record; remaining lines are section, "
            "paragraph, and direct_speech records. All records share schema, record_kind, "
            "section_id, paragraph_id, speech_id, display_text, tokens, and provenance "
            "(absolute source_path, source/fb2 SHA-256, archive_member, and namespace-agnostic "
            "element_xpath with one-based sibling indices). "
            "Section IDs are sec-0001... in document order; paragraph IDs are "
            "<section_id>-p0001...; speech IDs are <paragraph_id>-s001... so repeated "
            "section titles never collide. All direct <p> children of sections are emitted, "
            "including empty ones (tokens=[]). Section titles are stored on section records; "
            "metadata/annotation paragraphs outside bodies are ignored.\n\n"
            "SECTION KINDS: title-keyword heuristic for this corpus: normalized tokens "
            "starting with пролог -> prologue; starting with интерлюди -> interlude; other "
            "titled sections -> story; untitled -> untitled. Ordinal IDs preserve document "
            "order even when interlude titles repeat.\n\n"
            "OFFSETS: direct_speech.provenance.paragraph_display_text_start/end are Python "
            "Unicode codepoint offsets into the parent paragraph record's display_text "
            "(use display_text[start:end]). Inline markup uses the same offsets.\n\n"
            "NORMALIZATION: NFKC, casefold, drop combining marks, ё/Ё -> е, then split on "
            "non-alphanumeric characters. No stemming; digits and й are preserved.\n\n"
            "DIALOGUE HEURISTIC (ru_dash_dialogue_v1): a paragraph beginning (after optional "
            "whitespace) with -, –, or — plus whitespace is dialogue. Spaced dashes outside "
            "balanced quotes/parentheses split candidate segments. Lowercase narrator tags "
            "after comma or sentence-final punctuation, and short speech-verb cues, are "
            "excluded when supported by punctuation/case/length; conflicting cases are "
            "emitted with status=uncertain. Adjacent speech segments across an internal "
            "dash are merged. Non-dialogue guillemet quotes are extracted only when "
            "introduced by a colon after a strong Russian speech-verb cue. Speaker and "
            "actor labels are never inferred.\n\n"
            "LIMITATIONS: heuristic, not ground truth. A narrator tag beginning with a "
            "capitalized proper name and no speech cue may look like continued speech; "
            "unusual punctuation or no-dash dialogue can produce uncertain or missed "
            "spans. Consider only status=confident for automated downstream use and review "
            "status=uncertain plus suspicious boundaries manually."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parse_parser.add_argument(
        "input",
        help="Path to a .fb2 file or a ZIP archive containing an .fb2 member",
    )
    parse_parser.add_argument(
        "-o",
        "--output",
        default="-",
        help="Output JSONL path (default: - for stdout)",
    )
    parse_parser.add_argument(
        "--member",
        default=None,
        help="Exact FB2 member name inside a ZIP archive (required only if multiple .fb2 members exist)",
    )
    parse_parser.add_argument(
        "--summary",
        action="store_true",
        help="Write a compact counts-only JSON summary to stderr",
    )
    parse_parser.add_argument(
        "--version",
        action="version",
        version=f"{PARSER_NAME} {PARSER_VERSION}",
    )

    transcribe = subparsers.add_parser(
        "transcribe", help="Transcribe a selected interval and write a local JSON result."
    )
    transcribe.add_argument("source", type=Path, help="Path to source MP3/audio file.")
    transcribe.add_argument("--start", type=float, required=True, help="Interval start in seconds.")
    transcribe.add_argument("--end", type=float, required=True, help="Interval end in seconds.")
    transcribe.add_argument(
        "--model", dest="model_selector", choices=tuple(MODEL_REPO_IDS), default=DEFAULT_MODEL,
        help="faster-whisper model selector (default: base; small for later comparison).",
    )
    transcribe.add_argument(
        "--model-cache-dir", type=Path, default=DEFAULT_MODEL_CACHE_DIR,
        help="Local Hugging Face-style model cache root.",
    )
    transcribe.add_argument(
        "--model-dir", type=Path, default=None,
        help="Explicit local model snapshot directory (skips cache resolution).",
    )
    transcribe.add_argument("--model-revision", default="main", help="Model cache ref or commit.")
    transcribe.add_argument(
        "--allow-download", action="store_true",
        help="Allow Hugging Face download if model is absent from local cache (off by default).",
    )
    transcribe.add_argument(
        "--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
        help="Per-window ASR cache directory.",
    )
    transcribe.add_argument("--output", type=Path, default=None, help="Local JSON output path.")
    transcribe.add_argument(
        "--cpu-threads", type=int, default=DEFAULT_CPU_THREADS,
        help=f"CPU inference thread bound (1..{MAX_CPU_THREADS}, default {DEFAULT_CPU_THREADS}).",
    )
    transcribe.add_argument(
        "--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS,
        help=f"Bounded window length in seconds (max {MAX_WINDOW_SECONDS}, default {DEFAULT_WINDOW_SECONDS}).",
    )
    transcribe.add_argument(
        "--overlap-seconds", type=float, default=DEFAULT_OVERLAP_SECONDS,
        help=f"Window overlap in seconds (default {DEFAULT_OVERLAP_SECONDS}).",
    )
    transcribe.add_argument(
        "--match-tolerance", type=float, default=DEFAULT_WORD_MATCH_TOLERANCE_SECONDS,
        help="Max midpoint distance for duplicate word matching in overlaps.",
    )
    transcribe.add_argument(
        "--conflict-tolerance", type=float, default=DEFAULT_CONFLICT_TOLERANCE_SECONDS,
        help="Max midpoint distance for conflicting-word resolution in overlaps.",
    )
    transcribe.add_argument(
        "--force-refresh", action="store_true",
        help="Ignore existing per-window cache entries and recompute them.",
    )

    align = subparsers.add_parser(
        "align",
        description=(
            "Align parsed book passages against ordered faster-whisper ASR results "
            "and write JSONL target records."
        ),
        epilog=(
            "INPUT ORDER: positional or --asr files must be passed in book/audio order; "
            "consecutive MP3 parts may split a sentence or word. Times are copied as "
            "file-relative seconds from source.path and are never extrapolated beyond "
            "the supplied ASR words. --asr-dir collects *.json in natural filename order.\n\n"
            "TARGETS: paragraphs without interrupted direct speech use target_kind=paragraph "
            "and the paragraph_id. A paragraph with two or more direct_speech parser spans "
            "is replaced by one direct_speech target per span, keeping narrator asides out "
            "of those clips. Empty paragraphs are not passages and produce no target.\n\n"
            "OUTPUT: one JSONL record per selected target with target_id, target_kind, and "
            "status=found|not_found. Found records have ordered segments with audio_file, "
            "start_sec, end_sec plus start_trimmed/end_trimmed flags. Not-found records have "
            "segments=[] and a reason (too_short_to_disambiguate, ambiguous_match, or "
            "no_reliable_match).\n\n"
            "METADATA: when --output is a file, align writes <output>.metadata.json with "
            "book and ASR input hashes, model revisions, runtime/ASR settings, selected "
            "sections, output hash, and counts. Use --metadata-output to choose another path."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    align.add_argument(
        "text",
        nargs="?",
        type=Path,
        help="Path to parse-fb2 JSONL records.",
    )
    align.add_argument(
        "asr",
        nargs="*",
        type=Path,
        help="Ordered transcribe JSON result files (optional when --asr/--asr-dir is used).",
    )
    align.add_argument(
        "--text",
        "--book",
        dest="text_option",
        type=Path,
        default=None,
        help="Path to parse-fb2 JSONL records (alternative to the positional argument).",
    )
    align.add_argument(
        "--asr",
        "--asr-file",
        dest="asr_options",
        action="extend",
        nargs="+",
        type=Path,
        default=[],
        help="One or more ordered transcribe JSON result files; may be repeated.",
    )
    align.add_argument(
        "--asr-dir",
        dest="asr_dirs",
        action="append",
        type=Path,
        default=[],
        help="Directory of transcribe JSON files, collected in natural filename order.",
    )
    align.add_argument(
        "-o",
        "--output",
        default="-",
        help="Output JSONL path (default: - for stdout).",
    )
    align.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help=(
            "Reproducible alignment metadata sidecar path (default: "
            "<output>.metadata.json when --output is a file)."
        ),
    )
    align.add_argument(
        "--section",
        "--section-id",
        dest="section_options",
        action="append",
        default=[],
        help="Book section ID to include; may be repeated or comma-separated via --sections.",
    )
    align.add_argument(
        "--sections",
        dest="section_options",
        action="extend",
        nargs="+",
        default=[],
        help="Book section IDs to include (comma/space-separated); defaults to all sections.",
    )
    align.add_argument(
        "--summary",
        action="store_true",
        help="Write a compact counts-only JSON summary to stderr.",
    )
    align.add_argument(
        "--version",
        action="version",
        version=f"{ALIGNER_NAME} {ALIGNER_VERSION}",
    )

    app = subparsers.add_parser(
        "app",
        description=(
            "Start the local annotation application for importing existing alignments, "
            "browsing the queue, and retaining reviewed proposals."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    app.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Configurable local SQLite workspace (default: data/annotation).",
    )
    app.add_argument(
        "--manifests-dir",
        type=Path,
        default=DEFAULT_MANIFESTS_DIR,
        help="Root for generated review JSONL manifests (default: manifests).",
    )
    app.add_argument(
        "--cast-credits",
        type=Path,
        default=None,
        help=(
            "Cast credits CSV to import into the directory before serving "
            f"(default when present: {DEFAULT_CAST_CREDITS})."
        ),
    )
    app.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local interface to bind (default: 127.0.0.1).",
    )
    app.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to bind; use 0 to select a free port (default: 8765).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "parse-fb2":
        try:
            records = parse_fb2_to_jsonl(
                Path(args.input),
                args.output,
                args.member,
            )
        except (InputError, OSError) as exc:
            print(f"{PARSER_NAME}: error: {exc}", file=sys.stderr)
            return 1

        if args.summary:
            print(summary_json(records), file=sys.stderr)
        return 0

    if args.command == "align":
        if args.text_option is not None and args.text is not None:
            parser.error("text specified both positionally and with --text")
        text_path = args.text_option if args.text_option is not None else args.text
        if text_path is None:
            parser.error("the following arguments are required: text")

        asr_paths = [*args.asr, *args.asr_options]
        try:
            for asr_dir in args.asr_dirs:
                if not asr_dir.is_dir():
                    raise AlignmentError(f"ASR directory not found: {asr_dir}")
                asr_paths.extend(
                    sorted(asr_dir.glob("*.json"), key=_natural_path_key)
                )
            section_ids = _split_section_values(args.section_options)
            records = align_files(
                text_path,
                asr_paths,
                output_path=args.output,
                section_ids=section_ids or None,
                metadata_output_path=args.metadata_output,
            )
        except (AlignmentError, OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        if args.summary:
            print(
                json.dumps(
                    build_alignment_summary(records),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
        return 0

    if args.command == "app":
        from .annotation import AnnotationError, AnnotationLibrary, serve

        if not 0 <= args.port <= 65535:
            print("annotation app: error: port must be between 0 and 65535", file=sys.stderr)
            return 1
        try:
            library = AnnotationLibrary(args.workspace, args.manifests_dir)
            cast_path = args.cast_credits
            if cast_path is None and DEFAULT_CAST_CREDITS.is_file():
                cast_path = DEFAULT_CAST_CREDITS
            if cast_path is not None:
                library.import_cast_credits(cast_path)
            serve(library, host=args.host, port=args.port)
        except (AnnotationError, OSError) as exc:
            print(f"annotation app: error: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        summary = run_transcription(
            args.source,
            args.start,
            args.end,
            model_selector=args.model_selector,
            model_cache_dir=args.model_cache_dir,
            model_dir=args.model_dir,
            model_revision=args.model_revision,
            allow_download=args.allow_download,
            cache_dir=args.cache_dir,
            output_path=args.output,
            cpu_threads=args.cpu_threads,
            window_seconds=args.window_seconds,
            overlap_seconds=args.overlap_seconds,
            match_tolerance_seconds=args.match_tolerance,
            conflict_tolerance_seconds=args.conflict_tolerance,
            force_refresh=args.force_refresh,
        )
    except (DependencyError, ModelResolutionError, AudioDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
