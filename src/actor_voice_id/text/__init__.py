"""Text parsing and direct-speech heuristics."""

from .dialogue import DIALOGUE_HEURISTIC_ID, extract_direct_speech
from .fb2 import InputError, load_fb2
from .normalize import NORMALIZATION_ID, normalize_tokens
from .parse import (
    PARSER_NAME,
    PARSER_VERSION,
    SCHEMA,
    build_records,
    build_summary,
    parse_fb2,
    parse_fb2_to_jsonl,
    summary_json,
)

__all__ = [
    "DIALOGUE_HEURISTIC_ID",
    "InputError",
    "NORMALIZATION_ID",
    "PARSER_NAME",
    "PARSER_VERSION",
    "SCHEMA",
    "build_records",
    "build_summary",
    "extract_direct_speech",
    "load_fb2",
    "normalize_tokens",
    "parse_fb2",
    "parse_fb2_to_jsonl",
    "summary_json",
]
