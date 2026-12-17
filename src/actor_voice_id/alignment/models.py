"""Shared data structures, metadata, and tuning constants for alignment."""

from __future__ import annotations

from dataclasses import dataclass


ALIGNER_NAME = "align.py"
ALIGNER_VERSION = "1.0.0"
ALIGNMENT_ALGORITHM = "monotonic_anchor_chain_character_edit_v1"

_NGRAM_SIZES = (5, 4, 3, 2, 1)
_MAX_BOOK_OCCURRENCES = {5: 8, 4: 6, 3: 4, 2: 2, 1: 1}
_GAP_BOOK = -0.55
_GAP_ASR = -0.55
_GROUP_EXTRA_TOKEN_PENALTY = 0.70
_MAX_LOCAL_GAP_TOKENS = 220
_MAX_LOCAL_GAP_CELLS = 80_000
_EDGE_WINDOW_TOKENS = 160
_BOUNDED_EDGE_BOOK_TOKENS = 60
_BOUNDED_EDGE_ASR_TOKENS = 80
_BOUNDED_EDGE_SCORE = 2.0
_SLIDING_ASR_WINDOW_TOKENS = 160
_ANCHOR_CONTEXT_WINDOW = 80
_ANCHOR_ASR_WINDOW = 160
_MAX_INTERNAL_ASR_HOLE = 2
_MAX_INTERNAL_TIME_GAP_SECONDS = 5.0
_SEAM_BOUNDARY_TOLERANCE_SECONDS = 5.0
_NEG_INF = -1.0e12


class AlignmentError(ValueError):
    """Raised when alignment inputs are missing or structurally invalid."""


@dataclass(slots=True)
class _Target:
    target_id: str
    target_kind: str
    section_id: str
    tokens: tuple[str, ...]
    token_start: int = 0
    token_end: int = 0


@dataclass(frozen=True, slots=True)
class _AsrToken:
    text: str
    audio_file: str
    file_order: int
    word_index: int
    start_sec: float
    end_sec: float
    file_end_sec: float | None = None


@dataclass(frozen=True, slots=True)
class _Anchor:
    book_start: int
    book_end: int
    asr_start: int
    asr_end: int
    weight: float
    context_score: float
    occurrences: int

    @property
    def size(self) -> int:
        return self.book_end - self.book_start


@dataclass(frozen=True, slots=True)
class _RawMatch:
    book_start: int
    book_end: int
    asr_start: int
    asr_end: int
    similarity: float
    score: float


@dataclass(frozen=True, slots=True)
class _TimedSlice:
    audio_file: str
    file_order: int
    start_sec: float
    end_sec: float


@dataclass(frozen=True, slots=True)
class _BookMatch:
    asr_start: int
    asr_end: int
    similarity: float
    score: float
    source: str
    time_slices: tuple[_TimedSlice, ...]


@dataclass(frozen=True, slots=True)
class _MatchedToken:
    rel_pos: int
    book_index: int
    match: _BookMatch
