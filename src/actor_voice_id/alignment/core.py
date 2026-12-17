"""Compatibility facade for the alignment package.

The implementation is split by responsibility across the sibling modules.
This module re-exports the former public surface so existing callers that
import from actor_voice_id.alignment.core keep working.
"""

from __future__ import annotations

from .anchors import _build_anchors, _context_score
from .evaluation import (
    _best_match_for_token,
    _boundary_is_strong,
    _build_bracket_context,
    _evaluate_target,
    _not_found,
    _pattern_counts,
    _segments_from_run,
)
from .gap_alignment import _align_gap_bounded, _align_large_gap_internal
from .inputs import (
    _asr_tokens_from_documents,
    _load_asr_documents,
    _load_jsonl,
    _record_tokens,
    _select_targets,
)
from .models import (
    ALIGNER_NAME,
    ALIGNER_VERSION,
    ALIGNMENT_ALGORITHM,
    _ANCHOR_ASR_WINDOW,
    _ANCHOR_CONTEXT_WINDOW,
    _BOUNDED_EDGE_ASR_TOKENS,
    _BOUNDED_EDGE_BOOK_TOKENS,
    _BOUNDED_EDGE_SCORE,
    _EDGE_WINDOW_TOKENS,
    _GAP_ASR,
    _GAP_BOOK,
    _GROUP_EXTRA_TOKEN_PENALTY,
    _MAX_BOOK_OCCURRENCES,
    _MAX_INTERNAL_ASR_HOLE,
    _MAX_INTERNAL_TIME_GAP_SECONDS,
    _MAX_LOCAL_GAP_CELLS,
    _MAX_LOCAL_GAP_TOKENS,
    _NEG_INF,
    _NGRAM_SIZES,
    _SLIDING_ASR_WINDOW_TOKENS,
    AlignmentError,
    _Anchor,
    _AsrToken,
    _BookMatch,
    _MatchedToken,
    _RawMatch,
    _Target,
    _TimedSlice,
)
from .pipeline import align_files, align_records, build_summary
from .scoring import (
    _align_dp,
    _char_similarity,
    _group_score,
    _length_score,
    _lengths_plausible_for_group,
    _pair_score,
)
from .streams import (
    _add_raw_matches,
    _align_streams,
    _fallback_matches_without_anchors,
    _time_slices_for_asr_group,
)
