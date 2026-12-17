"""Sequential book-to-ASR alignment for target passages."""

from .models import (
    ALIGNER_NAME,
    ALIGNER_VERSION,
    ALIGNMENT_ALGORITHM,
    AlignmentError,
)
from .pipeline import alignment_metadata_path, align_files, align_records, build_summary

__all__ = [
    "ALIGNER_NAME",
    "ALIGNER_VERSION",
    "ALIGNMENT_ALGORITHM",
    "AlignmentError",
    "align_files",
    "alignment_metadata_path",
    "align_records",
    "build_summary",
]
