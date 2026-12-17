"""Deterministic token normalization for Russian-friendly text search."""

from __future__ import annotations

import unicodedata


NORMALIZATION_ID = "nfkc_casefold_strip_marks_yo_to_e_alnum_v1"


def normalize_tokens(text: str) -> list[str]:
    """Normalize Russian-friendly searchable tokens deterministically.

    Steps: Unicode NFKC -> casefold -> drop combining marks -> ё/Ё to е ->
    split on characters that are not Unicode alphanumeric.  No stemming or
    lemmatization is applied; digits are retained.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    chars: list[str] = []
    for ch in normalized:
        if unicodedata.category(ch) == "Mn":
            continue
        if ch == "ё":
            ch = "е"
        chars.append(ch if ch.isalnum() else " ")
    return "".join(chars).split()
