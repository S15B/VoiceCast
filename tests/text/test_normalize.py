from __future__ import annotations

import unittest

from actor_voice_id.text.normalize import NORMALIZATION_ID, normalize_tokens


class NormalizeTokensTests(unittest.TestCase):
    def test_normalization_id(self) -> None:
        self.assertEqual(
            NORMALIZATION_ID,
            "nfkc_casefold_strip_marks_yo_to_e_alnum_v1",
        )

    def test_nfkc_casefold_yo_marks_digits_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_tokens("  Ёлка,\tЙОД-42! Straße  \u0301"),
            ["елка", "йод", "42", "strasse"],
        )
        self.assertEqual(normalize_tokens("ＡＢ１２"), ["ab12"])
        self.assertEqual(
            normalize_tokens("Привет… «Мир» — 2026"),
            ["привет", "мир", "2026"],
        )
        self.assertEqual(normalize_tokens(""), [])

    def test_yo_and_marks_are_normalized_without_stemming(self) -> None:
        self.assertEqual(normalize_tokens("Ёжики ёжики"), ["ежики", "ежики"])
        self.assertEqual(normalize_tokens("\u0301"), [])
        self.assertEqual(normalize_tokens("сказка"), ["сказка"])


if __name__ == "__main__":
    unittest.main()
