from __future__ import annotations

import math
import unittest

from actor_voice_id.asr.overlap import (
    RawWord,
    merge_window_words,
    normalize_token,
    normalize_window_words,
    reconcile_overlap,
)
from actor_voice_id.asr.windows import WindowSpec, plan_windows
from actor_voice_id.text.normalize import normalize_tokens


class OverlapTests(unittest.TestCase):
    def test_normalize_words_to_source_seconds_and_monotonic(self) -> None:
        window = WindowSpec(0, 600.0, 610.0, 9_600_000, 9_760_000, 160_000)
        raw = [
            RawWord(" один", 0.5, 1.0, 0.9),
            RawWord(" два", 0.8, 1.2, 0.8),
            RawWord(" три", 1.1, 1.5, 0.7),
            RawWord(" вне", 12.0, 12.5, 0.9),
            RawWord(" плохо", math.nan, 1.0, 0.5),
        ]
        words, stats = normalize_window_words(raw, window, 600.0, 750.0)
        self.assertEqual(len(words), 3)
        self.assertEqual(words[0]["start"], 600.5)
        self.assertEqual(words[0]["end"], 601.0)
        self.assertEqual(words[1]["start"], 601.0)
        self.assertGreaterEqual(words[2]["start"], words[1]["end"])
        self.assertEqual(stats["outside_window_words_skipped"], 1)
        self.assertEqual(stats["invalid_words_skipped"], 1)
        for left, right in zip(words, words[1:]):
            self.assertLessEqual(left["end"], right["start"])
        for word in words:
            self.assertLessEqual(600.0, word["start"])
            self.assertLessEqual(word["end"], 610.0)

    def test_asr_token_normalization_remains_distinct_from_text_normalization(self) -> None:
        self.assertEqual(normalize_token("Ёлка-Тест_1!"), "ёлкатест_1")
        self.assertEqual(normalize_tokens("Ёлка-Тест_1!"), ["елка", "тест", "1"])

    def test_overlap_dedup_preserves_real_repetitions(self) -> None:
        def w(word: str, start: float, end: float, wi: int, ws: float, we: float, p: float = 0.8):
            return {
                "word": word,
                "start": start,
                "end": end,
                "probability": p,
                "_window_index": wi,
                "_window_start": ws,
                "_window_end": we,
            }

        existing = [
            w(" да", 50.10, 50.30, 0, 0.0, 60.0),
            w(" да", 50.45, 50.65, 0, 0.0, 60.0),
        ]
        incoming = [
            w(" да", 50.12, 50.32, 1, 50.0, 80.0),
            w(" да", 50.47, 50.67, 1, 50.0, 80.0),
        ]
        merged, stats = reconcile_overlap(existing, incoming)
        self.assertEqual([x["word"] for x in merged], [" да", " да"])
        self.assertEqual(stats["duplicates_matched"], 2)

        one_sided = reconcile_overlap(existing, incoming[:1])[0]
        self.assertEqual(len(one_sided), 2)
        one_sided_other = reconcile_overlap(existing[:1], incoming)[0]
        self.assertEqual(len(one_sided_other), 2)
        asym_left = [
            w(" альфа", 50.10, 50.30, 0, 0.0, 60.0),
            w(" бета", 50.45, 50.65, 0, 0.0, 60.0),
            w(" гамма", 50.80, 51.00, 0, 0.0, 60.0),
        ]
        asym_right = [w(" бета", 50.47, 50.67, 1, 50.0, 80.0)]
        asym_merged, asym_stats = reconcile_overlap(asym_left, asym_right)
        self.assertEqual(len(asym_merged), 3)
        self.assertEqual(asym_stats["duplicates_matched"], 1)
        self.assertEqual(
            len(asym_left) + len(asym_right) - asym_stats["duplicates_matched"],
            len(asym_merged),
        )

    def test_overlap_resolves_conflicts_and_prefers_interior_context(self) -> None:
        def w(word: str, start: float, end: float, wi: int, ws: float, we: float, p: float = 0.8):
            return {
                "word": word,
                "start": start,
                "end": end,
                "probability": p,
                "_window_index": wi,
                "_window_start": ws,
                "_window_end": we,
            }

        existing = [w(" старое", 59.80, 60.00, 0, 0.0, 60.0)]
        incoming = [w(" новое", 59.82, 60.10, 1, 50.0, 80.0)]
        merged, stats = reconcile_overlap(existing, incoming)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["word"], " новое")
        self.assertEqual(stats["conflicts_resolved"], 1)

        dup_existing = [w(" слово", 50.10, 50.40, 0, 0.0, 60.0, 0.6)]
        dup_incoming = [w(" слово", 50.12, 50.42, 1, 50.0, 80.0, 0.95)]
        merged_dup, _ = reconcile_overlap(dup_existing, dup_incoming)
        self.assertEqual(merged_dup[0]["_window_index"], 0)

    def test_merge_across_windows_is_monotonic_and_bounded(self) -> None:
        windows = plan_windows(0.0, 60.0, 30.0, 5.0)
        entries = []
        for window in windows:
            raw = []
            for abs_start in (27.0, 27.4):
                if window.start_seconds <= abs_start < window.end_seconds:
                    rel = abs_start - window.start_seconds
                    raw.append(RawWord(" да", rel, rel + 0.2, 0.8))
            words, _ = normalize_window_words(raw, window, 0.0, 60.0)
            entries.append({"window": window, "words": words})
        merged, stats = merge_window_words(entries, 0.0, 60.0)
        self.assertEqual(len([w for w in merged if w["word"].strip() == "да"]), 2)
        self.assertEqual(stats["duplicates_matched"], 2)
        self.assertEqual(
            stats["raw_window_word_count"]
            - stats["duplicates_matched"]
            - stats["conflicts_resolved"],
            stats["reconciled_word_count"],
        )
        for left, right in zip(merged, merged[1:]):
            self.assertLessEqual(left["end"], right["start"])
        for word in merged:
            self.assertLessEqual(0.0, word["start"])
            self.assertLessEqual(word["end"], 60.0)

    def test_merge_keeps_chronology_when_an_interleaving_survives_a_third_window(self) -> None:
        windows = plan_windows(0.0, 34.0, 30.0, 28.0)
        words = [
            [{"word": " раньше", "start": 2.8, "end": 5.0, "probability": 0.9}],
            [{"word": " позже", "start": 3.0, "end": 3.1, "probability": 0.9}],
            [],
        ]
        entries = [
            {"window": window, "words": window_words}
            for window, window_words in zip(windows, words, strict=True)
        ]
        merged, _ = merge_window_words(entries, 0.0, 34.0)
        self.assertEqual([word["word"] for word in merged], [" раньше", " позже"])
        self.assertEqual(merged[0]["start"], 2.8)

    def test_merge_keeps_unmatched_overlap_words_chronological(self) -> None:
        windows = plan_windows(0.0, 55.0)
        self.assertEqual(len(windows), 2)
        raw_by_window = {
            0: [RawWord(" первое", 26.0, 26.05, 0.9)],
            1: [RawWord(" второе", 2.0, 2.05, 0.8)],
        }
        entries = []
        for window in windows:
            words, _ = normalize_window_words(
                raw_by_window[window.index],
                window,
                window.start_seconds,
                window.end_seconds,
            )
            entries.append({"window": window, "words": words})

        merged, stats = merge_window_words(entries, 0.0, 55.0)

        self.assertEqual([word["word"] for word in merged], [" первое", " второе"])
        self.assertEqual([word["start"] for word in merged], [26.0, 27.0])
        self.assertEqual([word["end"] for word in merged], [26.05, 27.05])
        self.assertEqual(stats["duplicates_matched"], 0)
        self.assertEqual(stats["conflicts_resolved"], 0)

if __name__ == "__main__":
    unittest.main()
