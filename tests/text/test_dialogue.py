from __future__ import annotations

import unittest

from actor_voice_id.text.dialogue import DIALOGUE_HEURISTIC_ID, extract_direct_speech


class DialogueExtractionTests(unittest.TestCase):
    def test_heuristic_id(self) -> None:
        self.assertEqual(DIALOGUE_HEURISTIC_ID, "ru_dash_dialogue_v1")

    def test_confident_direct_speech_excludes_lowercase_narrator(self) -> None:
        spans, stats = extract_direct_speech("— Привет, — сказал он.")

        self.assertEqual(
            spans,
            [
                {
                    "start": 2,
                    "end": 9,
                    "display_text": "Привет,",
                    "tokens": ["привет"],
                    "status": "confident",
                    "basis": ["leading_dialogue_dash"],
                }
            ],
        )
        self.assertEqual(
            stats,
            {
                "narrator_interruptions_excluded": 1,
                "internal_dashes_merged": 0,
            },
        )

    def test_uncertain_direct_speech_preserves_conflict_basis(self) -> None:
        spans, stats = extract_direct_speech("  – Привет, — Алексей.")

        self.assertEqual(
            spans,
            [
                {
                    "start": 4,
                    "end": 11,
                    "display_text": "Привет,",
                    "tokens": ["привет"],
                    "status": "confident",
                    "basis": ["leading_dialogue_dash"],
                },
                {
                    "start": 14,
                    "end": 22,
                    "display_text": "Алексей.",
                    "tokens": ["алексей"],
                    "status": "uncertain",
                    "basis": ["comma_before_dash_uppercase_conflict"],
                },
            ],
        )
        self.assertEqual(stats["narrator_interruptions_excluded"], 0)

    def test_internal_dashes_are_merged(self) -> None:
        spans, stats = extract_direct_speech("— Привет — сказал он — как дела?")

        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["start"], 2)
        self.assertEqual(spans[0]["end"], 32)
        self.assertEqual(spans[0]["display_text"], "Привет — сказал он — как дела?")
        self.assertEqual(
            spans[0]["basis"],
            ["leading_dialogue_dash", "internal_dash_or_continuation"],
        )
        self.assertEqual(stats["internal_dashes_merged"], 2)

    def test_speech_resumes_after_narrator_interruption(self) -> None:
        spans, stats = extract_direct_speech(
            "— Привет, — сказал он. — Как дела?"
        )

        self.assertEqual(
            [span["display_text"] for span in spans],
            ["Привет,", "Как дела?"],
        )
        self.assertEqual(spans[1]["basis"], ["resume_after_narrator"])
        self.assertEqual(spans[1]["start"], 25)
        self.assertEqual(spans[1]["end"], 34)
        self.assertEqual(stats["narrator_interruptions_excluded"], 1)

    def test_dashes_inside_balanced_quotes_and_parentheses_do_not_split(self) -> None:
        for text in (
            "— «Привет — пока», — сказал он.",
            "— (Привет — пока), — сказал он.",
        ):
            with self.subTest(text=text):
                spans, stats = extract_direct_speech(text)
                self.assertEqual(len(spans), 1)
                self.assertEqual(
                    spans[0]["display_text"],
                    "«Привет — пока»," if "«" in text else "(Привет — пока),",
                )
                self.assertEqual(
                    spans[0]["basis"],
                    ["leading_dialogue_dash"],
                )
                self.assertEqual(stats["narrator_interruptions_excluded"], 1)

    def test_guillemets_require_colon_and_speech_cue(self) -> None:
        text = "Он тихо сказал: «  Привет, мир!  » И улыбнулся."
        spans, stats = extract_direct_speech(text)

        self.assertEqual(
            spans,
            [
                {
                    "start": 19,
                    "end": 31,
                    "display_text": "Привет, мир!",
                    "tokens": ["привет", "мир"],
                    "status": "confident",
                    "basis": ["quotation_marks", "colon_plus_speech_cue"],
                }
            ],
        )
        self.assertEqual(text[spans[0]["start"]:spans[0]["end"]], "Привет, мир!")
        self.assertEqual(
            stats,
            {
                "narrator_interruptions_excluded": 0,
                "internal_dashes_merged": 0,
            },
        )

        self.assertEqual(extract_direct_speech("Он улыбнулся: «Привет!»")[0], [])
        self.assertEqual(extract_direct_speech("Он сказал «Привет!»")[0], [])

    def test_short_uppercase_action_tag_is_uncertain(self) -> None:
        spans, _ = extract_direct_speech("— Привет! — Он улыбнулся.")

        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[1]["status"], "uncertain")
        self.assertEqual(spans[1]["basis"], ["uppercase_short_narrator_cue"])
        self.assertEqual(spans[1]["display_text"], "Он улыбнулся.")


if __name__ == "__main__":
    unittest.main()
