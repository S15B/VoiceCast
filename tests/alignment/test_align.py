from __future__ import annotations

import unittest

from actor_voice_id.alignment import AlignmentError, align_records, build_summary


def _book(
    paragraphs: list[tuple[str, str, list[str], list[dict[str, object]]]],
    *,
    section_id: str = "sec-0001",
    section_title: str = "Рассказ",
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = [
        {
            "record_kind": "section",
            "section_id": section_id,
            "section_ordinal": int(section_id.split("-")[1]),
            "display_text": section_title,
            "tokens": [section_title.lower()],
        }
    ]
    for paragraph_id, display_text, tokens, speech in paragraphs:
        records.append(
            {
                "record_kind": "paragraph",
                "section_id": section_id,
                "paragraph_id": paragraph_id,
                "display_text": display_text,
                "tokens": tokens,
                "direct_speech_ids": [item["speech_id"] for item in speech],
            }
        )
        records.extend(speech)
    return records


def _speech(
    paragraph_id: str,
    ordinal: int,
    display_text: str,
    tokens: list[str],
) -> dict[str, object]:
    return {
        "record_kind": "direct_speech",
        "section_id": paragraph_id.split("-p")[0],
        "paragraph_id": paragraph_id,
        "speech_id": f"{paragraph_id}-s{ordinal:03d}",
        "speech_ordinal": ordinal,
        "display_text": display_text,
        "tokens": tokens,
        "status": "confident",
    }


def _asr(
    words: list[tuple[str, float, float]],
    *,
    audio_file: str = "part-1.mp3",
    duration: float | None = None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "source": {"path": audio_file},
        "result": {
            "words": [
                {"word": word, "start": start, "end": end}
                for word, start, end in words
            ]
        },
    }
    if duration is not None:
        document["source"]["probe"] = {
            "origin_seconds": 0.0,
            "usable_duration_seconds": duration,
        }
    return document


class AlignRecordsTests(unittest.TestCase):
    def test_zero_duration_asr_word_never_becomes_a_found_segment(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Здравствуйте.",
                    ["здравствуйте"],
                    [],
                )
            ]
        )
        asr = _asr([("Здравствуйте.", 2.0, 2.0)])

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["status"], "not_found")
        self.assertEqual(result[0]["segments"], [])
        self.assertEqual(result[0]["reason"], "no_reliable_match")

    def test_zero_duration_slice_is_dropped_while_valid_slice_is_kept(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Привет, мир.",
                    ["привет", "мир"],
                    [],
                )
            ]
        )
        asr = _asr([("Привет", 1.0, 1.5), ("мир", 1.5, 1.5)])

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["status"], "found")
        self.assertEqual(
            result[0]["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 1.0, "end_sec": 1.5}],
        )

    def test_progress_callback_reports_selection_streams_and_evaluation(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Ежик в тумане.",
                    ["ежик", "в", "тумане"],
                    [],
                )
            ]
        )
        asr = _asr([("ежик", 1.0, 1.3), ("в", 1.35, 1.5), ("тумане", 1.6, 2.0)])
        events: list[dict[str, object]] = []

        result = align_records(
            records,
            [asr],
            section_ids=["sec-0001"],
            progress_callback=events.append,
        )

        self.assertEqual(result[0]["status"], "found")
        phases = [event.get("phase") for event in events]
        self.assertIn("targets_selected", phases)
        self.assertIn("streams_aligned", phases)
        self.assertIn("evaluating_targets", phases)
        evaluated = [event for event in events if event.get("phase") == "evaluating_targets"]
        self.assertEqual(evaluated[-1]["completed_targets"], 1)

    def test_exact_match_normalizes_text_and_emits_required_schema(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Ёжик в тумане.",
                    ["Ёжик", "в", "тумане"],
                    [],
                )
            ]
        )
        asr = _asr(
            [
                ("ежик,", 1.0, 1.4),
                ("в", 1.45, 1.55),
                ("тумане.", 1.6, 2.2),
            ],
            audio_file="/audio/story/part-1.mp3",
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(
            result,
            [
                {
                    "target_id": "sec-0001-p0001",
                    "target_kind": "paragraph",
                    "status": "found",
                    "segments": [
                        {
                            "audio_file": "/audio/story/part-1.mp3",
                            "start_sec": 1.0,
                            "end_sec": 2.2,
                        }
                    ],
                    "start_trimmed": False,
                    "end_trimmed": False,
                }
            ],
        )

    def test_character_similarity_handles_misspellings_and_merged_words(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Бельзедор положил в шкатулке подарок.",
                    ["бельзедор", "положил", "в", "шкатулке", "подарок"],
                    [],
                )
            ]
        )
        asr = _asr(
            [
                ("Белезидор", 0.5, 1.2),
                ("положил", 1.3, 1.9),
                ("вшкатулке", 2.0, 2.8),
                ("подарок", 2.9, 3.5),
            ]
        )

        record = align_records(records, [asr], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 0.5, "end_sec": 3.5}],
        )
        self.assertFalse(record["start_trimmed"])
        self.assertFalse(record["end_trimmed"])

    def test_split_asr_word_matches_one_book_token(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Он вошел вшкатулке.",
                    ["он", "вошел", "вшкатулке"],
                    [],
                )
            ]
        )
        asr = _asr(
            [
                ("Он", 0.0, 0.4),
                ("вошел", 0.5, 1.0),
                ("в", 1.1, 1.3),
                ("шкатулке", 1.3, 2.0),
            ]
        )

        record = align_records(records, [asr], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(record["segments"][0]["start_sec"], 0.0)
        self.assertEqual(record["segments"][0]["end_sec"], 2.0)

    def test_split_word_match_does_not_bridge_long_internal_gap(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Шкатулку.",
                    ["шкатулку"],
                    [],
                )
            ]
        )
        asr = _asr([("шка", 0.9, 1.4), ("тулку", 61.0, 61.5)])

        record = align_records(records, [asr], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "not_found")
        self.assertEqual(record["segments"], [])

    def test_interrupted_direct_speech_uses_speech_ids_and_excludes_narration(self) -> None:
        paragraph_id = "sec-0001-p0001"
        first = _speech(paragraph_id, 1, "Привет,", ["привет"])
        second = _speech(paragraph_id, 2, "Как дела?", ["как", "дела"])
        records = _book(
            [
                (
                    paragraph_id,
                    "- Привет, - сказал он. - Как дела?",
                    ["привет", "сказал", "он", "как", "дела"],
                    [first, second],
                )
            ]
        )
        asr = _asr(
            [
                ("Привет", 0.0, 0.5),
                ("сказал", 0.6, 1.0),
                ("он", 1.0, 1.2),
                ("Как", 1.5, 2.0),
                ("дела", 2.0, 2.4),
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(
            [item["target_id"] for item in result],
            [f"{paragraph_id}-s001", f"{paragraph_id}-s002"],
        )
        self.assertEqual([item["target_kind"] for item in result], ["direct_speech"] * 2)
        self.assertEqual(
            result[0]["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 0.0, "end_sec": 0.5}],
        )
        self.assertEqual(
            result[1]["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 1.5, "end_sec": 2.4}],
        )

    def test_single_speech_span_keeps_paragraph_target(self) -> None:
        paragraph_id = "sec-0001-p0001"
        speech = _speech(paragraph_id, 1, "Привет!", ["привет"])
        records = _book(
            [
                (
                    paragraph_id,
                    "Он сказал: «Привет!»",
                    ["он", "сказал", "привет"],
                    [speech],
                )
            ]
        )
        asr = _asr(
            [("Он", 0.0, 0.4), ("сказал", 0.5, 1.0), ("привет", 1.1, 1.6)]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["target_id"], paragraph_id)
        self.assertEqual(result[0]["target_kind"], "paragraph")

    def test_single_speech_span_with_following_narration_uses_speech_target(self) -> None:
        paragraph_id = "sec-0001-p0001"
        speech = _speech(
            paragraph_id,
            1,
            "Открывайте северные ворота!",
            ["открывайте", "северные", "ворота"],
        )
        speech["provenance"] = {
            "paragraph_display_text_start": 2,
            "paragraph_display_text_end": 29,
            "offset_unit": "unicode_codepoints",
        }
        records = _book(
            [
                (
                    paragraph_id,
                    "— Открывайте северные ворота! — торопливо сказал он.",
                    ["открывайте", "северные", "ворота", "торопливо", "сказал", "он"],
                    [speech],
                )
            ]
        )
        asr = _asr(
            [
                ("Открывайте", 0.0, 0.5),
                ("северные", 0.5, 0.9),
                ("ворота", 0.9, 1.4),
                ("торопливо", 1.5, 2.0),
                ("сказал", 2.0, 2.5),
                ("он", 2.5, 2.9),
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["target_id"], f"{paragraph_id}-s001")
        self.assertEqual(result[0]["target_kind"], "direct_speech")
        self.assertEqual(result[0]["status"], "found")
        self.assertEqual(
            result[0]["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 0.0, "end_sec": 1.4}],
        )
        self.assertFalse(result[0]["start_trimmed"])
        self.assertFalse(result[0]["end_trimmed"])

    def test_omissions_and_rewrites_keep_gaps_and_recover_later(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Он улыбнулся и сказал.",
                    ["он", "улыбнулся", "и", "сказал"],
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Совсем другой текст для замены.",
                    ["совсем", "другой", "текст", "для", "замены"],
                    [],
                ),
                (
                    "sec-0001-p0003",
                    "Финальная реплика восстановлена.",
                    ["финальная", "реплика", "восстановлена"],
                    [],
                ),
            ]
        )
        asr = _asr(
            [
                ("Он", 0.0, 0.4),
                ("сказал", 0.5, 1.0),
                ("Совсем", 1.1, 1.5),
                ("новая", 1.6, 2.0),
                ("фраза", 2.0, 2.4),
                ("тут", 2.4, 2.7),
                ("Финальная", 3.0, 3.5),
                ("реплика", 3.5, 4.0),
                ("восстановлена", 4.0, 4.5),
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["status"], "found")
        self.assertEqual(result[0]["segments"][0]["start_sec"], 0.0)
        self.assertEqual(result[0]["segments"][0]["end_sec"], 1.0)
        self.assertFalse(result[0]["start_trimmed"])
        self.assertFalse(result[0]["end_trimmed"])

        self.assertEqual(result[1]["status"], "not_found")
        self.assertEqual(result[1]["segments"], [])
        self.assertEqual(result[1]["reason"], "no_reliable_match")

        self.assertEqual(result[2]["status"], "found")
        self.assertEqual(result[2]["segments"][0]["start_sec"], 3.0)
        self.assertEqual(result[2]["segments"][0]["end_sec"], 4.5)

    def test_music_and_laughter_between_lines_stay_outside_clips(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Первая строка здесь.",
                    ["первая", "строка", "здесь"],
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Вторая строка там.",
                    ["вторая", "строка", "там"],
                    [],
                ),
            ]
        )
        asr = _asr(
            [
                ("Первая", 0.0, 0.5),
                ("строка", 0.5, 1.0),
                ("здесь", 1.0, 1.5),
                ("ха", 1.6, 1.8),
                ("ха", 1.8, 2.0),
                ("музыка", 2.1, 2.8),
                ("Вторая", 3.5, 4.0),
                ("строка", 4.0, 4.5),
                ("там", 4.5, 5.0),
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["segments"][0]["end_sec"], 1.5)
        self.assertEqual(result[1]["segments"][0]["start_sec"], 3.5)

    def test_uncertain_edges_are_trimmed_and_flagged(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Лишнее настоящее слово здесь конец.",
                    ["лишнее", "настоящее", "слово", "здесь", "конец"],
                    [],
                )
            ]
        )
        asr = _asr(
            [
                ("шум", 0.0, 0.4),
                ("настоящее", 0.5, 1.0),
                ("слово", 1.0, 1.4),
                ("здесь", 1.4, 1.8),
                ("другое", 2.5, 3.0),
            ]
        )

        record = align_records(records, [asr], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 0.5, "end_sec": 1.8}],
        )
        self.assertTrue(record["start_trimmed"])
        self.assertTrue(record["end_trimmed"])

    def test_recovers_after_large_divergent_stretch(self) -> None:
        paragraphs: list[tuple[str, str, list[str], list[dict[str, object]]]] = [
            (
                "sec-0001-p0001",
                "Начальная уникальная фраза книги.",
                ["начальная", "уникальная", "фраза", "книги"],
                [],
            )
        ]
        for index in range(1, 251):
            paragraphs.append(
                (
                    f"sec-0001-p{index + 1:04d}",
                    f"Пропущенный отрывок номер {index}.",
                    [f"пропущенный{index}", "отрывок", "номер", str(index)],
                    [],
                )
            )
        paragraphs.append(
            (
                "sec-0001-p0252",
                "Финальная уникальная фраза книги.",
                ["финальная", "уникальная", "фраза", "книги"],
                [],
            )
        )
        records = _book(paragraphs)
        asr_words = (
            ["Начальная", "уникальная", "фраза", "книги"]
            + [f"шум{index}" for index in range(250)]
            + ["Финальная", "уникальная", "фраза", "книги"]
        )
        asr = _asr(
            [
                (word, round(index * 0.2, 4), round((index + 1) * 0.2, 4))
                for index, word in enumerate(asr_words)
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        found_ids = [item["target_id"] for item in result if item["status"] == "found"]
        self.assertEqual(found_ids, ["sec-0001-p0001", "sec-0001-p0252"])
        last = result[-1]
        self.assertEqual(
            last["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 50.8, "end_sec": 51.6}],
        )

    def test_duplicate_passages_are_reported_as_ambiguous(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Как дела друг?",
                    ["как", "дела", "друг"],
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Как дела друг?",
                    ["как", "дела", "друг"],
                    [],
                ),
            ]
        )
        asr = _asr(
            [("Как", 0.0, 0.4), ("дела", 0.5, 0.9), ("друг", 1.0, 1.4)]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual([item["status"] for item in result], ["not_found", "not_found"])
        self.assertEqual([item["reason"] for item in result], ["ambiguous_match"] * 2)

    def test_duplicate_long_passages_are_reported_as_ambiguous(self) -> None:
        tokens = ["золотая", "лиса", "быстро", "бежит", "через", "темный", "лес"]
        text = " ".join(tokens) + "."
        records = _book(
            [
                ("sec-0001-p0001", text, tokens, []),
                ("sec-0001-p0002", text, tokens, []),
            ]
        )
        asr = _asr(
            [
                (word, index * 0.5, (index + 1) * 0.5)
                for index, word in enumerate(tokens)
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual([item["status"] for item in result], ["not_found", "not_found"])
        self.assertEqual([item["reason"] for item in result], ["ambiguous_match"] * 2)

    def test_repeated_partial_match_is_ambiguous_without_context(self) -> None:
        shared = [
            "сегодня",
            "утром",
            "собрались",
            "рыцари",
            "открывать",
            "северные",
            "ворота",
        ]
        first = ["первый", "отряд", *shared, "у", "древней", "реки"]
        second = ["второй", "отряд", *shared, "в", "высоких", "горах"]
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Первый отряд сегодня утром собрались рыцари открывать северные ворота у древней реки.",
                    first,
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Второй отряд сегодня утром собрались рыцари открывать северные ворота в высоких горах.",
                    second,
                    [],
                ),
            ]
        )
        asr = _asr(
            [
                (word, index * 0.5, (index + 1) * 0.5)
                for index, word in enumerate(shared)
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual([item["status"] for item in result], ["not_found", "not_found"])
        self.assertEqual([item["reason"] for item in result], ["ambiguous_match"] * 2)

    def test_repeated_partial_match_is_disambiguated_by_surrounding_context(self) -> None:
        shared = [
            "сегодня",
            "утром",
            "собрались",
            "рыцари",
            "открывать",
            "северные",
            "ворота",
        ]
        first_suffix = ["у", "древней", "реки"]
        first = ["первый", "отряд", *shared, *first_suffix]
        second = ["второй", "отряд", *shared, "в", "высоких", "горах"]
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Первый отряд сегодня утром собрались рыцари открывать северные ворота у древней реки.",
                    first,
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Второй отряд сегодня утром собрались рыцари открывать северные ворота в высоких горах.",
                    second,
                    [],
                ),
            ]
        )
        asr = _asr(
            [
                (word, index * 0.5, (index + 1) * 0.5)
                for index, word in enumerate([*shared, *first_suffix])
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["status"], "found")
        self.assertEqual(
            result[0]["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 0.0, "end_sec": 5.0}],
        )
        self.assertTrue(result[0]["start_trimmed"])
        self.assertFalse(result[0]["end_trimmed"])
        self.assertEqual(result[1]["status"], "not_found")
        self.assertEqual(result[1]["reason"], "ambiguous_match")

    def test_fallback_preserves_monotonic_order_across_targets(self) -> None:
        records = _book(
            [
                ("sec-0001-p0001", "кот спит", ["кот", "спит"], []),
                ("sec-0001-p0002", "пёс ест", ["пёс", "ест"], []),
            ]
        )
        asr = _asr(
            [
                ("пёс", 0.0, 0.4),
                ("ест", 0.5, 0.9),
                ("кот", 2.0, 2.4),
                ("спит", 2.5, 2.9),
            ]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[0]["status"], "found")
        self.assertEqual(result[1]["status"], "not_found")
        self.assertEqual(result[1]["reason"], "no_reliable_match")

    def test_surrounding_anchors_disambiguate_one_repeated_passage(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Уникальное начало истории здесь.",
                    ["уникальное", "начало", "истории", "здесь"],
                    [],
                ),
                (
                    "sec-0001-p0002",
                    "Как дела друг?",
                    ["как", "дела", "друг"],
                    [],
                ),
                (
                    "sec-0001-p0003",
                    "Уникальное продолжение истории тут.",
                    ["уникальное", "продолжение", "истории", "тут"],
                    [],
                ),
                (
                    "sec-0001-p0004",
                    "Совершенно другой отрывок текста.",
                    ["совершенно", "другой", "отрывок", "текста"],
                    [],
                ),
                (
                    "sec-0001-p0005",
                    "Как дела друг?",
                    ["как", "дела", "друг"],
                    [],
                ),
                (
                    "sec-0001-p0006",
                    "Финальный уникальный отрывок книги.",
                    ["финальный", "уникальный", "отрывок", "книги"],
                    [],
                ),
            ]
        )
        words = (
            "Уникальное начало истории здесь Как дела друг "
            "Уникальное продолжение истории тут Совершенно другой отрывок текста "
            "Финальный уникальный отрывок книги"
        ).split()
        asr = _asr(
            [(word, index * 0.5, (index + 1) * 0.5) for index, word in enumerate(words)]
        )

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual(result[1]["target_id"], "sec-0001-p0002")
        self.assertEqual(result[1]["status"], "found")
        self.assertEqual(result[4]["status"], "not_found")
        self.assertEqual(result[4]["reason"], "ambiguous_match")

    def test_seam_across_two_mp3_parts_emits_two_ordered_segments(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Один два шкатулке четыре пять.",
                    ["один", "два", "шкатулке", "четыре", "пять"],
                    [],
                )
            ]
        )
        part_one = _asr(
            [("один", 10.0, 10.5), ("два", 10.5, 11.0), ("шка", 11.0, 11.4)],
            audio_file="story-1-1.mp3",
            duration=11.4,
        )
        part_two = _asr(
            [("тулке", 0.0, 0.5), ("четыре", 0.6, 1.0), ("пять", 1.0, 1.4)],
            audio_file="story-1-2.mp3",
            duration=10.0,
        )

        record = align_records(records, [part_one, part_two], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [
                {"audio_file": "story-1-1.mp3", "start_sec": 10.0, "end_sec": 11.4},
                {"audio_file": "story-1-2.mp3", "start_sec": 0.0, "end_sec": 1.4},
            ],
        )
        self.assertFalse(record["start_trimmed"])
        self.assertFalse(record["end_trimmed"])

    def test_cross_file_match_requires_actual_seam_continuity(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Альфа бета гамма дельта эпсилон дзета.",
                    ["альфа", "бета", "гамма", "дельта", "эпсилон", "дзета"],
                    [],
                )
            ]
        )
        part_one = _asr(
            [("Альфа", 240.0, 240.5), ("бета", 240.5, 241.0), ("гамма", 241.0, 241.5)],
            audio_file="story-1-1.mp3",
            duration=600.0,
        )
        part_two = _asr(
            [
                ("дельта", 60.0, 60.5),
                ("эпсилон", 60.5, 61.0),
                ("дзета", 61.0, 61.5),
            ],
            audio_file="story-1-2.mp3",
            duration=600.0,
        )

        record = align_records(
            records,
            [part_one, part_two],
            section_ids=["sec-0001"],
        )[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(len(record["segments"]), 1)
        self.assertEqual(
            len({segment["audio_file"] for segment in record["segments"]}),
            1,
        )
        self.assertTrue(record["start_trimmed"] or record["end_trimmed"])

    def test_fuzzy_left_extension_does_not_reconnect_invalid_seam(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Сидзука откроет северные ворота утром.",
                    ["сидзука", "откроет", "северные", "ворота", "утром"],
                    [],
                )
            ]
        )
        part_one = _asr(
            [("сезу", 240.0, 240.5)],
            audio_file="part-1.mp3",
            duration=600.0,
        )
        part_two = _asr(
            [
                ("откроет", 60.0, 60.5),
                ("северные", 60.5, 61.0),
                ("ворота", 61.0, 61.5),
                ("утром", 61.5, 62.0),
            ],
            audio_file="part-2.mp3",
            duration=600.0,
        )

        record = align_records(
            records,
            [part_one, part_two],
            section_ids=["sec-0001"],
        )[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "part-2.mp3", "start_sec": 60.0, "end_sec": 62.0}],
        )
        self.assertTrue(record["start_trimmed"])
        self.assertFalse(record["end_trimmed"])

    def test_fuzzy_right_extension_does_not_reconnect_invalid_seam(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Сидзука откроет северные ворота сегодня.",
                    ["сидзука", "откроет", "северные", "ворота", "сегодня"],
                    [],
                )
            ]
        )
        part_one = _asr(
            [
                ("сидзука", 240.0, 240.5),
                ("откроет", 240.5, 241.0),
                ("северные", 241.0, 241.5),
                ("ворота", 241.5, 242.0),
            ],
            audio_file="part-1.mp3",
            duration=600.0,
        )
        # This token passes only the relaxed edge-extension threshold.
        part_two = _asr(
            [("сдни", 60.0, 60.5)],
            audio_file="part-2.mp3",
            duration=600.0,
        )

        record = align_records(
            records,
            [part_one, part_two],
            section_ids=["sec-0001"],
        )[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "part-1.mp3", "start_sec": 240.0, "end_sec": 242.0}],
        )
        self.assertFalse(record["start_trimmed"])
        self.assertTrue(record["end_trimmed"])

    def test_partial_asr_at_seam_emits_only_supported_side(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Один два три четыре пять.",
                    ["один", "два", "три", "четыре", "пять"],
                    [],
                )
            ]
        )
        part_one = _asr(
            [("Один", 10.0, 10.5), ("два", 10.5, 11.0), ("три", 11.0, 11.5)],
            audio_file="story-1-1.mp3",
        )

        record = align_records(records, [part_one], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "story-1-1.mp3", "start_sec": 10.0, "end_sec": 11.5}],
        )
        self.assertFalse(record["start_trimmed"])
        self.assertTrue(record["end_trimmed"])

    def test_only_one_seam_side_located_sets_trimmed_flag(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Один два три четыре пять.",
                    ["один", "два", "три", "четыре", "пять"],
                    [],
                )
            ]
        )
        part_two = _asr(
            [("четыре", 20.0, 20.5), ("пять", 20.5, 21.0)],
            audio_file="story-1-2.mp3",
        )

        record = align_records(records, [part_two], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(
            record["segments"],
            [{"audio_file": "story-1-2.mp3", "start_sec": 20.0, "end_sec": 21.0}],
        )
        self.assertTrue(record["start_trimmed"])
        self.assertFalse(record["end_trimmed"])

    def test_partial_run_does_not_extrapolate_to_source_duration(self) -> None:
        records = _book(
            [
                (
                    "sec-0001-p0001",
                    "Один два три четыре.",
                    ["один", "два", "три", "четыре"],
                    [],
                )
            ]
        )
        asr = _asr([("Один", 0.0, 0.5), ("два", 0.5, 1.0), ("три", 1.0, 1.5)])
        asr["source"]["probe"] = {"container_duration_seconds": 3000.0}

        record = align_records(records, [asr], section_ids=["sec-0001"])[0]

        self.assertEqual(record["status"], "found")
        self.assertEqual(record["segments"][0]["end_sec"], 1.5)
        self.assertTrue(record["end_trimmed"])

    def test_short_repeated_word_is_not_exported(self) -> None:
        records = _book(
            [
                ("sec-0001-p0001", "Да.", ["да"], []),
                ("sec-0001-p0002", "Да.", ["да"], []),
            ]
        )
        asr = _asr([("Да", 0.0, 0.4)])

        result = align_records(records, [asr], section_ids=["sec-0001"])

        self.assertEqual([item["status"] for item in result], ["not_found", "not_found"])
        self.assertEqual(
            [item["reason"] for item in result],
            ["too_short_to_disambiguate", "too_short_to_disambiguate"],
        )

    def test_section_selection_and_missing_asr(self) -> None:
        records = _book(
            [
                ("sec-0001-p0001", "Первый текст.", ["первый", "текст"], []),
            ]
        )
        records.extend(
            _book(
                [("sec-0002-p0001", "Второй текст.", ["второй", "текст"], [])],
                section_id="sec-0002",
                section_title="Второй",
            )
        )

        result = align_records(records, [], section_ids=["sec-0002"])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["target_id"], "sec-0002-p0001")
        self.assertEqual(result[0]["status"], "not_found")
        self.assertEqual(result[0]["segments"], [])
        self.assertEqual(result[0]["reason"], "no_reliable_match")

        summary = build_summary(result)
        self.assertEqual(summary["targets"], 1)
        self.assertEqual(summary["not_found"], 1)

        with self.assertRaises(AlignmentError):
            align_records(records, [], section_ids=["sec-9999"])


if __name__ == "__main__":
    unittest.main()
