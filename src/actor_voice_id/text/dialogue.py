"""Russian dash-dialogue and explicit guillemet speech extraction."""

from __future__ import annotations

import re
from typing import Any

from .normalize import normalize_tokens


DIALOGUE_HEURISTIC_ID = "ru_dash_dialogue_v1"

_LEADING_WS_RE = re.compile(r"\s*")
_LEADING_DIALOGUE_RE = re.compile(r"[-–—]\s+")
_SPACED_DASH_RE = re.compile(r"\s+([-–—])\s+")
_GUILLEMET_SPAN_RE = re.compile(r"«([^«»]*)»")
_CLAUSE_BREAK_RE = re.compile(r"[.!?…]")

# Strong speech-verb cues.  Prefixes are checked against normalized tokens
# (casefolded, ё->е).  They are deliberate inflections/prefixes rather than
# broad stems such as "сказ", which would match "сказка".
_SPEECH_CUE_PREFIXES = (
    "сказал", "сказала", "сказали", "сказать", "сказано", "сказав",
    "говорит", "говорил", "говорила", "говорили", "говоря", "говоришь",
    "говорю", "говорят", "говорите", "говори",
    "спросил", "спросила", "спросили", "спросить", "спросив", "спросит",
    "спрошу", "спросишь", "спросите", "спросят", "спрашив",
    "ответил", "ответила", "ответили", "ответить", "ответив", "отвечает",
    "отвечал", "отвечала", "отвечали", "отвечай",
    "произнес", "произнести", "произнеся", "проговор", "промолв",
    "восклик", "закрич", "крикнул", "крикнула", "крикнули", "крикнув",
    "кричит", "кричал", "кричала", "кричали", "крича", "вскрик", "вскрич",
    "шепнул", "шепнула", "шепнули", "шептал", "шептала", "шептали",
    "шепчет", "шепча", "прошепт",
    "бормоч", "пробормот", "пробурч", "буркнул", "буркнула", "буркнули",
    "ворч", "проворч", "рыч", "прорыч", "зарыч", "рявк", "прошип",
    "шипя", "прохрип", "хрипя", "прорев", "ревел", "ревела",
    "возразил", "возразила", "возразили", "возразить", "возразив", "возража",
    "заметил", "заметила", "заметили", "заметить", "заметив",
    "добавил", "добавила", "добавили", "добавить", "добавив", "добавля",
    "продолжил", "продолжила", "продолжили", "продолжить", "продолжив",
    "продолжа",
    "повторил", "повторила", "повторили", "повторить", "повторив", "повторя",
    "перебил", "перебила", "перебили", "перебить", "перебив", "перебива",
    "подхватил", "подхватила", "подхватили", "подхватив", "подхватыва",
    "подтвердил", "подтвердила", "подтвердили", "подтвердив", "подтвержда",
    "объяснил", "объяснила", "объяснили", "объяснив", "объясня",
    "сообщил", "сообщила", "сообщили", "сообщив",
    "заявил", "заявила", "заявили", "заявив",
    "рассказал", "рассказала", "рассказали", "рассказав", "рассказыва",
    "уточнил", "уточнила", "уточнили", "уточнив",
    "пояснил", "пояснила", "пояснили", "пояснив",
    "процедил", "процедила", "процедили", "процедив",
    "выпалил", "выпалила", "выпалили",
    "отозвался", "отозвалась", "отозвались", "отозвавшись",
    "откликнулся", "откликнулась", "откликнулись",
    "обратился", "обратилась", "обратились", "обратившись", "обращается",
    "обращался", "обращалась",
    "позвал", "позвала", "позвали", "позвав",
    "окликнул", "окликнула", "окликнули",
)

# Weaker non-verbal narration cues.  These are used only with structural
# narration signals (for example, lowercase after sentence-final punctuation).
_ACTION_CUE_PREFIXES = (
    "улыб", "усмех", "вздох", "пожал", "подум", "решил", "решила",
    "решили", "решив", "засме", "рассме", "смеет", "смеял", "смеясь",
    "взглянул", "взглянула", "посмотрел", "посмотрела", "кивнул",
    "кивнула", "кивнули", "покачал", "покачала", "махнул", "махнула",
    "нахмур", "покрасн", "побледн", "задум", "кивнув",
)


def _cue_level(text: str) -> str:
    tokens = normalize_tokens(text)
    if any(tok.startswith(_SPEECH_CUE_PREFIXES) for tok in tokens):
        return "speech"
    if any(tok.startswith(_ACTION_CUE_PREFIXES) for tok in tokens):
        return "action"
    return "none"


def _first_alpha_case(text: str) -> str:
    for ch in text:
        if ch.isalpha():
            return "upper" if ch.isupper() else "lower"
    return "none"


def _dialogue_delimiters(body: str) -> list[re.Match[str]]:
    """Find spaced dashes at quote/parenthesis depth zero."""
    delimiters: list[re.Match[str]] = []
    depth = 0
    pos = 0
    for match in _SPACED_DASH_RE.finditer(body):
        chunk = body[pos:match.start()]
        for ch in chunk:
            if ch in "«([":
                depth += 1
            elif ch in "»)]" and depth > 0:
                depth -= 1
        if depth == 0:
            delimiters.append(match)
        pos = match.end()
    return delimiters


def _classify_dialogue_segment(
    segment: str,
    *,
    previous_last_char: str,
    state: str,
) -> tuple[str, str]:
    """Classify a segment after an internal spaced dash.

    Returns (role, basis) where role is "speech", "narrator", or "uncertain".
    The rules are conservative: conflicting punctuation/case/cue signals become
    uncertain rather than confident direct speech.
    """
    lead_case = _first_alpha_case(segment)
    last = segment[-1]
    tokens = normalize_tokens(segment)
    words = len(tokens)
    cue = _cue_level(segment)
    period_end = last in ".…"

    # A narrator tag ending in a comma is normally closed by a dash that
    # resumes the interrupted speech, even when that speech starts lowercase.
    if state in ("narrator", "uncertain") and previous_last_char == ",":
        return "speech", "resume_after_interruption_comma"

    if previous_last_char == ",":
        if lead_case == "lower":
            if cue == "speech" or words <= 25:
                return "narrator", "comma_before_dash_lowercase"
            return "uncertain", "comma_before_dash_lowercase_long"
        if lead_case == "upper":
            return "uncertain", "comma_before_dash_uppercase_conflict"
        return "uncertain", "comma_before_dash_no_letter"

    if previous_last_char in ".!?…" and lead_case == "lower":
        if cue == "speech" or words <= 20:
            return "narrator", "sentence_before_dash_lowercase"
        return "uncertain", "sentence_before_dash_lowercase_long"

    if (
        previous_last_char not in ",;:.!?…"
        and lead_case == "lower"
        and cue == "speech"
        and period_end
        and words <= 10
    ):
        return "narrator", "mid_sentence_speech_cue"

    if state == "narrator" and lead_case == "upper":
        return "speech", "resume_after_narrator"

    if (
        previous_last_char in ".!?…"
        and lead_case == "upper"
        and state != "narrator"
        and cue in ("speech", "action")
        and words <= 6
        and period_end
    ):
        return "uncertain", "uppercase_short_narrator_cue"

    if previous_last_char in ".!?…" and lead_case == "upper":
        return "speech", "sentence_after_dash_uppercase"

    if state == "narrator" and lead_case == "lower":
        if cue == "speech" and period_end and words <= 10:
            return "narrator", "narrator_chain_speech_cue"
        return "uncertain", "lowercase_after_narrator"

    return "speech", "internal_dash_or_continuation"


def extract_direct_speech(text: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract direct-speech spans with codepoint offsets into *text*.

    Dash-introduced paragraphs are segmented at spaced dashes outside balanced
    quotes/parentheses.  Narrator tags are excluded; adjacent speech segments
    across an internal punctuation dash are merged into one span.  Non-dialogue
    paragraphs contribute only guillemet quotes explicitly introduced by a
    colon after a strong speech-verb cue.
    """
    stats = {
        "narrator_interruptions_excluded": 0,
        "internal_dashes_merged": 0,
    }
    spans: list[dict[str, Any]] = []

    leading_ws = _LEADING_WS_RE.match(text)
    lead_end = leading_ws.end() if leading_ws else 0
    dialogue_match = _LEADING_DIALOGUE_RE.match(text, lead_end)

    if dialogue_match:
        body_start = dialogue_match.end()
        body = text[body_start:]
        delimiters = _dialogue_delimiters(body)

        bounds: list[tuple[int, int]] = []
        pos = 0
        for delimiter in delimiters:
            bounds.append((body_start + pos, body_start + delimiter.start()))
            pos = delimiter.end()
        bounds.append((body_start + pos, len(text)))

        active_start: int | None = None
        active_end: int | None = None
        active_basis: list[str] = []
        state = "speech"
        previous_last_char = ""

        def close_active() -> None:
            nonlocal active_start, active_end, active_basis
            if active_start is not None and active_end is not None:
                span_text = text[active_start:active_end]
                span_tokens = normalize_tokens(span_text)
                if span_tokens:
                    spans.append({
                        "start": active_start,
                        "end": active_end,
                        "display_text": span_text,
                        "tokens": span_tokens,
                        "status": "confident",
                        "basis": list(active_basis),
                    })
            active_start = None
            active_end = None
            active_basis = []

        for index, (raw_start, raw_end) in enumerate(bounds):
            raw = text[raw_start:raw_end]
            core = raw.strip()
            if not core:
                if index == 0:
                    previous_last_char = ""
                continue

            core_start = raw_start + (len(raw) - len(raw.lstrip()))
            core_end = raw_end - (len(raw) - len(raw.rstrip()))

            if index == 0:
                if normalize_tokens(core):
                    active_start = core_start
                    active_end = core_end
                    active_basis = ["leading_dialogue_dash"]
                previous_last_char = core[-1]
                state = "speech"
                continue

            role, reason = _classify_dialogue_segment(
                core,
                previous_last_char=previous_last_char,
                state=state,
            )

            if role == "narrator":
                close_active()
                stats["narrator_interruptions_excluded"] += 1
                state = "narrator"
            elif role == "uncertain":
                close_active()
                span_tokens = normalize_tokens(core)
                if span_tokens:
                    spans.append({
                        "start": core_start,
                        "end": core_end,
                        "display_text": text[core_start:core_end],
                        "tokens": span_tokens,
                        "status": "uncertain",
                        "basis": [reason],
                    })
                state = "uncertain"
            else:
                if state == "speech" and active_start is not None:
                    active_end = core_end
                    if reason not in active_basis:
                        active_basis.append(reason)
                    stats["internal_dashes_merged"] += 1
                else:
                    close_active()
                    if normalize_tokens(core):
                        active_start = core_start
                        active_end = core_end
                        active_basis = [reason]
                state = "speech"

            previous_last_char = core[-1]

        close_active()
        return spans, stats

    # Non-dialogue narrative: only extract an explicit quoted speech span when
    # it is introduced by a colon after a clause containing a strong speech cue.
    for match in _GUILLEMET_SPAN_RE.finditer(text):
        before = text[:match.start()].rstrip()
        if not before.endswith(":"):
            continue
        clause = _CLAUSE_BREAK_RE.split(before)[-1]
        if _cue_level(clause) != "speech":
            continue
        content = match.group(1)
        if not content.strip():
            continue
        content_start = match.start(1) + (len(content) - len(content.lstrip()))
        content_end = match.end(1) - (len(content) - len(content.rstrip()))
        span_text = text[content_start:content_end]
        span_tokens = normalize_tokens(span_text)
        if span_tokens:
            spans.append({
                "start": content_start,
                "end": content_end,
                "display_text": span_text,
                "tokens": span_tokens,
                "status": "confident",
                "basis": ["quotation_marks", "colon_plus_speech_cue"],
            })
    return spans, stats
