from __future__ import annotations

"""Mandarin-specific timing, comparison and study-subtitle helpers.

Dubline's duration model counts characters or whitespace-separated words, which is
meaningless for Chinese: one hanzi is one spoken syllable and there are no spaces.
Everything here works in syllables instead.
"""

import re
from collections import deque
from statistics import median

HANZI = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_HANZI = re.compile(f"[{HANZI}]")
# IndexTTS pronunciation markup, e.g. 银<行|HANG2>
_MARKUP = re.compile(r"<([^<>|]+)\|([^<>|]+)>")
_SENTENCE = re.compile(r"[^。！？!?…]+[。！？!?…]*[”’」』\"']*")

# Syllables per voiced second.  Only a starting point: RateTracker replaces it with
# the measured rate of the actual voices after a few lines.
NATURAL_RATE = 4.8
# Beyond this range a line stops sounding like natural speech, so a poor fit is left to
# the translation rewrite (too long) or to a pause (too short).
SLOWEST, FASTEST = 1.25, 0.80      # IndexTTS duration factors: >1 slower, <1 faster


def is_mandarin(language: str | None) -> bool:
    return str(language or "").strip().lower() in {"chinese", "zh", "zho", "mandarin"}


def prompt_label(language: str) -> str:
    """How to name the target language to an LLM."""
    return "Simplified Chinese (spoken Mandarin)" if is_mandarin(language) else language


def strip_markup(text: str) -> str:
    return _MARKUP.sub(r"\1", str(text))


def number_to_hanzi(value: int) -> str:
    """Read 0-99,999,999 aloud in Mandarin: 10 -> 十, 105 -> 一百零五."""
    digits = "零一二三四五六七八九"
    if value < 10:
        return digits[value]
    if value >= 10_000:
        high, low = divmod(value, 10_000)
        return number_to_hanzi(high) + "万" + (("零" if low < 1000 else "") + _under_ten_thousand(low) if low else "")
    spoken = _under_ten_thousand(value)
    return spoken[1:] if 10 <= value < 20 else spoken


def _under_ten_thousand(value: int) -> str:
    digits, result, gap = "零一二三四五六七八九", "", False
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit, value = divmod(value, unit)
        if digit:
            result += ("零" if gap and result else "") + digits[digit] + name
            gap = False
        else:
            gap = True
    return result


def spell_numbers(text: str) -> str:
    text = re.sub(r"(\d+)\s*[%％]", r"百分之\1", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)

    def read(match: re.Match) -> str:
        raw = match.group()
        # Years, phone numbers and codes are read digit by digit.
        if len(raw) > 8 or (len(raw) > 1 and raw[0] == "0") or text[match.end():match.end() + 1] == "年" and len(raw) == 4:
            return "".join("零一二三四五六七八九"[int(d)] for d in raw)
        return number_to_hanzi(int(raw))
    return re.sub(r"\d+", read, text)


def syllables(text: str) -> int:
    """Spoken syllables: one per hanzi, plus an estimate for any embedded Latin names."""
    spoken = spell_numbers(strip_markup(text))
    latin = sum(max(1, len(re.findall(r"[aeiouy]+", word.lower()))) for word in re.findall(r"[A-Za-z']+", spoken))
    return len(_HANZI.findall(spoken)) + latin


def predicted_seconds(text: str) -> float:
    body = strip_markup(text).strip().rstrip("。！？!?….,， ")
    pauses = len(re.findall(r"[，、；：,;:]", body)) * 0.12 + len(re.findall(r"[。！？!?…]+|——", body)) * 0.25
    return max(0.25, syllables(text) / NATURAL_RATE + pauses)


class RateTracker:
    """Learns how fast this job's voices really speak, from takes already generated."""

    def __init__(self, initial: float = NATURAL_RATE):
        self.initial = initial
        self.observed: deque[float] = deque(maxlen=40)

    @property
    def rate(self) -> float:
        return median(self.observed) if len(self.observed) >= 3 else self.initial

    def observe(self, text: str, factor: float, voiced_seconds: float) -> None:
        count = syllables(text)
        if count < 4 or voiced_seconds <= 0.2:
            return                              # very short lines are mostly attack and decay
        rate = count * factor / voiced_seconds
        if 2.5 <= rate <= 9.0:                  # outside this the take itself is broken
            self.observed.append(rate)

    def factor(self, text: str, target_seconds: float) -> float:
        natural = max(0.2, syllables(text) / self.rate)
        return min(SLOWEST, max(FASTEST, target_seconds / natural))


def corrected_factor(applied: float, target_seconds: float, voiced_seconds: float) -> float:
    """Second attempt, scaled from the factor that was really used, not the one requested."""
    return min(SLOWEST, max(FASTEST, applied * target_seconds / max(0.1, voiced_seconds)))


# --- spoken-word QC --------------------------------------------------------------

def comparison_text(text: str) -> str:
    """Toneless pinyin syllables, so ASR homophones, digits and traditional characters match."""
    from pypinyin import lazy_pinyin
    spoken = spell_numbers(strip_markup(text)).lower()
    tokens: list[str] = []
    for chunk in re.findall(f"[{HANZI}]+|[a-z']+", spoken):
        tokens += lazy_pinyin(chunk) if _HANZI.match(chunk) else [chunk]
    return " ".join(tokens)


# --- study subtitles -------------------------------------------------------------

_PUNCTUATION = str.maketrans({"，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":", "、": ",",
                              "“": "“", "”": "”", "（": "(", "）": ")", "《": "“", "》": "”"})
# Words where 儿 is a full syllable (son, child) rather than an r-ending.
_FULL_ER = {"儿", "女儿", "婴儿", "幼儿", "孤儿", "少儿", "胎儿", "健儿", "宠儿", "侄儿", "患儿", "育儿", "混血儿", "新生儿"}


def pinyin_line(text: str) -> str:
    """Word-spaced pinyin with tone marks; pronunciation markup overrides the dictionary."""
    import jieba
    from pypinyin import Style, lazy_pinyin
    from pypinyin.contrib.tone_convert import to_tone
    jieba.setLogLevel(60)

    plain, overrides = "", {}
    position = 0
    for match in _MARKUP.finditer(str(text)):
        plain += text[position:match.start()]
        readings = match.group(2).split()
        for offset in range(len(match.group(1))):
            if offset < len(readings):
                overrides[len(plain) + offset] = to_tone(readings[offset].lower().replace("v", "ü"))
        plain += match.group(1)
        position = match.end()
    plain += str(text)[position:]

    output, cursor = "", 0
    for word in jieba.cut(plain):
        start, cursor = cursor, cursor + len(word)
        if not _HANZI.search(word):
            mark = word.translate(_PUNCTUATION)
            if re.fullmatch(r"[\s]*", mark):
                continue
            if re.fullmatch(r"[^\w“(]+", mark):
                output = output.rstrip() + mark + " "
            elif mark in {"“", "("}:
                output += mark
            else:
                output += mark + " "
            continue
        readings = lazy_pinyin(word, style=Style.TONE, errors=lambda run: list(run))
        joined = ""
        for offset, reading in enumerate(readings):
            reading = overrides.get(start + offset, reading)
            if (word[offset] == "儿" and offset and offset == len(word) - 1 and word not in _FULL_ER
                    and start + offset not in overrides):
                reading = "r"
            elif joined and reading[:1] in "aāáǎàoōóǒòeēéěè":
                joined += "'"
            joined += reading
        output += joined + " "
    return output.strip()


def _wrap(text: str, width: int, breaks: str) -> str:
    """Split an over-long subtitle line in two near the middle, preferably at punctuation."""
    if len(text) <= width:
        return text
    middle = len(text) / 2
    points = [i + 1 for i, char in enumerate(text[:-1]) if char in breaks]
    near = [i for i in points if abs(i - middle) <= len(text) * 0.25]
    if not near:
        near = [i + 1 for i, char in enumerate(text[:-1]) if char == " "] or [round(middle)]
    cut = min(near, key=lambda i: abs(i - middle))
    return text[:cut].rstrip() + "\n" + text[cut:].lstrip()


def study_cards(cues: list[dict]) -> list[dict]:
    """Subtitle cards that match the spoken dub: start, end, hanzi, pinyin, english.

    Lines where the original sound was kept have no Mandarin audio, so they get no card.
    A cue holding several sentences becomes several cards when both languages agree on
    the sentence count; otherwise it stays whole so the translation remains correct.
    """
    cards: list[dict] = []
    for index, cue in enumerate(cues):
        marked = str(cue.get("spoken_text") or "")
        shown = str(cue.get("english") or "").strip()
        # spoken_text carries pronunciation markup; a plain respelling must not leak into subtitles.
        marked = marked if marked and strip_markup(marked) == shown else shown
        if not shown or cue.get("nonverbal_filler"):
            continue
        start, end = float(cue["start"]), float(cue["end"])
        voiced = float((cue.get("qc") or {}).get("active_duration") or 0.0)
        following = next((float(item["start"]) for item in cues[index + 1:] if float(item["start"]) > start), float("inf"))
        end = max(end, min(start + voiced + 0.15, following - 0.04))
        english = " ".join(str(cue.get("source") or "").split())
        chinese_parts = [part.strip() for part in _SENTENCE.findall(marked) if part.strip()]
        english_parts = [part.strip() for part in re.split(r"(?<=[.!?…])[\"”']*\s+(?=[\"“'A-Z0-9])", english) if part.strip()]
        weights = [max(1, syllables(part)) for part in chinese_parts]
        if not (1 < len(chinese_parts) == len(english_parts)) or (end - start) * min(weights) / sum(weights) < 0.7:
            chinese_parts, english_parts, weights = [marked], [english], [1]
        cursor = start
        for chinese, original, weight in zip(chinese_parts, english_parts, weights):
            finish = cursor + (end - start) * weight / sum(weights)
            cards.append({"start": cursor, "end": finish, "hanzi": strip_markup(chinese),
                          "pinyin": pinyin_line(chinese), "english": original})
            cursor = finish
    return cards


def render_cards(cards: list[dict], fields: tuple[str, ...]) -> list[dict]:
    widths = {"hanzi": (22, "，。！？；：、"), "pinyin": (64, ",.!?;:"), "english": (56, ",.!?;:")}
    return [{"start": card["start"], "end": card["end"],
             "text": "\n".join(_wrap(card[field], *widths[field]) for field in fields if card.get(field))}
            for card in cards]
