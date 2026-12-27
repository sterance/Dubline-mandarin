from __future__ import annotations

"""Uses the subtitle file as the script: its words are final and speech only supplies timing.

Each speaker's turn on each card becomes one line.  A forced aligner is told the words and
answers when they are spoken, so nothing here can mishear a name.
"""

import json
import subprocess
from pathlib import Path
from typing import Callable

from app.config import settings
from app.services.subprocess_control import controlled_lines, terminate_process

PAD = .65                 # speech may start or end this far outside its card
MAX_GAP, MAX_WINDOW = 3.0, 180.0
TOLERANCE = .35
# Measured on a real episode: 2% of words fall outside a card that fits, 37% when the file is
# 1 s out, 69% at 2 s, 80% with the wrong text.
MAX_MISPLACED = .25
FASTEST_WORD = .09        # seconds; quicker than this means the aligner ran out of audio


def _spoken_words(text: str) -> list[str]:
    """The tokens the aligner times: everything between spaces that has a letter or digit."""
    return [token for token in str(text).split() if any(char.isalnum() for char in token)]


def alignment_windows(cards: list[dict], duration: float) -> list[dict]:
    """Group neighbouring cards, so words near a card's edge are placed in context."""
    windows: list[dict] = []
    for index, card in enumerate(cards):
        start, end = float(card["start"]), float(card["end"])
        if windows and start - windows[-1]["end"] < MAX_GAP and end - windows[-1]["start"] <= MAX_WINDOW:
            windows[-1]["cards"].append(index)
            windows[-1]["end"] = max(windows[-1]["end"], end)
        else:
            windows.append({"start": start, "end": end, "cards": [index]})
    for window in windows:
        window["start"] = round(max(0.0, window["start"] - PAD), 3)
        window["end"] = round(min(duration, window["end"] + PAD), 3)
        window["text"] = " ".join(str(cards[index]["text"]) for index in window["cards"])
    return windows


def align_cards(cards: list[dict], audio: Path, duration: float, folder: Path, language: str,
                checkpoint: Callable[[], None], loading: Callable[[float], None],
                progress: Callable[[float], None]) -> list[list[dict]] | None:
    """Timed words for every card, or None when the aligner cannot be used."""
    if not settings.qwen_asr_runtime.is_file() or not (settings.qwen_aligner_model / "model.safetensors").is_file():
        return None
    windows = alignment_windows(cards, duration)
    manifest, output = folder / "subtitle-align-manifest.json", folder / "subtitle-alignment.json"
    manifest.write_text(json.dumps({"audio": str(audio), "language": language, "windows": windows,
                                    "aligner_model": str(settings.qwen_aligner_model)}, ensure_ascii=False), encoding="utf-8")
    output.unlink(missing_ok=True)
    process = subprocess.Popen(
        [str(settings.qwen_asr_runtime), "-m", "app.services.subtitle_align_worker",
         "--manifest", str(manifest), "--output", str(output)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    tail: list[str] = []
    try:
        for line in controlled_lines(process, checkpoint):
            tail = [*tail, line.rstrip()][-10:]
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and "loading" in event:
                loading(float(event["loading"]))
            elif isinstance(event, dict) and "progress" in event:
                progress(float(event["progress"]))
        code = process.wait()
    except BaseException:
        terminate_process(process); raise
    if code != 0 or not output.is_file():
        raise RuntimeError("Subtitle alignment failed: " + "\n".join(tail))
    return share_words(cards, windows, json.loads(output.read_text(encoding="utf-8")))


def share_words(cards: list[dict], windows: list[dict], aligned: list[list]) -> list[list[dict]]:
    """Hand the aligned words back to their cards, keeping the subtitle's own spelling."""
    timed: list[list[dict]] = [[] for _ in cards]
    for window, words in zip(windows, aligned):
        expected = [(index, token) for index in window["cards"] for token in _spoken_words(cards[index]["text"])]
        if len(expected) != len(words):
            continue                              # these cards fall back to their own times
        for (index, token), (_, start, end) in zip(expected, words):
            timed[index].append({"word": token, "start": float(start), "end": float(end), "probability": 1.0})
    return timed


def misplaced_share(cards: list[dict], timed: list[list[dict]]) -> float:
    """How many words are spoken away from their card: near 0 when the file fits this video."""
    outside = total = 0
    for card, words in zip(cards, timed):
        total += len(_spoken_words(card["text"]))
        outside += sum(word["start"] < float(card["start"]) - TOLERANCE or word["end"] > float(card["end"]) + TOLERANCE
                       for word in words)
        outside += 0 if words else len(_spoken_words(card["text"]))
    return outside / max(1, total)


def _card_shares(cards: list[dict]) -> list[tuple[float, float]]:
    """Untimed fallback: two speakers on one card split its time by the length of their lines."""
    shares = []
    for index, card in enumerate(cards):
        start, end = float(card["start"]), float(card["end"])
        if card.get("simultaneous_card"):
            first = index - int(card.get("card_speaker_index", 0))
            turns = [first + offset for offset in range(index - first + 1)]
            while turns[-1] + 1 < len(cards) and cards[turns[-1] + 1].get("simultaneous_card") \
                    and int(cards[turns[-1] + 1].get("card_speaker_index", 0)) > 0:
                turns.append(turns[-1] + 1)
            sizes = {turn: len(str(cards[turn]["text"])) for turn in turns if 0 <= turn < len(cards)}
            before, total = sum(size for turn, size in sizes.items() if turn < index), max(1, sum(sizes.values()))
            start, end = (start + (end - start) * before / total,
                          start + (end - start) * (before + sizes[index]) / total)
        shares.append((start, end))
    return shares


def lines_from_cards(cards: list[dict], timed: list[list[dict]] | None, language: str, target_is_source: bool,
                     duration: float) -> list[dict]:
    """One line per speaker turn.  Text always comes from the subtitle, never from recognition."""
    lines = []
    for index, (card, words, (card_start, card_end)) in enumerate(zip(cards, timed or [[] for _ in cards], _card_shares(cards))):
        low = max(0.0, float(card["start"]) - PAD)
        high = min(duration, float(card["end"]) + PAD)
        words = [{**word, "start": round(min(max(word["start"], low), high), 3),
                  "end": round(min(max(word["end"], low), high), 3)} for word in words]
        placed = [word for word in words if word["end"] > word["start"]]
        # Where the aligner lost its place, words have no length or lie far away. What is left of such
        # a line says nothing about when it is spoken: its card does.
        if len(placed) * 2 < len(words) or placed and placed[-1]["end"] - placed[0]["start"] < FASTEST_WORD * len(words):
            placed = []
        start, end = (placed[0]["start"], placed[-1]["end"]) if placed else (card_start, min(duration, card_end))
        if end - start < .05:
            continue
        text = str(card["text"])
        confidence = 1.0 if placed else .6
        lines.append({
            "start": round(start, 3), "end": round(end, 3),
            "subtitle_start": round(float(card["start"]), 3), "subtitle_end": round(float(card["end"]), 3),
            "source": text, "literal_translation": text, "english": text, "adapted_dialogue": text,
            "subtitle_source_evidence": text, "source_is_subtitle": True, "words": placed,
            "source_language": language, "translation_is_target": target_is_source,
            "transcription_confidence": 1.0, "timing_confidence": confidence, "alignment_confidence": confidence,
            "confidence_source": "subtitle file",
            "asr_engine": "Subtitle file + Qwen3 Forced Aligner 0.6B" if placed else "Subtitle file",
            "subtitle_speaker_hint": card.get("subtitle_speaker_hint"),
            "nonverbal_annotations": card.get("nonverbal_annotations", []),
            **({"keep_original": True} if card.get("keep_original") else {}),
            # Two people on one card are two lines for the dub, and one card again in its subtitles.
            **({"shared_cards": [index - int(card.get("card_speaker_index", 0))]} if card.get("simultaneous_card") else {}),
        })
    lines.sort(key=lambda line: (line["subtitle_start"], line["start"]))
    # A line that keeps its card's time leaves the lines around it the time in which they were heard.
    for index, line in enumerate(lines):
        if timed is None or line["words"]:
            continue
        before = max((other["end"] for other in lines[:index] if other["words"]), default=0.0)
        after = min((other["start"] for other in lines[index + 1:] if other["words"]), default=duration)
        start, end = max(line["start"], before), min(line["end"], after)
        if end - start >= FASTEST_WORD * len(_spoken_words(line["source"])):
            line["start"], line["end"] = round(start, 3), round(end, 3)
    # The aligner may let neighbours touch; a line never starts before the one it follows.
    for previous, line in zip(lines, lines[1:]):
        if line["start"] < previous["end"] and line["end"] > previous["end"] and line["start"] >= previous["start"]:
            line["start"] = previous["end"]
    return sorted(lines, key=lambda line: line["start"])
