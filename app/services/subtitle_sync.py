from __future__ import annotations

"""Line subtitles up with the speech in *this* video, by matching what was heard.

Subtitle files are routinely early or late, made for a different frame rate, or timed to a
cut with different ad breaks.  Speech recognition is only run close to subtitle times, so a
bad offset silently loses dialogue.  Everything here works on words and times alone.
"""

import re
from bisect import bisect_left
from statistics import median

# Speed differences seen in the wild: PAL 25 fps, film 24, NTSC film 23.976.
_NTSC = 24000 / 1001
RATIOS = (1.0, _NTSC / 25, 25 / _NTSC, 24 / 25, 25 / 24, _NTSC / 24, 24 / _NTSC)
REPORT = "subtitle-sync.json"       # the measurements of one project, in its folder
TOLERANCE = 0.45          # seconds between a subtitle appearing and its first word


def _plain(word: str) -> str:
    return re.sub(r"[^\w]", "", str(word).lower())


def find_anchors(cards: list[dict], heard: list[dict]) -> list[tuple[float, float]]:
    """(subtitle time, heard time) wherever a three-word phrase occurs exactly once in both."""
    written = []
    for card in cards:
        tokens = [_plain(token) for token in str(card["text"]).split()]
        tokens = [token for token in tokens if token]
        # The second speaker on a shared card starts at an unknown moment.
        exact = not card.get("card_speaker_index")
        span = float(card["end"]) - float(card["start"])
        written += [(token, float(card["start"]) + span * .85 * position / len(tokens), exact and position == 0)
                    for position, token in enumerate(tokens)]
    spoken = [(_plain(word.get("word", "")), float(word["start"])) for word in heard]
    spoken = [item for item in spoken if item[0]]

    def phrases(items: list[tuple]) -> dict[tuple, int | None]:
        found: dict[tuple, int | None] = {}
        for index in range(len(items) - 2):
            key = tuple(item[0] for item in items[index:index + 3])
            if sum(map(len, key)) >= 7:
                found[key] = None if key in found else index
        return found

    left, right = phrases(written), phrases(spoken)
    pairs = [(written[i][1], spoken[j][1], written[i][2]) for key, i in left.items()
             if i is not None and (j := right.get(key)) is not None]
    starts = [pair[:2] for pair in pairs if pair[2]]
    return sorted(starts if len(starts) >= 6 else [pair[:2] for pair in pairs])


def _densest(values: list[float], width: float) -> tuple[int, float]:
    """Size and median of the tightest cluster of values."""
    values = sorted(values)
    best, centre, low = 0, 0.0, 0
    for high in range(len(values)):
        while values[high] - values[low] > width:
            low += 1
        if high - low + 1 > best:
            best, centre = high - low + 1, median(values[low:high + 1])
    return best, centre


def measure_sync(cards: list[dict], heard: list[dict]) -> dict:
    """status: "ok", "corrected", "mismatch" (wrong file) or "unknown" (too little speech to judge)."""
    anchors = find_anchors(cards, heard)
    fits = []
    for order, ratio in enumerate(RATIOS):
        count, offset = _densest([spoken - written * ratio for written, spoken in anchors], TOLERANCE * 2)
        # A different speed must explain clearly more lines than normal speed does.
        fits.append((count - (max(2, .1 * count) if order else 0), count, ratio, offset))
    _, count, ratio, offset = max(fits, key=lambda item: item[0]) if anchors else (0, 0, 1.0, 0.0)
    report = {"anchors": len(anchors), "agreeing": count, "speed": round(ratio, 5), "offset": round(offset, 3)}
    if count < 4:
        # Only the same language with different content is a wrong file.  English subtitles on
        # a French film share almost no words and are still perfectly usable.
        vocabulary = {_plain(token) for card in cards for token in str(card["text"]).split()}
        shared = sum(_plain(word.get("word", "")) in vocabulary for word in heard) / max(1, len(heard))
        return {**report, "status": "mismatch" if len(heard) >= 80 and shared >= .5 else "unknown"}
    # Re-cut versions shift part-way through: follow the neighbouring lines instead of one offset.
    recut = len(anchors) >= 12 and count < .8 * len(anchors)
    first, last = anchors[0][0], anchors[-1][0]
    drift = max(abs(first * ratio + offset - first), abs(last * ratio + offset - last))
    report.update(recut=recut, largest_shift=round(drift, 2),
                  _anchors=[(written, spoken - written * ratio) for written, spoken in anchors])
    return {**report, "status": "corrected" if recut or drift > .25 else "ok"}


def retime(cards: list[dict], report: dict) -> list[dict]:
    if report.get("status") != "corrected":
        return cards
    ratio, offset, anchors = report["speed"], report["offset"], report.get("_anchors", [])
    times = [written for written, _ in anchors]

    def local_offset(moment: float) -> float:
        if not report["recut"]:
            return offset
        position = bisect_left(times, moment)
        near = sorted(anchors[max(0, position - 5):position + 5], key=lambda item: abs(item[0] - moment))[:5]
        count, centre = _densest([shift for _, shift in near], TOLERANCE * 2)
        return centre if count >= 3 else offset

    result = []
    for card in cards:
        shift = local_offset(float(card["start"]))
        start, end = float(card["start"]) * ratio + shift, float(card["end"]) * ratio + shift
        if end > 0:
            result.append({**card, "start": round(max(0.0, start), 3), "end": round(end, 3)})
    return sorted(result, key=lambda card: card["start"])


def describe(report: dict) -> str:
    if report["status"] == "corrected":
        speed = "" if report["speed"] == 1 else f" at {report['speed']:.4f}× speed"
        cut = ", following several cuts" if report.get("recut") else ""
        return f"Subtitles were out of sync and have been corrected: {report['offset']:+.2f} s{speed}{cut} ({report['agreeing']} matching phrases)"
    if report["status"] == "ok":
        return f"Subtitle timing verified against the audio ({report['agreeing']} matching phrases)"
    if report["status"] == "mismatch":
        return "The subtitle file does not match what is said in this video, so it was ignored; using speech recognition alone"
    return "Too little matching speech to verify subtitle timing; used as supplied"
