from __future__ import annotations

import difflib
import html
import json
import re
import subprocess
from pathlib import Path


TEXT_SUBTITLE_CODECS = {"subrip", "ass", "ssa", "webvtt", "mov_text", "text", "microdvd"}
ENGLISH_CODES = {"en", "eng", "english"}


def audio_streams(probe: dict) -> list[dict]:
    result = []
    ordinal = 0
    for stream in probe.get("streams", []):
        if stream.get("codec_type") != "audio":
            continue
        tags = stream.get("tags", {})
        disposition = stream.get("disposition", {})
        result.append({
            "index": int(stream["index"]), "ordinal": ordinal,
            "codec": stream.get("codec_name", "unknown"), "channels": int(stream.get("channels", 0) or 0),
            "layout": stream.get("channel_layout"), "language": str(tags.get("language", "und")).lower(),
            "title": tags.get("title") or tags.get("handler_name") or f"Audio track {ordinal + 1}",
            "default": bool(disposition.get("default")),
        })
        ordinal += 1
    return result


def choose_audio(streams: list[dict], preferred_index: int | None = None) -> tuple[dict, list[str]]:
    if not streams:
        raise RuntimeError("The source has no audio track")
    if preferred_index is not None:
        selected = next((item for item in streams if int(item["index"]) == int(preferred_index)), None)
        if selected is None:
            raise RuntimeError(f"Selected audio stream {preferred_index} does not exist")
        return selected, []
    reject = ("commentary", "audio description", "descriptive", "director", "isolated score",
              "music only", "karaoke")
    scored = []
    for item in streams:
        label = f"{item['title']} {item['language']}".lower()
        score = (3.0 if item["default"] else 0.0) + min(2.0, item["channels"] / 3)
        score -= 12.0 if any(marker in label for marker in reject) else 0.0
        scored.append((score, -item["ordinal"], item))
    scored.sort(reverse=True, key=lambda value: (value[0], value[1]))
    warnings = []
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 1.0:
        warnings.append("multiple plausible programme audio tracks were found; verify the selected track")
    return scored[0][2], warnings


def probe_media(path: Path) -> dict:
    process = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return json.loads(process.stdout)


def media_duration(probe: dict) -> float:
    values = [probe.get("format", {}).get("duration")]
    values += [stream.get("duration") for stream in probe.get("streams", [])]
    parsed = []
    for value in values:
        try:
            parsed.append(float(value))
        except (TypeError, ValueError):
            pass
    return max(parsed, default=0.0)


def subtitle_streams(probe: dict) -> list[dict]:
    result = []
    for stream in probe.get("streams", []):
        if stream.get("codec_type") != "subtitle":
            continue
        tags = stream.get("tags", {})
        result.append({
            "index": stream["index"],
            "codec": stream.get("codec_name", "unknown"),
            "language": str(tags.get("language", "und")).lower(),
            "title": tags.get("title") or f"Subtitle track {stream['index']}",
            "default": bool(stream.get("disposition", {}).get("default")),
            "forced": bool(stream.get("disposition", {}).get("forced")),
            "hearing_impaired": bool(stream.get("disposition", {}).get("hearing_impaired")),
            "text": stream.get("codec_name") in TEXT_SUBTITLE_CODECS,
        })
    return result


def choose_embedded(streams: list[dict], preferred_index: int | None = None) -> dict | None:
    compatible = [item for item in streams if item["text"]]
    if not compatible:
        return None
    if preferred_index is not None:
        return next((item for item in compatible if int(item["index"]) == int(preferred_index)), None)
    def undesirable(item: dict) -> bool:
        label = str(item.get("title", "")).lower()
        return item.get("forced") or any(marker in label for marker in
            ("forced", "signs", "songs", "commentary", "director", "trivia"))
    full = [item for item in compatible if not undesirable(item)]
    compatible = full or compatible
    return sorted(compatible, key=lambda item: (
        undesirable(item),
        item["language"] not in ENGLISH_CODES,
        item.get("hearing_impaired", False),
        not item["default"],
        item["index"],
    ))[0]


def extract_embedded(video: Path, stream: dict, output: Path) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", f"0:{stream['index']}", str(output)],
                   check=True, capture_output=True)
    return output


_MATROSKA_SUBTITLES = {"subrip", "srt", "ass", "ssa", "webvtt", "text", "hdmv_pgs_subtitle", "hdmv_text_subtitle",
                       "dvd_subtitle", "dvb_subtitle", "arib_caption"}


def matroska_streams(streams: list[dict]) -> list[tuple[dict, str]]:
    """The source streams an MKV can hold, each with its codec argument.

    MP4 and MOV files often carry a chapter-title or timecode data track, and store text
    subtitles in a form Matroska rejects.  FFmpeg refuses the whole file if either is copied.
    """
    kept = []
    for stream in streams:
        kind, codec = stream.get("codec_type"), str(stream.get("codec_name", ""))
        if kind in {"video", "audio", "attachment"} or (kind == "subtitle" and codec in _MATROSKA_SUBTITLES):
            kept.append((stream, "copy"))
        elif kind == "subtitle" and codec == "mov_text":
            kept.append((stream, "srt"))
    return kept


def normalize_sidecar(path: Path, output: Path, fps: float = 23.976) -> Path:
    if path.suffix.lower() == ".srt":
        return path
    if path.suffix.lower() == ".sub" and is_microdvd(path):
        cues = parse_microdvd(path, fps)
        write_srt(cues, output)
        return output
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), str(output)], check=True, capture_output=True)
    return output


def is_microdvd(path: Path) -> bool:
    try:
        sample = path.read_bytes()[:256].decode("utf-8", errors="ignore")
    except OSError:
        return False
    return bool(re.search(r"\{\d+\}\{\d+\}", sample))


def parse_microdvd(path: Path, fps: float) -> list[dict]:
    result = []
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        match = re.match(r"\{(\d+)\}\{(\d+)\}(.*)", raw)
        if not match:
            continue
        text = re.sub(r"\{[^}]+\}", "", match.group(3)).replace("|", " ")
        result.append({"start": int(match.group(1)) / fps, "end": int(match.group(2)) / fps, "text": clean_text(text)})
    return result


# "♪ la la ♪", "## la la ##" and "# la la" mark singing; "#1" does not.
SONG_MARK = re.compile(r"[♪♫]+|(?<!\w)#{2,}|(?<!\w)#(?=\s|$)")


# Credits and adverts that subtitle sites insert as the first or last cards.
_CREDIT = re.compile(r"(?i)(?:subtitles?|captions?|captioned|synced?|sync|corrected|corrections?|transcript|ripped|resync(?:ed)?)"
                     r"[\w ,&]{0,30}\bby\b|opensubtitles|subscene|addic7ed|(?:https?://|www\.)\S+|\b\w+\.(?:org|com|net)\b")
# Words that are only capitalised at the start of a sentence; scanners capitalise them at line starts.
_LOWER = set("a after all an and are as at because before but by for from had has have if in into is it of on or our "
             "over than that the their them then there they this to under until up was we were what when where which "
             "while who why will with without you your surely".split())


def read_text(path: Path) -> str:
    """Decode a subtitle file whatever program wrote it."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _uncapitalise_wraps(lines: list[str]) -> list[str]:
    """"a family / Of possums" -> "a family / of possums"."""
    fixed = lines[:1]
    for line in lines[1:]:
        first = re.match(r"[A-Za-z']+", line)
        if first and first.group().lower() in _LOWER and first.group()[0].isupper() and not first.group()[1:].isupper() \
                and not re.search(r"[.!?:…\"”\])♪#*]\s*$", fixed[-1]):
            line = line[0].lower() + line[1:]
        fixed.append(line)
    return fixed


_CARD = re.compile(
    r"(?:^|\n)(?:\d+\s*\n)?(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})[^\n]*\n(.*?)(?=\n\s*\n|\Z)",
    re.DOTALL)
_LINE_BREAK = re.compile(r"(?i)<br\s*/?>|\\n|[\x0b\x0c\x85\u2028\u2029]")
_TAG = re.compile(r"<[^>]+>|\{\\[^}]+\}")
# "- Hello", "-Hello" and ">> Hello" start a speaker's words; "--" is a pause.
_DASH = re.compile(r"(?:[-‐‑–—−](?![-‐‑–—−])|>>+)\s*")
_NAMED = re.compile(r"[A-Z][A-Z0-9 _.'#-]{1,28}:(?=\s+\S)")
_ENDED = re.compile(r"(?:[.!?…\"”')\]♪♫#:*]|[-–—])$")


def _with_line_breaks(raw: str) -> str:
    """The text of a card with every kind of line break as a real one, and without {\\an8} position marks."""
    return html.unescape(_LINE_BREAK.sub("\n", re.sub(r"\{\\[^}]+\}", "", raw)))


def speaker_turns(raw: str) -> list[list[str]]:
    """The lines of one card, grouped by who says them; tags and the marks of a new speaker are removed.

    A dash on any line, a change of text colour, "NAME:" and ">>" start another speaker. Every other
    line only wraps the one before it.
    """
    text = _with_line_breaks(raw)
    names = any(char.islower() for char in _TAG.sub("", text))         # in capitals throughout, "NOTE:" is no name
    # Where the colour changes, between two sentences and not after a name: "TAPE: <colour>Hello".
    parts, colours, last = [], [], None
    for piece in re.split(r"(<[^>]+>|\n)", text):
        if opened := re.match(r"(?i)<font\b(?:[^>]*?\bcolor\s*=\s*[\"']?([#\w]+))?", piece):
            colours.append((opened.group(1) or (colours[-1] if colours else "")).lower())
        elif re.match(r"(?i)</font", piece):
            colours = colours[:-1]
        elif piece == "\n" or not _TAG.fullmatch(piece):
            if re.search(r"\w", piece):
                colour, before = colours[-1] if colours else "", "".join(parts).rstrip()
                if last is not None and colour != last and not re.search(r"\w:$", before) \
                        and (_ENDED.search(before) or not re.match(r"\W*[a-z]", piece)):
                    parts.append("\0")
                last = colour
            parts.append(piece)
    turns: list[list[str]] = []
    dashed = False                  # the card itself opens with "- "
    for block in _TAG.sub("", "".join(parts)).split("\0"):
        starts = True
        for line in block.split("\n"):
            # "Drop it! - I'm dropping it." is two speakers on one line.
            for position, line in enumerate(re.split(r"(?<=[.!?…\"”])\s+(?=[-–](?![-–])\s?[A-Z\"“])", line)):
                line = re.sub(r"\s+", " ", line).strip()
                if not line:
                    continue
                dash, ended = _DASH.match(line), bool(turns) and bool(_ENDED.search(turns[-1][-1]))
                words = line[dash.end():] if dash else line
                spaced = bool(dash) and dash.group().endswith(" ")
                dashed = dashed or (not turns and spaced)
                if not turns or starts or position or (dash and (ended or dashed and spaced or not re.match(r"[a-z\d]", words))) \
                        or (names and ended and _NAMED.match(line)):
                    turns.append([words])
                elif dash and not spaced:                 # "anti / -winger" is one word
                    turns[-1][-1] += line
                else:
                    turns[-1].append(line)
                starts = False
                if not turns[-1][-1]:                  # a dash with nothing after it
                    turns[-1].pop()
                    if not turns[-1]:
                        turns.pop()
    return turns


def shown_together(texts: list[str]) -> str:
    """One card: a line for each speaker when there are several, and no other line break."""
    return "\n".join(f"- {text}" for text in texts) if len(texts) > 1 else "".join(texts)


def on_one_card(one: dict, two: dict) -> bool:
    """Whether the subtitles show these lines together, as the words of two different people."""
    return bool(set(one.get("shared_cards") or []) & set(two.get("shared_cards") or []))


def within_film(cards: list[dict], duration: float) -> list[dict]:
    """Leave out cards after the end of the video, such as the credits of a longer version."""
    return [{**card, "end": min(float(card["end"]), duration)} for card in cards
            if min(float(card["end"]), duration) - float(card["start"]) >= .5 * (float(card["end"]) - float(card["start"])) > 0]


def clean_cards(source: Path) -> list[dict]:
    """The cards of a subtitle file, in which a line break always means another speaker. Times and sound notes stay."""
    cards = []
    for match in _CARD.finditer(read_text(source)):
        turns = [" ".join(_uncapitalise_wraps(lines)) for lines in speaker_turns(match.group(3))]
        if turns:
            cards.append({"start": timestamp(match.group(1)), "end": timestamp(match.group(2)), "text": shown_together(turns)})
    return cards


def same_words(cards: list[dict], source: Path) -> bool:
    """Whether rewritten cards still have every letter and digit of the file they came from."""
    def letters(texts) -> str:
        return "".join(re.sub(r"[\W_]+", "", _TAG.sub("", text)) for text in texts).lower()
    return letters(card["text"] for card in cards) == letters(
        _with_line_breaks(match.group(3)) for match in _CARD.finditer(read_text(source)))


def parse_srt(path: Path) -> list[dict]:
    content = read_text(path)
    cues = []
    matches = list(_CARD.finditer(content))
    for number, match in enumerate(matches):
        start, end = timestamp(match.group(1)), timestamp(match.group(2))
        raw = _TAG.sub("", html.unescape(match.group(3)))
        if (number < 3 or number >= len(matches) - 4) and _CREDIT.search(raw):
            continue
        annotations = re.findall(r"\[([^\]]+)\]", raw)
        values = []
        for turn in speaker_turns(match.group(3)):
            text = re.sub(r"\[[^\]]*\]|\([^)]*\)|(?m:^\s*\*[^*\n]+\*\s*$)", "", "\n".join(turn))
            # A scanned "1" is often followed by a stray space: "1 50 miles".
            text = re.sub(r"(?<![\d.,])1 (?=\d{1,3}\b(?! \d))", "1", text)
            lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
            lines = [line for line in lines if re.search(r"\w", line)]      # drops lone "##" and "♪"
            if value := " ".join(_uncapitalise_wraps(lines)).strip(" -–—"):
                values.append(value)
        multi = len(values) > 1
        for position, value in enumerate(values):
            sung = bool(SONG_MARK.search(value))
            speaker = None
            label = re.match(r"^([A-Z][A-Z0-9 _.'-]{1,28}):\s*(.+)$", value)
            if label:
                speaker, value = label.group(1).title(), label.group(2)
            text = clean_text(value)
            if text:
                cues.append({"start": start, "end": end, "text": text,
                             "subtitle_speaker_hint": speaker,
                             "card_speaker_index": position if multi else 0,
                             "simultaneous_card": multi,
                             "nonverbal_annotations": annotations,
                             **({"keep_original": True} if sung else {})})
    return cues


def clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"\{\\[^}]+\}", "", value)
    value = SONG_MARK.sub(" ", html.unescape(value).replace("\n", " "))
    value = re.sub(r"\s+", " ", value).strip(" -–—")
    return value


def timestamp(value: str) -> float:
    hours, minutes, seconds = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def write_srt(cues: list[dict], output: Path) -> None:
    blocks = []
    for index, cue in enumerate(cues, 1):
        blocks.append(f"{index}\n{format_timestamp(cue['start'])} --> {format_timestamp(cue['end'])}\n{cue['text']}\n")
    output.write_text("\n".join(blocks), encoding="utf-8")


def format_timestamp(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def looks_english(cues: list[dict], language: str | None = None) -> bool:
    if (language or "").lower() in ENGLISH_CODES:
        return True
    sample = " ".join(item["text"] for item in cues[:80]).lower()
    words = re.findall(r"[a-z']+", sample)
    if not words:
        return False
    common = {"the", "a", "to", "and", "you", "i", "is", "it", "of", "that", "we", "in", "this", "what", "me", "my", "for", "on"}
    ascii_ratio = sum(char.isascii() for char in sample) / max(1, len(sample))
    return ascii_ratio > 0.93 and sum(word in common for word in words) >= max(2, len(words) // 35)


def _plain_word(value: str) -> str:
    return re.sub(r"[^\w]", "", str(value).lower())


def _share_card(tokens: list[str], spoken: list[tuple[str, int]], owners: list[tuple[int, float]]) -> list[int]:
    """Decide which speech cue says each word of one subtitle card.

    ``spoken`` holds the recognised words near the card as (word, cue index); ``owners``
    the overlapping cues in order with their overlap in seconds.
    """
    matcher = difflib.SequenceMatcher(None, [_plain_word(t) for t in tokens], [word for word, _ in spoken], autojunk=False)
    assigned: list[int | None] = [None] * len(tokens)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            if _plain_word(tokens[block.a + offset]):
                assigned[block.a + offset] = spoken[block.b + offset][1]
    known = [(position, cue) for position, cue in enumerate(assigned) if cue is not None]
    if not known:
        # Paraphrased beyond recognition: divide by speaking time, breaking at punctuation if close.
        total, shares, start = sum(seconds for _, seconds in owners), [], 0
        for order, (cue, seconds) in enumerate(owners):
            remaining = len(tokens) - start
            count = remaining if order == len(owners) - 1 else round(len(tokens) * seconds / max(total, .001))
            stop = min(len(tokens), start + count)
            if order < len(owners) - 1:
                stop = next((i + 1 for i in sorted(range(start, len(tokens)), key=lambda i: abs(i + 1 - stop))
                             if abs(i + 1 - stop) <= 2 and tokens[i][-1] in ".!?,;:…"), stop)
            shares += [cue] * (stop - start)
            start = stop
        return shares
    result = []
    for position in range(len(tokens)):
        before = next((item for item in reversed(known) if item[0] <= position), None)
        after = next((item for item in known if item[0] >= position), None)
        if before is None or after is None or before[1] == after[1]:
            result.append((before or after)[1])
        else:
            # An unrecognised word between two cues belongs before the sentence break, else to the earlier cue.
            gap = tokens[before[0]:position]
            result.append(after[1] if any(token[-1] in ".!?…" for token in gap) else before[1])
    return result


def _look_alike(word: str) -> str:
    """Collapse characters that scanners confuse, so "I'II" and "I'll" compare equal."""
    word = re.sub(r"[^\w|]", "", str(word))
    for wrong, right in (("rn", "m"), ("vv", "w")):
        word = word.replace(wrong, right)
    return re.sub(r"[Il1|]", "i", re.sub(r"[O0]", "o", word)).lower()


def repair_from_speech(tokens: list[str], spoken: list[str]) -> list[str]:
    """Fix scanning errors in subtitle words using the words actually heard at that moment.

    Only spelling-equivalent fixes are made ("a way" -> "away", "I'II" -> "I'll").  Where the
    subtitle and the recogniser really disagree, the subtitle wins.
    """
    label = re.match(r"^[A-Z][\w.']*:$", tokens[0]) if tokens else None
    if label and len(tokens) > 2 and spoken and _plain_word(tokens[0]) not in {_plain_word(word) for word in spoken}:
        tokens = tokens[1:]                       # "Marge: Look out" names the speaker
    result: list[str] = []
    matcher = difflib.SequenceMatcher(None, [_plain_word(t) for t in tokens], [_plain_word(w) for w in spoken], autojunk=False)
    for kind, a, b, c, d in matcher.get_opcodes():
        written, heard = tokens[a:b], spoken[c:d]
        if kind == "replace" and len(written) > len(heard):
            position = 0
            for word in heard:                    # rejoin words the scanner split
                size = next((n for n in range(2, len(written) - position + 1)
                             if _plain_word("".join(written[position:position + n])) == _plain_word(word)), 0)
                if size:
                    first, *rest = written[position:position + size]
                    written[position:position + size] = [first + "".join(rest)]
                position += 1
        elif kind == "replace" and len(written) == len(heard):
            for index, (wrong, right) in enumerate(zip(written, heard)):
                if _look_alike(wrong) == _look_alike(right):
                    head, tail = re.match(r"^\W*", wrong).group(), re.search(r"[^\w|]*$", wrong).group()
                    written[index] = head + re.sub(r"^\W+|\W+$", "", right) + tail
        result += written
    return result


def assign_subtitles_to_speech(cards: list[dict], cues: list[dict]) -> None:
    """Give each speech cue the subtitle words it actually speaks (in place).

    One card often spans two speech cues, and one cue often spans two cards.  Every
    subtitle word goes to exactly one cue, so no line is translated and voiced twice.
    A cue that no subtitle word belongs to keeps its recognised text.
    """
    pieces: dict[int, list[tuple[float, int, str]]] = {}
    sung: dict[int, set[bool]] = {}
    for order, card in enumerate(cards):
        start, end = float(card["start"]), float(card["end"])
        owners = [(index, min(end, float(cue["end"])) - max(start, float(cue["start"]))) for index, cue in enumerate(cues)]
        owners = [(index, overlap) for index, overlap in owners if overlap > .05]
        tokens = str(card["text"]).split()
        if not owners or not tokens:
            continue
        nearby = [(str(word.get("word", "")), index) for index, _ in owners for word in cues[index].get("words") or []
                  if start - .6 <= (float(word["start"]) + float(word["end"])) / 2 <= end + .6]
        nearby = [item for item in nearby if _plain_word(item[0])]
        tokens = repair_from_speech(tokens, [word for word, _ in nearby])
        if len(owners) == 1:
            shares = [owners[0][0]] * len(tokens)
        else:
            spoken = [(_plain_word(word), index) for word, index in nearby]
            shares = None
            if card.get("simultaneous_card"):
                # "- Hi. / - Hello." are two speakers' whole lines: never divide one between cues.
                wanted = {_plain_word(token) for token in tokens}
                score = lambda index: sum(1 for word, cue in spoken if cue == index and word in wanted)
                fallback = min(int(card.get("card_speaker_index", 0)), len(owners) - 1)
                best = max(range(len(owners)), key=lambda i: (score(owners[i][0]), i == fallback))
                shares = [owners[best][0]] * len(tokens)
            shares = shares or _share_card(tokens, spoken, owners)
        for index in dict.fromkeys(shares):
            text = " ".join(token for token, owner in zip(tokens, shares) if owner == index)
            pieces.setdefault(index, []).append((start, order, text))
            sung.setdefault(index, set()).add(bool(card.get("keep_original")))
    for index, found in pieces.items():
        evidence = " ".join(text for _, _, text in sorted(found))
        cues[index]["subtitle_source_evidence"] = evidence
        cues[index]["source"] = evidence
        if sung[index] == {True}:
            cues[index]["keep_original"] = True      # singing stays in the original language
