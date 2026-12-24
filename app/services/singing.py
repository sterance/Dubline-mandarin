from __future__ import annotations

"""Finds songs by listening, so sung lines can keep the original performance.

Uses a small AudioSet classifier (CED-mini, sherpa-onnx) on the CPU: roughly 25 seconds for
a 22-minute episode.  Runs as its own process:
    python -m app.services.singing --install MODEL_DIR
    python -m app.services.singing --audio FILE --model MODEL_DIR --output scores.json
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ARCHIVE = "sherpa-onnx-ced-mini-audio-tagging-2024-04-19"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/{ARCHIVE}.tar.bz2"
SHA256 = "bec8bfa0af2c20ec3a9e7c6dd6c92d0fb6e96d6b25370ebe7a48e7283a60a02c"
FILES = ("model.int8.onnx", "class_labels_indices.csv")

SINGING = {"Singing", "Choir", "Chant", "Male singing", "Female singing", "Child singing", "Rapping",
           "Vocal music", "Song", "A capella"}
SPEECH = {"Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
          "Conversation", "Narration, monologue"}
WINDOW, HOP = 3.0, 1.0
# Measured: speech, also over instrumental music, scores singing below .02; songs .03-.28.
CLEAR, FAINT = .03, .008
MAX_SPEECH = .25          # someone talking over a song still scores well above this as speech


def is_installed(model_dir: Path) -> bool:
    return all((model_dir / name).is_file() for name in FILES)


def install(model_dir: Path) -> None:
    import io
    import tarfile
    import urllib.request
    if is_installed(model_dir):
        return
    with urllib.request.urlopen(URL, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("The song detector download failed its integrity check")
    model_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as archive:
        for name in FILES:
            (model_dir / name).write_bytes(archive.extractfile(f"{ARCHIVE}/{name}").read())


def score_audio(audio: Path, model_dir: Path) -> list[tuple[float, float, float]]:
    """(window centre, singing, speech) once a second."""
    import numpy as np
    import sherpa_onnx
    import soundfile as sf
    tagger = sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(
        model=sherpa_onnx.AudioTaggingModelConfig(ced=str(model_dir / FILES[0]), num_threads=4),
        labels=str(model_dir / FILES[1]), top_k=527))
    scores = []
    with sf.SoundFile(audio) as reader:
        rate, total = reader.samplerate, len(reader)
        length = round(WINDOW * rate)
        for start in range(0, max(1, total - length // 2), round(HOP * rate)):
            reader.seek(start)
            samples = reader.read(length, dtype="float32", always_2d=True).mean(axis=1)
            if len(samples) < rate // 2:
                break
            stream = tagger.create_stream()
            stream.accept_waveform(rate, np.ascontiguousarray(samples))
            found = {event.name: event.prob for event in tagger.compute(stream)}
            scores.append((round((start + len(samples) / 2) / rate, 2),
                           round(max(found.get(name, 0.0) for name in SINGING), 4),
                           round(max(found.get(name, 0.0) for name in SPEECH), 4)))
    return scores


def music_marks(srt: Path) -> list[tuple[float, float]]:
    """Times where the subtitles themselves say someone is singing."""
    from app.services.subtitles import SONG_MARK, read_text, timestamp
    marks = []
    for block in re.split(r"\n\s*\n", read_text(srt)):
        times = re.search(r"(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)", block)
        if times and (re.search(r"[\[(][^\])]*\bsing(?:s|ing)?\b[^\])]*[\])]", block, re.I)
                      or any(SONG_MARK.search(line) and re.search(r"\w", re.sub(r"\[[^\]]*\]", "", line))
                             for line in block[times.end():].splitlines())):
            marks.append((timestamp(times.group(1)), timestamp(times.group(2))))
    return marks


def song_regions(scores: list[tuple[float, float, float]], marks: list[tuple[float, float]] = ()) -> list[tuple[float, float]]:
    """Clear singing, extended outward while fainter singing continues (half-spoken verses)."""
    half = WINDOW / 2
    sung = []
    for index, (time, _, speech) in enumerate(scores):
        near = scores[max(0, index - 1):index + 2]
        level = sum(item[1] for item in near) / len(near)
        marked = any(start - 1 <= time <= end + 1 for start, end in marks)
        seed = marked or (level >= CLEAR and speech < MAX_SPEECH)
        sung.append((time, seed, level >= FAINT))
    regions: list[list[float]] = []
    for index, (time, seed, _) in enumerate(sung):
        if not seed:
            continue
        low = high = index
        for step in (-1, 1):
            edge, cursor = index, index + step
            while 0 <= cursor < len(sung) and abs(sung[cursor][0] - sung[edge][0]) <= 5:
                if sung[cursor][1] or sung[cursor][2]:
                    edge = cursor
                cursor += step
            low, high = (edge, high) if step < 0 else (low, edge)
        start, end = max(0.0, sung[low][0] - half), sung[high][0] + half
        if regions and start <= regions[-1][1] + 2:
            regions[-1][1] = max(regions[-1][1], end)
        else:
            regions.append([start, end])
    return [(round(a, 2), round(b, 2)) for a, b in regions if b - a >= 4]


def mark_sung_cues(cues: list[dict], regions: list[tuple[float, float]]) -> int:
    """Flag cues that lie mostly inside a song; returns how many were newly flagged."""
    count = 0
    for cue in cues:
        start, end = float(cue["start"]), float(cue["end"])
        covered = sum(max(0.0, min(end, b) - max(start, a)) for a, b in regions)
        if covered >= .6 * max(.1, end - start) and not cue.get("keep_original"):
            cue["keep_original"] = True
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.install:
        install(args.install)
        print("Song detector ready")
        return
    args.output.write_text(json.dumps(score_audio(args.audio, args.model)), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
