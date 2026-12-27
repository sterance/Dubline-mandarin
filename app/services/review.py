from __future__ import annotations

"""What happens to a finished dub: watch it, then reject it or add it to the original video.

A finished dub is "pending": one video in the output folder with the dub as its only sound and
the study subtitles as separate tracks. Approving it converts the dub from its lossless master to
the format of the original soundtrack, then has MKVToolNix add it and the subtitles to a copy of
the original. The original is removed only when that file passes every check and the person confirms.
"""

import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from app.config import settings
from app.services import mandarin, output as saving, subtitle_sync
from app.services.languages import iso2
from app.services.qc import DUB_TRACK_MARKER
from app.services.subtitles import (clean_cards, looks_english, media_duration, normalize_sidecar, parse_srt, probe_media, same_words, within_film,
                                    write_srt)

# Export name, and what the track is called in players.
STUDY_TRACKS = (("study", "Hanzi + Pinyin + English"), ("pinyin", "Hanzi + Pinyin"), ("srt", "Hanzi"), ("pinyin_only", "Pinyin"))
PLAYS_IN_BROWSERS = {"h264", "vp9", "av1"}


class CannotMerge(RuntimeError):
    """A reason the person can act on; the original has not been touched."""


def subtitle_tracks(exports: dict, target_language: str) -> list[tuple[str, str, Path]]:
    names = STUDY_TRACKS if mandarin.is_mandarin(target_language) else (("srt", target_language),)
    return [(kind, name, Path(exports[kind])) for kind, name in names if exports.get(kind) and Path(exports[kind]).is_file()]


# --- the pending video ----------------------------------------------------------------------

def make_pending(run: Callable, source: Path, audio: Path, exports: dict, output: Path, target_language: str,
                 video_override: Path | None = None) -> None:
    """The picture with the dub as its only sound and each kind of subtitle as its own track."""
    tracks, language = subtitle_tracks(exports, target_language), iso2(target_language)
    inputs = ["-i", str(video_override or source), "-i", str(audio), *(part for _, _, path in tracks for part in ("-i", str(path)))]
    maps = ["-map", "0:V:0?", "-map", "1:a:0", *(part for order in range(len(tracks)) for part in ("-map", f"{order + 2}:s:0"))]
    labels = ["-metadata:s:a:0", f"language={language}", "-metadata:s:a:0", f"title={target_language} {DUB_TRACK_MARKER}",
              "-disposition:a:0", "default"]
    for order, (_, name, _) in enumerate(tracks):
        labels += [f"-metadata:s:s:{order}", f"language={language}", f"-metadata:s:s:{order}", f"title={name}",
                   f"-disposition:s:{order}", "0" if order else "default"]
    run("ffmpeg", "-y", "-v", "error", *inputs, *maps, "-map_metadata", "-1", "-map_chapters", "-1",
        "-c", "copy", "-c:s", "srt", *labels, str(output))


def pending_problems(path: Path, subtitles: int) -> list[str]:
    kinds = [item.get("codec_type") for item in probe_media(path).get("streams", [])]
    wanted = {"video": 1, "audio": 1, "subtitle": subtitles}
    return [f"the pending video has {kinds.count(kind)} {kind} track(s) instead of {count}"
            for kind, count in wanted.items() if kinds.count(kind) != count]


def make_preview(pending: Path, output: Path, progress: Callable[[float], None]) -> None:
    """The same picture and sound in a file every browser plays; browsers cannot open most MKV files."""
    probe = probe_media(pending)
    video = next((item for item in probe["streams"] if item.get("codec_type") == "video"), {})
    length = float(probe.get("format", {}).get("duration") or 0)
    if video.get("codec_name") in PLAYS_IN_BROWSERS and video.get("pix_fmt") in {"yuv420p", "yuvj420p"}:
        picture = ["-c:v", "copy"]
    else:
        picture = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-vf", "scale=-2:'min(720,ih)'"]
    _ffmpeg("the preview could not be made", length, progress, output, "-i", str(pending), "-map", "0:V:0?", "-map", "0:a:0",
            *picture, "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart")


def _ffmpeg(problem: str, length: float, progress: Callable[[float], None], output: Path, *arguments: str) -> None:
    """Write ``output``, reporting progress through ``length`` seconds. A failure leaves no file behind."""
    process = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-progress", "pipe:1", *arguments, str(output)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    notes = []
    try:
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit() and length:
                progress(min(1.0, int(value) / 1e6 / length))
            elif not value:
                notes.append(line.strip())
        if process.wait():
            raise RuntimeError(f"{problem}: " + " ".join(notes)[-300:])
    except BaseException:
        process.kill(); process.wait()
        output.unlink(missing_ok=True)
        raise


# --- the dub in the format of the original soundtrack ---------------------------------------

LOSSY = {"aac": "aac", "ac3": "ac3", "eac3": "eac3", "dts": "dca", "mp3": "libmp3lame", "mp2": "mp2", "opus": "libopus", "vorbis": "libvorbis"}
LOSSLESS = {"flac": "flac", "alac": "alac", "pcm_s16le": "pcm_s16le", "pcm_s24le": "pcm_s24le"}
CODEC_NAMES = {"aac": "AAC", "ac3": "Dolby Digital", "eac3": "Dolby Digital Plus", "dts": "DTS", "mp3": "MP3", "mp2": "MP2", "opus": "Opus",
               "vorbis": "Vorbis", "flac": "FLAC", "alac": "ALAC", "pcm_s16le": "PCM 16-bit", "pcm_s24le": "PCM 24-bit"}


def _bit_rate(path: Path, stream: dict) -> int:
    """Many MKV files do not say how large a track is; then its packets are added up."""
    tags = {key.upper(): value for key, value in stream.get("tags", {}).items()}
    for value in (stream.get("bit_rate"), tags.get("BPS"), tags.get("BPS-ENG")):
        if str(value or "").isdigit() and int(value):
            return int(value)
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(stream["index"]), "-show_entries", "packet=size,duration_time",
                           "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    size = seconds = 0.0
    for line in done.stdout.splitlines():
        try:
            duration, amount = line.split(",")[:2]
            seconds += float(duration); size += int(amount)
        except ValueError:
            continue
    if not size or not seconds:
        raise CannotMerge("The quality of the original soundtrack could not be read")
    return round(size * 8 / seconds)


def sound_format(original: Path, track: int | None, dub_channels: int) -> dict:
    """How to store the dub so that it matches the original's audio track (``track`` is its stream number)."""
    audio = [item for item in probe_media(original).get("streams", []) if item.get("codec_type") == "audio"]
    stream = next((item for item in audio if item["index"] == track), audio[0] if audio else None)
    if stream is None:
        return {"codec": "flac", "rate": 48000, "channels": dub_channels, "arguments": ["-c:a", "flac"], "label": "FLAC"}
    codec, profile = str(stream.get("codec_name")), str(stream.get("profile") or "")
    rate, channels = int(stream.get("sample_rate") or 48000), min(int(stream.get("channels") or 2), dub_channels)
    if codec == "dts" and profile not in ("DTS", "DTS-ES", "DTS 96/24"):
        codec = "lossless DTS"
    if codec not in LOSSY:                      # lossless, or a format nothing here can write: lose nothing
        codec = codec if codec in LOSSLESS else "flac"
        arguments = ["-c:a", LOSSLESS[codec]]
        size = ""
    else:
        if codec in ("ac3", "eac3", "dts"):     # the most these encoders can write
            rate, channels = min(rate, 48000), min(channels, 6)
        bit_rate = round(_bit_rate(original, stream) * channels / max(channels, int(stream.get("channels") or channels)))
        if "HE-AAC" in profile:
            bit_rate *= 2                       # plain AAC needs about twice the size to sound the same
        arguments = ["-c:a", LOSSY[codec], "-b:a", str(bit_rate), *(("-strict", "-2") if codec == "dts" else ())]
        if codec == "dts":                      # FFmpeg's DTS encoder delays the sound by this much without saying so
            arguments += ["-af", f"aresample={rate},atrim=start_sample=512,asetpts=PTS-STARTPTS"]
        size = f", {round(bit_rate / 1000)} kb/s"
    layout = {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(channels, f"{channels} channels")
    return {"codec": codec, "rate": rate, "channels": channels, "arguments": arguments,
            "label": f"{CODEC_NAMES[codec]}, {layout}, {rate / 1000:g} kHz{size}"}


def convert_dub(pending: Path, wanted: dict, output: Path, progress: Callable[[float], None]) -> None:
    """The dub's lossless master as one audio track in the wanted format."""
    probe = probe_media(pending)
    title = next((item.get("tags", {}).get("title", "") for item in probe["streams"] if item.get("codec_type") == "audio"), "")
    _ffmpeg("the dub could not be converted to the original's audio format", float(probe.get("format", {}).get("duration") or 0), progress, output,
            "-i", str(pending), "-map", "0:a:0", "-map_metadata:g", "-1", "-map_chapters", "-1", *wanted["arguments"], "-ar", str(wanted["rate"]),
            "-ac", str(wanted["channels"]), "-metadata:s:a:0", "title=" + title.replace(DUB_TRACK_MARKER, "AI Dub"), "-f", "matroska")


def same_sound(one: Path, two: Path, track: int) -> bool:
    """Whether audio ``track`` of ``two`` sounds like the first of ``one``, at the same moments throughout."""
    import numpy as np
    heard = []
    for path, number in ((one, 0), (two, track)):
        done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:a:{number}", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                              capture_output=True)
        heard.append(np.frombuffer(done.stdout[:len(done.stdout) // 2 * 2], dtype=np.int16))
    length = min(map(len, heard))
    if not length or max(map(len, heard)) - length > 1600:        # a fifth of a second
        return False
    products = np.zeros(3)
    for start in range(0, length, 8000 * 60):
        a, b = (sound[start:start + 8000 * 60][:length - start].astype(np.float64) for sound in heard)
        products += (a @ b, a @ a, b @ b)
    return bool(products[0] > .8 * np.sqrt(products[1] * products[2]) > 0)


# --- adding the dub to the original ---------------------------------------------------------

def mkvmerge() -> str:
    found = settings.mkvtoolnix_dir / "mkvmerge.exe"
    program = str(found) if found.is_file() else shutil.which("mkvmerge")
    if not program:
        raise CannotMerge("MKVToolNix is missing. Run setup.ps1 -OnlyMkvToolNix in the Dubline folder, then approve again")
    return program


def subtitle_charset(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "UTF-16"
    try:
        raw.decode("utf-8-sig")
        return "UTF-8"
    except UnicodeDecodeError:
        return "CP1252"


def tidy_subtitles(original: Path, folder: Path, duration: float) -> Path:
    """The original subtitles with a line break only where the speaker changes, timed to this video.

    Where the dub had to correct the file's times, the same correction is used here. The file itself is
    not touched, and one whose words would not survive exactly is used as it is.
    """
    readable = normalize_sidecar(original, folder / "original-subtitles-converted.srt")
    cards = clean_cards(readable)
    if not cards or not same_words(cards, readable):
        return original
    report = folder / subtitle_sync.REPORT
    if report.is_file():
        cards = subtitle_sync.retime(cards, json.loads(report.read_text(encoding="utf-8")))
    cards = within_film(cards, duration)                  # a card after the end would make the video longer
    if not cards:
        return original
    tidy = folder / "original-subtitles.srt"
    write_srt(cards, tidy)
    return tidy


def _tracks(program: str, path: Path) -> list[dict]:
    done = subprocess.run([program, "--ui-language", "en", "-J", str(path)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        info = json.loads(done.stdout)
    except ValueError:
        info = {}
    if not info.get("container", {}).get("supported"):
        raise CannotMerge(f"MKVToolNix cannot read {path.name}")
    return info["tracks"]


def merge(original: Path, pending: Path, sound: Path, english: Path, output: Path, progress: Callable[[float], None]) -> None:
    """Copy every track of the original, then the dub from ``sound``, the source subtitles and the generated ones."""
    program = mkvmerge()
    first, dub = _tracks(program, original), _tracks(program, pending)
    order = [(0, item["id"]) for kind in ("video", "audio") for item in first if item["type"] == kind]
    order += [(3, 0)]
    order += [(0, item["id"]) for item in first if item["type"] not in ("video", "audio")]
    order += [(1, 0)] + [(2, item["id"]) for item in dub if item["type"] == "subtitles"]
    language = "eng" if looks_english(_cards_of(english)) else "und"
    not_default = [part for item in dub if item["type"] == "subtitles" for part in ("--default-track-flag", f"{item['id']}:0")]
    process = subprocess.Popen(
        [program, "--ui-language", "en", "--output-charset", "UTF-8", "--gui-mode", "-o", str(output),
         str(original),
         "--sub-charset", f"0:{subtitle_charset(english)}", "--language", f"0:{language}",
         "--track-name", "0:" + ("English (original)" if language == "eng" else "Original"), "--default-track-flag", "0:0", str(english),
         "--no-video", "--no-audio", "--no-chapters", "--no-global-tags", "--no-attachments", *not_default, str(pending),
         "--no-global-tags", "--default-track-flag", "0:0", str(sound),
         "--track-order", ",".join(f"{file}:{track}" for file, track in order)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    notes = []
    for line in process.stdout:
        if found := re.match(r"#GUI#progress (\d+)%", line):
            progress(int(found.group(1)) / 100)
        elif found := re.match(r"#GUI#(?:error|warning) (.+)", line):
            notes.append(found.group(1).strip())
    if process.wait() not in (0, 1):            # 1 means it finished with warnings; the checks below decide
        raise CannotMerge("MKVToolNix could not write the file: " + (" ".join(notes)[-300:] or "no reason given"))


def _cards_of(path: Path) -> list[dict]:
    if path.suffix.lower() == ".srt":
        return parse_srt(path)
    return [{"text": text} for _, text in _subtitle_cards(path, 1, subtitle_charset(path))[0]]


def _fingerprints(path: Path, kind: str, decoded: bool) -> list[str]:
    """One SHA-256 for each video ("V") or audio ("a") track: of the stored data, or of the decoded result."""
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:{kind}?", *(() if decoded else ("-c", "copy")),
                           *(("-fps_mode", "passthrough") if decoded and kind == "V" else ()), "-f", "streamhash", "-hash", "sha256", "-"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    # "0,v,SHA256=1f0e…" from older FFmpeg, "0,    8501, 1f0e…" from newer.
    return re.findall(r"(?m)^\d+,.*?\b([0-9a-fA-F]{64})\s*$", done.stdout) if not done.returncode else []


def same_tracks(before: list[tuple[Path, int]], after: list[tuple[Path, int]], kind: str) -> bool:
    """Whether the numbered tracks match exactly.

    MKVToolNix may drop padding bytes that carry no picture, so when the stored data differs
    every decoded frame is compared instead.
    """
    for decoded in (False, True):
        known = {path: _fingerprints(path, kind, decoded) for path, _ in (*before, *after)}
        one, two = ([known[path][number] if number < len(known[path]) else None for path, number in side] for side in (before, after))
        if one == two and None not in one:
            return True
    return False


def _subtitle_cards(path: Path, count: int, charset: str | None = None) -> list[list[tuple[float, str]]]:
    """Every card of the last ``count`` subtitle tracks as (start, text)."""
    total = sum(item.get("codec_type") == "subtitle" for item in probe_media(path).get("streams", []))
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / f"{number}.srt" for number in range(count)]
        done = subprocess.run(["ffmpeg", "-y", "-v", "error", *(("-sub_charenc", charset) if charset not in (None, "UTF-8") else ()), "-i", str(path),
                               *(part for number, file in enumerate(files) for part in ("-map", f"0:s:{total - count + number}", "-c:s", "srt", str(file)))],
                              capture_output=True)
        if done.returncode or total < count:
            return []
        result = []
        for file in files:
            cards = []
            for block in re.split(r"\n\s*\n(?=\d+\n)", file.read_text(encoding="utf-8", errors="replace").strip()):
                lines = block.split("\n")
                if len(lines) > 2 and (at := re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", lines[1])):
                    hours, minutes, seconds, millis = map(int, at.groups())
                    cards.append((hours * 3600 + minutes * 60 + seconds + millis / 1000, " ".join(" ".join(lines[2:]).split())))
            result.append(sorted(card for card in cards if card[1]))
        return result


def _same_cards(one: list[tuple[float, str]], two: list[tuple[float, str]]) -> bool:
    return bool(one) and [text for _, text in one] == [text for _, text in two] \
        and all(abs(a - b) < .05 for (a, _), (b, _) in zip(one, two))


def check_merged(original: Path, pending: Path, sound: Path, wanted: dict, english: Path, merged: Path,
                 progress: Callable[[float], None]) -> list[dict]:
    """Compare the new file with everything that went into it. Nothing is assumed from the merge having finished."""
    checks: list[dict] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})
        progress(len(checks) / 7)

    old, dub, new = probe_media(original), probe_media(pending), probe_media(merged)

    def count(probe: dict, kind: str) -> int:
        return sum(item.get("codec_type") == kind and not item.get("disposition", {}).get("attached_pic") for item in probe.get("streams", []))

    videos, audios, subtitles, added = count(old, "video"), count(old, "audio"), count(old, "subtitle"), count(dub, "subtitle")
    check("The picture is identical to the original",
          videos and count(new, "video") == videos
          and same_tracks([(original, n) for n in range(videos)], [(merged, n) for n in range(videos)], "V"))
    check(f"All {audios} original audio track(s) are there and identical",
          same_tracks([(original, n) for n in range(audios)], [(merged, n) for n in range(audios)], "a"))
    check("The dub is the last audio track",
          count(new, "audio") == audios + 1 and same_tracks([(sound, 0)], [(merged, audios)], "a") and same_sound(pending, merged, audios))
    added_sound = [item for item in new["streams"] if item.get("codec_type") == "audio"][-1:]
    check(f"The dub has the original's audio format ({wanted['label']})",
          [(item["codec_name"], int(item["sample_rate"]), item["channels"]) for item in added_sound]
          == [(wanted["codec"], wanted["rate"], wanted["channels"])])
    cards = _subtitle_cards(merged, added + 1)
    source = _subtitle_cards(english, 1, subtitle_charset(english))
    generated = _subtitle_cards(pending, added)
    check(f"All {added + 1} new subtitle tracks are there, with every line",
          added and len(cards) == added + 1 and all(_same_cards(a, b) for a, b in zip([*source, *generated], cards, strict=True)))
    check("Everything else in the original was kept (chapters, attachments, other subtitles)",
          count(new, "subtitle") == subtitles + added + 1 and count(new, "attachment") >= count(old, "attachment")
          and [round(float(item["start_time"]), 1) for item in new.get("chapters", [])]
          == [round(float(item["start_time"]), 1) for item in old.get("chapters", [])])
    lengths = [float(item.get("format", {}).get("duration") or 0) for item in (old, new)]
    check("The length is unchanged", lengths[0] and abs(lengths[0] - lengths[1]) < .5)
    return checks


# --- the steps the person takes -------------------------------------------------------------

class Reviewer:
    """Runs the merges one at a time, away from the page and the dubbing worker. Uses no graphics card."""

    def __init__(self, store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="merge")

    def _set(self, job_id: str, **values) -> dict:
        with self.store.lock:
            job = self.store.get_or_404(job_id)
            return self.store.update(job_id, review={**(job.get("review") or {}), **values})

    def _claim(self, job_id: str, expected: str, /, **values) -> dict:
        """Move on from ``expected``, so a second click cannot start the same thing twice."""
        with self.store.lock:
            job = self.store.get_or_404(job_id)
            if (job.get("review") or {}).get("state") != expected:
                raise CannotMerge("This video has already moved on; reload the page")
            if values:
                self._set(job_id, **values)
            return self.store.get_or_404(job_id)

    def recover(self) -> None:
        """A merge that was cut off by closing Dubline goes back to pending."""
        for item in self.store.list_summaries(limit=1000):
            review = item.get("review") or {}
            if review.get("state") == "merging":
                if review.get("merged_file"):
                    Path(review["merged_file"]).unlink(missing_ok=True)
                self._set(item["id"], state="pending", error="Dubline was closed before this finished. Your original was not touched.")

    def approve(self, job_id: str) -> None:
        job = self._claim(job_id, "pending")
        original, pending = Path(job["input_path"]), Path(job.get("output_path") or "")
        if job.get("uploads"):
            raise CannotMerge("This video was sent from another computer, so its original is not here")
        if not pending.is_file():
            raise CannotMerge(f"The pending video is gone: {pending}")
        if not saving.original_is_unchanged(job):
            raise CannotMerge("The original has moved or changed since this dub was made")
        english = next((Path(path) for path in job.get("sidecars", []) if Path(path).is_file()), None)
        if english is None:
            raise CannotMerge("The original subtitle file is gone")
        mkvmerge()
        target = original.with_suffix(".mkv")
        if target != original and target.exists():
            raise CannotMerge(f"{target.name} already exists beside the original")
        merged = original.with_name(f"{original.stem}.with-dub.mkv")
        if merged.exists() and str(merged) != (job.get("review") or {}).get("merged_file"):
            raise CannotMerge(f"{merged.name} already exists beside the original")
        try:
            saving.check_writable(original.parent)
            free = shutil.disk_usage(original.parent).free
        except (OSError, saving.CannotSave) as exc:
            raise CannotMerge(str(exc)) from exc
        needed = original.stat().st_size + pending.stat().st_size
        if free < needed:
            raise CannotMerge(f"The original's drive needs {needed / 1024 ** 3:.1f} GB free, but has {free / 1024 ** 3:.1f} GB")
        self._claim(job_id, "pending", state="merging", error=None, checks=[], merged_file=str(merged), progress=0,
                    step="Converting the dub to the original's audio format")
        track = ((job.get("media") or {}).get("working_audio_stream") or {}).get("index")
        self.pool.submit(self._merge, job_id, original, pending, english, merged, track, Path(job["folder"]) / "dub-as-original.mka")

    def _merge(self, job_id: str, original: Path, pending: Path, english: Path, merged: Path,
               track: int | None, sound: Path) -> None:
        shown = -5.0

        def report(start: float, share: float, step: str) -> Callable[[float], None]:
            def progress(value: float) -> None:
                nonlocal shown
                now = start + share * value
                if now - shown >= 2 or value >= 1:
                    shown = now
                    self._set(job_id, progress=round(now, 1), step=step)
            return progress
        checks: list[dict] = []
        try:
            dub = next((item for item in probe_media(pending).get("streams", []) if item.get("codec_type") == "audio"), None)
            if dub is None:
                raise CannotMerge("The pending video has no dub in it")
            wanted = sound_format(original, track, int(dub["channels"]))
            convert_dub(pending, wanted, sound, report(0, 15, "Converting the dub to the original's audio format"))
            english = tidy_subtitles(english, sound.parent, media_duration(probe_media(original)))
            merge(original, pending, sound, english, merged, report(15, 45, "Adding the dub and subtitles to a copy of the original"))
            checks = check_merged(original, pending, sound, wanted, english, merged, report(60, 40, "Checking the new file against the original"))
            failed = [item["name"] for item in checks if not item["passed"]]
            if failed:
                raise CannotMerge("The new file did not pass these checks, so it was removed: " + "; ".join(failed))
            self._set(job_id, state="merged", progress=100, step="", checks=checks, original=str(original), target=str(original.with_suffix(".mkv")),
                      original_size=original.stat().st_size, merged_size=merged.stat().st_size, merged_fingerprint=saving.fingerprint(merged),
                      original_permanent=not saving.has_recycle_bin(original), pending_permanent=not saving.has_recycle_bin(pending))
            self.store.append_log(job_id, f"Added the dub to a copy of the original as {wanted['label']}; all {len(checks)} checks passed. Waiting for confirmation")
        except Exception as exc:                    # whatever went wrong, the original is still in place
            merged.unlink(missing_ok=True)
            reason = str(exc) if isinstance(exc, CannotMerge) else f"{type(exc).__name__}: {exc}"
            self._set(job_id, state="pending", error=f"{reason}. Your original was not touched.", checks=checks)
            self.store.append_log(job_id, f"The dub was not added to the original: {reason}")
        finally:
            sound.unlink(missing_ok=True)

    def undo(self, job_id: str) -> None:
        """The person said no at the last step: remove the new file and keep the original."""
        job = self._claim(job_id, "merged", state="pending", error=None, checks=[])
        Path(job["review"]["merged_file"]).unlink(missing_ok=True)

    def confirm(self, job_id: str, permanent: bool) -> None:
        """Remove the original and give the checked file its name. The only step that deletes an original."""
        with self.store.lock:
            job = self._claim(job_id, "merged")
            review = job["review"]
            original, merged, target, pending = (Path(value) for value in (review["original"], review["merged_file"], review["target"], job["output_path"]))
            if not merged.is_file() or saving.fingerprint(merged) != review["merged_fingerprint"]:
                raise CannotMerge("The checked file has moved or changed, so nothing was deleted")
            if original.exists():                   # it is already gone when only the renaming failed last time
                if not saving.original_is_unchanged(job):
                    raise CannotMerge("The original has changed since the check, so nothing was deleted")
                if target != original and target.exists():
                    raise CannotMerge(f"{target.name} already exists beside the original, so nothing was deleted")
                if review["original_permanent"] and not permanent:
                    raise CannotMerge("The original's drive has no Recycle Bin. Confirm that it may be deleted permanently")
                try:
                    if review["original_permanent"]:
                        original.unlink()
                    else:
                        saving.recycle(original)
                except (OSError, saving.CannotSave) as exc:
                    raise CannotMerge(f"The original could not be removed, so nothing was changed: {exc}") from exc
            elif target.exists():
                raise CannotMerge(f"{target.name} already exists beside the original")
            try:
                merged.rename(target)
            except OSError as exc:
                raise CannotMerge(f"The original is removed, but {merged.name} could not be renamed: {exc}. Try again") from exc
            self._set(job_id, state="added", error=None)
            self.store.update(job_id, delivered_to=str(target))
            self.store.append_log(job_id, f"Added the dub to {target}; the old original was "
                                          + ("deleted" if review["original_permanent"] else "moved to the Recycle Bin"))
        self._clear(job, pending)

    def reject(self, job_id: str) -> None:
        job = self._claim(job_id, "pending")
        pending = Path(job.get("output_path") or "")
        self._claim(job_id, "pending", state="rejected", error=None)
        self._clear(job, pending)

    def _clear(self, job: dict, pending: Path) -> None:
        """The pending video goes to the Recycle Bin; where there is none it stays, and the page says so."""
        note = None
        if pending.is_file():
            try:
                saving.recycle(pending)
            except (OSError, saving.CannotSave) as exc:
                note = f"The pending video is still in the output folder because {exc}: {pending}"
        self._set(job["id"], note=note)
        try:
            (Path(job["folder"]) / "preview.mp4").unlink(missing_ok=True)
        except OSError:
            pass                                    # a player still has it open; it is only a spare copy
