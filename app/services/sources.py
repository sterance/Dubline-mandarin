from __future__ import annotations

"""Which videos can be dubbed, and where their subtitles are. Bazarr names them: "Film.mkv" has "Film.en.srt"."""

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.services.file_dialog import VIDEO_TYPES
from app.services.subtitles import audio_streams, probe_media


def subtitles_for(video: Path) -> Path:
    """Where the English subtitles of this video belong, whether they are there or not."""
    return video.with_name(f"{video.stem}.en.srt")


def _dubbed(video: Path) -> bool | None:
    """Whether an approved dub is already in the video; None when the video cannot be read."""
    try:
        return any("AI Dub" in stream["title"] for stream in audio_streams(probe_media(video)))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None


def pairs_in(folder: Path, already_queued: set[str]) -> tuple[list[Path], dict[str, list[Path]]]:
    """The videos in a folder and its subfolders that can be dubbed, and the others by the reason they cannot."""
    videos, left_out = [], {"no .en.srt file": [], "already in the project list": [], "already dubbed": [], "unreadable": []}
    for place, _, names in os.walk(folder.resolve()):
        present = {name.casefold() for name in names}
        for video in (Path(place, name) for name in names if Path(name).suffix.lower() in VIDEO_TYPES):
            if subtitles_for(video).name.casefold() not in present:
                left_out["no .en.srt file"].append(video)
            elif os.path.normcase(video) in already_queued:
                left_out["already in the project list"].append(video)
            else:
                videos.append(video)
    # Episode 2 comes before episode 10.
    videos.sort(key=lambda path: [(part.isdigit(), int(part) if part.isdigit() else 0, part)
                                  for part in re.split(r"(\d+)", str(path).casefold())])
    with ThreadPoolExecutor(8) as readers:
        dubbed = list(readers.map(_dubbed, videos))
    left_out["already dubbed"] = [video for video, done in zip(videos, dubbed) if done]
    left_out["unreadable"] = [video for video, done in zip(videos, dubbed) if done is None]
    return [video for video, done in zip(videos, dubbed) if done is False], {why: found for why, found in left_out.items() if found}
