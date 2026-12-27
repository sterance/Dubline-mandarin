from __future__ import annotations

"""Removes a finished run from this PC. The person's own video and subtitles, and network drives, are never touched."""

import glob
import shutil
from pathlib import Path

from app.services import output as saving


class CannotRemove(RuntimeError):
    """A reason the person can act on."""


def removable(job: dict) -> bool:
    """Cancelled, failed, rejected, or completed: its dub has been added to the video. A dub nobody decided about yet is not."""
    return job.get("status") in {"cancelled", "error"} or (
        job.get("status") == "complete" and (job.get("review") or {}).get("state") in {"rejected", "added"})


def _in_output_folder(job: dict, other_jobs: list[dict]) -> list[Path]:
    """What this run saved in the output folder: its performance logs, and a dub that could not be recycled earlier."""
    options = job.get("options") or {}
    root = Path(options.get("output_dir") or saving.output_folder())
    if not saving.has_recycle_bin(root):                 # a network drive
        return []
    names = f"{glob.escape(Path(job['filename']).stem)}.*.{job['id'][:6]}"
    found = [path for kind in ("json", "txt") for path in (root / "performance-logs").glob(f"{names}.{kind}")]
    dub = Path(job.get("output_path") or "")
    # A later dub of the same video may have been given the same name, so it has to be this run's own.
    if (dub.is_file() and dub.resolve().is_relative_to(root.resolve()) and dub.stat().st_size == job.get("output_size")
            and not any(other.get("output_path") == job["output_path"] for other in other_jobs)):
        found.append(dub)
    return found


def remove_files(job: dict, data: Path, other_jobs: list[dict]) -> None:
    folder = data / "jobs" / job["id"]
    try:
        for path in _in_output_folder(job, other_jobs):
            path.unlink(missing_ok=True)
        if folder.is_dir():
            shutil.rmtree(folder)
    except OSError as exc:
        name = Path(exc.filename).name if exc.filename else folder.name
        raise CannotRemove(f"{job['filename']} was not trashed completely because {name} is in use. Try again in a moment") from exc
