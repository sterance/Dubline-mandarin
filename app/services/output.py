from __future__ import annotations

"""Where finished dubs are saved: the output folder, beside the original, or in its place."""

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Callable, Literal

from app.config import settings

Mode = Literal["folder", "alongside", "replace"]
MODES = ("folder", "alongside", "replace")
# ".dub." keeps these apart from subtitles the person already has beside the film.
SUBTITLE_EXPORTS = {"srt": "dub.srt", "pinyin": "dub.pinyin.srt", "study": "dub.study.srt"}
_dialog = threading.Lock()


class CannotSave(RuntimeError):
    """A reason the person can act on."""


# --- the output folder ------------------------------------------------------------------

def _preferences() -> Path:
    return settings.dub_workdir / "output-settings.json"


def output_folder() -> Path:
    try:
        chosen = json.loads(_preferences().read_text(encoding="utf-8"))["folder"]
        return Path(chosen)
    except (OSError, ValueError, KeyError, TypeError):
        return settings.dub_delivery_dir or settings.base_dir / "output"


def set_output_folder(folder: Path) -> Path:
    folder = folder.expanduser().resolve()
    check_writable(folder)
    _preferences().write_text(json.dumps({"folder": str(folder)}, ensure_ascii=False), encoding="utf-8")
    return folder


def check_writable(folder: Path) -> None:
    """Find out before an hour of processing, not after it."""
    probe = folder / f".dubline-{uuid.uuid4().hex}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise CannotSave(f"Files cannot be saved in {folder}: {exc.strerror or exc}") from exc


# --- Windows file dialogs ---------------------------------------------------------------

def ask(kind: Literal["media", "folder"], start: Path | None = None) -> list[str]:
    """Show a file dialog on this PC. Runs in its own process because Tk needs a main thread."""
    if not _dialog.acquire(blocking=False):
        raise CannotSave("A file window is already open. It may be behind the browser.")
    try:
        done = subprocess.run([sys.executable, "-m", "app.services.file_dialog", kind, str(start or "")],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode:
            raise CannotSave("Windows could not open a file window: " + done.stderr.strip()[-200:])
        return json.loads(done.stdout or "[]")
    finally:
        _dialog.release()


# --- saving -----------------------------------------------------------------------------

def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "modified": stat.st_mtime_ns}


def original_is_unchanged(job: dict) -> bool:
    try:
        return fingerprint(Path(job["input_path"])) == job.get("original_fingerprint")
    except (OSError, KeyError):
        return False


def _copy(source: Path, target: Path) -> Path:
    """Copy under a temporary name, so a full disk never leaves half a film behind."""
    partial = target.with_name(target.name + ".dubline-part")
    try:
        shutil.copy2(source, partial)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _section_label(options: dict) -> str:
    """Dubs of different sections of one film must not overwrite each other."""
    start, end = options.get("range_start"), options.get("range_end")
    if not start and end is None:
        return ""

    def clock(seconds: float | None) -> str:
        if seconds is None:
            return "end"
        minutes, rest = divmod(round(seconds), 60)
        return f"{minutes // 60}h{minutes % 60:02d}m{rest:02d}s" if minutes >= 60 else f"{minutes}m{rest:02d}s"
    return f".{clock(start or 0)}-{clock(end)}"


def _save_subtitles(exports: dict, folder: Path, stem: str) -> None:
    for kind, suffix in SUBTITLE_EXPORTS.items():
        source = Path(str((exports or {}).get(kind) or ""))
        if source.is_file():
            _copy(source, folder / f"{stem}.{suffix}")


def save_alongside(job: dict, output: Path, exports: dict) -> Path:
    original, options = Path(job["input_path"]), job.get("options", {})
    stem = f"{original.stem}{_section_label(options)}.{str(options.get('target_language', 'English')).lower()}"
    target = _copy(output, original.parent / f"{stem}.dub.mkv")
    _save_subtitles(exports, original.parent, stem)
    return target


def replace_original(job: dict, output: Path, exports: dict, passed: bool, log: Callable[[str], None]) -> Path:
    """Put the dub where the original was and the original in the Recycle Bin, or save beside it."""
    original = Path(job["input_path"])
    target = original.with_suffix(".mkv")
    earlier = job.get("delivered_to")
    problem = None
    if not passed:
        problem = "the finished file did not pass every file check"
    elif not original_is_unchanged(job):
        problem = "the original has moved or changed since the job was started"
    elif target != original and target.exists() and str(target) != earlier:
        problem = f"{target.name} already exists"
    if problem:
        log(f"The original was not replaced because {problem}; the dub was saved beside it")
        return save_alongside(job, output, exports)
    waiting = original.with_name(f"{original.stem}.{uuid.uuid4().hex[:8]}.dubline-part")
    try:
        shutil.copy2(output, waiting)              # the new file is safely on the disk first
        if waiting.stat().st_size != output.stat().st_size:
            raise CannotSave("the copy was incomplete")
        recycle(original)
        os.replace(waiting, target)
    except (OSError, CannotSave) as exc:
        if original.exists():
            waiting.unlink(missing_ok=True)
            log(f"The original was not replaced: {exc}. The dub was saved beside it")
            return save_alongside(job, output, exports)
        raise CannotSave(f"The original is in the Recycle Bin, but the dub could not be renamed from {waiting.name}: {exc}") from exc
    _save_subtitles(exports, original.parent, f"{original.stem}.{str(job.get('options', {}).get('target_language', 'English')).lower()}")
    log(f"Replaced the original with {target.name}; the original is in the Recycle Bin")
    return target


def recycle(path: Path) -> None:
    """Move a file to the Windows Recycle Bin; never delete it outright."""
    if os.name != "nt":
        raise CannotSave("the Recycle Bin is only available on Windows")
    import ctypes
    from ctypes import wintypes
    path = path.resolve()
    if len(str(path)) >= 260:
        raise CannotSave("its path is too long for the Recycle Bin")
    fixed_drive = 3
    if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != fixed_drive:
        raise CannotSave("its drive has no Recycle Bin")

    class Operation(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                    ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
    delete, silent, no_confirm, allow_undo, no_errors, warn_if_permanent = 3, 0x4, 0x10, 0x40, 0x400, 0x4000
    names = ctypes.create_unicode_buffer(str(path) + "\0")       # the list of names ends with two nulls
    operation = Operation(None, delete, ctypes.cast(names, wintypes.LPCWSTR), None,
                          silent | no_confirm | allow_undo | no_errors | warn_if_permanent, False, None, None)
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if code or operation.fAnyOperationsAborted or path.exists():
        raise CannotSave("Windows did not move it to the Recycle Bin")
