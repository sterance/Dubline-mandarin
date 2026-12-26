from __future__ import annotations

"""Where finished dubs are saved, the file windows used to choose things, and the Recycle Bin."""

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal

from app.config import settings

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

def ask(kind: Literal["video", "subtitles", "folder"], start: Path | None = None) -> list[str]:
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


def save_pending(job: dict, output: Path) -> Path:
    """Move a finished dub into the output folder, never over another file there."""
    options = job.get("options", {})
    folder = Path(options.get("output_dir") or output_folder()) / (options.get("delivery_dir") or "")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(job['filename']).stem}{_section_label(options)}.{str(options.get('target_language', 'Chinese')).lower()}.dub"
    target, number = folder / f"{stem}.mkv", 2
    while target.exists():
        target, number = folder / f"{stem} ({number}).mkv", number + 1
    _copy(output, target)
    output.unlink()
    return target


def has_recycle_bin(path: Path) -> bool:
    if os.name != "nt":
        return False
    import ctypes
    fixed_drive = 3
    return ctypes.windll.kernel32.GetDriveTypeW(path.resolve().anchor) == fixed_drive


def recycle(path: Path) -> None:
    """Move a file to the Windows Recycle Bin; never delete it outright."""
    if os.name != "nt":
        raise CannotSave("the Recycle Bin is only available on Windows")
    import ctypes
    from ctypes import wintypes
    path = path.resolve()
    if len(str(path)) >= 260:
        raise CannotSave("its path is too long for the Recycle Bin")
    if not has_recycle_bin(path):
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
