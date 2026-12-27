from __future__ import annotations

import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from app.services import profiler
from app.services.worker_profile import PREFIX


def percentages(update: Callable, start: float, span: float, label: str) -> Callable[[float], None]:
    """Returns a function that shows ``label · N%`` for a step that is 0 to 1 done.

    ``start`` and ``span`` are the step's place on the bar for the whole job. The number only climbs,
    and repeats are left out, because every change is written to the job database.
    """
    shown, saved = -1, 0.0

    def report(value: float) -> None:
        nonlocal shown, saved
        value = min(1.0, max(0.0, value))
        percent, now = int(value * 100 + 1e-6), time.monotonic()
        if percent <= shown or (0 < percent < 100 and now - saved < .25):
            return
        shown, saved = percent, now
        update(start + value * span, f"{label} · {percent}%")
    return report


def then(loading: Callable[[float], None], work: Callable[[float], None]) -> Callable[[float], None]:
    """Reports ``loading``, and shows the work that follows as soon as loading is done."""
    def report(value: float) -> None:
        loading(value)
        if value >= 1:
            work(0)
    return report


def part(progress: Callable[[float], None] | None, start: float, end: float) -> Callable[[float], None] | None:
    """The share of ``progress`` that belongs to one of several jobs inside a step."""
    return (lambda value: progress(start + value * (end - start))) if progress else None


def ffmpeg_seconds(line: str) -> float | None:
    """How far FFmpeg is, from a line of its ``-progress`` report."""
    key, _, value = line.strip().partition("=")
    return int(value) / 1e6 if key == "out_time_us" and value.isdigit() else None


FFMPEG_REPORT = re.compile(r"(frame|fps|stream_\w+|bitrate|total_size|out_time\w*|dup_frames|drop_frames|speed|progress)=")


def terminate_process(process: subprocess.Popen) -> None:
    """Stop a model child predictably, escalating only after a grace period."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def discard(path: Path, patience: float = 10) -> None:
    """Delete what a program left unfinished when it was stopped.

    On Windows a virtual environment's python.exe only starts the real one, which ends a moment after
    it and keeps its files locked until then.
    """
    until = time.monotonic() + patience
    while True:
        try:
            return path.unlink(missing_ok=True)
        except PermissionError:
            if time.monotonic() >= until:
                raise
            time.sleep(.05)


def controlled_lines(process: subprocess.Popen, checkpoint: Callable[[], None],
                     interval: float = .25) -> Iterator[str]:
    """Drain merged model output without letting a silent process hide controls.

    Reading ``stdout`` directly can block for minutes while a model loads.  A
    dedicated drain thread prevents pipe back-pressure while this iterator calls
    the job checkpoint at a fixed cadence.  Any pause/cancel exception terminates
    the child before it can continue writing partial outputs.
    """
    if process.stdout is None:
        raise RuntimeError("Controlled child process has no output stream")
    pending: queue.Queue[str | None] = queue.Queue()

    def drain() -> None:
        try:
            assert process.stdout is not None
            for value in process.stdout:
                pending.put(value)
        finally:
            pending.put(None)

    reader = threading.Thread(target=drain, name="model-output-drain", daemon=True)
    reader.start()
    program = profiler.watch(process.args)
    reached_eof = False
    try:
        while True:
            checkpoint()
            try:
                value = pending.get(timeout=interval)
            except queue.Empty:
                if process.poll() is not None and not reader.is_alive():
                    reached_eof = True
                    break
                continue
            if value is None:
                reached_eof = True
                break
            profiler.program_line(program, value)
            if value.startswith(PREFIX):
                continue
            yield value
    except BaseException:
        terminate_process(process)
        raise
    finally:
        if not reached_eof:
            terminate_process(process)
        reader.join(timeout=2)
        profiler.program_done(program)
        if process.poll() is not None and process.stdout:
            process.stdout.close()
