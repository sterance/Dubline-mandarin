from __future__ import annotations

"""Lets a helper program report timings to the performance log.

Some workers run in environments without the app's dependencies: standard library only.
``controlled_lines`` removes these reports from the output, so callers never see them.
"""

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

PREFIX = '{"profile"'
_timers: dict[str, float] = defaultdict(float)


def mark(name: str, **values) -> None:
    print(json.dumps({"profile": name, **values}), flush=True)


def loading(files: list[Path], steps: int) -> Callable[[], None]:
    """Report how far loading a model is. Call the returned function after each of the ``steps``.

    The model files are read into Windows' file cache in the background, which is most of the wait
    and the part that can be measured; the steps are what the program does with them.
    """
    files = [path for path in files if path.is_file()]
    total, lock, state = max(1, sum(path.stat().st_size for path in files)), threading.Lock(), {"read": 0, "steps": 0, "shown": -1.0}

    def report() -> None:
        value = round(.7 * min(1.0, state["read"] / total) + .3 * state["steps"] / steps, 3)
        if value >= state["shown"] + .01 or state["shown"] < value == 1.0:
            state["shown"] = value
            print(json.dumps({"loading": value}), flush=True)

    def read() -> None:
        for path in files:
            with path.open("rb", buffering=0) as handle:
                while block := handle.read(16 * 1024 * 1024):
                    with lock:
                        state["read"] += len(block); report()

    def step() -> None:
        with lock:
            state["steps"] += 1
            if state["steps"] == steps:
                state["read"] = total            # the model is loaded, whatever the reader is still doing
            report()
    threading.Thread(target=read, daemon=True).start()
    return step


@contextmanager
def timed(name: str) -> Iterator[None]:
    """Add up the time spent on one kind of work; ``report_timers`` sends the totals."""
    began = time.perf_counter()
    try:
        yield
    finally:
        _timers[name] += time.perf_counter() - began


def report_timers() -> None:
    mark("work", **{f"{name}_seconds": round(value, 2) for name, value in _timers.items()})
    _timers.clear()
