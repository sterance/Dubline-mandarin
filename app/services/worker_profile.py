from __future__ import annotations

"""Lets a helper program report timings to the performance log.

Some workers run in environments without the app's dependencies: standard library only.
``controlled_lines`` removes these reports from the output, so callers never see them.
"""

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator

PREFIX = '{"profile"'
_timers: dict[str, float] = defaultdict(float)


def mark(name: str, **values) -> None:
    print(json.dumps({"profile": name, **values}), flush=True)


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
