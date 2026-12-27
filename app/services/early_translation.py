from __future__ import annotations

"""Turbo: translate in the background while the speakers are being identified."""

import copy
import threading
import time
from typing import Callable

from app.services.dialogue import merge_into_utterances
from app.services.subtitles import on_one_card


def merge_by_sentence(cues: list[dict]) -> list[dict]:
    """Join subtitle cards that carry one sentence on, before anyone knows who is speaking.

    A card that starts in lower case continues the card before it, so it has the same speaker.
    """
    group, previous = 0, None
    marked = []
    for cue in cues:
        carries_on = (previous is not None and not on_one_card(previous, cue) and not cue.get("simultaneous_card") and not previous.get("simultaneous_card")
                      and str(cue.get("source", "")).lstrip(" \"'“‘")[:1].islower())
        group += not carries_on
        marked.append({**cue, "speaker_id": group})
        previous = cue
    merged = merge_into_utterances(marked)
    for cue in merged:
        cue.pop("speaker_id")
    return merged


class EarlyTranslation:
    def __init__(self, translate: Callable, cues: list[dict], checkpoint: Callable[[], None]):
        """``translate(cues, progress, checkpoint)`` returns the finished copies, in order."""
        self.before = copy.deepcopy(cues)
        self.progress, self.index = 0.0, 0
        self.result: list[dict] | None = None
        self.error: BaseException | None = None
        self.stopped = threading.Event()

        def report(value: float, index: int) -> None:
            self.progress, self.index = value, index

        def check() -> None:
            if self.stopped.is_set():
                raise RuntimeError("The job ended before its translation did")
            checkpoint()

        def work() -> None:
            try:
                self.result = translate(copy.deepcopy(self.before), report, check)
            except BaseException as exc:         # handed to the job when it asks for the result
                self.error = exc
        self.thread = threading.Thread(target=work, name="early-translation", daemon=True)
        self.thread.start()

    def finish(self, cues: list[dict], checkpoint: Callable[[], None], progress: Callable[[float, int], None]) -> None:
        """Wait for the translation, then add only what it changed: ``cues`` gained speakers meanwhile."""
        while self.thread.is_alive():
            checkpoint()
            progress(self.progress, self.index)
            self.thread.join(timeout=.5)
        if self.error is not None:
            raise self.error
        if len(self.result) != len(cues):
            raise RuntimeError("The background translation returned a different number of lines")
        for cue, old, new in zip(cues, self.before, self.result):
            cue.update({key: value for key, value in new.items() if key not in old or old[key] != value})

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=15)
