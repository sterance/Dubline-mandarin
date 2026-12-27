from __future__ import annotations

"""How far a dub is, in time: the share of the whole run that is behind it, and how long is left.

Every step has an expected length, from the last finished runs with the same settings on this computer
or, before there are any, from the figures below. While a step runs, its own percentage shows how fast it
really goes, and that gradually replaces the expectation. Steps a run skips count for nothing once passed.
"""

import hashlib
import json
import os
import re
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.config import settings
from app.services.profiler import RECORDED_SETTINGS, stage_key

HISTORY = "step-times.json"
KEPT_RUNS = 5
LINES_PER_SECOND = .2             # of video, until the subtitles have been read


@dataclass(frozen=True)
class Step:
    name: str                     # its label on the page, without the numbers
    per: str                      # what makes it longer: "film" (seconds of video), "line" or "run"
    seconds: float                # for one of those
    used: Callable = lambda s: True


# In the order they run. Measured on an RTX 4070 Super at middle quality; the steps that only full quality
# has are rough. They matter for the first run with new settings and never after it.
STEPS = (
    Step("Identifying the spoken language", "run", 20, lambda s: s.dub_detect_language),
    Step("Reading the soundtrack from the video", "film", .0008),
    Step("Separating music and effects", "film", .332, lambda s: s.dub_background and not s.dub_separation),
    Step("Separating dialogue from the film mix", "film", .332, lambda s: s.dub_separation),
    Step("Recovering difficult voice lines", "film", .05, lambda s: s.dub_separation),
    Step("Running modern vocal recovery", "film", .1, lambda s: s.dub_separation),
    Step("Preparing clean dialogue for understanding", "film", .0005),
    Step("Loading the subtitle timing model", "run", 10, lambda s: s.dub_align_subtitles),
    Step("Timing the subtitle lines against the audio", "film", .006, lambda s: s.dub_align_subtitles),
    # Only for a subtitle file that does not fit the video: counted at half its length, as it may not come.
    Step("Loading the speech recognition model", "run", 5, lambda s: s.dub_align_subtitles),
    Step("Checking subtitle timing against the audio", "film", .064, lambda s: s.dub_align_subtitles),
    Step("Loading the subtitle timing model", "run", 4, lambda s: s.dub_align_subtitles),
    Step("Timing the subtitle lines against the audio", "film", .0023, lambda s: s.dub_align_subtitles),
    Step("Measuring source rhythm, pitch, pauses, and position", "line", .008),
    Step("Loading the speaker model", "run", 10),
    Step("Mapping speaker turns", "film", .0425),
    Step("Checking visible speakers", "film", .3, lambda s: s.dub_visual_speakers),
    Step("Measuring source rhythm, pitch, pauses, and position per utterance", "line", .008, lambda s: not s.dub_early_translation),
    Step("Translating line # of #", "line", .08, lambda s: s.dub_early_translation),
    Step("Translating line # of #", "line", 10, lambda s: not s.dub_early_translation and not s.dub_fit_wording),
    Step("Adapting difficult line # of #", "line", 10, lambda s: not s.dub_early_translation and s.dub_fit_wording),
    Step("Independent bilingual QC · line # of #", "line", 1.5, lambda s: s.dub_check_translation),
    Step("Understanding scene emotion # of #", "line", 2.5, lambda s: s.dub_text_emotion),
    Step("Preparing a voice sample for each line", "line", .088),
    Step("Loading the voice model", "run", 26),
    Step("Voicing line # of #", "line", 1.4, lambda s: s.dub_voice_batch > 1),
    Step("Voicing line # of #", "line", 4, lambda s: s.dub_voice_batch <= 1),
    Step("Second take of rushed line # of #", "line", .25, lambda s: s.dub_second_take_rushed),
    Step("Resynthesizing corrected line # of #", "line", 3, lambda s: s.dub_rewrite_misfits),
    Step("Measuring alternative phrasings for line #", "line", 3, lambda s: s.dub_select_by_measured_duration),
    Step("Verifying spoken words · line # of #", "line", .5, lambda s: s.dub_check_words),
    Step("Regenerating word mismatch · line # of #", "line", .5, lambda s: s.dub_check_words),
    Step("Checking voice identity against each character", "line", .1, lambda s: s.dub_check_voices),
    Step("Matching dialogue tone, distance, and room sound", "line", .052, lambda s: s.dub_match_tone),
    Step("Running automatic line quality checks", "line", .005),
    Step("Placing every line on the original timeline", "film", .0016),
    Step("Balancing dialogue with the source soundtrack", "film", .0135),
    Step("Writing the subtitles", "run", .8),
    Step("Putting the dub and its subtitles with the video", "film", .0005),
    Step("Checking the finished video", "run", .3),
    Step("Preparing the player", "film", .008),
    Step("Saving to the output folder", "run", .2),
)


def name_and_share(label: str) -> tuple[str, float]:
    """"Voicing line 5 of 40 · 12%" is the step "Voicing line # of #", and .12 of it is done."""
    percent = re.search(r"(\d+(?:\.\d+)?)%\s*$", label)
    return stage_key(label).removesuffix("#").removesuffix(" · ") if percent else stage_key(label), \
        min(1.0, float(percent.group(1)) / 100) if percent else 0.0


def same_settings(options: dict) -> str:
    """A name for everything that decides how long the steps take, so full and turbo runs are never mixed."""
    chosen = {name: str(getattr(settings, name)) for name in RECORDED_SETTINGS if hasattr(settings, name)}
    chosen.update({name: str(options.get(name)) for name in ("target_language", "engine", "audio_mode")})
    return hashlib.sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest()[:16]


class Estimate:
    """Give it every label the page shows; it answers with the percentage and the seconds left."""

    def __init__(self, options: dict, folder: Path | None = None, *, behind: float = 0.0, shown: float = 0.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.clock, self.behind, self.shown = clock, behind, shown
        self.whole = behind <= 0                  # a resumed run skips steps, so it teaches nothing
        self.settings_name = same_settings(options)
        self.path = Path(folder or settings.dub_workdir) / HISTORY
        self.steps = [step for step in STEPS if step.used(settings)]
        seen: dict[str, int] = {}
        self.ids = []
        for step in self.steps:
            seen[step.name] = seen.get(step.name, 0) + 1
            self.ids.append(f"{step.name} @{seen[step.name]}")
        self.film: float | None = None
        self.lines: int | None = None
        runs = self._history().get(self.settings_name, [])
        self.learned_from = len(runs)
        self.rates = [self._rate(number, runs) for number in range(len(self.steps))]
        self.started = self.step_started = clock()
        self.at, self.name = -1, ""               # the step that is running, and its label
        self.known = False                        # whether that label is one of the steps above
        self.first = self.share = 0.0             # of the running step: at its first report, and now
        self.spent: dict[str, float] = {}
        self.lock = threading.Lock()

    # --- what is expected ---------------------------------------------------------------

    def _history(self) -> dict:
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
            for run in (run for runs in found.values() for run in runs):
                [float(rate) for rate in run["rates"].values()]
            return found
        except (OSError, ValueError, TypeError, KeyError, AttributeError):      # missing or damaged: start again
            return {}

    def _rate(self, number: int, runs: list[dict]) -> float:
        if not runs:
            return self.steps[number].seconds
        rates = [float(run["rates"].get(self.ids[number], 0)) for run in runs]
        return statistics.median(rates) if len(rates) > 2 else statistics.fmean(rates)

    def _size(self, step: Step) -> float:
        film = self.film or 0.0
        return {"film": film, "line": self.lines if self.lines is not None else film * LINES_PER_SECOND, "run": 1.0}[step.per]

    def _expected(self, number: int) -> float:
        return self.rates[number] * self._size(self.steps[number])

    def _left_of_step(self, now: float) -> float:
        expected, spent = self._expected(self.at) if self.known else 0.0, now - self.step_started
        done = self.share - self.first
        if done <= 0:
            return max(expected * (1 - self.share) - spent, expected * .05)
        seen = spent * (1 - self.share) / done                       # if it carries on as it has gone so far
        trust = min(1.0, 2 * done / max(.01, 1 - self.first))
        return (1 - trust) * expected * (1 - self.share) + trust * seen

    # --- what happens -------------------------------------------------------------------

    def _enter(self, name: str, share: float, now: float) -> None:
        self._leave(now)
        following = next((number for number in range(self.at + 1, len(self.steps)) if self.steps[number].name == name), None)
        self.known = following is not None
        if self.known:
            self.at = following
        self.name, self.first, self.share, self.step_started = name, share, share, now

    def _leave(self, now: float) -> None:
        if self.known:
            step = self.ids[self.at]
            self.spent[step] = self.spent.get(step, 0.0) + now - self.step_started

    def report(self, label: str) -> tuple[float, float]:
        """The percentage, which never goes back, and the seconds left."""
        with self.lock:
            now, (name, share) = self.clock(), name_and_share(label)
            if name != self.name:
                self._enter(name, share, now)
            self.share = max(self.share, share)
            left = self._left_of_step(now) + sum(self._expected(number) for number in range(self.at + 1, len(self.steps)))
            behind = self.behind + now - self.started
            if self.film:                         # before the length of the video is known, there is nothing to go by
                self.shown = max(self.shown, min(99.0, 100 * behind / max(.001, behind + left)))
            return self.shown, left

    def shown_on_page(self, label: str) -> dict:
        """What a job stores about its progress. A mistake here must never stop a dub."""
        try:
            percent, left = self.report(label)
        except Exception:
            return {}
        eta = {"remaining_seconds": round(left), "finishes_at": round(time.time() + left), "learned_from": self.learned_from}
        return {"progress": round(percent, 1), "eta": eta if self.film else None}

    def learn(self) -> None:
        """Remember how long this finished run took, for the next one with the same settings."""
        with self.lock:
            now = self.clock()
            self._leave(now)
            self.known = False
            if not self.whole or not self.film:
                return
            rates = {step: self.spent.get(step, 0.0) / max(1e-6, self._size(self.steps[number])) for number, step in enumerate(self.ids)}
            history = self._history()
            history[self.settings_name] = [*history.get(self.settings_name, []),
                                           {"film": self.film, "lines": self.lines, "rates": rates}][-KEPT_RUNS:]
            partial = self.path.with_name(self.path.name + ".part")
            partial.write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(partial, self.path)
