from __future__ import annotations

"""Measures where a run spends its time and saves a performance log.

Each job gets one log, as ``.json`` (everything) and ``.txt`` (a summary), in
``<output folder>/performance-logs``. A job that is paused, fails or is redone adds a
session to the same log. Logs hold timings and settings, never dialogue.

Measuring must not be able to harm a dub: every entry point swallows its own errors.
"""

import functools
import json
import os
import re
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from app.config import settings
from app.services import output as saving

VERSION = 1
SAMPLE_SECONDS = 2
SAVE_EVERY = 60.0
# Named one by one so that a credential in the settings can never reach a log.
RECORDED_SETTINGS = (
    "dub_detect_language", "dub_align_subtitles", "dub_early_translation", "dub_plain_translation", "dub_shorten_only_misfits", "dub_second_take_rushed", "dub_fit_wording",
    "dub_rewrite_misfits", "dub_check_translation", "dub_text_emotion", "dub_line_emotion", "dub_tentative_voices",
    "dub_preload_voice", "dub_voice_batch", "dub_voice_beams", "dub_voice_steps", "dub_voice_guidance",
    "dub_voice_reference_seconds", "dub_voice_half_precision", "dub_voice_retry", "dub_check_words", "dub_check_voices",
    "dub_second_engine", "dub_measure_pitch", "dub_match_tone", "dub_measure_loudness", "dub_extra_exports",
    "dub_gpu_stage_cooldown_seconds", "translation_temperature",
    "dub_separation", "dub_background", "dub_visual_speakers", "dub_diarization_device", "dub_diarization_batch_size",
    "dub_llama_gpu_layers", "translation_per_line", "dub_measure_all_takes",
    "dub_select_by_measured_duration", "dub_lengthen_short_takes", "dub_gpu_line_cooldown_seconds",
)
MONITOR = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
           "--format=csv,noheader,nounits", "-l", str(SAMPLE_SECONDS))
_active: "Profiler | None" = None


def _safe(function: Callable) -> Callable:
    @functools.wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception:
            return None
    return guarded


def stage_key(label: str) -> str:
    """'Voicing line 7 of 336' and 'Voicing line 8 of 336' are the same stage."""
    return re.sub(r"(?<![\w-])\d[\d:.,]*%?(?!\w)", "#", label).strip()


def _program_name(command) -> tuple[str, bool]:
    """The worker or tool a command runs, and whether it is one of our workers."""
    parts = [str(part) for part in command] if isinstance(command, (list, tuple)) else str(command).split()
    if "-m" in parts[:-1]:
        return parts[parts.index("-m") + 1].rsplit(".", 1)[-1], True
    return Path(parts[0]).stem.lower(), False


class Program:
    """One run of a helper program."""

    def __init__(self, owner: "Profiler", command) -> None:
        self.name, self.worker = _program_name(command)
        self.owner, self.started = owner, time.monotonic()
        self.stage = owner.stages[-1]["stage"] if owner.stages else ""
        self.first_progress: float | None = None
        self.updates = 0
        self.marks: list[dict] = []
        self.timers: dict[str, float] = defaultdict(float)

    def line(self, text: str) -> None:
        if text.startswith('{"profile"'):
            event = json.loads(text)
            self.marks.append({"at": round(time.monotonic() - self.started, 2), **event})
        elif '"progress"' in text:
            self.updates += 1
            if self.first_progress is None:
                self.first_progress = time.monotonic() - self.started
        elif match := re.match(r">> (\w+_time|Total inference time): ([\d.]+) seconds", text):
            self.timers[match[1]] += float(match[2])      # IndexTTS reports its own steps

    def done(self) -> None:
        seconds = time.monotonic() - self.started
        if not self.worker:
            tool = self.owner.tools[self.name]
            tool["calls"] += 1; tool["seconds"] += seconds
            return
        loaded = next((mark["at"] for mark in self.marks if mark["profile"] == "model loaded"), None)
        self.owner.programs.append({
            "name": self.name, "stage": self.stage, "at": round(self.started - self.owner.started, 1),
            "seconds": round(seconds, 2), "model_loaded_after": loaded,
            "first_progress_after": None if self.first_progress is None else round(self.first_progress, 2),
            "updates": self.updates, "marks": self.marks,
            "timers": {name: round(value, 2) for name, value in self.timers.items()},
        })


class Profiler:
    def __init__(self, job: dict) -> None:
        self.job, self.folder = job, Path(job["folder"])
        self.started, self.began_at = time.monotonic(), time.time()
        self.stages: list[dict] = []
        self.programs: list[dict] = []
        self.tools: dict[str, dict] = defaultdict(lambda: {"calls": 0, "seconds": 0.0})
        self.overhead: dict[str, dict] = defaultdict(lambda: {"calls": 0, "seconds": 0.0})
        self.samples: list[list] = []                 # [at, gpu %, gpu MB, watts, °C, cpu %, ram MB]
        self.last_update = self.started
        self.last_save = self.started
        self.stopping = threading.Event()
        self.monitor: subprocess.Popen | None = None
        self.previous = self._previous_sessions()

    # --- recording ----------------------------------------------------------------------

    def _previous_sessions(self) -> list[dict]:
        try:
            return json.loads((self.folder / "performance.json").read_text(encoding="utf-8"))["sessions"]
        except (OSError, ValueError, KeyError):
            return []

    def stage(self, label: str, progress: float | None, left: float | None = None) -> None:
        now, key = time.monotonic(), stage_key(label)
        if self.stages and self.stages[-1]["stage"] == key:
            current = self.stages[-1]
            current["steps"].append(round(now - self.last_update, 3))
            if progress is not None:
                current["progress_to"] = round(progress, 2)
        else:
            self._close_stage(now)
            self.stages.append({"stage": key, "at": round(now - self.started, 2), "seconds": 0.0,
                                "progress_from": progress, "progress_to": progress, "left": left, "steps": []})
            if now - self.last_save >= SAVE_EVERY:
                self.save("running")
        self.last_update = now

    def _close_stage(self, now: float) -> None:
        if self.stages:
            self.stages[-1]["seconds"] = round(now - self.started - self.stages[-1]["at"], 2)

    # --- hardware -----------------------------------------------------------------------

    def watch_hardware(self) -> None:
        try:
            import psutil
            psutil.cpu_percent()
        except ImportError:
            psutil = None
        try:      # one long-lived query, much cheaper than starting nvidia-smi for every sample
            self.monitor = subprocess.Popen(MONITOR, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.monitor = None

        def readings() -> Iterator[list]:
            if self.monitor:
                for line in self.monitor.stdout:
                    try:
                        yield [float(value) for value in line.split(",")[:4]]
                    except ValueError:
                        yield [None] * 4
            while not self.stopping.wait(SAMPLE_SECONDS):      # no NVIDIA card, or the query ended
                yield [None] * 4

        def collect() -> None:
            for gpu in readings():
                if self.stopping.is_set():
                    return
                cpu = psutil.cpu_percent() if psutil else None
                ram = round(psutil.virtual_memory().used / 2**20) if psutil else None
                self.samples.append([round(time.monotonic() - self.started, 1), *gpu, cpu, ram])

        threading.Thread(target=_safe(collect), name="dubline-profiler", daemon=True).start()

    def stop_hardware(self) -> None:
        self.stopping.set()
        if self.monitor and self.monitor.poll() is None:
            self.monitor.kill()

    def _usage(self, start: float, end: float) -> dict:
        rows = [row for row in list(self.samples) if start <= row[0] < end]

        def values(column: int) -> list[float]:
            return [row[column] for row in rows if row[column] is not None]
        gpu, memory, cpu = values(1), values(2), values(5)
        return {"gpu_percent": round(statistics.fmean(gpu)) if gpu else None,
                "gpu_idle_share": round(sum(value < 10 for value in gpu) / len(gpu), 2) if gpu else None,
                "gpu_memory_peak_mb": round(max(memory)) if memory else None,
                "cpu_percent": round(statistics.fmean(cpu)) if cpu else None}

    # --- saving -------------------------------------------------------------------------

    def session(self, status: str) -> dict:
        now = time.monotonic()
        self._close_stage(now)
        stages = []
        for item in self.stages:
            steps = item["steps"]
            stages.append({**item, **self._usage(item["at"], item["at"] + item["seconds"]),
                           "step_median": round(statistics.median(steps), 2) if steps else None,
                           "step_max": round(max(steps), 2) if steps else None})
        rounded = lambda table: {name: {"calls": row["calls"], "seconds": round(row["seconds"], 2)}  # noqa: E731
                                 for name, row in table.items()}
        return {"status": status, "began_at": datetime.fromtimestamp(self.began_at).isoformat(timespec="seconds"),
                "seconds": round(now - self.started, 1), "stages": stages, "programs": self.programs,
                "tools": rounded(self.tools), "overhead": rounded(self.overhead),
                "sample_columns": ["at", "gpu_percent", "gpu_memory_mb", "gpu_watts", "gpu_celsius", "cpu_percent", "ram_mb"],
                "samples": list(self.samples)}

    def document(self, status: str, job: dict | None = None) -> dict:
        job = job or self.job
        options = job.get("options") or {}
        return {"version": VERSION, "job": job.get("id"), "file": job.get("filename"),
                "media_seconds": (job.get("media") or {}).get("duration"),
                "lines": job.get("cue_count"),
                "options": {name: options.get(name) for name in
                            ("target_language", "engine", "audio_mode")},
                "settings": {name: getattr(settings, name) for name in RECORDED_SETTINGS if hasattr(settings, name)},
                "computer": {"processors": os.cpu_count()},
                "sessions": [*self.previous, self.session(status)]}

    def save(self, status: str, job: dict | None = None) -> dict:
        document = self.document(status, job)
        _write(self.folder / "performance.json", json.dumps(document, ensure_ascii=False, default=str))
        self.last_save = time.monotonic()
        return document

    def log_path(self) -> Path:
        chosen = (self.job.get("options") or {}).get("output_dir")
        root = Path(chosen) if chosen else saving.output_folder()
        created = datetime.fromtimestamp(float(self.job.get("created_at") or self.began_at))
        stem = Path(str(self.job.get("filename") or "dub")).stem
        return root / "performance-logs" / f"{stem}.{created:%Y-%m-%d-%H%M}.{str(self.job['id'])[:6]}"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


# --- entry points used by the pipeline ------------------------------------------------------

@_safe
def start(job: dict) -> None:
    global _active
    _active = None
    profiler = Profiler(job)
    _active = profiler
    profiler.watch_hardware()


@_safe
def stage(label: str, progress: float | None = None, left: float | None = None) -> None:
    """``left`` is the time left that the page shows, so that a log tells how good the estimate was."""
    if _active:
        _active.stage(label, progress, left)


@_safe
def _add_overhead(name: str, seconds: float) -> None:
    if _active:
        row = _active.overhead[name]
        row["calls"] += 1; row["seconds"] += seconds


@contextmanager
def overhead(name: str) -> Iterator[None]:
    """Time that is not dubbing work: safety checks, cool-downs, bookkeeping."""
    began = time.monotonic()
    try:
        yield
    finally:
        _add_overhead(name, time.monotonic() - began)


@_safe
def watch(command) -> Program | None:
    return Program(_active, command) if _active else None


@_safe
def program_line(program: Program | None, text: str) -> None:
    if program:
        program.line(text)


@_safe
def program_done(program: Program | None) -> None:
    if program:
        program.done()


@_safe
def finish(job: dict | None) -> Path | None:
    """Save the log and return the path of its summary."""
    global _active
    profiler, _active = _active, None
    if not profiler:
        return None
    profiler.stop_hardware()
    document = profiler.save(str((job or {}).get("status") or "unknown"), job)
    path = profiler.log_path()
    _write(path.with_name(path.name + ".json"), json.dumps(document, ensure_ascii=False, default=str))
    summary_path = path.with_name(path.name + ".txt")
    _write(summary_path, summary(document))
    return summary_path


# --- the readable summary -------------------------------------------------------------------

def clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"


def _show(value, suffix: str = "") -> str:
    return "-" if value is None else f"{value}{suffix}"


def summary(document: dict) -> str:
    sessions = document["sessions"]
    total = sum(item["seconds"] for item in sessions) or 1.0
    media = document.get("media_seconds")
    lines = ["DUBLINE PERFORMANCE LOG", "", f"File      {document['file']}",
             f"Result    {sessions[-1]['status']}", f"Run time  {clock(total)}"
             + (f" for {clock(media)} of video ({total / media:.1f}x its length)" if media else ""),
             f"Lines     {_show(document.get('lines'))}",
             "Settings  " + ", ".join(f"{name}={value}" for name, value in document["settings"].items())]
    if len(sessions) > 1:
        lines.append(f"Sessions  {len(sessions)} (the job was paused, stopped or redone; times below add them up)")

    grouped: dict[str, dict] = {}
    for stage_ in (item for session in sessions for item in session["stages"]):
        row = grouped.setdefault(stage_["stage"], {"seconds": 0.0, "steps": [], "gpu": [], "idle": []})
        row["seconds"] += stage_["seconds"]; row["steps"] += stage_["steps"]
        if stage_["gpu_percent"] is not None:
            row["gpu"].append((stage_["gpu_percent"], stage_["seconds"]))
            row["idle"].append((stage_["gpu_idle_share"], stage_["seconds"]))

    def weighted(pairs: list[tuple]) -> float | None:
        weight = sum(seconds for _, seconds in pairs)
        return sum(value * seconds for value, seconds in pairs) / weight if weight else None

    lines += ["", "WHERE THE TIME WENT, longest first",
              f"{'time':>8} {'share':>6} {'steps':>6} {'median':>8} {'slowest':>8} {'GPU':>5} {'GPU idle':>9}  stage"]
    for name, row in sorted(grouped.items(), key=lambda pair: -pair[1]["seconds"]):
        steps, gpu, idle = row["steps"], weighted(row["gpu"]), weighted(row["idle"])
        lines.append(f"{clock(row['seconds']):>8} {row['seconds'] / total:>6.1%} {len(steps) or '-':>6} "
                     f"{f'{statistics.median(steps):.1f}s' if steps else '-':>8} {f'{max(steps):.1f}s' if steps else '-':>8} "
                     f"{'-' if gpu is None else f'{gpu:.0f}%':>5} {'-' if idle is None else f'{idle:.0%}':>9}  {name}")

    programs: dict[str, dict] = {}
    for item in (item for session in sessions for item in session["programs"]):
        row = programs.setdefault(item["name"], {"runs": 0, "seconds": 0.0, "loading": 0.0, "timers": defaultdict(float)})
        row["runs"] += 1; row["seconds"] += item["seconds"]
        # Without a mark from the worker, the first progress report is the best evidence.
        row["loading"] += item["model_loaded_after"] or item["first_progress_after"] or 0.0
        for name, value in item["timers"].items():
            row["timers"][name] += value
        for mark in item["marks"]:
            for name, value in mark.items():
                if name.endswith("_seconds"):
                    row["timers"][name.removesuffix("_seconds").replace("_", " ")] += value
    if programs:
        lines += ["", "HELPER PROGRAMS (part of the stages above; 'loading' is the time until a model is ready)",
                  f"{'time':>8} {'loading':>8} {'runs':>5}  program"]
        for name, row in sorted(programs.items(), key=lambda pair: -pair[1]["seconds"]):
            lines.append(f"{clock(row['seconds']):>8} {clock(row['loading']):>8} {row['runs']:>5}  {name}")
            lines += [f"{clock(value):>8} {'':>14}    {timer}" for timer, value in
                      sorted(row["timers"].items(), key=lambda pair: -pair[1])]

    requests: dict[str, dict] = {}
    for mark in (mark for session in sessions for item in session["programs"] for mark in item["marks"]):
        for kind, values in (mark.get("requests") or {}).items():
            row = requests.setdefault(kind, defaultdict(float))
            for name, value in values.items():
                row[name] += value
    if requests:
        lines += ["", "LANGUAGE MODEL REQUESTS",
                  f"{'time':>8} {'requests':>9} {'retries':>8} {'average':>8} {'tokens in':>10} {'out':>8} {'out/s':>6}  purpose"]
        for kind, row in sorted(requests.items(), key=lambda pair: -pair[1]["seconds"]):
            lines.append(f"{clock(row['seconds']):>8} {row['calls']:>9.0f} {row['retries']:>8.0f} "
                         f"{f'''{row['seconds'] / max(1, row['calls']):.1f}s''':>8} {row['tokens_in']:>10.0f} "
                         f"{row['tokens_out']:>8.0f} {row['tokens_out'] / max(.01, row['seconds']):>6.0f}  {kind}")

    extra: dict[str, dict] = {}
    for session in sessions:
        for name, row in [*session["overhead"].items(), *session["tools"].items()]:
            entry = extra.setdefault(name, {"calls": 0, "seconds": 0.0})
            entry["calls"] += row["calls"]; entry["seconds"] += row["seconds"]
    if extra:
        lines += ["", "SAFETY CHECKS, BOOKKEEPING AND MEDIA TOOLS (also part of the stages above)",
                  f"{'time':>8} {'times':>8}  what"]
        for name, row in sorted(extra.items(), key=lambda pair: -pair[1]["seconds"]):
            lines.append(f"{clock(row['seconds']):>8} {row['calls']:>8}  {name}")

    lines += ["", "IN ORDER, with the progress bar at the start and end of each stage, and the time left it showed at the start"]
    for number, session in enumerate(sessions, 1):
        if len(sessions) > 1:
            lines.append(f"Session {number}, {session['began_at']}, {session['status']}")
        for item in session["stages"]:
            span = "" if item["progress_from"] is None else f"{item['progress_from']:g}% to {item['progress_to']:g}%"
            left = "" if item.get("left") is None else clock(item["left"])
            lines.append(f"{clock(item['at']):>8} {clock(item['seconds']):>8}  {span:<18} {left:>8}  {item['stage']}")
    return "\n".join(lines) + "\n"
