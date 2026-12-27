"""The progress bar follows time: it is tested by running invented dubs against a made-up clock."""

import json
import re

import pytest

from app.config import BASE_DIR, settings
from app.services import estimate, pipeline, profiler
from app.services.estimate import Estimate, name_and_share
from app.store import JobStore

FILM, LINES = 1200.0, 250


@pytest.fixture
def middle(monkeypatch):
    for line in (BASE_DIR / ".env.middle").read_text(encoding="utf-8").splitlines():
        if re.match(r"[A-Z]", line):
            name, value = line.split("=", 1)
            current = getattr(settings, name.lower())
            if isinstance(current, (bool, int, float)):
                monkeypatch.setattr(settings, name.lower(), type(current)(float(value)))


def run(folder, speed=lambda name: 1.0, skip=(), behind=0.0, shown=0.0, learn=False):
    """An invented dub in which each step takes ``speed`` times what is built in. Returns (time, bar, time left)."""
    now, seen = [0.0], []
    dub = Estimate({"target_language": "Chinese"}, folder, behind=behind, shown=shown, clock=lambda: now[0])
    dub.report("Inspecting media")
    dub.film, dub.lines = FILM, LINES
    for step in dub.steps:
        if step.name in skip:
            continue
        seconds = step.seconds * {"film": FILM, "line": LINES, "run": 1}[step.per] * speed(step.name)
        for percent in range(0, 101, 5):
            label = step.name.replace("# of #", f"{percent * LINES // 100} of {LINES}")
            seen.append((now[0], *dub.report(f"{label} · {percent}%")))
            now[0] += seconds / 20 if percent < 100 else 0
    if learn:
        dub.learn()
    return seen, now[0]


def worst(seen, total):
    return max(abs(bar - 100 * at / total) for at, bar, _ in seen)


def test_the_label_tells_the_step_and_how_much_of_it_is_done():
    assert name_and_share("Voicing line 5 of 40 · 12%") == ("Voicing line # of #", .12)
    assert name_and_share("Loading the speaker model") == ("Loading the speaker model", 0)
    assert name_and_share("Independent bilingual QC · line 3 of 9 · 30%") == ("Independent bilingual QC · line # of #", .3)


def test_every_step_is_named_as_the_pipeline_names_it():
    """A renamed label would silently fall out of the estimate."""
    code = "".join((BASE_DIR / "app" / "services" / name).read_text(encoding="utf-8") for name in ("pipeline.py",))
    for step in estimate.STEPS:
        words = [part.strip() for part in re.split(r"#( of #)?", step.name) if part and part.strip(" of#")]
        assert all(word.removeprefix("Adapting difficult").removesuffix("line").strip(" ·") in code for word in words), step.name


def test_at_half_the_time_the_bar_is_at_half(middle, tmp_path):
    seen, total = run(tmp_path)
    assert worst(seen, total) < 1.5
    assert all(abs(left - (total - at)) < .03 * total for at, _, left in seen)


def test_the_bar_never_goes_back_and_ends_below_100(middle, tmp_path):
    seen, _ = run(tmp_path, speed=lambda name: 6 if name.startswith("Voicing") else 1)
    bars = [bar for _, bar, _ in seen]
    assert bars == sorted(bars) and bars[-1] <= 99


def test_the_time_left_adjusts_to_the_speed_of_this_run(middle, tmp_path):
    seen, total = run(tmp_path, speed=lambda name: 3 if name.startswith("Separating music") else 1)
    separation = 3 * .332 * FILM
    at, _, left = next(item for item in seen if item[0] >= .5 * separation)
    assert abs(left - (total - at)) < .05 * total


def test_finished_runs_teach_the_next_one(middle, tmp_path):
    unusual = {"Voicing line # of #": 4, "Checking subtitle timing against the audio": 0}
    speed = lambda name: unusual.get(name, 1)                            # noqa: E731
    before, total = run(tmp_path, speed, learn=True)
    after, _ = run(tmp_path, speed)
    assert worst(before, total) > 15 and worst(after, total) < 1.5
    # Another quality is another history.
    settings.dub_voice_steps += 1
    assert Estimate({"target_language": "Chinese"}, tmp_path).learned_from == 0
    settings.dub_voice_steps -= 1
    for _ in range(9):
        run(tmp_path, learn=True)
    kept, = json.loads((tmp_path / estimate.HISTORY).read_text(encoding="utf-8")).values()
    assert len(kept) == estimate.KEPT_RUNS
    # One run held up by something else hardly matters among several.
    run(tmp_path, speed=lambda name: 10, learn=True)
    assert worst(*run(tmp_path)) < 1.5


def test_a_resumed_run_continues_the_bar_and_teaches_nothing(middle, tmp_path):
    done = ("Separating music and effects", "Checking subtitle timing against the audio")
    seen, total = run(tmp_path, skip=done, behind=600, shown=40, learn=True)
    bars = [bar for _, bar, _ in seen]
    assert bars[0] >= 40 and bars == sorted(bars)
    assert abs(bars[len(bars) // 2] - 100 * (600 + seen[len(bars) // 2][0]) / (600 + total)) < 6
    assert not (tmp_path / estimate.HISTORY).exists()


@pytest.mark.parametrize("damaged", ["", "[]", '{"a": 1}', '{"a": [{}]}', '{"a": [{"rates": {"x": "y"}}]}'])
def test_a_damaged_history_is_ignored(tmp_path, damaged):
    (tmp_path / estimate.HISTORY).write_text(damaged)
    assert Estimate({}, tmp_path).learned_from == 0


def test_a_mistake_in_the_estimate_cannot_stop_a_dub(tmp_path, monkeypatch):
    dub = Estimate({}, tmp_path)
    monkeypatch.setattr(dub, "report", lambda label: 1 / 0)
    assert dub.shown_on_page("Voicing line 1 of 2 · 50%") == {}


def test_the_job_gets_the_bar_the_time_left_and_its_place_in_the_steps(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.create({"id": "one", "filename": "Invented.mkv", "folder": str(tmp_path / "one"), "input_path": str(tmp_path / "Invented.mkv"),
                  "status": "queued", "stage": "", "progress": 0, "options": {}, "logs": []})
    monkeypatch.setattr(settings, "dub_workdir", tmp_path)
    monkeypatch.setattr(pipeline, "inspect_system", lambda: {"cuda": True})
    monkeypatch.setattr(pipeline, "probe_media", lambda path: pytest.fail("stop here"))
    monkeypatch.setattr(profiler, "start", lambda job: None)
    with pytest.raises(pytest.fail.Exception):
        pipeline.run_pipeline("one", store)
    job = store.list_summaries()[0]
    assert job["milestone"] == 2 and job["progress"] == 0 and job["eta"] is None      # the length is not known yet
