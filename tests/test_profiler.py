import json
import subprocess
import sys
import time

import pytest

from app.config import settings
from app.services import profiler
from app.services.subprocess_control import controlled_lines

FAKE_CARD = (sys.executable, "-u", "-c", "import time\nwhile True:\n print('50, 4000, 120.5, 60', flush=True); time.sleep(.02)")
WORKER = """
import sys, time
sys.path.insert(0, {root!r})
from app.services.worker_profile import mark, report_timers, timed
time.sleep(.05); mark("model loaded")
for i in range(3):
    with timed("first_takes"): time.sleep(.02)
    print('>> gpt_gen_time: 0.50 seconds'); print('{{"progress": %s, "index": %d}}' % ((i + 1) / 3, i), flush=True)
report_timers()
mark("requests", requests={{"translating a line": {{"calls": 3, "retries": 1, "seconds": 1.5, "tokens_in": 900, "tokens_out": 60}}}})
"""


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "MONITOR", ("no-such-program",))     # never query the real card
    monkeypatch.setattr(settings, "dub_workdir", tmp_path)
    (tmp_path / "job").mkdir()
    yield {"id": "abcdef123456", "filename": "Film.mkv", "folder": str(tmp_path / "job"), "status": "complete",
           "created_at": time.time(), "cue_count": 3, "media": {"duration": 10.0},
           "options": {"output_dir": str(tmp_path / "out"), "target_language": "Chinese"}}
    profiler.finish(None)


def saved(tmp_path):
    folder = tmp_path / "out" / "performance-logs"
    (summary,), (data,) = folder.glob("*.txt"), folder.glob("*.json")
    return summary.read_text(encoding="utf-8"), json.loads(data.read_text(encoding="utf-8"))


def test_numbered_steps_belong_to_one_stage():
    assert profiler.stage_key("Voicing line 7 of 336") == profiler.stage_key("Voicing line 12 of 336")
    assert profiler.stage_key("Mapping speaker turns · 41%") == "Mapping speaker turns · #"
    assert profiler.stage_key("Loading Qwen3-TTS for primary synthesis") == "Loading Qwen3-TTS for primary synthesis"


def test_a_run_is_measured_and_saved(job, tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "MONITOR", FAKE_CARD)
    profiler.start(job)
    monitor = profiler._active.monitor
    profiler.stage("Adapting dialogue", 37.2)
    process = subprocess.Popen([sys.executable, "-c", WORKER.format(root=str(settings.base_dir)), "-m", "app.services.fake_worker"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seen = []
    for line in controlled_lines(process, lambda: None, .02):
        seen.append(line)
        if "progress" in line:
            profiler.stage(f"Adapting difficult line {len(seen)} of 3", 37.4)
    assert process.wait() == 0
    assert not [line for line in seen if "profile" in line]              # callers never see the reports
    with profiler.overhead("graphics card cool-down after a stage"):
        time.sleep(.02)
    path = profiler.finish(job)
    assert path.is_file() and monitor.wait(timeout=5) is not None        # nothing is left running
    text, data = saved(tmp_path)
    session = data["sessions"][0]
    assert [stage["stage"] for stage in session["stages"]] == ["Adapting dialogue", "Adapting difficult line # of #"]
    assert len(session["stages"][1]["steps"]) == 2
    assert session["stages"][0]["gpu_percent"] == 50
    (program,) = session["programs"]
    assert program["name"] == "fake_worker" and program["updates"] == 3
    assert program["model_loaded_after"] >= .05 and program["timers"]["gpt_gen_time"] == 1.5
    for expected in ("Film.mkv", "complete", "fake_worker", "first takes", "translating a line", "cool-down", "37.2% to 37.2%"):
        assert expected in text, expected


def test_a_resumed_job_keeps_its_earlier_measurements(job, tmp_path):
    for status in ("error", "complete"):
        profiler.start(job)
        profiler.stage("Inspecting media", 2)
        profiler.finish({**job, "status": status})
    text, data = saved(tmp_path)
    assert [session["status"] for session in data["sessions"]] == ["error", "complete"]
    assert "Sessions  2" in text


def test_logs_hold_no_credentials(job, tmp_path):
    profiler.start(job); profiler.finish(job)
    assert set(saved(tmp_path)[1]["settings"]) <= set(profiler.RECORDED_SETTINGS)
    assert not [name for name in profiler.RECORDED_SETTINGS if "token" in name or "key" in name]
    assert all(hasattr(settings, name) for name in profiler.RECORDED_SETTINGS)


def test_a_broken_profiler_cannot_disturb_the_run(job, tmp_path, monkeypatch):
    def broken(*_, **__): raise RuntimeError("broken")
    profiler.start(job)
    for name in ("stage", "save"):
        monkeypatch.setattr(profiler.Profiler, name, broken)
    monkeypatch.setattr(profiler.Program, "line", broken); monkeypatch.setattr(profiler.Program, "done", broken)
    profiler.stage("Voicing line 1 of 3", 44)
    process = subprocess.Popen([sys.executable, "-c", "print('hello')"], stdout=subprocess.PIPE, text=True)
    assert [line.strip() for line in controlled_lines(process, lambda: None, .02)] == ["hello"]
    with pytest.raises(ZeroDivisionError), profiler.overhead("x"):
        1 / 0                                                            # the pipeline's own errors still surface
    assert profiler.finish(job) is None


def test_a_failed_run_still_saves_its_log(job, tmp_path, monkeypatch):
    from app.services import pipeline
    from app.store import JobStore
    store = JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(pipeline, "inspect_system", lambda: {"cuda": False})
    store.create({**job, "status": "queued", "input_path": str(tmp_path / "Film.mkv"), "logs": [], "cues": []})
    pipeline.run_pipeline(job["id"], store)
    after = store.get(job["id"])
    assert after["status"] == "error" and "CUDA" in after["error"]
    assert "performance log" in after["logs"][-1]
    text, data = saved(tmp_path)
    assert data["sessions"][0]["status"] == "error" and "Result    error" in text
    assert "checking for pause or cancel" in data["sessions"][0]["overhead"]
