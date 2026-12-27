"""Percentages shown for each step come from work that was really done."""

import json
import subprocess
import sys

import pytest

from app.config import settings
from app.services import asr, pipeline, subtitle_script, tts
from app.services.subprocess_control import percentages


def test_a_percentage_only_climbs_and_is_not_saved_twice():
    shown = []
    report = percentages(lambda bar, stage: shown.append((bar, stage)), 26, 2, "Timing")
    for value in (0, 0, .001, 1.0, .5, 1.2):
        report(value)
    assert shown == [(26, "Timing · 0%"), (28, "Timing · 100%")]


def test_ffmpeg_reports_how_far_it_is_and_its_messages_stay_readable(tmp_path):
    seen = []
    pipeline.run("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=3", str(tmp_path / "tone.wav"), progress=seen.append, seconds=3)
    assert seen[-1] == pytest.approx(1, abs=.02) and seen == sorted(seen)
    measured = pipeline.loudnorm_measure(tmp_path / "tone.wav", -23, 18, 3, seen.append)
    assert float(measured["input_i"]) < 0
    with pytest.raises(pipeline.CommandFailed) as failure:
        pipeline.run("ffmpeg", "-y", "-v", "error", "-i", str(tmp_path / "missing.wav"), str(tmp_path / "out.wav"), progress=seen.append, seconds=3)
    assert "No such file" in str(failure.value) and "out_time" not in str(failure.value)


def test_loading_a_model_is_measured_by_the_bytes_read(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"0" * 40 * 1024 * 1024)
    code = ("import sys, time; from pathlib import Path; from app.services.worker_profile import loading;"
            "loaded = loading([Path(sys.argv[1])], 2); time.sleep(1); loaded(); loaded()")
    lines = subprocess.run([sys.executable, "-c", code, str(tmp_path / "model.bin")], capture_output=True, text=True, check=True).stdout
    values = [json.loads(line)["loading"] for line in lines.splitlines()]
    assert values == [.28, .56, .7, .85, 1.0]


def test_saving_reports_the_share_copied(tmp_path):
    from app.services import output
    source = tmp_path / "dub.mkv"
    source.write_bytes(b"1" * 10 * 1024 * 1024)
    seen = []
    saved = output.save_pending({"filename": "Invented.mkv", "options": {"output_dir": str(tmp_path / "out")}}, source, seen.append)
    assert seen == [.4, .8, 1.0] and saved.stat().st_size == 10 * 1024 * 1024 and not source.exists()


@pytest.fixture
def helper(monkeypatch, tmp_path):
    """Replaces the model programs by one that prints the given lines and writes the given result."""
    start = subprocess.Popen
    for name in ("qwen_asr_model", "qwen_aligner_model", "qwen_asr_escalation_model"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "model.safetensors").touch()
        monkeypatch.setattr(settings, name, folder)
    monkeypatch.setattr(settings, "qwen_asr_runtime", tmp_path / "qwen_aligner_model" / "model.safetensors")

    def replace(lines, result=None):
        code = "import sys\nprint(sys.argv[1])\nif sys.argv[3] != '-': open(sys.argv[3], 'w').write(sys.argv[2])"

        def popen(command, **options):
            output = command[command.index("--output") + 1] if "--output" in command else "-"
            return start([sys.executable, "-c", code, "\n".join(lines), json.dumps(result), output], **options)
        monkeypatch.setattr(subprocess, "Popen", popen)
    return replace


def test_the_page_follows_the_subtitle_timing_program(helper, tmp_path):
    helper(['{"loading": 0.4}', "library chatter", "12", '{"loading": 1.0}', '{"progress": 0.5}', '{"progress": 1.0}'],
           [[["Hello", 1.1, 1.4]]])
    heard = []
    timed = subtitle_script.align_cards([{"start": 1, "end": 2, "text": "Hello"}], tmp_path / "film.flac", 5, tmp_path, "English", lambda: None,
                                        lambda value: heard.append(("loading", value)), lambda value: heard.append(("timing", value)))
    assert heard == [("loading", .4), ("loading", 1.0), ("timing", .5), ("timing", 1.0)]
    assert timed[0][0]["start"] == 1.1


def test_listening_twice_is_one_climb(helper, tmp_path):
    helper(['{"loading": 1.0}', '{"progress": 0.5, "window": 0}', '{"progress": 1.0, "window": 1}'],
           [{"start": 0, "end": 1, "asr_window": 0, "alignment_confidence": .1, "source": "a"}])      # unclear, so heard again
    heard, loaded = [], []
    asr.transcribe_aligned([{"path": "a"}, {"path": "b"}], tmp_path, "English", lambda value, index: heard.append(round(value, 3)),
                           lambda: None, loaded.append)
    assert heard == [.4, .8, .9, 1.0] and loaded == [1.0]


def test_loading_the_voice_model_counts_its_parts(helper, tmp_path):
    helper([f">> {part}: C:/somewhere" for part in tts.LOADED_PARTS] + ['{"progress": 1.0, "index": 0}'])
    loaded, voiced = [], []
    tts.synthesize_voice_lines({}, tmp_path, voiced.append, lambda: None, loaded.append)
    assert loaded == [.2, .4, .6, .8, 1.0] and len(voiced) == 1
