import json
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.config import BASE_DIR, Settings, settings
from app.services import adapter_worker, fast_voice, pipeline, tts
from app.services.audio_fit import fit_audio
from app.services.early_translation import EarlyTranslation, merge_by_sentence
from app.store import JobStore


@pytest.fixture(params=["turbo", "middle"])
def shortcuts(monkeypatch, request):
    """Exactly what .env.turbo or .env.middle switches on."""
    lines = (BASE_DIR / f".env.{request.param}").read_text(encoding="utf-8").splitlines()
    values = dict(line.lower().split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    chosen = Settings(_env_file=None, **values)
    for name in values:
        assert name in Settings.model_fields, name       # a misspelt switch would silently do nothing
        if name != "dub_delivery_dir":
            monkeypatch.setattr(settings, name, getattr(chosen, name))
    return request.param


def test_the_chosen_quality_is_used_on_top_of_the_own_settings(tmp_path, monkeypatch):
    from app import config
    for name in ("HF_TOKEN", "DUB_WORKDIR", "DUB_VOICE_BEAMS", "DUB_VOICE_BATCH", "DUBLINE_QUALITY"):
        monkeypatch.delenv(name, raising=False)
    own = f"HF_TOKEN=invented\nDUB_WORKDIR={tmp_path.as_posix()}/work\nDUB_VOICE_BEAMS=5\n"
    (tmp_path / ".env").write_text(own); (tmp_path / ".env.middle").write_text("DUB_VOICE_BEAMS=3\nDUB_VOICE_BATCH=8\n")
    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    load = config.get_settings.__wrapped__
    assert (load().dub_voice_beams, load().dub_voice_batch) == (5, 1)
    monkeypatch.setenv("DUBLINE_QUALITY", "middle")
    chosen = load()
    assert (chosen.dub_voice_beams, chosen.dub_voice_batch, chosen.dub_workdir.name) == (3, 8, "work")
    monkeypatch.setenv("DUBLINE_QUALITY", "best")
    with pytest.raises(RuntimeError, match="no quality called 'best'"):
        load()
    assert (tmp_path / ".env").read_text() == own


def test_full_quality_takes_no_shortcuts():
    def switches(name):
        lines = (BASE_DIR / f".env.{name}").read_text(encoding="utf-8").splitlines()
        return dict(line.lower().split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    full, turbo = switches("full"), switches("turbo")
    assert set(full) <= set(Settings.model_fields)
    chosen, careful = Settings(_env_file=None, **full), Settings.model_fields
    same = {"dub_delivery_dir", "dub_visual_speakers", "musetalk_enabled", "dub_separation", "dub_llama_gpu_layers", "dub_diarization_device"}
    for name in set(turbo) - same:
        assert getattr(chosen, name) == careful[name].default, name


def test_a_whole_dub_runs_on_the_shortcut_settings(tmp_path, monkeypatch, shortcuts):
    film = tmp_path / "Invented film.mkv"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=14", "-f", "lavfi", "-i",
                    "sine=f=220:d=14", "-c:v", "mpeg4", "-c:a", "aac", str(film)], check=True)
    script = tmp_path / "Invented film.srt"
    script.write_text("1\n00:00:01,000 --> 00:00:02,500\nThe blue kettle is\n\n2\n00:00:02,600 --> 00:00:04,000\nfull of marbles.\n\n"
                      "3\n00:00:05,000 --> 00:00:07,000\nWho put them there?\n\n4\n00:00:08,000 --> 00:00:10,000\nIt was the gardener.\n",
                      encoding="utf-8")
    unused = lambda *a, **k: pytest.fail("this step should have been skipped")
    for name in ("detect_language", "validate_translations", "analyze_context_emotions", "backtranscribe_lines",
                 "score_speaker_similarity", "synthesize_qwen_fallback", "measured_lufs"):
        monkeypatch.setattr(pipeline, name, unused)
    middle, matched, timed = shortcuts == "middle", [], []
    match = pipeline.match_acoustics
    monkeypatch.setattr(pipeline, "match_acoustics", (lambda *a: (matched.append(1), match(*a))[1]) if middle else unused)

    def align(cards, audio, duration, folder, language, checkpoint, loading, progress):
        timed.append(len(cards)); loading(1.0); progress(1.0)
        return [[{"word": word, "start": card["start"] + .1 + n * .2, "end": card["start"] + .3 + n * .2, "probability": 1.0}
                 for n, word in enumerate(card["text"].split())] for card in cards]
    monkeypatch.setattr(pipeline.subtitle_script, "align_cards", align if middle else unused)
    monkeypatch.setattr(pipeline, "inspect_system", lambda: {"cuda": True})
    monkeypatch.setattr(pipeline, "gpu_stage", lambda *a, **k: nullcontext())
    prepared = []
    monkeypatch.setattr(pipeline, "prepare_voice_worker", lambda: prepared.append(1))
    monkeypatch.setattr(pipeline, "diarize", lambda *a: {"version": 2, "exclusive_diarization": [
        {"start": 1, "end": 4, "speaker": "A"}, {"start": 5, "end": 5.45 if middle else 5.9, "speaker": "B"}, {"start": 8, "end": 10, "speaker": "A"}]})
    translated, voiced = [], []

    def translate(cues, folder, progress, checkpoint, target_language):
        translated.append([cue["source"] for cue in cues])
        for index, cue in enumerate(cues):
            cue.update(english="蓝色水壶", faithful_translation="蓝色水壶", translation_is_target=True, adaptation_confidence=.9)
            progress((index + 1) / len(cues), index)
        return cues

    def voice(manifest, folder, progress, checkpoint, loading):
        items = manifest["items"]; voiced.extend(items); loading(1.0)
        for number, item in enumerate(reversed(items), 1):
            rate = 22_050
            sf.write(item["raw"], .2 * np.sin(np.arange(int(rate * item["target"] * .9)) * .06), rate)
            progress({"progress": number / len(items) * .8, "index": number - 1, "cue_index": item["cue_index"], "attempts": 1,
                      "raw_duration": item["target"] * .9, **fit_audio(Path(item["raw"]), Path(item["fitted"]), item["target"])})
        for item in (items[2], items[0]):
            progress({"progress": .9, "index": 0, "cue_index": item["cue_index"], "attempts": 2, "second_take": "not better", "rushed_lines": 2,
                      **{key: 0 for key in ("raw_duration", "stretch_percent", "active_duration")}})
    monkeypatch.setattr(pipeline, "adapt_dialogue", translate)
    monkeypatch.setattr(pipeline, "synthesize_voice_lines", voice)

    def separate(soundtrack, voices, background, progress, checkpoint):
        assert (tmp_path / "jobs" / "one" / "cues.json").is_file()              # the subtitles were checked first
        frames = sf.info(str(soundtrack)).frames
        sf.write(background, .05 * np.sin(np.arange(frames) * 2 * np.pi * 1500 / 48_000), 48_000, format="FLAC")
        voices.write_bytes(b"voices"); progress(1.0)
    monkeypatch.setattr(pipeline, "separate_cinematic_audio", separate)

    store = JobStore(tmp_path / "jobs.db")
    store.create({"id": "one", "status": "queued", "folder": str(tmp_path / "jobs" / "one"), "input_path": str(film),
                  "filename": film.name, "sidecars": [str(script)], "logs": [],
                  "options": {"target_language": "Chinese", "engine": "indextts", "audio_mode": "separate",
                              "output_dir": str(tmp_path / "finished")}})
    shown, bar, places, save = [], [], [], store.update
    monkeypatch.setattr(store, "update", lambda *a, **k: (shown.append(str(k.get("stage"))), bar.append(k["progress"]) if "progress" in k else None,
                                                          places.append(k["milestone"]) if "milestone" in k else None, save(*a, **k))[3])
    pipeline.run_pipeline("one", store)

    job = store.get("one")
    assert not job.get("error"), job["error"]
    # The lines came back last to first; the count only climbs.
    assert [stage for stage in shown if stage.startswith(("Voicing line", "Second take"))] == [
        "Voicing line 1 of 3 · 33%", "Voicing line 2 of 3 · 67%", "Voicing line 3 of 3 · 100%",
        "Second take of rushed line 1 of 2 · 50%", "Second take of rushed line 2 of 2 · 100%"]
    # Every step says how far it is, except those that are over at once or cannot be measured.
    silent = {stage for stage in shown if stage != "None" and "%" not in stage}
    assert silent <= {"Inspecting media", "Registering recurring characters across the whole film", "Finding the best dialogue source",
                      "Prepared 4 Chinese voice lines", "Loading the speaker model", "Registering visible speakers and mouth motion",
                      "Matched 2 source voices", "Translating", "Chinese dub ready to watch"}
    assert bar == sorted(bar) and bar[-1] == 100                      # the bar never goes back
    assert places == sorted(places)                                   # and neither do the names of the steps under it
    assert job["qc"]["failures"] == []
    assert translated == [["The blue kettle is full of marbles.", "Who put them there?", "It was the gardener."]]
    # Nothing is flagged because a check was skipped; the second speaker really is uncertain.
    assert [cue["review_reasons"] for cue in job["cues"]] == [[], ["speaker identity is uncertain"], []]
    assert [cue["speaker_id"] for cue in job["cues"]] == [1, 2, 1]
    assert all(item["emotion_vector"] is None for item in voiced)
    assert all((item["emotion_audio"] is not None) == middle for item in voiced)
    assert timed == ([4] if middle else []) and matched == ([1] if middle else [])
    assert "speaker-references" not in voiced[1]["reference"]        # an uncertain speaker keeps the line's own voice
    assert prepared == [1]
    # Music and effects play where nobody speaks, and nothing of the original voices (220 Hz) is left.
    mixed, rate = sf.read(tmp_path / "jobs" / "one" / "english-mix.flac", always_2d=True)
    quiet = mixed[int(11.5 * rate):int(13 * rate), 0]
    pitch = lambda hertz: 2 * abs(np.mean(quiet * np.exp(-2j * np.pi * hertz * np.arange(len(quiet)) / rate)))
    assert pitch(1500) > .01 and pitch(220) < .02 * pitch(1500)
    assert float(pipeline.loudnorm_measure(tmp_path / "jobs" / "one" / "english-mix.flac", -23, 18)["input_i"]) == pytest.approx(-23, abs=.3)
    assert not list((tmp_path / "jobs" / "one").glob("*.partial.flac"))
    # Finished means waiting for the person: one video in the output folder, and something to play.
    assert [path.name for path in (tmp_path / "finished").glob("*.*")] == ["Invented film.chinese.dub.mkv"]
    assert job["status"] == "complete" and job["review"] == {"state": "pending"} and Path(job["output_path"]).is_file()
    kinds = [item["codec_type"] for item in pipeline.probe_media(Path(job["output_path"]))["streams"]]
    assert kinds == ["video", "audio", *["subtitle"] * 4] and (tmp_path / "jobs" / "one" / "preview.mp4").is_file()


def test_a_wrong_subtitle_file_is_reported_before_the_long_work(tmp_path, monkeypatch):
    film, script = tmp_path / "Invented film.mkv", tmp_path / "Other film.srt"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=14", "-f", "lavfi", "-i",
                    "sine=f=220:d=14", "-c:v", "mpeg4", "-c:a", "aac", str(film)], check=True)
    script.write_text("1\n00:00:01,000 --> 00:00:04,000\nThe blue kettle is full of marbles.\n", encoding="utf-8")
    monkeypatch.setattr(settings, "dub_separation", False)
    monkeypatch.setattr(settings, "dub_background", True)
    monkeypatch.setattr(settings, "dub_align_subtitles", True)
    monkeypatch.setattr(settings, "dub_workdir", tmp_path)
    monkeypatch.setattr(pipeline, "inspect_system", lambda: {"cuda": True})
    monkeypatch.setattr(pipeline, "gpu_stage", lambda *a, **k: nullcontext())
    monkeypatch.setattr(pipeline, "separate_cinematic_audio", lambda *a: pytest.fail("the music was separated first"))
    monkeypatch.setattr(pipeline.subtitle_script, "align_cards", lambda cards, *a: [
        [{"word": word, "start": 9, "end": 9.4, "probability": 1.0} for word in card["text"].split()] for card in cards])
    monkeypatch.setattr(pipeline, "transcribe_long_audio", lambda *a, **k: [
        {"words": [{"word": f"other{n}", "start": n * .1, "end": n * .1 + .1} for n in range(120)]}])
    store = JobStore(tmp_path / "jobs.db")
    store.create({"id": "one", "status": "queued", "folder": str(tmp_path / "jobs" / "one"), "input_path": str(film), "filename": film.name,
                  "sidecars": [str(script)], "logs": [], "options": {"target_language": "Chinese", "engine": "indextts", "audio_mode": "separate",
                                                                   "output_dir": str(tmp_path / "finished")}})
    pipeline.run_pipeline("one", store)
    job = store.get("one")
    assert job["status"] == "error" and job["error"].startswith("The subtitle file does not belong to this video")
    assert not list((tmp_path / "finished").glob("*.mkv"))


def test_a_shout_keeps_the_original_sound_but_not_its_neighbours(tmp_path):
    from app.services.dialogue import is_nonverbal_filler
    assert is_nonverbal_filler("D'oh!") and not is_nonverbal_filler("47.")
    rate = 48_000
    sf.write(tmp_path / "film.flac", np.full(rate * 6, .5), rate)
    sf.write(tmp_path / "bed.flac", np.full(rate * 6, .1), rate)
    cues = [{"start": 1.0, "end": 1.99}, {"start": 2.0, "end": 2.5, "nonverbal_filler": True}, {"start": 2.51, "end": 3.0},
            {"start": 4.0, "end": 5.0}, {"start": 4.2, "end": 4.6, "nonverbal_filler": True}]       # shouted over a line
    assert pipeline.keep_original_shouts(tmp_path / "film.flac", tmp_path / "bed.flac", cues, tmp_path / "out.flac") == 1
    heard, _ = sf.read(tmp_path / "out.flac")
    assert heard[int(2.25 * rate)] == pytest.approx(.5, abs=.001)
    outside = np.r_[heard[:int(1.99 * rate)], heard[int(2.51 * rate):]]
    assert np.allclose(outside, .1, atol=.001) and np.abs(np.diff(heard)).max() < .001        # no clicks


@pytest.mark.parametrize("channels,louder", [(1, 1), (2, 1), (1, 2.5)])
def test_every_mix_gets_the_same_loudness_and_keeps_its_ending(tmp_path, channels, louder):
    rate, time = 48_000, np.arange(48_000 * 4) / 48_000
    bed = louder * .1 * np.sin(2 * np.pi * 1500 * time)
    speech = louder * .2 * np.sin(2 * np.pi * 300 * time) * (time < 2)
    sf.write(tmp_path / "bed.flac", np.stack([bed] * channels, 1), rate)
    sf.write(tmp_path / "voice.flac", np.stack([speech] * 2, 1), rate)
    pipeline.mix_audio(tmp_path / "bed.flac", tmp_path / "voice.flac", tmp_path / "mix.flac", 4.0, "separate", tmp_path / "bed.flac")
    mix, _ = sf.read(tmp_path / "mix.flac", always_2d=True)
    level = lambda hertz, a, b: 2 * abs(np.mean(mix[int(a * rate):int(b * rate), 0] * np.exp(-2j * np.pi * hertz * time[int(a * rate):int(b * rate)])))
    assert float(pipeline.loudnorm_measure(tmp_path / "mix.flac", -23, 18)["input_i"]) == pytest.approx(-23, abs=.3)
    assert level(1500, .5, 1.5) < .6 * level(1500, 2.8, 3.3) < level(300, .5, 1.5)       # the background dips under speech
    assert len(mix) == rate * 4 and level(1500, 3.9, 3.99) == pytest.approx(level(1500, 2.8, 3.3), rel=.03)


def test_only_a_card_that_carries_on_is_joined():
    def card(number, start, end, text, **more):
        return {"id": number, "start": start, "end": end, "source": text, "english": text, "words": [], **more}
    cues = merge_by_sentence([card(1, 0, 1, "I left the ladder"), card(2, 1.1, 2, "behind the shed."),
                              card(3, 2.2, 3, "But the gate—"), card(4, 3.1, 4, "Never mind the gate"),
                              card(5, 4.1, 5, "so it goes", simultaneous_card=True)])
    assert [cue["source"] for cue in cues] == ["I left the ladder behind the shed.", "But the gate—", "Never mind the gate", "so it goes"]
    assert all("speaker_id" not in cue and cue["utterance"] for cue in cues)


def test_early_translation_keeps_what_was_learned_meanwhile():
    cues = [{"source": "One spoon.", "english": "One spoon."}]
    early = EarlyTranslation(lambda lines, report, check: [{**line, "english": "一把勺子"} for line in lines], cues, lambda: None)
    cues[0]["speaker_id"] = 3
    early.finish(cues, lambda: None, lambda *a: None)
    assert cues == [{"source": "One spoon.", "english": "一把勺子", "speaker_id": 3}]


def test_early_translation_reports_its_failure_and_can_be_stopped():
    def broken(lines, report, check):
        raise RuntimeError("no model")
    early = EarlyTranslation(broken, [{}], lambda: None)
    with pytest.raises(RuntimeError, match="no model"):
        early.finish([{}], lambda: None, lambda *a: None)

    def endless(lines, report, check):
        while True:
            check()
    early = EarlyTranslation(endless, [{}], lambda: None)
    early.stop()
    assert not early.thread.is_alive()


class Model:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def create_chat_completion(self, messages, **options):
        self.prompts.append((messages[0]["content"], options))
        text, reason = self.answers.pop(0)
        return {"choices": [{"message": {"content": text}, "finish_reason": reason}], "usage": {}}


def test_plain_translation_is_one_short_request_per_line(monkeypatch):
    monkeypatch.setattr(adapter_worker, "TARGET", "Chinese")
    monkeypatch.setattr(adapter_worker, "TARGET_LABEL", "Simplified Chinese")
    cues = [{"start": 0, "end": 2, "source": "The kettle is blue.", "english": "x", "translation_is_target": False},
            {"start": 2, "end": 3, "source": "Oh!", "english": "Oh!", "translation_is_target": True},
            {"start": 3, "end": 5, "source": "Bring me the ladder.", "english": "x", "translation_is_target": False}]
    model = Model(("译文：“水壶是蓝色的。”\n（注：直译）", "stop"), ("把梯子拿给我……", "length"), ('{"translation": "把梯子拿来。"}', "stop"))
    adapter_worker.plain_pass(model, cues)
    assert [cue["english"] for cue in cues] == ["水壶是蓝色的。", "Oh!", "把梯子拿来。"]     # the cut-off answer was asked again
    assert "response_format" not in model.prompts[0][1] and "response_format" in model.prompts[2][1]
    shared = "Film scene, for context only:\nThe kettle is blue.\nOh!\nBring me the ladder."
    assert all(prompt.startswith(shared) for prompt, _ in model.prompts[:2])         # so the model reads the scene once


def test_only_a_line_that_cannot_fit_is_shortened(monkeypatch):
    monkeypatch.setattr(adapter_worker, "TARGET", "Chinese")
    monkeypatch.setattr(adapter_worker, "TARGET_LABEL", "Simplified Chinese")
    monkeypatch.setattr(settings, "dub_shorten_only_misfits", True)

    def lines(following=4.3):
        return [{"start": 0, "end": 3, "source": "The kettle is blue.", "english": "x", "translation_is_target": False},
                {"start": 3, "end": 4.2, "source": "Can you bring me the long ladder now?", "english": "x", "translation_is_target": False},
                {"start": following, "end": following + 1, "source": "Oh!", "english": "Oh!", "translation_is_target": True}]
    long = "请问你现在能不能把那架长梯子拿过来给我？"
    cues, model = lines(), Model(("水壶是蓝色的。", "stop"), (long, "stop"), ("你能把长梯子拿来给我？", "stop"))
    adapter_worker.plain_pass(model, cues)
    assert [cue["english"] for cue in cues] == ["水壶是蓝色的。", "你能把长梯子拿来给我？", "Oh!"] and cues[1]["faithful_translation"] == long
    assert "at most" not in model.prompts[0][0] and "kettle" not in model.prompts[2][0] and len(model.prompts) == 3
    # With enough silence after it, the whole line can be said.
    cues, model = lines(following=12), Model(("水壶是蓝色的。", "stop"), (long, "stop"))
    adapter_worker.plain_pass(model, cues)
    assert cues[1]["english"] == long and len(model.prompts) == 2
    # An answer to the line, another line, or one that is cut off, no shorter or far too short is not used.
    for answer in (("好的，我现在就把梯子拿过来。", "stop"), ("昨天厨房里谁吃完了蛋糕？", "stop"), ("你能把长梯子拿来给我？", "length"),
                   (long, "stop"), ("能拿？", "stop"), ("", "stop")):
        cues = lines(); adapter_worker.plain_pass(Model(("水壶是蓝色的。", "stop"), (long, "stop"), answer), cues)
        assert cues[1]["english"] == long


def test_a_rushed_line_gets_one_more_take_and_keeps_the_better(tmp_path, monkeypatch, capsys):
    from app.services import tts_worker
    monkeypatch.setattr(settings, "dub_second_take_rushed", True)
    # Seconds of voice in the first and second take, for a slot of one second.
    takes = {0: [.9], 1: [1.8, 1.0], 2: [1.5, 1.9], 3: [1.6, .3], 4: [1.7]}      # the last cannot be voiced again

    class Group:
        def __init__(self, model):
            pass

        def synthesize(self, items, language, done):
            left = []
            for item in items:
                if not takes[item["cue_index"]]:
                    left.append(item)
                    continue
                seconds = takes[item["cue_index"]].pop(0)
                sf.write(item["raw"], .2 * np.sin(np.arange(int(22_050 * seconds)) * .06), 22_050)
                done(item, 1.0)
            return left
    monkeypatch.setattr(fast_voice, "GroupVoice", Group)
    engine = type("Engine", (), {"_load": lambda self: None})()
    items = [{"cue_index": n, "text": "水壶是蓝色的", "language": "ZH", "target": 1.0,
              "raw": str(tmp_path / f"raw{n}.wav"), "fitted": str(tmp_path / f"fitted{n}.wav")} for n in range(5)]
    tts_worker.voice_together(engine, items)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    last = {event["cue_index"]: event for event in events}
    assert [last[n].get("second_take") for n in range(5)] == [None, "used", "not better", "not better", "not better"]   # line 3 lost its words
    assert [event["rushed_lines"] for event in events if event.get("second_take")] == [4] * 4
    assert sf.info(items[1]["raw"]).duration == pytest.approx(1.0, abs=.01) and sf.info(items[2]["raw"]).duration == pytest.approx(1.5, abs=.01)
    assert last[2]["stretch_percent"] > 12 and not any(takes.values())
    assert [event["progress"] for event in events] == sorted(event["progress"] for event in events) and events[-1]["progress"] == 1
    assert not list(tmp_path.glob("*.second.wav"))


def test_a_line_may_use_part_of_the_silence_after_it():
    cues = [{"start": 0, "end": 1}, {"start": 1.25, "end": 2}, {"start": 9, "end": 10}]
    assert adapter_worker.room_for(cues, 0) == pytest.approx(1.1)
    assert adapter_worker.room_for(cues, 1) == pytest.approx(.75 * 1.45)


def test_groups_hold_similar_lines_and_every_line_once():
    found = fast_voice.groups([9, 1, 8, 2, 7], 2)
    assert found == [[1, 3], [4, 2], [0]]


def test_the_speed_comes_from_the_real_length():
    assert fast_voice.fitted_factor(2.0, 2.2) == pytest.approx(1.1)
    assert fast_voice.fitted_factor(4.0, 1.0) == .80 and fast_voice.fitted_factor(1.0, 9.0) == 1.25


def test_an_unused_voice_program_is_stopped(monkeypatch):
    import sys
    real = subprocess.Popen
    monkeypatch.setattr(tts, "_start_voice_worker", lambda *a: real(
        [sys.executable, "-c", "import sys; sys.stdin.readline()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
    tts.prepare_voice_worker(); process = tts._prepared
    tts.discard_voice_worker()
    assert process.poll() is not None and tts._prepared is None


def test_the_prepared_voice_program_is_given_the_lines(monkeypatch, tmp_path):
    import sys
    real, started = subprocess.Popen, []

    def start(*arguments):
        started.append(arguments)
        return real([sys.executable, "-c", "import sys; print('got', sys.stdin.readline().strip())"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    monkeypatch.setattr(tts, "_start_voice_worker", start)
    tts.prepare_voice_worker()
    process = tts._voice_worker(tmp_path / "lines.json")
    assert process.stdout.read().strip() == f"got {tmp_path / 'lines.json'}" and started == [("--wait",)]
    process.wait()


def test_the_pause_check_does_not_load_the_lines(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    store.create({"id": "one", "cues": [{"id": 1}]})
    assert store.control("one") is None and store.control("missing") is None
    store.update("one", control="pause")
    assert store.control("one") == "pause"
