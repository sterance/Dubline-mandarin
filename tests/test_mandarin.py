import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.config import settings
from app.services import adapter_worker, mandarin
from app.services.pipeline import remux, write_exports
from app.services.qc import DUB_TRACK_MARKER, media_qc, normalize_words
from app.services.subtitles import assign_subtitles_to_speech, parse_srt


# --- speech rate ---------------------------------------------------------------

@pytest.fixture
def fake_voice(monkeypatch, tmp_path):
    """Runs the real TTS worker with a voice that speaks at a known, hidden rate."""
    from app.services import tts, tts_worker

    def run(lines, true_rate):
        calls = []

        class Model:
            def infer(self, text, output_path, duration_factor, **_):
                seconds = mandarin.syllables(text) / true_rate * duration_factor
                calls.append((text, duration_factor))
                t = np.arange(round(seconds * 24_000)) / 24_000
                sf.write(output_path, (0.3 * np.sin(2 * np.pi * 180 * t)).astype("float32"), 24_000)

        monkeypatch.setattr(tts.IndexTTSEngine, "_load", lambda self: Model())
        monkeypatch.setattr(settings, "dub_gpu_line_cooldown_seconds", 0)
        monkeypatch.setattr(tts_worker.os, "_exit", lambda code: None)
        items = [{"text": text, "reference": "r.wav", "raw": str(tmp_path / f"raw{i}.wav"), "fitted": str(tmp_path / f"fit{i}.wav"),
                  "target": target, "emotion_strength": 0.6, "language": "ZH", "cue_index": i} for i, (text, target) in enumerate(lines)]
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps({"engine": "indextts", "items": items}), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["w", "--manifest", str(manifest)])
        tts_worker.main()
        return calls
    return run


LINES = [("最后一个甜甜圈是你吃的吗？", 2.6), ("我十分钟后就得上班了。", 2.2), ("我们应该在晚饭前给你妹妹打个电话。", 3.4),
         ("你能不能把电视的声音关小一点？", 3.0), ("我从来没说过这样的话。", 2.1), ("明天早上记得把垃圾拿出去。", 2.5)]


@pytest.mark.parametrize("true_rate", [4.0, 4.8, 5.8])
def test_mandarin_lines_fit_their_slots_at_natural_speed(fake_voice, capsys, true_rate):
    fake_voice(LINES, true_rate)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"progress"')]
    assert len(events) == len(LINES)
    for event in events:
        assert event["stretch_percent"] <= 8.0, event
    for event in events[3:]:                                    # after calibration nothing is rushed or left half empty
        assert event["active_fill_percent"] >= 80, event


def test_rate_is_learned_and_impossible_lines_are_not_retried(fake_voice, capsys):
    calls = fake_voice(LINES + [("这句话实在是太长了根本不可能在一秒钟之内说完", 1.0)], 5.8)
    assert [factor for text, factor in calls if text.startswith("这句话")] == [mandarin.FASTEST]
    assert all(mandarin.FASTEST <= factor <= mandarin.SLOWEST for _, factor in calls)


def test_other_languages_keep_the_original_duration_model():
    from app.services.tts import IndexTTSEngine
    assert IndexTTSEngine("preview").plan_factor("x" * 28, 2.0, "EN") == pytest.approx(1.0)
    assert IndexTTSEngine("preview").plan_factor("x" * 14, 9.0, "ES") == 1.8


# --- translation fitting -------------------------------------------------------

def test_duration_model_distinguishes_long_from_short_chinese(monkeypatch):
    long, short = "我们应该在晚饭前给你妹妹打个电话。", "晚饭前给你妹妹打电话。"
    monkeypatch.setattr(adapter_worker, "TARGET", "Chinese")
    assert adapter_worker.predicted_seconds(long) > adapter_worker.predicted_seconds(short) * 1.4
    assert adapter_worker.hard_line({"start": 0, "end": 2.0, "faithful_translation": long})
    assert not adapter_worker.hard_line({"start": 0, "end": 4.0, "faithful_translation": long})
    best, _ = adapter_worker.choose_candidate(long, [short], 2.2, True, semantic=[
        {"index": i, "adequacy": .9, "terminology": 1, "register": .9} for i in (0, 1)], cue={"start": 0, "end": 2.2})
    assert best == short
    assert adapter_worker.plausible_length("We should call your sister before dinner.", long)
    assert not adapter_worker.plausible_length("Oh no.", long * 2)
    monkeypatch.setattr(adapter_worker, "TARGET", "English")
    assert adapter_worker.predicted_seconds("one two three") == pytest.approx(3 / 2.65)


# --- spoken-word check ------------------------------------------------------------

def test_spoken_check_accepts_equivalent_chinese_and_rejects_wrong_words():
    assert normalize_words("我10分钟后到。", "zh") == normalize_words("我十分鐘後到", "zh")
    assert normalize_words("他在银<行|HANG2>里", "zh") == normalize_words("他在银行里", "zh")
    assert normalize_words("今天很热", "zh") != normalize_words("明天很冷", "zh")
    assert normalize_words("I have 10", "en") == "i have ten"


def test_numbers():
    expected = {0: "零", 10: "十", 15: "十五", 105: "一百零五", 110: "一百一十", 1005: "一千零五", 10500: "一万零五百", 100005: "十万零五"}
    assert {n: mandarin.number_to_hanzi(n) for n in expected} == expected
    assert mandarin.spell_numbers("1999年涨了20%") == "一九九九年涨了百分之二十"


# --- subtitles onto speech -----------------------------------------------------------

def speech(start, text, pace=.3):
    words = [{"word": w, "start": start + i * pace, "end": start + i * pace + .25} for i, w in enumerate(text.split())]
    return {"start": start, "end": words[-1]["end"], "source": text, "words": words}


def card(start, end, text, **extra):
    return {"start": start, "end": end, "text": text, **extra}


def test_card_spanning_two_speech_cues_is_not_repeated():
    cues = [speech(1.0, "did you lock the door"), speech(4.0, "because i can hear someone")]
    assign_subtitles_to_speech([card(1.0, 5.6, "Did you lock the door? Because I can hear someone.")], cues)
    assert [c["source"] for c in cues] == ["Did you lock the door?", "Because I can hear someone."]


def test_two_cards_in_one_cue_and_partial_overlap():
    cues = [speech(0.0, "put the ladder back in the garage before it rains"), speech(4.0, "i mean it")]
    assign_subtitles_to_speech([card(0, 1.5, "Put the ladder back"), card(1.55, 5.0, "in the garage before it rains. I mean it!")], cues)
    assert [c["source"] for c in cues] == ["Put the ladder back in the garage before it rains.", "I mean it!"]


def test_paraphrased_card_uses_every_word_once():
    cues = [speech(0.0, "aaa bbb ccc ddd"), speech(2.0, "eee fff ggg hhh")]
    text = "Something else entirely, but split sensibly."
    assign_subtitles_to_speech([card(0, 3.2, text)], cues)
    assert " ".join(c["source"] for c in cues) == text and all(c["source"] for c in cues)


def test_two_speaker_card_and_unsubtitled_speech(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:04,000\n- Where are my keys?\n- On the table.\n", encoding="utf-8")
    cues = [speech(1.0, "where are my keys"), speech(2.6, "on the table"), speech(9.0, "never mind")]
    assign_subtitles_to_speech(parse_srt(srt), cues)
    assert [c["source"] for c in cues] == ["Where are my keys?", "On the table.", "never mind"]


# --- study subtitles --------------------------------------------------------------------

def test_pinyin():
    assert mandarin.pinyin_line("他在银行里走了半天。") == "tā zài yínháng lǐ zǒu le bàntiān."
    assert mandarin.pinyin_line("西安的女儿去哪儿了？") == "xī'ān de nǚ'ér qù nǎr le?"
    assert mandarin.pinyin_line("我<行|XING2>你不<行|HANG2>") .count("xíng") == 1


def test_study_exports_match_the_final_dub(tmp_path):
    cues = [
        {"id": 1, "start": 1.0, "end": 3.0, "english": "他在银行里走了半天。", "spoken_text": "他在银<行|HANG2>里走了半天。",
         "source": "He walked around the bank for ages.", "speaker_id": 1, "qc": {"active_duration": 2.4}},
        {"id": 2, "start": 3.2, "end": 3.6, "english": "哦", "source": "Uh", "speaker_id": 1, "nonverbal_filler": True},
        {"id": 3, "start": 5.0, "end": 9.0, "english": "门锁了吗？我听见有人。", "source": "Is the door locked? I can hear someone.", "speaker_id": 1},
    ]
    clips = tmp_path / "clips"; clips.mkdir()
    for index in (1, 2, 3):
        sf.write(clips / f"{index:06d}.wav", np.zeros(24_000, dtype="float32"), 24_000)
    exports = write_exports(tmp_path, cues, clips, 10.0, "Chinese")
    study = parse_blocks(exports["study"]); plain = parse_blocks(exports["srt"])
    assert study[0][1:] == ["他在银行里走了半天。", "tā zài yínháng lǐ zǒu le bàntiān.", "He walked around the bank for ages."]
    assert [block[1] for block in plain] == ["他在银行里走了半天。", "门锁了吗？", "我听见有人。"]
    assert [block[-1] for block in study[1:]] == ["Is the door locked?", "I can hear someone."]
    assert study[0][0] == "00:00:01,000 --> 00:00:03,160"        # the card may not run into the next line
    assert "<" not in Path(exports["pinyin"]).read_text(encoding="utf-8").replace("-->", "")
    assert "study" not in write_exports(tmp_path, cues, clips, 10.0, "English")


def parse_blocks(path):
    return [block.split("\n")[1:] for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n")]


# --- track order ----------------------------------------------------------------------------

@pytest.mark.parametrize("position,originals", [("second", 1), ("second", 2), ("first", 2), ("second", 0)])
def test_dub_track_position(tmp_path, monkeypatch, position, originals):
    monkeypatch.setattr(settings, "dub_audio_track", position)
    source, mix, output = tmp_path / "s.mkv", tmp_path / "m.flac", tmp_path / "o.mkv"
    audio = [arg for i in range(originals) for arg in ("-f", "lavfi", "-i", f"sine=frequency={300 + i * 200}:duration=2")]
    maps = [arg for i in range(originals) for arg in ("-map", f"{i + 1}:a", f"-metadata:s:a:{i}", "language=eng", f"-metadata:s:a:{i}", f"title=Original {i}")]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=24:duration=2", *audio, "-map", "0:v", *maps,
                    "-c:v", "ffv1", "-c:a", "flac", str(source)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=2,volume=-20dB", "-c:a", "flac", str(mix)], check=True)
    remux(source, mix, output, target_language="Chinese")
    streams = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_streams", "-of", "json", str(output)],
                                        capture_output=True, text=True, encoding="utf-8", check=True).stdout)["streams"]
    titles = [s["tags"]["title"] for s in streams]
    where = 1 if position == "second" and originals else 0
    assert len(titles) == originals + 1 and DUB_TRACK_MARKER in titles[where] and streams[where]["tags"]["language"] == "zho"
    assert [t for t in titles if "Original" in t] == [f"Original {i}" for i in range(originals)]
    assert [s["disposition"]["default"] for s in streams] == [1] + [0] * originals
    evidence = media_qc(output, 2.0, source, expected_language="zho")
    assert evidence["streams_preserved_exactly"] and evidence["dub_lossless_track"]
    alone = media_qc(mix, 2.0)
    assert evidence["integrated_lufs"] == pytest.approx(alone["integrated_lufs"], abs=.2)      # measured the dub, not the original


def test_face_tracking_can_be_disabled(tmp_path, monkeypatch):
    from app.services.visual_speakers import build_face_registry, register_visual_speakers
    monkeypatch.setattr(settings, "dub_visual_speakers", False)
    assert not build_face_registry(Path("x.mkv"), tmp_path, 1.0, None, None)["available"]
    assert not register_visual_speakers(Path("x.mkv"), [], tmp_path, None, None)["available"]


# --- hearing-impaired subtitles, wrapped cards, songs --------------------------------------

def write_cards(path, *texts):
    path.write_text("\n".join(f"{i + 1}\n00:00:{i * 4:02d},000 --> 00:00:{i * 4 + 3:02d},000\n{text}\n" for i, text in enumerate(texts)), encoding="utf-8")
    return path


def test_music_marks_are_not_dialogue_and_wrapped_turns_stay_whole(tmp_path):
    cards = parse_srt(write_cards(tmp_path / "a.srt", "####[Band Playing]", "- ## [ All Singing ]\n- What was that?", "[ Door Slams ]\n-",
                                  "- I left the ladder\nbehind the shed.\n- Which shed?", "- You could have asked\nme first.\n- [ Sighs ]",
                                  "# We are the champions of nothing", "We're #1!"))
    assert [c["text"] for c in cards] == ["What was that?", "I left the ladder behind the shed.", "Which shed?", "You could have asked me first.",
                                          "We are the champions of nothing", "We're #1!"]
    assert [bool(c.get("keep_original")) for c in cards] == [False] * 4 + [True, False]
    assert [c["simultaneous_card"] for c in cards] == [False, True, True, False, False, False]


def test_song_lines_keep_the_original_and_do_not_merge_with_speech():
    from app.services.dialogue import merge_into_utterances
    cues = [speech(0.0, "we are the champions"), speech(1.5, "that was terrible")]
    assign_subtitles_to_speech([card(0, 1.4, "We are the champions", keep_original=True), card(1.5, 3, "That was terrible.")], cues)
    for c in cues: c["speaker_id"] = 1
    merged = merge_into_utterances(cues)
    assert [m["nonverbal_filler"] for m in merged] == [True, False]


def test_ellipsis_carries_a_sentence_on_only_before_lower_case():
    from app.services.dialogue import is_nonverbal_filler, merge_into_utterances
    def cue(start, text): return {"id": 1, "start": start, "end": start + 1, "source": text, "speaker_id": 1, "words": []}
    joined = merge_into_utterances([cue(0, "There will be a vote to decide..."), cue(1.2, "who pays for the fence.")])
    assert [m["source"] for m in joined] == ["There will be a vote to decide who pays for the fence."]
    assert len(merge_into_utterances([cue(0, "I thought..."), cue(1.2, "Never mind.")])) == 2
    assert all(is_nonverbal_filler(t) for t in ("D'oh!", "Aah! Oh!", "Whoo-hoo!")) and not is_nonverbal_filler("Oh no, the fence!")


@pytest.mark.parametrize("container", ["mkv", "mp4"])
@pytest.mark.parametrize("gop,start", [(48, 27.3), (250, 27.3), (250, 20.0), (250, 5.0)])
def test_selected_section_start_matches_its_audio(tmp_path, gop, start, container):
    from app.services.pipeline import keyframe_at_or_before
    rate = 48_000
    beeps = np.zeros(40 * rate, dtype="float32")
    for t in range(40): beeps[t * rate:t * rate + 2400] = 0.5 * np.sin(2 * np.pi * (400 + 20 * t) * np.arange(2400) / rate)
    sf.write(tmp_path / "a.wav", beeps, rate)
    source, section, audio = tmp_path / f"s.{container}", tmp_path / "x.mkv", tmp_path / "x.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24000/1001:d=40", "-i", str(tmp_path / "a.wav"),
                    "-c:v", "libx264", "-bf", "3", "-g", str(gop), "-sc_threshold", "0", "-c:a", "aac", str(source)], check=True)
    real = keyframe_at_or_before(source, start)
    assert start - gop / 23.9 <= real <= start
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{real + .15:.3f}", "-i", str(source), "-t", "10", "-map", "0", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", str(section)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(section), "-vn", "-af", "aresample=async=1:first_pts=0", "-ar", str(rate), "-ac", "1", str(audio)], check=True)
    heard, _ = sf.read(audio)
    loud = np.flatnonzero(np.abs(heard) > .1)
    onset = loud[np.r_[True, np.diff(loud) > 5000]][1]
    pitch = np.fft.rfftfreq(24_000, 1 / rate)[np.argmax(np.abs(np.fft.rfft(heard[onset:onset + 2300], 24_000)))]
    beep = round((pitch - 400) / 20)
    assert onset / rate == pytest.approx(beep - real, abs=.13)
