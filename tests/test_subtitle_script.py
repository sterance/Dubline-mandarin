"""The subtitle file is the script, and no original speech reaches the dub unasked."""

import numpy as np
import pytest

from app.config import settings
from app.services import pipeline, subtitle_script
from app.services.pipeline import SAMPLE_RATE, render_timeline
from app.services.subtitles import parse_srt

SRT = """1
00:00:01,000 --> 00:00:03,000
Megan, I bought a tractor.

2
00:00:03,100 --> 00:00:06,000
- Oh, my God, no.
- I'd call it an investment.

3
00:00:08,000 --> 00:00:10,000
[ Chuckles ]
Mm-hmm. Hi, Megan!
"""


@pytest.fixture
def cards(tmp_path):
    path = tmp_path / "invented.srt"
    path.write_text(SRT, encoding="utf-8")
    return parse_srt(path)


def speak(cards, shift=0.0):
    """Stand-in for the aligner: words spread evenly over each turn."""
    timed = []
    for card, (start, end) in zip(cards, subtitle_script._card_shares(cards)):
        words = subtitle_script._spoken_words(card["text"])
        step = (end - start) / len(words)
        timed.append([{"word": word, "start": start + shift + i * step, "end": start + shift + (i + 1) * step, "probability": 1.0}
                      for i, word in enumerate(words)])
    return timed


def build(cards, tmp_path, monkeypatch, aligned, **options):
    monkeypatch.setattr(pipeline, "audio_duration", lambda path: 12.0)
    monkeypatch.setattr(subtitle_script, "align_cards", aligned)
    monkeypatch.setattr(pipeline, "transcribe_long_audio", lambda *a, **k: pytest.fail("speech recognition was used"))
    return pipeline.cues_from_script(cards, tmp_path / "audio.flac", tmp_path, {"target_language": "Chinese", "audio_mode": "replace", **options},
                                     [], lambda: None, lambda *a: None, lambda message: None)[0]


def test_every_line_is_the_subtitle_wording_with_one_speaker_each(cards, tmp_path, monkeypatch):
    lines = build(cards, tmp_path, monkeypatch, lambda section, *a: speak(section))
    texts = ["Megan, I bought a tractor.", "Oh, my God, no.", "I'd call it an investment.", "Mm-hmm. Hi, Megan!"]
    for key in ("source", "english", "literal_translation", "adapted_dialogue"):      # the page shows "english"
        assert [line[key] for line in lines] == texts
    assert all(left["end"] <= right["start"] for left, right in zip(lines, lines[1:]))
    assert not any(line["translation_is_target"] for line in lines)


def test_lines_survive_without_an_aligner(cards, tmp_path, monkeypatch):
    lines = build(cards, tmp_path, monkeypatch, lambda *a: None)
    assert len(lines) == 4
    assert lines[1]["start"] == 3.1 and lines[1]["end"] == lines[2]["start"] and lines[2]["end"] == 6.0


def test_a_late_file_is_noticed_and_only_then_listened_to(cards, tmp_path, monkeypatch):
    assert subtitle_script.misplaced_share(cards, speak(cards)) == 0
    assert subtitle_script.misplaced_share(cards, speak(cards, 2.0)) > subtitle_script.MAX_MISPLACED
    asked = []

    def corrected(parsed, marks, *rest):
        asked.append(True)
        return [{**card, "start": card["start"] + 2, "end": card["end"] + 2} for card in parsed], marks
    monkeypatch.setattr(pipeline, "synchronise_subtitles", corrected)
    true_times = speak(cards, 2.0)
    lines = build(cards, tmp_path, monkeypatch, lambda *a: true_times)
    assert asked == [True]
    assert lines[0]["start"] == pytest.approx(3.0) and lines[0]["source"] == "Megan, I bought a tractor."


def test_words_go_back_to_their_own_cards(cards):
    windows = subtitle_script.alignment_windows(cards, 12.0)
    assert [window["cards"] for window in windows] == [[0, 1, 2, 3]]
    count = len(subtitle_script._spoken_words(windows[0]["text"]))
    timed = subtitle_script.share_words(cards, windows, [[["x", i, i + 1] for i in range(count)]])
    assert [[word["word"] for word in words] for words in timed] == [subtitle_script._spoken_words(card["text"]) for card in cards]
    assert subtitle_script.share_words(cards, windows, [[["x", 0, 1]]]) == [[], [], [], []]


def test_words_flung_outside_the_card_are_pulled_back(cards):
    timed = speak(cards)
    timed[3][0] = {**timed[3][0], "start": 6.1, "end": 6.4}
    line = subtitle_script.lines_from_cards(cards, timed, "English", False, 12.0)[-1]
    assert line["start"] >= 8.0 - subtitle_script.PAD


def test_songs_are_dubbed_when_no_original_audio_is_delivered(tmp_path):
    cues = [{"start": 0, "end": 2, "keep_original": True}]
    pipeline.keep_songs(cues, tmp_path, [], lambda: None, lambda message: None, True)
    assert "keep_original" not in cues[0]


def test_two_voices_in_a_line_do_not_leave_the_original_under_the_dub(tmp_path, monkeypatch):
    import soundfile as sf
    monkeypatch.setattr(settings, "dub_mute_whole_utterance", True)
    original, fitted = tmp_path / "original.flac", tmp_path / "fitted"
    fitted.mkdir()
    sf.write(original, np.full(SAMPLE_RATE * 2, .2, dtype=np.float32), SAMPLE_RATE)
    sf.write(fitted / "000001.wav", np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
    render_timeline([{"start": .5, "end": 1.5, "overlapping_speech": True}], fitted, tmp_path / "out.wav", 2.0, original)
    rendered, _ = sf.read(tmp_path / "out.wav")
    assert abs(rendered[SAMPLE_RATE]) < .001


def test_cards_after_the_end_of_the_video_are_dropped():
    cards = [{"start": 1.0, "end": 3.0, "text": "inside"}, {"start": 18.0, "end": 21.0, "text": "runs over"},
             {"start": 19.0, "end": 23.0, "text": "mostly after"}, {"start": 30.0, "end": 31.0, "text": "credits"}]
    assert [(card["text"], card["end"]) for card in pipeline.within_film(cards, 20.0)] == [("inside", 3.0), ("runs over", 20.0)]
