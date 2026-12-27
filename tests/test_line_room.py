"""Short lines get the time they need: from the silence after them, and from their card when the aligner got lost."""

import numpy as np
import pytest
import soundfile as sf

from app.services import adapter_worker, mandarin, pipeline, subtitle_script
from app.services.audio_fit import fit_audio
from app.services.tts_worker import slot_for


def card(start, end, text):
    return {"start": start, "end": end, "text": text}


def spoken(*times):
    return [{"word": "x", "start": start, "end": end, "probability": 1.0} for start, end in times]


def times(cards, timed):
    return [(line["start"], line["end"]) for line in subtitle_script.lines_from_cards(cards, timed, "English", False, 60.0)]


def test_a_line_the_aligner_lost_keeps_its_cards_time():
    cards = [card(1, 3, "The ladder is green."), card(4, 7, "Nobody told the gardener about it."), card(8, 10, "He knows.")]
    good, last = spoken((1.2, 1.5), (1.5, 1.9), (1.9, 2.1), (2.1, 2.6)), spoken((8.3, 8.6), (8.6, 9.1))
    squeezed = spoken((7.5, 7.5), (7.5, 7.5), (7.5, 7.5), (7.5, 7.58), (7.58, 7.58), (7.58, 7.62))
    elsewhere = spoken(*[(20 + n, 20.5 + n) for n in range(6)])
    impossible = spoken(*[(5 + n * .03, 5.03 + n * .03) for n in range(6)])
    for lost in (squeezed, elsewhere, impossible):
        assert times(cards, [good, lost, last]) == [(1.2, 2.6), (4, 7), (8.3, 9.1)]
    # A few lost words do not matter.
    heard = spoken((4.5, 4.8), (4.8, 5.1), (5.1, 5.4), (5.4, 5.9), (5.9, 5.9), (5.9, 5.9))
    assert times(cards, [good, heard, last])[1] == (4.5, 5.9)


def test_a_cards_time_never_covers_what_was_heard_around_it():
    cards = [card(1, 3, "The ladder is green."), card(3, 6, "Who said so?"), card(6, 8, "He did.")]
    timed = [spoken((2.4, 2.7), (2.7, 3.0), (3.0, 3.2), (3.2, 3.5)), spoken((9, 9), (9, 9), (9, 9)), spoken((5.6, 5.9), (5.9, 6.3))]
    assert times(cards, timed) == [(2.4, 3.5), (3.5, 5.6), (5.6, 6.3)]


def test_a_take_may_run_on_as_far_as_its_words_need():
    text = "好的，我知道了"
    cues = [{"start": 0, "end": .3}, {"start": 9, "end": 9.3}, {"start": 9.9, "end": 10.2}, {"start": 20, "end": 20.3, "mouth_visible": True}]
    assert pipeline.room_seconds(cues, 0, text) == pytest.approx(mandarin.longest_natural_seconds(text))
    assert pipeline.room_seconds(cues, 1, text) == pytest.approx(.75)            # stops before the next line
    assert pipeline.room_seconds(cues, 3, text) == pipeline.target_seconds(cues, 3)
    long = {"start": 30, "end": 36}
    assert pipeline.room_seconds([long], 0, text) == pipeline.target_seconds([long], 0)   # it never gets less
    assert adapter_worker.room_for(cues, 0) == pytest.approx(.3 * 1.45)


def test_the_voice_aims_for_normal_speed_when_there_is_room():
    text = "好的，我知道了"
    normal = mandarin.predicted_seconds(text)
    assert slot_for({"text": text, "target": .4, "room": 9}) == pytest.approx(normal)
    assert slot_for({"text": text, "target": .4, "room": .6}) == .6
    assert slot_for({"text": text, "target": 5, "room": 5}) == 5
    assert slot_for({"text": text, "target": .4}) == .4


def test_a_long_take_uses_the_room_before_it_is_sped_up(tmp_path):
    take, fitted = tmp_path / "take.wav", tmp_path / "fitted.wav"
    sf.write(take, .2 * np.sin(np.arange(22_050) * .06), 22_050)
    assert fit_audio(take, fitted, .4)["stretch_percent"] > 100
    assert fit_audio(take, fitted, .4, room=2.0)["stretch_percent"] == 0
    assert sf.info(fitted).duration == pytest.approx(1.0, abs=.02)               # no longer than the take
    assert 10 < fit_audio(take, fitted, .4, room=.8)["stretch_percent"] < 40
    assert sf.info(fitted).duration == pytest.approx(.8, abs=.01)
    fit_audio(take, fitted, 1.5, room=3.0)
    assert sf.info(fitted).duration == pytest.approx(1.5, abs=.01)


def test_the_lines_are_counted_from_the_subtitle_file(tmp_path):
    script = tmp_path / "Invented.srt"
    script.write_text("1\n00:00:01,000 --> 00:00:02,500\nThe blue kettle is\n\n2\n00:00:02,600 --> 00:00:04,000\nfull of marbles.\n\n"
                      "3\n00:00:05,000 --> 00:00:07,000\nWho put them there?\n", encoding="utf-8")
    assert pipeline.expected_lines([str(script)], 60) == 2
    assert pipeline.expected_lines([], 60) is None and pipeline.expected_lines([str(tmp_path / "missing.srt")], 60) is None
