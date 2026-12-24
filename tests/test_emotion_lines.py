import pytest

from app.config import settings
from app.services.pipeline import follows_source_performance, lines_needing_emotion, target_seconds


def line(start, end, **values):
    return {"start": start, "end": end, "english": "x", "reference_quality": .05, **values}


def test_only_lines_that_use_the_text_are_read():
    cues = [line(0, 2), line(3, 5, reference_quality=0.0), line(6, 6.2), line(6.3, 8), line(9, 10, reference_quality=0.0, nonverbal_filler=True)]
    assert lines_needing_emotion(cues, "auto") == [1, 2]        # no usable original audio; too short to copy from
    assert lines_needing_emotion(cues, "text") == lines_needing_emotion(cues, "neutral") == [0, 1, 2, 3]
    assert lines_needing_emotion(cues, "source") == []


@pytest.mark.parametrize("mode", ["auto", "text", "neutral"])
def test_every_voiced_line_has_a_source_of_emotion(mode):
    cues = [line(i, i + length, reference_quality=quality)
            for i, (length, quality) in enumerate([(.1, .05), (.4, .05), (.9, .05), (.9, 0.0), (.3, 0.0)])]
    unread = lines_needing_emotion(cues, mode)
    for index, cue in enumerate(cues):
        assert follows_source_performance(cue, target_seconds(cues, index), mode) != (index in unread)


def test_readings_are_kept_but_made_when_an_edit_needs_them():
    cues = [line(0, 2, emotion_vector=None), line(2.1, 4, reference_quality=0.0, emotion_vector=[0.0] * 8)]
    assert lines_needing_emotion(cues, "auto") == []
    cues[0]["end"] = .2; cues[1]["start"] = .3                  # shortened by hand: too little audio to copy
    assert lines_needing_emotion(cues, "auto") == [0]


def test_a_take_may_use_part_of_the_following_silence(monkeypatch):
    monkeypatch.setattr(settings, "dub_lipsync_slack", False)
    cues = [line(0, 2), line(2.35, 4, mouth_visible=True), line(9, 10)]
    assert target_seconds(cues, 0) == pytest.approx(2.2)        # limited by the next line
    assert target_seconds(cues, 1) == pytest.approx(1.65 * 1.12)
    assert target_seconds(cues, 2) == pytest.approx(1.45)       # the last line
