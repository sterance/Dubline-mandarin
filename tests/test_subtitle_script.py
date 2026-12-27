"""The subtitle file is the script, and no original speech reaches the dub unasked."""

import numpy as np
import pytest

from app.config import settings
from app.services import pipeline, subtitle_script
from app.services.pipeline import SAMPLE_RATE, render_timeline
from app.services.dialogue import merge_into_utterances
from app.services.early_translation import merge_by_sentence
from app.services.subtitles import clean_cards, parse_srt, same_words, write_srt
from app.store import JobStore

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


def card(tmp_path, text):
    path = tmp_path / "card.srt"
    path.write_text(f"1\n00:00:01,000 --> 00:00:04,000\n{text}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("text, people", [
    ("More soup, Megan?\n- Thanks.", ["More soup, Megan?", "Thanks."]),                      # one dash is enough
    ("-More soup?\n-Thanks.", ["More soup?", "Thanks."]),
    ("I hid the ladder\nbehind the shed.\n- which shed?", ["I hid the ladder behind the shed.", "which shed?"]),
    ("- I hid the ladder\nbehind the shed.", ["I hid the ladder behind the shed."]),
    ("I thought we could--\n- Never!", ["I thought we could--", "Never!"]),
    ("I hid the ladder\n- you know - there.", ["I hid the ladder - you know - there."]),      # a pause, not a person
    ("- Megan,\n- was it the rake?", ["Megan,", "was it the rake?"]),
    ("Nobody here is anti\n-ladder.", ["Nobody here is anti-ladder."]),
    ("{\\an8}The shed{\\need a ladder? Call us} is shut.", ["The shed is shut."]),
    ("Drop the rake! - I'm dropping it.", ["Drop the rake!", "I'm dropping it."]),
    ("&gt;&gt; Good evening.\n&gt;&gt; Is it?", ["Good evening.", "Is it?"]),
    ('<font color="#ffff00">Whose rake is\nthis?</font><font color="#00ffff"> Mine.</font>\n<font color="#ffff00">Oh.</font>',
     ["Whose rake is this?", "Mine.", "Oh."]),
    ('I <font color="#ffff00">really</font> mean it.', ["I really mean it."]),                # emphasis
    ("<i>The shed<br>is locked.</i>", ["The shed is locked."]),
    ("The shed\nIs locked.\n-", ["The shed is locked."]),
    ("One.\nTwo.", ["One. Two."]),
])
def test_a_line_break_means_another_speaker_and_nothing_else(tmp_path, text, people):
    source = card(tmp_path, text)
    before = source.read_bytes()
    assert [item["text"] for item in parse_srt(source)] == [item.strip("- ") for item in people]
    assert [item["simultaneous_card"] for item in parse_srt(source)] == [len(people) > 1] * len(people)
    tidy = tmp_path / "tidy.srt"
    write_srt(clean_cards(source), tidy)
    lines = tidy.read_text(encoding="utf-8").strip().split("\n")[2:]
    assert lines == ([f"- {item}" for item in people] if len(people) > 1 else people)
    assert same_words(clean_cards(tidy), source) and not same_words([{"text": "Something else"}], source)
    assert clean_cards(tidy) == clean_cards(source) and source.read_bytes() == before


def test_names_start_a_speaker_and_sound_notes_stay_only_in_the_tidy_file(tmp_path):
    source = card(tmp_path, "MEGAN: The rake?\nJOSEF: [sighs]\nIn the shed.")
    assert [(item["subtitle_speaker_hint"], item["text"]) for item in parse_srt(source)] == [("Megan", "The rake?"), ("Josef", "In the shed.")]
    assert "- JOSEF: [sighs] In the shed." in clean_cards(source)[0]["text"]
    assert len(parse_srt(card(tmp_path, "THE SHED IS SHUT.\nREMEMBER: KNOCK."))) == 1       # capitals throughout


def test_the_two_speakers_of_one_card_are_never_joined_again(tmp_path):
    lines = subtitle_script.lines_from_cards(parse_srt(card(tmp_path, "I thought we could--\n- never, Megan!")), None, "English", False, 10.0)
    assert len(lines) == 2 and lines[0]["end"] <= lines[1]["start"]
    assert len(merge_by_sentence(lines)) == 2
    merged = merge_into_utterances([{**line, "id": number, "speaker_id": 1} for number, line in enumerate(lines, 1)])
    assert [item["shared_cards"] for item in merged] == [[0], [0]]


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


# --- the file decides the words ---------------------------------------------------------

def dub_lines(tmp_path, monkeypatch, text, heard=None, name="invented.srt", **options):
    """The lines a job would dub. ``heard``: what speech recognition finds, when it may be asked at all."""
    script = tmp_path / name
    script.write_text(text, encoding="utf-8")
    logs = []
    monkeypatch.setattr(settings, "dub_align_subtitles", True)
    monkeypatch.setattr(pipeline, "audio_duration", lambda path: 60.0)
    monkeypatch.setattr(subtitle_script, "align_cards", lambda cards, *a: speak(cards, 30.0 if heard else 0.0))
    monkeypatch.setattr(pipeline, "transcribe_long_audio",
                        lambda *a, **k: [{"words": heard}] if heard else pytest.fail("speech recognition was used"))
    return pipeline.build_cues(tmp_path / "film.mkv", tmp_path / "audio.flac", tmp_path, {"sidecars": [str(script)]}, {"streams": []},
                               {"source_language": "auto", "target_language": "Chinese", "audio_mode": "replace", "subtitle_mode": "sidecar", **options},
                               lambda: None, lambda *a: None, logs.append)


@pytest.mark.parametrize("words", ["Vamos, Pepe!", "D'oh! Hmm... Barney?", "The ladder is behind the shed."])
@pytest.mark.parametrize("mode", ["sidecar", "auto", "embedded"])
def test_the_words_are_the_files_whatever_they_look_like(tmp_path, monkeypatch, words, mode):
    lines, note = dub_lines(tmp_path, monkeypatch, f"1\n00:00:01,000 --> 00:00:04,000\n{words}\n", subtitle_mode=mode)
    assert [line["source"] for line in lines] == [words] and "invented.srt" in note
    assert lines[0]["source_language"] == "English" and lines[0]["source_is_subtitle"]


def test_a_file_for_another_video_stops_the_job(tmp_path, monkeypatch):
    heard = [{"word": f"otherword{n}", "start": n * .3, "end": n * .3 + .2} for n in range(150)]
    with pytest.raises(pipeline.SubtitleProblem, match="does not belong to this video"):
        dub_lines(tmp_path, monkeypatch, SRT, heard)
    # With too little speech to judge by, the file is trusted.
    lines, _ = dub_lines(tmp_path, monkeypatch, SRT, heard[:20])
    assert len(lines) == 4


@pytest.mark.parametrize("text", ["", "no times in here", "1\n00:50:00,000 --> 00:50:02,000\nFar after the end.\n"])
def test_an_unusable_file_is_never_replaced_by_listening(tmp_path, monkeypatch, text):
    with pytest.raises(pipeline.SubtitleProblem, match="nothing was dubbed"):
        dub_lines(tmp_path, monkeypatch, text)


def test_the_page_shows_the_plain_message(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.create({"id": "one", "filename": "Invented.mkv", "folder": str(tmp_path / "one"), "input_path": str(tmp_path / "Invented.mkv"),
                  "status": "queued", "stage": "", "progress": 0, "options": {}, "logs": []})
    monkeypatch.setattr(pipeline, "inspect_system", lambda: {"cuda": True})

    def refuse(path):
        raise pipeline.SubtitleProblem("The subtitle file does not belong to this video.")
    monkeypatch.setattr(pipeline, "probe_media", refuse)
    pipeline.run_pipeline("one", store)
    assert store.get("one")["error"] == "The subtitle file does not belong to this video." and store.get("one")["status"] == "error"
