"""Subtitle files used exactly as downloaded: timing, scanning errors, songs."""
import random

import pytest

from app.services import pipeline, review, singing, subtitle_sync
from app.services.subtitles import assign_subtitles_to_speech, parse_srt, repair_from_speech, write_srt

SYLLABLES = "ba ko mi tel ran sho vi lum der pa gri fen ost ul nah wex".split()


def film(seed=1, lines=150):
    """Cards with invented words, a few seconds apart."""
    rng, cards, clock = random.Random(seed), [], 5.0
    lexicon = ["".join(rng.choices(SYLLABLES, k=rng.randint(1, 3))) for _ in range(400)]
    for _ in range(lines):
        words = rng.choices(lexicon, k=rng.randint(3, 9))
        cards.append({"start": clock, "end": clock + len(words) * .33 + .4, "text": " ".join(words)})
        clock = cards[-1]["end"] + rng.uniform(.1, 6)
    return cards


def hear(cards, warp, low=0.0, high=1e9):
    rng, words = random.Random(9), []
    for card in cards:
        clock = card["start"] + rng.uniform(0, .3)
        for token in card["text"].split():
            if rng.random() > .05:
                words.append({"word": token if rng.random() > .08 else "misheard", "start": warp(clock), "end": warp(clock) + .3})
            clock += .33
    return [word for word in words if low <= word["start"] < high]


@pytest.mark.parametrize("warp,window", [
    (lambda t: t + 2.7, (0, 1e9)), (lambda t: t - 30, (0, 1e9)), (lambda t: t * 23.976 / 25 + 1, (0, 1e9)),
    (lambda t: t + (0 if t < 250 else 14 if t < 500 else 30), (0, 1e9)), (lambda t: t - 6, (300, 420)),
])
def test_subtitles_are_moved_to_where_their_words_are_heard(warp, window):
    cards = film()
    report = subtitle_sync.measure_sync(cards, hear(cards, warp, *window))
    assert report["status"] == "corrected"
    moved = [card["start"] for card in subtitle_sync.retime(cards, report)]
    wanted = [warp(card["start"]) for card in cards if max(0, window[0]) < warp(card["start"]) < window[1]]
    errors = sorted(min(abs(value - target) for value in moved) for target in wanted)
    assert errors[int(len(errors) * .95)] < .45


def test_good_wrong_and_foreign_subtitles_are_told_apart():
    cards = film()
    heard = hear(cards, lambda t: t)
    assert subtitle_sync.measure_sync(cards, heard)["status"] == "ok"
    words = [token for card in cards for token in card["text"].split()]
    random.Random(3).shuffle(words)
    wrong = [{**card, "text": " ".join(words.pop() for _ in card["text"].split())} for card in cards]
    assert subtitle_sync.measure_sync(wrong, heard)["status"] == "mismatch"
    foreign = [{**card, "text": " ".join("x" + token for token in card["text"].split())} for card in cards]
    assert subtitle_sync.measure_sync(foreign, heard)["status"] == "unknown"
    assert subtitle_sync.measure_sync(cards, heard[:10])["status"] in {"ok", "unknown"}


@pytest.mark.parametrize("written,heard,expected", [
    ("Go a way, please.", "Go away please", "Go away, please."),
    ("I'II teII them.", "I'll tell them", "I'll tell them."),
    ("They never leam.", "They never learn", "They never learn."),
    ("Marta: Shut the gate!", "Shut the gate", "Shut the gate!"),
    ("Listen: they are here.", "Listen they are here", "Listen: they are here."),
    ("You are late again.", "We are late again", "You are late again."),
])
def test_scanning_errors_are_repaired_only_when_the_audio_agrees(written, heard, expected):
    assert " ".join(repair_from_speech(written.split(), heard.split())) == expected


def test_messy_file(tmp_path):
    cards = ["Subtitles by Somebody", "It is 1 50 metres to the end\nOf the road.", "(door slams)\nWho is there?", "*coughs*\nI *really* mean it.",
             "Caf\u00e9 is open.", "One.", "Two.", "Three.", "Four.", "Five.", "www.example.org"]
    path = tmp_path / "a.srt"
    path.write_bytes("\r\n".join(f"{i + 1}\r\n00:00:{i * 4:02d},000 --> 00:00:{i * 4 + 3:02d},000\r\n" + text.replace("\n", "\r\n") + "\r\n"
                                 for i, text in enumerate(cards)).encode("cp1252"))
    assert [card["text"] for card in parse_srt(path)] == [
        "It is 150 metres to the end of the road.", "Who is there?", "I *really* mean it.", "Caf\u00e9 is open.", "One.", "Two.", "Three.", "Four.", "Five."]


def seconds(*parts):
    scores, clock = [], 1.5
    for length, sing, speech in parts:
        for _ in range(length):
            scores.append((clock, sing, speech)); clock += 1
    return scores


def test_song_regions():
    speech, song, patter, over = (0.0005, .8), (.1, .02), (.012, .5), (.025, .5)
    assert singing.song_regions(seconds((60, *speech))) == []
    assert singing.song_regions(seconds((30, *speech), (20, *over), (30, *speech))) == []              # talking over a record
    (start, end), = singing.song_regions(seconds((30, *speech), (15, *patter), (20, *song), (30, *speech)))
    assert 27 <= start <= 32 and 63 <= end <= 69                                                    # half-spoken verse belongs to the song
    (start, end), = singing.song_regions(seconds((30, *speech), (20, *patter), (30, *speech)), [(38.0, 41.0)])
    assert 27 <= start <= 32 and 48 <= end <= 54                                                    # seeded by the subtitles' own marker


def test_sung_cues_are_kept_and_marks_are_read(tmp_path):
    cues = [{"start": 10, "end": 13}, {"start": 19, "end": 23}, {"start": 40, "end": 42}]
    assert singing.mark_sung_cues(cues, [(8, 20)]) == 1 and cues[0]["keep_original"] and "keep_original" not in cues[1]
    path = tmp_path / "a.srt"
    path.write_text("1\n00:00:01,000 --> 00:00:02,000\n[ All Singing ]\n\n2\n00:00:03,000 --> 00:00:04,000\n####[Orchestra]\n\n"
                    "3\n00:00:05,000 --> 00:00:06,000\n\u266a la la la \u266a\n\n4\n00:00:07,000 --> 00:00:08,000\nI was singing.\n", encoding="utf-8")
    assert singing.music_marks(path) == [(1.0, 2.0), (5.0, 6.0)]


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_recovery_models_always_get_stereo(tmp_path, channels):
    import numpy as np
    import soundfile as sf
    from app.services.pipeline import stereo_for_recovery
    mix = tmp_path / "mix.flac"
    tone = .3 * np.sin(np.arange(48_000) * .05).astype("float32")
    sf.write(mix, np.stack([tone] * channels, axis=1), 48_000)
    result, rate = sf.read(stereo_for_recovery(mix, tmp_path), always_2d=True)
    assert result.shape == (48_000, 2) and rate == 48_000
    if channels == 1:
        assert np.allclose(result[:, 0], tone, atol=1e-3)          # same level as the original


def test_adaptive_background_accepts_stereo_stem_on_mono_film(tmp_path):
    import numpy as np
    import soundfile as sf
    from app.services.pipeline import build_adaptive_background
    rng = np.random.default_rng(0)
    music, voice = .1 * rng.standard_normal(96_000).astype("float32"), .2 * np.sin(np.arange(96_000) * .03).astype("float32")
    sf.write(tmp_path / "mix.wav", music + voice, 48_000, subtype="FLOAT")
    sf.write(tmp_path / "bed.wav", music + voice, 48_000, subtype="FLOAT")            # the separator missed the voice
    sf.write(tmp_path / "vocal.wav", np.stack([voice, voice], axis=1), 48_000, subtype="FLOAT")
    cues = [{"start": .5, "end": 1.5, "dialogue_source": "HTDemucs recovery"}]
    assert build_adaptive_background(tmp_path / "mix.wav", tmp_path / "bed.wav", cues, tmp_path / "out.wav",
                                     {"HTDemucs recovery": tmp_path / "vocal.wav"}) == 1
    out, _ = sf.read(tmp_path / "out.wav", always_2d=True)
    assert out.shape[1] == 1 and np.abs(out[30_000:60_000, 0] - music[30_000:60_000]).max() < .01


@pytest.mark.parametrize("extras", ["none", "chapters", "timecode", "subtitles", "all"])
def test_mp4_with_tracks_an_mkv_cannot_hold(tmp_path, extras):
    import subprocess
    from app.services.pipeline import CommandFailed, probe_media, run
    from app.services.subtitles import matroska_streams
    meta, srt, film = tmp_path / "c.txt", tmp_path / "s.srt", tmp_path / "f.mp4"
    meta.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=4000\ntitle=One\n", encoding="utf-8")
    srt.write_text("1\n00:00:00,500 --> 00:00:03,500\nhello\n", encoding="utf-8")
    text, marks = extras in {"subtitles", "all"}, extras in {"chapters", "all"}
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=4", "-f", "lavfi", "-i", "sine=d=4", "-i", str(srt), "-i", str(meta),
                    "-map", "0", "-map", "1", *(["-map", "2", "-c:s", "mov_text"] if text else []), "-map_chapters", "3" if marks else "-1",
                    *(["-timecode", "00:00:00:00"] if extras in {"timecode", "all"} else []), "-c:v", "libx264", "-c:a", "aac", str(film)], check=True)
    kept = matroska_streams(probe_media(film)["streams"])
    assert [codec for _, codec in kept] == ["copy", "copy"] + ["srt"] * text
    output = tmp_path / "o.mkv"
    run("ffmpeg", "-y", "-v", "error", "-i", str(film), *(p for s, _ in kept for p in ("-map", f"0:{s['index']}")), "-c", "copy",
        *(["-c:s", "srt"] if text else []), str(output))
    if extras != "none":
        bad = tmp_path / "bad.mkv"
        with pytest.raises((CommandFailed, subprocess.CalledProcessError)):
            run("ffmpeg", "-y", "-v", "error", "-i", str(film), "-map", "0", "-c", "copy", str(bad))


@pytest.mark.parametrize("warp", [lambda t: t * 25 / 23.976 + 1.5, lambda t: t + (3 if t < 250 else 14 if t < 500 else 30)], ids=["speed", "recut"])
def test_the_original_subtitles_get_the_times_the_dub_used(tmp_path, monkeypatch, warp):
    """A file made for another version: approving must move it exactly as the dubbing did."""
    cards = film()
    source = tmp_path / "invented.srt"
    write_srt([{**card, "text": card["text"].replace(" ", "\n", 1)} for card in cards], source)
    before = source.read_bytes()
    folder = tmp_path / "job"; folder.mkdir()
    (folder / "source-language.txt").write_text("English")
    monkeypatch.setattr(pipeline, "audio_duration", lambda path: 2000.0)
    monkeypatch.setattr(pipeline, "transcribe_long_audio", lambda *a, **k: [{"words": hear(cards, warp)}])
    dubbed, _ = pipeline.synchronise_subtitles(parse_srt(source), [], tmp_path / "a.flac", folder, {}, lambda: None, lambda *a: None, lambda m: None, (0, 1))
    tidy = parse_srt(review.tidy_subtitles(source, folder, 2000.0))
    plain = [[(round(card["start"], 3), round(card["end"], 3), card["text"]) for card in one] for one in (tidy, dubbed)]
    assert plain[0] == plain[1]
    assert abs(tidy[-1]["start"] - warp(cards[-1]["start"])) < .5 < abs(tidy[-1]["start"] - cards[-1]["start"])
    assert source.read_bytes() == before
    # Cards after the end of the video are left out, and a file that fitted keeps its own times.
    end = tidy[-3]["end"]
    assert parse_srt(review.tidy_subtitles(source, folder, end))[-1]["end"] <= end
    (folder / subtitle_sync.REPORT).unlink()
    assert [round(card["start"], 3) for card in parse_srt(review.tidy_subtitles(source, folder, 2000.0))] == [round(card["start"], 3) for card in cards]
