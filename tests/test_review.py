import os
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.services import output as saving, review
from app.services.subtitles import probe_media
from app.store import JobStore

HANZI = "1\n00:00:00,500 --> 00:00:01,500\n水壶是蓝色的。\n\n2\n00:00:01,600 --> 00:00:02,600\n梯子在花园里。\n"
ENGLISH = "1\n00:00:00,500 --> 00:00:01,500\nThe kettle is blue.\n\n2\n00:00:01,600 --> 00:00:02,600\nThe ladder is in the café garden,\nyou know.\n\n3\n00:00:02,700 --> 00:00:02,900\nIs it?\n- It is.\n"

try:
    review.mkvmerge()
    HAS_MKVTOOLNIX = True
except review.CannotMerge:
    HAS_MKVTOOLNIX = False
needs_mkvtoolnix = pytest.mark.skipif(not HAS_MKVTOOLNIX, reason="run setup.ps1 -OnlyMkvToolNix first")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """A pending dub of an invented film, made the way the pipeline makes it, and the page's server."""
    films, work, waiting, bin_ = (tmp_path / name for name in ("films", "work", "pending", "bin"))
    for folder in (films, work, waiting, bin_):
        folder.mkdir()
    monkeypatch.setattr(saving, "recycle", lambda path: os.replace(path, bin_ / path.name))
    monkeypatch.setattr(saving, "has_recycle_bin", lambda path: True)
    store = JobStore(tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(main, "store", store)
    monkeypatch.setattr(main, "reviewer", review.Reviewer(store))


    def make(name="Invented [film].mkv", **options):
        original, english = films / name, work / "Invented.en.srt"
        inputs = ["-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=3", "-f", "lavfi", "-i", "sine=f=300:d=3", "-f", "lavfi", "-i", "sine=f=500:d=3"]
        chapters = work / "chapters.txt"
        chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\nEND=1\ntitle=One\n[CHAPTER]\nTIMEBASE=1/1\nSTART=1\nEND=3\ntitle=Two\n")
        ffmpeg(*inputs, "-i", chapters, "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map_metadata", "3", "-map_chapters", "3", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=jpn", original)
        ffmpeg("-f", "lavfi", "-i", "sine=f=220:d=3", "-c:a", "flac", work / "mix.flac")
        english.write_bytes(ENGLISH.encode("cp1252"))
        exports = {}
        for kind, _ in review.STUDY_TRACKS:
            exports[kind] = str(work / f"{kind}.srt")
            Path(exports[kind]).write_text(HANZI.replace("。", f"。{kind}") + '\n3\n00:00:02,700 --> 00:00:02,900\n<font color="#F5E6A3">shuǐhú</font>\n', encoding="utf-8")
        dub, preview = work / "dubbed.mkv", work / "preview.mp4"
        review.make_pending(lambda *args: ffmpeg(*args[1:]), original, work / "mix.flac", exports, dub, "Chinese")
        seen = []
        review.make_preview(dub, preview, seen.append)
        assert seen == sorted(seen)
        job = {"id": "one", "filename": name, "folder": str(work), "input_path": str(original), "original_fingerprint": saving.fingerprint(original),
               "status": "complete", "stage": "", "options": {"target_language": "Chinese", "output_dir": str(waiting), **options},
               "sidecars": [str(english)], "exports": exports, "review": {"state": "pending"}, "logs": []}
        pending = saving.save_pending(job, dub)
        store.create({**job, "output_path": str(pending)})
        return original, pending

    client = TestClient(main.app)

    def step(name, **body):
        reply = client.post(f"/api/jobs/one/review/{name}", json=body)
        main.reviewer.pool.submit(lambda: None).result()        # wait for the merge
        return reply, store.get("one")["review"]
    return type("Shelf", (), {"make": staticmethod(make), "step": staticmethod(step), "client": client, "store": store, "bin": bin_,
                              "films": films, "waiting": waiting, "work": work})


def names(folder: Path) -> list[str]:
    return sorted(item.name for item in folder.iterdir())


def kinds(path: Path) -> list[str]:
    return [item["codec_type"] for item in probe_media(path)["streams"]]


def test_a_pending_video_has_only_the_dub_and_four_subtitle_tracks(shelf):
    _, pending = shelf.make()
    assert pending.name == "Invented [film].chinese.dub.mkv"
    streams = probe_media(pending)["streams"]
    assert [item["codec_type"] for item in streams] == ["video", "audio", *["subtitle"] * 4]
    assert "AI Dub" in streams[1]["tags"]["title"] and not review.pending_problems(pending, 4)
    assert [item["tags"]["title"] for item in streams[2:]] == ["Hanzi + Pinyin + English", "Hanzi + Pinyin", "Hanzi", "Pinyin"]
    assert review.pending_problems(pending, 5)
    # What the page plays: any part of the picture on request, and each kind of subtitle.
    part = shelf.client.get("/api/jobs/one/preview", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    captions = shelf.client.get("/api/jobs/one/captions/pinyin_only").text
    assert "<c.pinyin>shuǐhú</c>" in captions and "font" not in captions
    assert captions.startswith("WEBVTT\n") and "00:00:00.500 --> 00:00:01.500" in captions
    assert [item["kind"] for item in shelf.client.get("/api/jobs/one").json()["captions"]] == ["study", "pinyin", "srt", "pinyin_only"]


def test_a_second_dub_never_overwrites_the_first(tmp_path):
    job = {"filename": "Film.mkv", "options": {"output_dir": str(tmp_path / "out"), "target_language": "Chinese"}}
    for expected in ("Film.chinese.dub.mkv", "Film.chinese.dub (2).mkv"):
        dub = tmp_path / "dub.mkv"; dub.write_bytes(b"x")
        assert saving.save_pending(job, dub).name == expected and not dub.exists()


@needs_mkvtoolnix
def test_approving_corrects_the_times_of_the_english_track(shelf):
    shelf.make()
    (shelf.work / "subtitle-sync.json").write_text('{"status": "corrected", "speed": 1.0, "offset": 0.3, "recut": false, "_anchors": []}')
    _, state = shelf.step("approve")
    assert state["state"] == "merged" and all(item["passed"] for item in state["checks"]), state
    english, hanzi = (review._subtitle_cards(Path(state["merged_file"]), 5)[number] for number in (0, 3))
    assert [round(start, 1) for start, _ in english] == [.8, 1.9]          # the last card would start at the very end
    assert [round(start, 1) for start, _ in hanzi] == [.5, 1.6, 2.7]       # made for the dub, so already right


@needs_mkvtoolnix
@pytest.mark.parametrize("name", ["Invented [film].mkv", "Invented [film].mp4"])
def test_approving_adds_the_dub_and_deletes_only_after_confirmation(shelf, name):
    original, pending = shelf.make(name)
    before, picture = original.read_bytes(), review._fingerprints(original, "V", True)
    reply, state = shelf.step("approve")
    assert reply.status_code == 200 and state["state"] == "merged", state
    assert len(state["checks"]) == 7 and all(item["passed"] for item in state["checks"])
    # Until the person confirms, the original and the pending video are exactly where they were.
    assert original.read_bytes() == before and pending.is_file() and not names(shelf.bin)
    reply, state = shelf.step("confirm")
    assert reply.status_code == 200 and state["state"] == "added"
    assert names(shelf.films) == ["Invented [film].mkv"] and names(shelf.bin) == sorted([name, pending.name]) and not names(shelf.waiting)
    result = shelf.films / "Invented [film].mkv"
    assert review._fingerprints(result, "V", True) == picture and kinds(result) == ["video", *["audio"] * 3, *["subtitle"] * 5]
    streams = probe_media(result)["streams"]
    assert [item["tags"]["language"] for item in streams[1:]] == ["eng", "jpn", "chi", "eng", *["chi"] * 4] or \
           [item["tags"]["language"] for item in streams[1:]] == ["eng", "jpn", "zho", "eng", *["zho"] * 4]
    assert [item["tags"]["title"] for item in streams[4:]] == ["English (original)", "Hanzi + Pinyin + English", "Hanzi + Pinyin", "Hanzi", "Pinyin"]
    dub = streams[3]
    assert (dub["codec_name"], dub["sample_rate"], dub["channels"], dub["tags"]["title"]) == ("aac", "44100", 1, "Chinese AI Dub")
    assert not (shelf.work / "dub-as-original.mka").exists()
    assert streams[1]["disposition"]["default"] and not any(item["disposition"]["default"] for item in streams[3:])
    assert "The ladder is in the café garden, you know." in [text for _, text in review._subtitle_cards(result, 5)[0]]
    english = (shelf.work / "original-subtitles.srt").read_text(encoding="utf-8")
    assert "café garden, you know.\n" in english and "- Is it?\n- It is.\n" in english
    assert (shelf.work / "Invented.en.srt").read_bytes() == ENGLISH.encode("cp1252")      # the person's own file
    assert shelf.step("confirm")[0].status_code == 409


@needs_mkvtoolnix
def test_saying_no_at_the_last_step_keeps_the_original(shelf):
    original, pending = shelf.make()
    shelf.step("approve")
    assert names(shelf.films) == ["Invented [film].mkv", "Invented [film].with-dub.mkv"]
    _, state = shelf.step("undo")
    assert state["state"] == "pending" and names(shelf.films) == [original.name] and pending.is_file() and not names(shelf.bin)
    assert shelf.step("approve")[1]["state"] == "merged"            # and it can be approved again


@needs_mkvtoolnix
def test_a_drive_without_a_recycle_bin_needs_a_clear_yes(shelf, monkeypatch):
    original, _ = shelf.make()
    monkeypatch.setattr(saving, "has_recycle_bin", lambda path: False)
    assert shelf.step("approve")[1]["original_permanent"]
    reply, state = shelf.step("confirm")
    assert reply.status_code == 409 and state["state"] == "merged" and kinds(original).count("audio") == 2
    assert shelf.step("confirm", permanent=True)[1]["state"] == "added" and kinds(original).count("audio") == 3


@needs_mkvtoolnix
@pytest.mark.parametrize("fault", ["picture", "audio", "subtitles", "dub"])
def test_a_bad_merge_is_caught_and_removed(shelf, monkeypatch, fault):
    original, pending = shelf.make()
    before, merge = original.read_bytes(), review.merge

    def spoiled(source, dub, sound, english, output, progress):
        merge(source, dub, sound, english, output, progress)
        good = output.with_name("good.mkv"); os.replace(output, good)
        args = {"picture": ["-map", "0", "-c", "copy", "-c:v", "libx264", "-crf", "40"], "audio": ["-map", "0", "-map", "-0:a:1", "-c", "copy"],
                "subtitles": ["-map", "0", "-map", "-0:s:4", "-c", "copy"], "dub": ["-map", "0", "-c", "copy", "-c:a:2", "flac", "-filter:a:2", "volume=0.5"]}[fault]
        ffmpeg("-i", good, *args, output); good.unlink()
    monkeypatch.setattr(review, "merge", spoiled)
    _, state = shelf.step("approve")
    assert state["state"] == "pending" and "did not pass" in state["error"] and not all(item["passed"] for item in state["checks"])
    assert original.read_bytes() == before and names(shelf.films) == [original.name] and pending.is_file()


@needs_mkvtoolnix
def test_nothing_is_deleted_when_a_file_changed_before_the_confirmation(shelf):
    original, _ = shelf.make()
    _, state = shelf.step("approve")
    original.write_bytes(b"something newer")
    assert shelf.step("confirm")[0].status_code == 409 and original.read_bytes() == b"something newer" and Path(state["merged_file"]).is_file()


@needs_mkvtoolnix
@pytest.mark.parametrize("encoder,channels,rate,size,expected", [
    ("aac", 2, 44100, 96, ("aac", 2)), ("ac3", 6, 48000, 384, ("ac3", 6)), ("eac3", 2, 48000, 192, ("eac3", 2)), ("dca", 6, 48000, 768, ("dts", 6)),
    ("libmp3lame", 2, 44100, 128, ("mp3", 2)), ("libopus", 1, 48000, 64, ("opus", 1)), ("flac", 2, 48000, None, ("flac", 2)),
    ("pcm_s16le", 2, 48000, None, ("pcm_s16le", 2)), ("wmav2", 2, 44100, 128, ("flac", 2))])
def test_the_dub_takes_the_format_of_the_original(tmp_path, encoder, channels, rate, size, expected):
    original, pending, sound = tmp_path / "original.mkv", tmp_path / "pending.mkv", tmp_path / "sound.mka"
    noise = f"anoisesrc=d=6:r=48000:a=0.3:c=pink:s=4,lowpass=2000,tremolo=f=1:d=0.9,aformat=channel_layouts={channels}c"
    ffmpeg("-f", "lavfi", "-i", noise, "-ar", rate, "-ac", channels, *(("-b:a", f"{size}k") if size else ()), "-strict", "-2", "-c:a", encoder, original)
    ffmpeg("-f", "lavfi", "-i", noise, "-ac", channels, "-c:a", "flac", pending)
    wanted = review.sound_format(original, 0, channels)
    review.convert_dub(pending, wanted, sound, lambda value: None)
    english = tmp_path / "english.srt"; english.write_text(ENGLISH, encoding="utf-8")
    merged = tmp_path / "merged.mkv"
    review.merge(original, pending, sound, english, merged, lambda value: None)
    before, dub = [item for item in probe_media(merged)["streams"] if item["codec_type"] == "audio"]
    assert (dub["codec_name"], dub["channels"]) == expected and dub["sample_rate"] == before["sample_rate"]
    assert review.same_sound(pending, merged, 1)
    if size:
        before, dub = (review._bit_rate(path, {"index": 0}) for path in (original, sound))
        assert expected[0] == "flac" or dub == pytest.approx(before, rel=.2)
        ffmpeg("-i", pending, "-af", "adelay=100:all=1", "-c:a", "flac", tmp_path / "late.mkv")
        assert not review.same_sound(pending, tmp_path / "late.mkv", 0)


def test_what_cannot_be_approved_says_why_and_touches_nothing(shelf):
    original, _ = shelf.make()
    (shelf.films / "Invented [film].with-dub.mkv").write_bytes(b"mine")
    reply, state = shelf.step("approve")
    assert reply.status_code == 409 and "already exists" in reply.json()["detail"] and state["state"] == "pending"
    original.write_bytes(b"edited")
    assert "changed" in shelf.step("approve")[0].json()["detail"]
    assert names(shelf.films) == ["Invented [film].mkv", "Invented [film].with-dub.mkv"] and not names(shelf.bin)


def test_rejecting_recycles_the_pending_video_or_says_it_could_not(shelf, monkeypatch):
    original, pending = shelf.make()
    assert shelf.step("reject")[1]["state"] == "rejected" and names(shelf.bin) == [pending.name] and original.is_file()
    assert shelf.client.get("/api/jobs/one/preview").status_code == 404 and shelf.step("approve")[0].status_code == 409
    shelf.store.update("one", review={"state": "pending"}); pending.write_bytes(b"x")

    def refuse(path):
        raise saving.CannotSave("its drive has no Recycle Bin")
    monkeypatch.setattr(saving, "recycle", refuse)
    assert "still in the output folder" in shelf.step("reject")[1]["note"] and pending.is_file()


def test_a_merge_cut_off_by_closing_dubline_goes_back_to_pending(shelf):
    original, _ = shelf.make()
    half = shelf.films / "half.mkv"; half.write_bytes(b"x")
    shelf.store.update("one", review={"state": "merging", "merged_file": str(half)})
    main.reviewer.recover()
    state = shelf.store.get("one")["review"]
    assert state["state"] == "pending" and "not touched" in state["error"] and not half.exists() and original.is_file()


def test_a_job_needs_a_video_and_its_original_subtitles(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(saving.settings, "dub_workdir", tmp_path)
    monkeypatch.setattr(main, "store", JobStore(tmp_path / "data" / "jobs.sqlite3"))
    monkeypatch.setattr(main.worker, "submit", lambda _: None)
    saving.set_output_folder(tmp_path / "电影")
    film, english = tmp_path / "Film [x264][AAC 1.0].mkv", tmp_path / "Film [x264][AAC 1.0].en.srt"
    film.write_bytes(b"x"); (tmp_path / "Film.en.srt").write_text(ENGLISH, encoding="utf-8")
    client = TestClient(main.app)

    def start(**options):
        return client.post("/api/jobs/local", json={"path": str(film), "options": options})
    # Only the file named after the video counts, and it has to be usable.
    for words, reason in ((None, english.name), ("", "no readable dialogue"), (HANZI, "already in Chinese")):
        if words is not None:
            english.write_text(words, encoding="utf-8")
        reply = start()
        assert reply.status_code == 400 and reason in reply.json()["detail"]
    english.write_text(ENGLISH, encoding="utf-8")
    reply = start()
    assert reply.status_code == 200, reply.text
    assert "input_path" not in reply.json() and "original_fingerprint" not in reply.json()
    job = main.store.get(reply.json()["id"])
    assert job["options"]["target_language"] == "Chinese" and job["options"]["output_dir"] == str((tmp_path / "电影").resolve())
    # The job keeps its own copy, so approving still works when the subtitle file has moved.
    english.unlink()
    assert Path(job["sidecars"][0]).read_text(encoding="utf-8") == ENGLISH and saving.original_is_unchanged(job)
    # The test client is not a browser on this PC, so it may not open windows here.
    assert client.post("/api/pick", json={"kind": "video"}).status_code == 403
