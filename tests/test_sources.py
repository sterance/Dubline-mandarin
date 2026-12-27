"""Subtitles found by name, and adding a whole folder to the queue."""

import subprocess

import pytest

from app import main
from app.services import sources
from app.store import JobStore


def video(path, title="Mono"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=0.2", "-metadata:s:a:0", f"title={title}", str(path)], check=True)
    return path


def with_subtitles(path, **kwargs):
    video(path, **kwargs)
    sources.subtitles_for(path).write_text("1\n00:00:01,000 --> 00:00:02,000\nThe kettle is blue.\n", encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "store", JobStore(tmp_path / "jobs.sqlite3"))
    return main.store


def test_the_dots_and_brackets_in_a_name_stay(tmp_path):
    name = "Invented Show (1999) - S01E02 - Mr. Kettle [SDTV][AAC 1.0][x264]"
    assert sources.subtitles_for(tmp_path / f"{name}.mp4") == tmp_path / f"{name}.en.srt"


def test_a_folder_adds_only_what_can_be_dubbed_in_episode_order(tmp_path, store):
    show = tmp_path / "Invented Show"
    tenth, second = with_subtitles(show / "Season 1" / "Episode 10.mkv"), with_subtitles(show / "Season 1" / "Episode 2.mkv")
    later = with_subtitles(show / "Season 10" / "Episode 1.mkv")
    earlier = with_subtitles(show / "Season 2" / "Episode 1.mkv")
    video(show / "Season 1" / "Episode 3.mkv")                                      # no subtitles
    (show / "Season 1" / "Episode 3.srt").write_text("x", encoding="utf-8")         # not a name Bazarr gives
    with_subtitles(show / "Season 1" / "Episode 4.mkv", title="Chinese AI Dub")
    broken = with_subtitles(show / "Season 1" / "Episode 5.mkv"); broken.write_bytes(b"x")
    found = main.folder_for_queue(show)
    assert [item["path"] for item in found["files"]] == [str(path.resolve()) for path in (second, tenth, earlier, later)]
    assert found["left_out"] == {"no .en.srt file": 1, "already dubbed": 1, "unreadable": 1}


@pytest.mark.parametrize("status, review, again", [
    ("queued", None, False), ("processing", None, False), ("paused", None, False), ("complete", {"state": "pending"}, False),
    ("complete", {"state": "rejected"}, True), ("error", None, True), ("cancelled", None, True)])
def test_a_video_is_not_queued_twice(tmp_path, store, status, review, again):
    film = with_subtitles(tmp_path / "films" / "Film.mkv")
    store.create({"id": "one", "status": status, "review": review, "input_path": str(film.resolve())})
    found = main.folder_for_queue(film.parent)
    assert len(found["files"]) == again and found["left_out"] == ({} if again else {"already in the project list": 1})


def test_a_restart_keeps_the_order_of_the_queue(tmp_path, monkeypatch, store):
    clock = iter(range(1, 100))
    monkeypatch.setattr("app.store.time.time", lambda: next(clock))
    for name in ("one", "two", "three"):
        store.create({"id": name, "status": "queued"})
    assert store.recover_interrupted() == ["one", "two", "three"]
