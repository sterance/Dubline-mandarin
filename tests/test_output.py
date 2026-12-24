import os
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.services import output as saving


def finished_job(tmp_path: Path, name: str = "Film.mp4", **options):
    films, work = tmp_path / "films", tmp_path / "job"
    films.mkdir(); work.mkdir()
    original = films / name
    original.write_bytes(b"original")
    dub, subtitles = work / "dubbed-english.mkv", work / "dub.srt"
    dub.write_bytes(b"dubbed video"); subtitles.write_text("dub subtitles")
    job = {"filename": name, "input_path": str(original), "original_fingerprint": saving.fingerprint(original),
           "options": {"target_language": "Chinese", **options}}
    return job, original, dub, {"srt": str(subtitles)}


@pytest.fixture
def bin_(tmp_path, monkeypatch):
    """A stand-in for the Recycle Bin."""
    folder = tmp_path / "bin"; folder.mkdir()
    monkeypatch.setattr(saving, "recycle", lambda path: os.replace(path, folder / path.name))
    return folder


def names(folder: Path) -> list[str]:
    return sorted(item.name for item in folder.iterdir())


def test_alongside_keeps_the_original_and_existing_subtitles(tmp_path):
    job, original, dub, exports = finished_job(tmp_path)
    mine = original.parent / "Film.chinese.srt"; mine.write_text("mine")
    target = saving.save_alongside(job, dub, exports)
    assert target.read_bytes() == b"dubbed video" and original.read_bytes() == b"original"
    assert mine.read_text() == "mine"
    assert names(original.parent) == ["Film.chinese.dub.mkv", "Film.chinese.dub.srt", "Film.chinese.srt", "Film.mp4"]


def test_dubs_of_different_sections_have_different_names(tmp_path):
    job, _, dub, exports = finished_job(tmp_path, range_start=60, range_end=150)
    assert saving.save_alongside(job, dub, exports).name == "Film.1m00s-2m30s.chinese.dub.mkv"


@pytest.mark.parametrize("name", ["Film.mp4", "Film.mkv"])
def test_replace_recycles_the_original(tmp_path, bin_, name):
    job, original, dub, exports = finished_job(tmp_path, name)
    target = saving.replace_original(job, dub, exports, True, lambda _: None)
    assert target == original.with_name("Film.mkv") and target.read_bytes() == b"dubbed video"
    assert (bin_ / name).read_bytes() == b"original"
    assert names(original.parent) == ["Film.chinese.dub.srt", "Film.mkv"]


@pytest.mark.parametrize("reason", ["failed checks", "changed", "name taken", "no recycle bin"])
def test_replace_keeps_the_original_when_it_is_not_safe(tmp_path, bin_, monkeypatch, reason):
    job, original, dub, exports = finished_job(tmp_path)
    content = b"original"
    if reason == "changed":
        content = b"edited since"; original.write_bytes(content)
    if reason == "name taken":
        original.with_suffix(".mkv").write_bytes(b"another film")
    if reason == "no recycle bin":
        def refuse(path): raise saving.CannotSave("its drive has no Recycle Bin")
        monkeypatch.setattr(saving, "recycle", refuse)
    notes = []
    target = saving.replace_original(job, dub, exports, reason != "failed checks", notes.append)
    assert target.name == "Film.chinese.dub.mkv" and target.read_bytes() == b"dubbed video"
    assert original.read_bytes() == content and not names(bin_)
    if reason == "name taken":
        assert original.with_suffix(".mkv").read_bytes() == b"another film"
    assert "not replaced" in notes[0]
    assert not [name for name in names(original.parent) if name.endswith("-part")]


def test_folder_choice_is_remembered_and_used(tmp_path, monkeypatch):
    from app.config import settings
    from app.services.pipeline import save_result
    monkeypatch.setattr(settings, "dub_workdir", tmp_path)
    monkeypatch.setattr(settings, "dub_delivery_dir", tmp_path / "default")
    assert saving.output_folder() == tmp_path / "default"
    chosen = saving.set_output_folder(tmp_path / "电影")
    assert saving.output_folder() == chosen
    job, _, dub, exports = finished_job(tmp_path, output_mode="folder", output_dir=str(chosen))
    assert save_result(job, dub, tmp_path / "none.html", exports, True, print) == chosen / "Film"
    assert (chosen / "Film" / "Film.chinese.dub.mkv").is_file()


def test_unworkable_destinations_are_refused_before_processing(tmp_path, monkeypatch):
    from app import main
    film = tmp_path / "Film.mkv"; film.write_bytes(b"x")
    monkeypatch.setattr(main, "probe_media", lambda _: {"streams": [{"codec_type": "video"}]})
    main.check_output({"output_mode": "replace"}, film)
    for options, source in (({"output_mode": "alongside"}, None), ({"output_mode": "replace"}, None),
                            ({"output_mode": "replace", "range_start": 5.0}, film),
                            ({"output_mode": "replace", "range_end": 5.0}, film)):
        with pytest.raises(HTTPException):
            main.check_output(options, source)
    monkeypatch.setattr(main, "probe_media", lambda _: {"streams": [{"codec_type": "audio"}]})
    with pytest.raises(HTTPException):
        main.check_output({"output_mode": "replace"}, film)


def test_picked_subtitles_reach_the_job_and_private_paths_do_not_reach_the_page(tmp_path, monkeypatch):
    from app import main
    from app.store import JobStore
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    (tmp_path / "data").mkdir()
    store = JobStore(tmp_path / "data" / "jobs.sqlite3")
    monkeypatch.setattr(main, "store", store)
    monkeypatch.setattr(main.worker, "submit", lambda _: None)
    film, subtitles = tmp_path / "Film.mkv", tmp_path / "other name.srt"
    film.write_bytes(b"x"); subtitles.write_text("x"); (tmp_path / "Film.srt").write_text("x")
    client = TestClient(main.app)
    reply = client.post("/api/jobs/local", json={"path": str(film), "subtitles": [str(subtitles)],
                                                 "options": {"output_mode": "alongside"}})
    assert reply.status_code == 200, reply.text
    assert "input_path" not in reply.json() and "original_fingerprint" not in reply.json()
    job = store.get(reply.json()["id"])
    assert job["sidecars"] == [str(subtitles.resolve())] and job["options"]["output_mode"] == "alongside"
    assert saving.original_is_unchanged(job)
    # The test client is not a browser on this PC, so it may not open windows here.
    assert client.post("/api/pick", json={"kind": "media"}).status_code == 403


def test_a_replaced_job_needs_its_original_back_before_changes(tmp_path):
    from app.main import require_original
    job, original, _, _ = finished_job(tmp_path)
    job["replaced_original"] = True
    require_original(job)
    original.unlink()
    with pytest.raises(HTTPException):
        require_original(job)
