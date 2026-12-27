"""Trashing a run removes everything Dubline made for it on this PC, and nothing else."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.services import output as saving
from app.store import JobStore


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA", tmp_path / "data")
    monkeypatch.setattr(main, "store", JobStore(tmp_path / "data" / "jobs.sqlite3"))
    monkeypatch.setattr(saving, "has_recycle_bin", lambda path: "network" not in str(path))
    films = tmp_path / "films"; films.mkdir()
    (films / "Film [x264].mkv").write_bytes(b"original"); (films / "Film [x264].en.srt").write_text("words")

    class Desk:
        client, store, root, running = TestClient(main.app), main.store, tmp_path, None

        def run(self, name, status="cancelled", state=None, output="output", **values):
            folder = tmp_path / "data" / "jobs" / name
            (folder / "subtitles").mkdir(parents=True); (folder / "subtitles" / "Film [x264].en.srt").write_text("words")
            logs = tmp_path / output / "performance-logs"; logs.mkdir(parents=True, exist_ok=True)
            for kind in ("json", "txt"):
                (logs / f"Film [x264].2026-01-02-0304.{name[:6]}.{kind}").write_text("log")
            self.store.create({"id": name, "status": status, "filename": "Film [x264].mkv", "folder": str(folder),
                               "input_path": str(films / "Film [x264].mkv"), "review": state and {"state": state},
                               "options": {"output_dir": str(tmp_path / output)}, **values})

        def files(self):
            return sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")
                          if path.is_file() and "sqlite3" not in path.name)
    return Desk()


@pytest.mark.parametrize("status, state", [("cancelled", None), ("error", None), ("complete", "rejected"), ("complete", "added")])
def test_trash_leaves_no_trace_and_keeps_the_persons_files(desk, status, state):
    desk.run("aaaaaa111111"); kept = desk.files()
    desk.run("bbbbbb222222", status, state)
    assert desk.client.get("/api/jobs/bbbbbb222222").json()["can_trash"]
    assert desk.client.delete("/api/jobs/bbbbbb222222").status_code == 200
    assert desk.files() == kept                                                       # the other run's files too
    assert [job["id"] for job in desk.client.get("/api/jobs").json()] == ["aaaaaa111111"]
    assert desk.client.get("/api/jobs/bbbbbb222222").status_code == 404


@pytest.mark.parametrize("status, state", [("queued", None), ("processing", None), ("paused", None),
                                           ("complete", "pending"), ("complete", "merging"), ("complete", "merged")])
def test_an_unfinished_run_cannot_be_trashed(desk, status, state):
    desk.run("aaaaaa111111", status, state); before = desk.files()
    assert not desk.client.get("/api/jobs").json()[0]["can_trash"]
    assert desk.client.delete("/api/jobs/aaaaaa111111").status_code == 409 and desk.files() == before


def test_a_cancelled_run_that_is_still_writing_is_left_alone(desk, monkeypatch):
    desk.run("aaaaaa111111"); before = desk.files()
    monkeypatch.setattr(main.worker, "running", "aaaaaa111111")
    reply = desk.client.delete("/api/jobs/aaaaaa111111")
    assert reply.status_code == 409 and "still stopping" in reply.json()["detail"] and desk.files() == before


def test_a_leftover_dub_goes_unless_it_belongs_to_a_later_run(desk):
    (desk.root / "output").mkdir()
    dub = desk.root / "output" / "Film [x264].chinese.dub.mkv"; dub.write_bytes(b"dub")
    same = {"output_path": str(dub), "output_size": 3}
    desk.run("aaaaaa111111", "complete", "rejected", **same)
    desk.run("bbbbbb222222", "complete", "pending", **same)
    assert desk.client.delete("/api/jobs/aaaaaa111111").status_code == 200 and dub.is_file()
    desk.store.update("bbbbbb222222", review={"state": "rejected"})
    assert desk.client.delete("/api/jobs/bbbbbb222222").status_code == 200 and not dub.exists()


def test_nothing_on_a_network_drive_is_deleted(desk):
    desk.run("aaaaaa111111", output="network")
    assert desk.client.delete("/api/jobs/aaaaaa111111").status_code == 200
    assert [name for name in desk.files() if name.startswith("network")] and not (desk.root / "data" / "jobs" / "aaaaaa111111").exists()


def test_a_file_in_use_keeps_the_run_on_the_page(desk, monkeypatch):
    desk.run("aaaaaa111111")
    def locked(folder):
        raise PermissionError(13, "in use", str(folder / "preview.mp4"))
    with monkeypatch.context() as patch:
        patch.setattr(main.cleanup.shutil, "rmtree", locked)
        reply = desk.client.delete("/api/jobs/aaaaaa111111")
        assert reply.status_code == 409 and "preview.mp4 is in use" in reply.json()["detail"]
    assert desk.client.get("/api/jobs").json() and desk.client.delete("/api/jobs/aaaaaa111111").status_code == 200
