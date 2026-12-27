from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import uuid
import copy
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.services import cleanup, output as saving, sources
from app.services.languages import SUPPORTED_TARGETS, normalize_language
from app.services.pipeline import PipelineWorker, inspect_system
from app.services.mandarin import SUBTITLE_COLOURS
from app.services.review import CannotMerge, Reviewer, subtitle_tracks
from app.services.subtitles import audio_streams, media_duration, normalize_sidecar, parse_srt, probe_media, read_text, subtitle_streams
from app.store import JobStore


BASE = settings.base_dir
# Relative vendor/model paths and worker module lookups are rooted at the project.
os.chdir(BASE)
settings.export_environment()
DATA = settings.dub_workdir
DATA.mkdir(parents=True, exist_ok=True)
WEB = BASE / "web"
store = JobStore(DATA / "dubstudio.sqlite3")
worker = PipelineWorker(store, DATA)
reviewer = Reviewer(store)


class FileSpec(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    size: int = Field(ge=0)
    kind: Literal["video", "audio", "subtitle", "subtitle_index"]


class JobCreate(BaseModel):
    files: list[FileSpec]
    options: dict = Field(default_factory=dict)


class LocalJobCreate(BaseModel):
    path: str
    subtitles: str | None = None
    options: dict = Field(default_factory=dict)


class MediaProbeRequest(BaseModel):
    path: str


class PickRequest(BaseModel):
    kind: Literal["video", "folder", "batch"]


class MediaTrackSelection(BaseModel):
    audio_index: int = Field(ge=0)
    subtitle_index: int | None = Field(default=None, ge=0)


def safe_name(name: str) -> str:
    name = Path(name).name.strip().replace("\x00", "")
    return name[:255] or "source.bin"


def public_job(job: dict) -> dict:
    result = copy.deepcopy(job)
    result["can_trash"] = cleanup.removable(job)
    result.pop("input_path", None)
    result.pop("folder", None)
    result.pop("original_fingerprint", None)
    for upload in result.get("uploads", []):
        upload.pop("path", None)
    if "exports" in job:                # not in the short records the page polls
        result["captions"] = [{"kind": kind, "name": name} for kind, name, _ in
                              subtitle_tracks(job["exports"] or {}, job.get("options", {}).get("target_language", ""))]
    return result


def check_output(options: dict) -> None:
    """Refuse an output folder that cannot be used before the processing starts."""
    try:
        saving.check_writable(Path(options["output_dir"]))
    except saving.CannotSave as exc:
        raise HTTPException(400, str(exc)) from exc


def check_subtitles(path: Path, target_language: str) -> None:
    """Refuse a file with no dialogue, or one that is already in the language of the dub."""
    if not path.is_file() or path.suffix.lower() not in {".srt", ".ass", ".ssa", ".vtt"}:
        raise HTTPException(400, "Choose the video's original subtitles as an .srt, .ass, .ssa or .vtt file")
    try:
        with tempfile.TemporaryDirectory() as scratch:
            cards = parse_srt(normalize_sidecar(path, Path(scratch) / "check.srt"))
    except (OSError, subprocess.CalledProcessError):
        cards = []
    if not cards:
        raise HTTPException(400, f"{path.name} has no readable dialogue")
    if target_language == "Chinese" and sum(bool(re.search(r"[\u4e00-\u9fff]", card["text"])) for card in cards) > len(cards) / 2:
        raise HTTPException(400, f"{path.name} is already in Chinese. Choose the original subtitles, not the ones Dubline made")


@asynccontextmanager
async def lifespan(_: FastAPI):
    reviewer.recover()
    worker.start()
    yield
    worker.stop()


app = FastAPI(title="Dubline", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/faq")
async def faq():
    return FileResponse(WEB / "faq.html")


@app.get("/api/system")
async def system_status():
    return inspect_system()


@app.get("/api/jobs")
async def list_jobs():
    return [public_job(item) for item in store.list_summaries(limit=1000)]


def on_this_pc(request: Request) -> bool:
    return os.name == "nt" and bool(request.client) and request.client.host in {"127.0.0.1", "::1"}


@app.get("/api/output")
async def output_settings(request: Request):
    return {"folder": str(saving.output_folder()), "can_browse": on_this_pc(request)}


@app.post("/api/pick")
def pick_files(spec: PickRequest, request: Request):
    """Open a file window on this PC. Unlike the browser's own, it says where the files are."""
    if not on_this_pc(request):
        raise HTTPException(403, "Files can only be picked from a browser on the PC that runs Dubline")
    try:
        chosen = saving.ask(spec.kind, saving.output_folder() if spec.kind == "folder" else None)
        if spec.kind == "folder":
            folder = saving.set_output_folder(Path(chosen[0])) if chosen else saving.output_folder()
            return {"folder": str(folder)}
    except saving.CannotSave as exc:
        raise HTTPException(409, str(exc)) from exc
    if spec.kind == "batch":
        return folder_for_queue(Path(chosen[0])) if chosen else {"files": [], "left_out": {}, "cancelled": True}
    return {"files": [picked(Path(item)) for item in chosen if Path(item).is_file()]}


def picked(video: Path) -> dict:
    subtitles = sources.subtitles_for(video)
    return {"path": str(video), "name": video.name, "size": video.stat().st_size,
            "subtitles": subtitles.name, "has_subtitles": subtitles.is_file()}


def folder_for_queue(folder: Path) -> dict:
    """What a folder would add to the queue. A video waiting, being dubbed or waiting for review is not added twice."""
    def taken(job: dict) -> bool:
        return job["status"] in {"queued", "processing", "paused"} or (
            job["status"] == "complete" and (job["review"] or {}).get("state") not in {"rejected", "added"})
    queued = {os.path.normcase(job["input_path"]) for job in store.list_summaries(limit=1000) if job["input_path"] and taken(job)}
    videos, left_out = sources.pairs_in(folder, queued)
    return {"files": [picked(video) for video in videos], "left_out": {why: len(found) for why, found in left_out.items()}}


@app.post("/api/media/probe")
async def probe_local_media(spec: MediaProbeRequest):
    source = Path(spec.path).expanduser().resolve()
    if not source.is_file():
        raise HTTPException(404, "That local video file was not found")
    info = probe_media(source)
    duration = media_duration(info)
    video = next((stream for stream in info.get("streams", []) if stream.get("codec_type") == "video"), None)
    if duration <= 0 or not audio_streams(info):
        raise HTTPException(400, "That file does not contain readable audio or video")
    return {"duration": duration, "width": video.get("width") if video else None,
            "height": video.get("height") if video else None,
            "audio_streams": audio_streams(info), "subtitle_streams": subtitle_streams(info)}


@app.post("/api/jobs")
async def create_job(spec: JobCreate):
    sources = [item for item in spec.files if item.kind in {"video", "audio"}]
    if len(sources) != 1:
        raise HTTPException(400, "Select exactly one source video or audio programme")
    incoming = sum(item.size for item in spec.files)
    free = shutil.disk_usage(DATA).free
    required = int(incoming * 2.2) + 2 * 1024 ** 3
    if free < required:
        raise HTTPException(507, f"Upload needs approximately {required / 1024 ** 3:.1f} GB of free working space, "
                                 f"but only {free / 1024 ** 3:.1f} GB is available")
    options = normalized_options(spec.options)
    check_output(options)
    job_id = uuid.uuid4().hex[:12]
    folder = DATA / "jobs" / job_id
    upload_dir = folder / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=False)
    uploads = []
    for index, item in enumerate(spec.files):
        name = safe_name(item.name)
        file_id = f"f{index + 1}"
        path = upload_dir / f"{file_id}-{name}"
        path.touch()
        uploads.append({"id": file_id, "name": name, "kind": item.kind, "size": item.size,
                        "received": 0, "path": str(path)})
    job = store.create({
        "id": job_id,
        "filename": sources[0].name,
        "folder": str(folder),
        "status": "uploading",
        "stage": "Uploading source files",
        "progress": 0,
        "uploads": uploads,
        "options": options,
        "cues": [],
        "logs": ["Job created"],
    })
    return public_job(job)


@app.put("/api/jobs/{job_id}/files/{file_id}")
async def upload_chunk(job_id: str, file_id: str, request: Request):
    job = store.get(job_id)
    if not job or job.get("status") != "uploading":
        raise HTTPException(409, "This upload is not active")
    upload = next((item for item in job["uploads"] if item["id"] == file_id), None)
    if not upload:
        raise HTTPException(404, "Upload file not found")
    expected_offset = int(upload["received"])
    try:
        supplied_offset = int(request.headers.get("Upload-Offset", expected_offset))
    except ValueError as exc:
        raise HTTPException(400, "Invalid upload offset") from exc
    if supplied_offset != expected_offset:
        return JSONResponse({"offset": expected_offset}, status_code=409)
    path = Path(upload["path"])
    with path.open("ab") as output:
        async for chunk in request.stream():
            if chunk:
                output.write(chunk)
    upload["received"] = path.stat().st_size
    if upload["received"] > upload["size"]:
        raise HTTPException(413, "Received more data than expected")
    total = sum(item["size"] for item in job["uploads"]) or 1
    received = sum(item["received"] for item in job["uploads"])
    job = store.update(job_id, uploads=job["uploads"], progress=round(received / total * 100, 1))
    return {"offset": upload["received"], "job": public_job(job)}


@app.post("/api/jobs/{job_id}/finalize")
async def finalize_upload(job_id: str):
    job = store.get_or_404(job_id)
    incomplete = [item["name"] for item in job.get("uploads", []) if item["received"] != item["size"]]
    if incomplete:
        raise HTTPException(409, f"Upload incomplete: {', '.join(incomplete)}")
    # Reconstitute uploaded VobSub .idx/.sub pairs under one shared basename so
    # FFmpeg can open the bitmap subtitle pair correctly.
    by_stem: dict[str, dict[str, dict]] = {}
    for item in job.get("uploads", []):
        suffix = Path(item["name"]).suffix.lower()
        if suffix in {".sub", ".idx"}:
            by_stem.setdefault(Path(item["name"]).stem.lower(), {})[suffix] = item
    pair_dir = Path(job["folder"]) / "sidecars"; pair_dir.mkdir(exist_ok=True)
    for stem, pair in by_stem.items():
        if not {".sub", ".idx"}.issubset(pair):
            continue
        for suffix, item in pair.items():
            target = pair_dir / f"{safe_name(stem)}{suffix}"
            shutil.copy2(item["path"], target)
            item["path"] = str(target)
    if by_stem:
        store.update(job_id, uploads=job["uploads"])
    source = next(item for item in job["uploads"] if item["kind"] in {"video", "audio"})
    try:
        uploaded_probe = probe_media(Path(source["path"]))
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip().splitlines()[-1:] or ["ffprobe could not read the file"]
        store.update(job_id, status="error", stage="Needs attention", error=f"Unreadable media: {detail[0]}")
        raise HTTPException(400, f"The uploaded source is not readable media: {detail[0]}") from exc
    tracks = audio_streams(uploaded_probe)
    if not tracks:
        store.update(job_id, status="error", stage="Needs attention", error="The source has no audio stream")
        raise HTTPException(400, "The uploaded source contains no audio stream")
    text_subtitles = [item for item in subtitle_streams(uploaded_probe) if item.get("text")]
    needs_audio = len(tracks) > 1 and job.get("options", {}).get("audio_stream_index") is None
    needs_subtitle = len(text_subtitles) > 1 and job.get("options", {}).get("subtitle_stream_index") is None
    if needs_audio or needs_subtitle:
        job = store.update(job_id, input_path=source["path"], status="awaiting_selection",
                           stage="Choose the programme tracks", progress=100,
                           media_selection={"audio_streams": tracks,
                                            "subtitle_streams": text_subtitles})
        return public_job(job)
    job = store.update(job_id, input_path=source["path"], status="queued", stage="Waiting for GPU worker", progress=0)
    worker.submit(job_id)
    return public_job(job)


@app.post("/api/jobs/{job_id}/media-tracks")
async def select_job_media_tracks(job_id: str, selection: MediaTrackSelection):
    job = store.get_or_404(job_id)
    if job.get("status") != "awaiting_selection":
        raise HTTPException(409, "This job is not waiting for a soundtrack choice")
    tracks = job.get("media_selection", {}).get("audio_streams", [])
    if not any(int(item["index"]) == selection.audio_index for item in tracks):
        raise HTTPException(400, "That audio stream does not exist")
    subtitles = job.get("media_selection", {}).get("subtitle_streams", [])
    if selection.subtitle_index is not None and not any(
            int(item["index"]) == selection.subtitle_index for item in subtitles):
        raise HTTPException(400, "That subtitle stream does not exist or is not text-readable")
    options = {**job.get("options", {}), "audio_stream_index": selection.audio_index,
               "subtitle_stream_index": selection.subtitle_index}
    job = store.update(job_id, options=options, status="queued", stage="Waiting for GPU worker", progress=0)
    worker.submit(job_id)
    return public_job(job)


@app.post("/api/jobs/local")
async def create_local_job(spec: LocalJobCreate):
    source = Path(spec.path).expanduser().resolve()
    if not source.is_file():
        raise HTTPException(404, "That local video file was not found")
    options = normalized_options(spec.options)
    check_output(options)
    # The words come from the subtitles, so there is no dub without them. Only the evaluation script asks for speech instead.
    subtitles = Path(spec.subtitles).expanduser().resolve() if spec.subtitles else None
    if not subtitles and options["subtitle_mode"] != "speech":
        subtitles = sources.subtitles_for(source)
        if not subtitles.is_file():
            raise HTTPException(400, f"No English subtitles were found: {subtitles.name} must be beside the video")
    if subtitles:
        check_subtitles(subtitles, options["target_language"])
    job_id = uuid.uuid4().hex[:12]
    folder = DATA / "jobs" / job_id
    (folder / "subtitles").mkdir(parents=True)
    # Kept with the job: approving the dub adds these to the video, however much later that is.
    kept = [str(shutil.copy2(subtitles, folder / "subtitles" / subtitles.name))] if subtitles else []
    job = store.create({
        "id": job_id, "filename": source.name, "folder": str(folder), "input_path": str(source),
        "original_fingerprint": saving.fingerprint(source), "status": "queued", "stage": "Waiting for GPU worker", "progress": 0,
        "uploads": [], "sidecars": kept, "options": options,
        "cues": [], "logs": ["Local source added without copying"],
    })
    worker.submit(job_id)
    return public_job(job)


@app.post("/api/jobs/{job_id}/control/{action}")
async def control_job(job_id: str, action: Literal["pause", "resume", "cancel"]):
    should_submit = False
    with store.lock:
        job = store.get_or_404(job_id)
        if action == "resume":
            if job["status"] not in {"paused", "error"}:
                raise HTTPException(409, "Only paused or failed jobs can be resumed")
            job = store.update(job_id, status="queued", stage="Waiting to resume", error=None)
            should_submit = True
        elif action == "pause":
            if job["status"] not in {"queued", "processing"}:
                raise HTTPException(409, "This job is not running")
            if job["status"] == "queued":
                job = store.update(job_id, status="paused", stage="Paused before processing", control=None)
            else:
                job = store.update(job_id, control="pause", stage="Pausing safely")
        else:
            if job["status"] in {"complete", "needs_review", "cancelled"}:
                raise HTTPException(409, "This job is no longer running")
            if job["status"] == "processing":
                job = store.update(job_id, control="cancel", stage="Cancelling")
            else:
                job = store.update(job_id, status="cancelled", stage="Cancelled", control=None)
    if should_submit:
        worker.submit(job_id)
    return public_job(store.get_or_404(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    """Trash a run: its local files first, so a file still in use never becomes one that nothing on the page shows."""
    job = store.get_or_404(job_id)
    if not cleanup.removable(job):
        raise HTTPException(409, "Only a cancelled, failed, rejected or completed run can be trashed")
    if worker.running == job_id:
        raise HTTPException(409, f"{job['filename']} is still stopping. Try again in a moment")
    try:
        cleanup.remove_files(job, DATA, [item for item in store.list_summaries(limit=1000) if item["id"] != job_id])
    except cleanup.CannotRemove as exc:
        raise HTTPException(409, str(exc)) from exc
    store.delete(job_id)
    return {"deleted": True}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    return public_job(store.get_or_404(job_id))


@app.get("/api/jobs/{job_id}/preview")
async def preview(job_id: str):
    path = Path(store.get_or_404(job_id)["folder"]) / "preview.mp4"
    if not path.is_file():
        raise HTTPException(404, "There is nothing to play for this project")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/captions/{kind}")
def captions(job_id: str, kind: Literal["study", "pinyin", "srt", "pinyin_only"]):
    """One kind of subtitle in the form the browser's player reads."""
    path = Path((store.get_or_404(job_id).get("exports") or {}).get(kind) or "")
    if not path.is_file():
        raise HTTPException(404, "Those subtitles were not made for this project")
    text = re.sub(r"(\d\d:\d\d:\d\d),(\d\d\d)", r"\1.\2", read_text(path))
    # Browsers ignore <font>: flow.css gives these names the same colours.
    for name, colour in SUBTITLE_COLOURS.items():
        text = re.sub(rf'<font color="{colour}">(.*?)</font>', rf"<c.{name}>\1</c>", text, flags=re.IGNORECASE)
    return Response("WEBVTT\n\n" + text, media_type="text/vtt; charset=utf-8")


class ReviewStep(BaseModel):
    # The page sends this only after showing that the drive has no Recycle Bin.
    permanent: bool = False


@app.post("/api/jobs/{job_id}/review/{step}")
def review_step(job_id: str, step: Literal["approve", "reject", "undo", "confirm"], choice: ReviewStep | None = None):
    try:
        if step == "confirm":
            reviewer.confirm(job_id, bool(choice and choice.permanent))
        else:
            getattr(reviewer, step)(job_id)
    except CannotMerge as exc:
        raise HTTPException(409, str(exc)) from exc
    return public_job(store.get_or_404(job_id))


@app.get("/api/jobs/{job_id}/download")
async def download(job_id: str):
    job = store.get_or_404(job_id)
    output = Path(job.get("output_path", ""))
    if job.get("status") not in {"complete", "needs_review"} or not output.is_file():
        raise HTTPException(409, "The dubbed video is not ready")
    target = job.get("options", {}).get("target_language", "English").lower()
    return FileResponse(output, filename=f"{Path(job['filename']).stem}.{target}.dub.mkv",
                        media_type="video/x-matroska")


@app.get("/api/jobs/{job_id}/qc")
async def download_qc(job_id: str):
    job = store.get_or_404(job_id)
    report = Path(job.get("qc_report_html", ""))
    if not report.is_file():
        raise HTTPException(409, "The quality-control report is not ready")
    return FileResponse(report, filename=f"{Path(job['filename']).stem}.qc.html", media_type="text/html")


@app.get("/api/jobs/{job_id}/export/{kind}")
async def download_export(job_id: str, kind: Literal["srt", "pinyin", "pinyin_only", "study", "csv", "edl", "clips", "mix", "dialogue"]):
    job = store.get_or_404(job_id)
    path = Path((job.get("exports") or {}).get(kind, ""))
    if not path.is_file():
        raise HTTPException(409, "That export is not ready")
    media_type = {"srt": "application/x-subrip", "pinyin": "application/x-subrip",
                  "pinyin_only": "application/x-subrip",
                  "study": "application/x-subrip", "csv": "text/csv", "edl": "text/plain",
                  "clips": "application/zip", "mix": "audio/flac", "dialogue": "audio/flac"}[kind]
    return FileResponse(path, filename=path.name, media_type=media_type)


def normalized_options(values: dict) -> dict:
    subtitle_mode = values.get("subtitle_mode", "auto")
    audio_mode = values.get("audio_mode", "separate")
    engine = values.get("engine", settings.dub_engine)
    glossary_values = values.get("glossary") or {}
    if not isinstance(glossary_values, dict):
        raise HTTPException(400, "Glossary must be a term-to-pronunciation object")
    return {
        "subtitle_mode": subtitle_mode if subtitle_mode in {"auto", "embedded", "sidecar", "speech"} else "auto",
        "audio_mode": audio_mode if audio_mode in {"separate", "duck", "replace"} else "separate",
        "engine": engine if engine in {"indextts", "qwen-tts", "preview"} else "indextts",
        "emotion_mode": values.get("emotion_mode") if values.get("emotion_mode") in {"auto", "source", "text", "neutral"} else "auto",
        "source_language": str(values.get("source_language", "auto")),
        "target_language": validated_target(values.get("target_language", "Chinese")),
        "mastering_preset": values.get("mastering_preset") if values.get("mastering_preset") in {"cinema", "broadcast", "web", "preserve"} else "broadcast",
        "whisper_model": str(values.get("whisper_model", settings.whisper_model)),
        "audio_stream_index": (int(values["audio_stream_index"])
                               if values.get("audio_stream_index") not in (None, "") else None),
        "subtitle_stream_index": (int(values["subtitle_stream_index"])
                                  if values.get("subtitle_stream_index") not in (None, "") else None),
        "glossary": {str(key).strip(): str(value).strip() for key, value in
                     glossary_values.items() if str(key).strip() and str(value).strip()},
        "allow_same_language": bool(values.get("allow_same_language")),
        "delivery_dir": delivery_subdir(values.get("delivery_dir")),
        "output_dir": str(saving.output_folder()),
        # Evaluation-only: reuse a finished job's upstream artifacts so an experiment re-runs
        # just the stages under test (see docs/experiments; ignored unless a job id is given).
        "seed_from_job": (re.sub(r"[^0-9a-f]", "", str(values.get("seed_from_job")).lower())[:32]
                          if values.get("seed_from_job") else None),
        "seed_tier": (values.get("seed_tier") if values.get("seed_tier") in {"asr", "translation"} else "translation"),
    }


def validated_target(value) -> str:
    name = normalize_language(value)
    if name not in SUPPORTED_TARGETS:
        raise HTTPException(400, f"Target language '{value}' is not supported; choose one of {', '.join(SUPPORTED_TARGETS)}")
    return name


def delivery_subdir(value) -> str | None:
    """A folder name inside the output folder; never an arbitrary path."""
    if value in (None, ""):
        return None
    name = str(value).strip().strip("/\\")
    if not name or any(part in {"", ".", ".."} for part in name.replace("\\", "/").split("/")):
        raise HTTPException(400, "delivery_dir must be a relative folder name inside the output folder")
    return name
