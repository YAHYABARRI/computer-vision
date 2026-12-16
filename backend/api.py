from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from backend.media import VIDEO_SUFFIXES, encode_video, inspect_video
from backend.metrics import Metrics
from detection.plate_models import load_plate_models, plate_models_available
from detection.plate_tracking import PlateTracker
from main import DEFAULT_MODEL, PROJECT_ROOT, process_video

app = FastAPI(title="Smart Vehicle Vision", version="6.1.0")
storage = Path(os.environ.get("SMART_VISION_STORAGE", PROJECT_ROOT / "outputs" / "web")).resolve()
library = PROJECT_ROOT / "data" / "Videos"
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
job_lock = Lock()
media_lock = Lock()
video_lock = Lock()
logger = logging.getLogger(__name__)
upload_limit = 1024 ** 3

Fraction = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Fraction, Fraction]
Polygon = Annotated[list[Point], Field(min_length=3, max_length=50)]


class AnalysisOptions(BaseModel):
    video_id: str
    yolo: bool = True
    tracking: bool = True
    trajectories: bool = True
    road_markings: bool = True
    crossing: bool = False
    plates: bool = False
    plate_show_full: bool = False
    confidence: float = Field(default=0.25, ge=0.01, le=1)
    camera: Literal["fixed", "moving"] = "fixed"
    line: list[Point] = Field(default_factory=list, max_length=50)
    roi: list[Polygon] = Field(default_factory=list, max_length=10)
    debug: bool = False
    max_frames: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_modules(self):
        if self.tracking and not self.yolo:
            raise ValueError("BoT-SORT nécessite YOLO.")
        if (self.trajectories or self.crossing) and not self.tracking:
            raise ValueError("Les trajectoires et les franchissements nécessitent BoT-SORT.")
        if self.plates and not self.tracking:
            raise ValueError("La reconnaissance des plaques nécessite BoT-SORT.")
        if self.plate_show_full and not self.plates:
            raise ValueError("Activez la reconnaissance des plaques pour conserver les numéros complets.")
        if self.debug and not self.road_markings:
            raise ValueError("Le diagnostic nécessite les marquages routiers.")
        if not self.yolo and not self.road_markings:
            raise ValueError("Activez au moins YOLO ou les marquages routiers.")
        if self.line and (len(self.line) < 2 or len(set(self.line)) != len(self.line)):
            raise ValueError("La polyligne nécessite au moins deux points distincts.")
        return self


def store_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.025 * (attempt + 1))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_id(identifier: str) -> None:
    if not identifier or not identifier.isascii() or not all(
        char.isalnum() or char in "-_" for char in identifier
    ):
        raise HTTPException(404, "Ressource introuvable.")


@lru_cache(maxsize=128)
def local_video(source: Path, modified: int) -> dict:
    del modified
    folder = storage / "previews" / source.stem
    with video_lock:
        config_name = f"{source.stem}.json"
        return {
            "id": source.stem, "name": source.name, "origin": "library",
            "configured_line": (PROJECT_ROOT / "configs" / "lines" / config_name).is_file(),
            "configured_roi": (PROJECT_ROOT / "configs" / "road_roi" / config_name).is_file(),
            **inspect_video(source, folder / "preview.jpg"),
        }


def get_video(video_id: str) -> tuple[dict, Path, Path]:
    validate_id(video_id)
    source = library / f"{video_id}.mp4"
    if source.is_file():
        return local_video(source, source.stat().st_mtime_ns), source, storage / "previews" / video_id
    folder = storage / "uploads" / video_id
    if (folder / "video.json").is_file():
        video = read_json(folder / "video.json")
        return video, folder / f"original{video['suffix']}", folder
    raise HTTPException(404, "Vidéo introuvable.")


def update(job_id: str, **changes) -> dict:
    path = storage / "jobs" / job_id / "job.json"
    with job_lock:
        job = read_json(path)
        job.update(changes)
        store_json(path, job)
    return job


def get_job(job_id: str) -> dict:
    validate_id(job_id)
    path = storage / "jobs" / job_id / "job.json"
    with job_lock:
        if not path.is_file():
            raise HTTPException(404, "Analyse introuvable.")
        return read_json(path)


def pixel_points(points: list[Point], video: dict) -> list[tuple[int, int]]:
    return [(round(x * (video["width"] - 1)), round(y * (video["height"] - 1))) for x, y in points]


def run_analysis(job_id: str, video: dict, source: Path, options: AnalysisOptions) -> None:
    folder = storage / "jobs" / job_id
    raw = folder / "frames.mp4"
    debug_raw = folder / "debug-frames.mp4"
    metrics = Metrics()
    last_update = 0.0
    try:
        update(job_id, status="running", stage="initializing")
        plate_tracker = PlateTracker(*load_plate_models(), show_full=options.plate_show_full) if options.plates else None

        def on_frame(processed, total, fps, detections):
            nonlocal last_update
            metrics.record(processed, fps, detections)
            now = time.monotonic()
            if now - last_update >= 0.35:
                percentage = min(89, int(90 * processed / total)) if total else None
                update(job_id, stage="processing", progress=percentage, frames=processed, total_frames=total)
                last_update = now

        options_data = options.model_dump()
        frames = process_video(
            input_path=source, output_path=raw, model_path=DEFAULT_MODEL,
            display=False, confidence=options.confidence, mode="track" if options.tracking else "detect",
            history_path=folder / ("tracking.csv" if options.tracking else "detections.csv"),
            line_crossing=options.crossing,
            line_config_path=PROJECT_ROOT / "configs" / "lines" / f"{video['id']}.json",
            events_path=folder / "events.csv", road_markings=options.road_markings,
            markings_path=folder / "markings.csv", road_camera=options.camera,
            road_roi_config_path=PROJECT_ROOT / "configs" / "road_roi" / f"{video['id']}.json",
            road_debug=options.debug, road_debug_output=debug_raw, max_frames=options.max_frames,
            detection_enabled=options.yolo, draw_trajectories=options.trajectories, record_detections=options.yolo,
            line_points_override=pixel_points(options.line, video),
            road_roi_override=[pixel_points(polygon, video) for polygon in options.roi],
            on_frame=on_frame,
            plate_tracker=plate_tracker,
        )
        result = metrics.finish(folder / "events.csv", options_data)
        if plate_tracker is not None:
            result["plates"] = plate_tracker.results()
        update(job_id, stage="encoding", progress=90, frames=frames, total_frames=frames)
        end = 96 if options.debug else 99
        progress_value = 90

        def encoding_progress(seconds: float):
            nonlocal progress_value
            percentage = min(end, 90 + int((end - 89) * seconds / result["duration"]))
            if percentage > progress_value:
                progress_value = percentage
                update(job_id, progress=percentage)

        encode_video(raw, folder / "annotated.mp4", encoding_progress)
        if options.debug:
            update(job_id, stage="debug", progress=96)
            encode_video(debug_raw, folder / "diagnostics.mp4")
        result["exports"] = sorted(
            file.name for file in folder.iterdir() if file.suffix == ".csv"
        ) + ["result.json", "annotated.mp4"]
        if options.debug:
            result["exports"].append("diagnostics.mp4")
        store_json(folder / "result.json", result)
        summary = {key: result[key] for key in (
            "duration", "fps", "frames", "detections", "peak_visible", "mean_visible",
            "distinct_ids", "crossings", "categories",
        )}
        update(job_id, status="completed", stage="done", progress=100, summary=summary)
    except Exception as exc:
        logger.exception("Échec de l’analyse %s", job_id)
        update(job_id, status="failed", stage="error", error=str(exc) or type(exc).__name__)
    finally:
        raw.unlink(missing_ok=True)
        debug_raw.unlink(missing_ok=True)


@app.get("/api/health")
def health():
    return {"status": "ready", "model_ready": (PROJECT_ROOT / DEFAULT_MODEL).is_file(),
            "plates_ready": plate_models_available()}


@app.get("/api/videos")
def list_videos():
    videos = []
    for source in sorted(library.glob("*.mp4")):
        try:
            videos.append(local_video(source, source.stat().st_mtime_ns))
        except (ValueError, OSError):
            logger.warning("Vidéo ignorée : %s", source.name)
    for path in (storage / "uploads").glob("*/video.json"):
        videos.append(read_json(path))
    return videos


@app.post("/api/videos", status_code=201)
def upload_video(file: UploadFile):
    name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(415, "Formats acceptés : MP4, M4V, MOV, AVI, MKV et WebM.")
    if file.size and file.size > upload_limit:
        raise HTTPException(413, "La vidéo dépasse la limite de 1 Go.")
    video_id = uuid4().hex
    folder = storage / "uploads" / video_id
    folder.mkdir(parents=True)
    original = folder / f"original{suffix}"
    try:
        with original.open("wb") as target:
            shutil.copyfileobj(file.file, target, length=1024 * 1024)
        video = {
            "id": video_id, "name": name, "suffix": suffix, "origin": "upload",
            "configured_line": False, "configured_roi": False,
            **inspect_video(original, folder / "preview.jpg"),
        }
        store_json(folder / "video.json", video)
    except (OSError, ValueError) as exc:
        original.unlink(missing_ok=True)
        (folder / "preview.jpg").unlink(missing_ok=True)
        (folder / "preview.tmp").unlink(missing_ok=True)
        folder.rmdir()
        raise HTTPException(422, str(exc)) from exc
    return video


@app.get("/api/videos/{video_id}/poster")
def poster(video_id: str):
    _, _, folder = get_video(video_id)
    return FileResponse(folder / "preview.jpg", media_type="image/jpeg")


@app.get("/api/videos/{video_id}/original")
def original_video(video_id: str, download: bool = False):
    video, original, folder = get_video(video_id)
    if download:
        return FileResponse(original, filename=video["name"])
    if video["browser_ready"]:
        return FileResponse(original, media_type="video/mp4")
    playable = folder / "playable.mp4"
    with media_lock:
        if not playable.is_file() or playable.stat().st_mtime_ns < original.stat().st_mtime_ns:
            try:
                encode_video(original, playable)
            except RuntimeError as exc:
                raise HTTPException(422, str(exc)) from exc
    return FileResponse(playable, media_type="video/mp4")


@app.post("/api/jobs", status_code=202)
def start_analysis(options: AnalysisOptions):
    video, source, _ = get_video(options.video_id)
    if options.crossing and not (options.line or video["configured_line"]):
        raise HTTPException(422, "Tracez une polyligne pour mesurer les franchissements.")
    if options.yolo and not (PROJECT_ROOT / DEFAULT_MODEL).is_file():
        raise HTTPException(503, "Les poids YOLO du projet sont introuvables.")
    if options.plates and not plate_models_available():
        raise HTTPException(503, "Installez les modèles de plaques avec uv run tools/setup_plate_models.py.")
    job_id = uuid4().hex
    folder = storage / "jobs" / job_id
    folder.mkdir(parents=True)
    job = {
        "id": job_id, "video_id": video["id"], "video_name": video["name"],
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "queued",
        "stage": "queued", "progress": 0, "frames": 0, "total_frames": None,
        "options": options.model_dump(), "summary": None,
    }
    store_json(folder / "job.json", job)
    worker.submit(run_analysis, job_id, video, source, options)
    return job


@app.get("/api/jobs")
def list_jobs():
    with job_lock:
        jobs = [read_json(path) for path in (storage / "jobs").glob("*/job.json")]
    return sorted(jobs, key=lambda job: job["created_at"], reverse=True)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return get_job(job_id)


@app.get("/api/jobs/{job_id}/stream")
async def job_stream(job_id: str):
    get_job(job_id)

    async def events():
        previous = None
        while True:
            job = get_job(job_id)
            if job != previous:
                yield f"data: {json.dumps(job, ensure_ascii=False)}\n\n"
                previous = job
            if job["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0.55)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str, response: Response):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Les résultats ne sont pas encore disponibles.")
    if job["options"].get("plates"):
        response.headers["Cache-Control"] = "no-store"
    return read_json(storage / "jobs" / job_id / "result.json")


@app.get("/api/jobs/{job_id}/files/{filename}")
def job_file(job_id: str, filename: str, download: bool = False):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Les résultats ne sont pas encore disponibles.")
    allowed = {"annotated.mp4", "diagnostics.mp4", "tracking.csv", "detections.csv", "events.csv", "markings.csv", "result.json"}
    path = storage / "jobs" / job_id / filename
    if filename not in allowed or not path.is_file():
        raise HTTPException(404, "Export indisponible pour cette analyse.")
    headers = {"Cache-Control": "no-store"} if job["options"].get("plates") else None
    return FileResponse(path, filename=filename if download else None, headers=headers)


for pending in list_jobs():
    if pending["status"] in {"queued", "running"}:
        update(pending["id"], status="failed", stage="error",
               error="Le serveur a été redémarré pendant l’analyse. Relancez-la pour obtenir un résultat.")
