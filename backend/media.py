from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import imageio_ffmpeg

VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}


def inspect_video(source: Path, thumbnail: Path) -> dict:
    capture = cv2.VideoCapture(str(source))
    try:
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError("Impossible de lire la première image de cette vidéo.")
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        codec = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little", signed=True)
        if not thumbnail.exists() or thumbnail.stat().st_mtime_ns < source.stat().st_mtime_ns:
            thumbnail.parent.mkdir(parents=True, exist_ok=True)
            scale = min(1.0, 960 / width)
            preview = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
            success, encoded = cv2.imencode(".jpg", preview)
            if not success:
                raise ValueError("Impossible de créer l’aperçu de la vidéo.")
            temporary = thumbnail.with_suffix(".tmp")
            temporary.write_bytes(encoded.tobytes())
            temporary.replace(thumbnail)
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3) if math.isfinite(fps) and fps > 0 else None,
            "duration": round(frames / fps, 3) if 0 < frames < math.inf and 0 < fps < math.inf else None,
            "browser_ready": source.suffix.lower() in {".mp4", ".m4v"} and codec in {b"h264", b"avc1"},
        }
    finally:
        capture.release()


def encode_video(
    source: Path,
    target: Path,
    progress: Callable[[float], None] | None = None,
) -> None:
    temporary = target.with_suffix(".encoding.mp4")
    try:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-nostdin", "-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            "-progress", "pipe:1", str(temporary),
        ]
        with TemporaryFile(mode="w+t", encoding="utf-8") as errors:
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=errors, text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            ) as process:
                assert process.stdout is not None
                for entry in process.stdout:
                    key, _, value = entry.strip().partition("=")
                    if progress and key == "out_time_us" and value.isdigit():
                        progress(int(value) / 1_000_000)
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(f"Échec de l’encodage H.264. {errors.read()[-400:]}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
