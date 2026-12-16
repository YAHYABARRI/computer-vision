"""Plate observations attached to the vehicle IDs already issued by BoT-SORT."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import mean
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detection.plate_models import MIN_OCR_CONFIDENCE, Box, PaddlePlateOCR, PlateDetector, PlateReading

if TYPE_CHECKING:
    from detection.vehicle_detector import VehicleDetection

SAMPLE_INTERVAL = 0.40
LABELS = {
    "unreadable": "Plaque illisible",
    "uncertain": "Reconnaissance incertaine",
}


@dataclass(frozen=True)
class Observation:
    timestamp: float
    confidence: float
    reading: PlateReading


@dataclass
class PlateTrack:
    last_sample: float = -SAMPLE_INTERVAL
    relative_box: tuple[float, float, float, float] | None = None
    history: deque[Observation] = field(default_factory=lambda: deque(maxlen=8))
    observations: int = 0
    status: str = "unreadable"
    plate: str | None = None
    timestamp: float = 0.0
    detection_confidence: float = 0.0
    recognition_confidence: float | None = None
    support: int = 0

    def observe(self, observation: Observation) -> None:
        self.history.append(observation)
        self.observations += 1
        candidates = [
            item for item in self.history
            if item.reading.plate and (item.reading.confidence or 0) >= MIN_OCR_CONFIDENCE
        ]
        votes = Counter(item.reading.plate for item in candidates)
        winner, count = votes.most_common(1)[0] if votes else (None, 0)
        self.timestamp = observation.timestamp
        self.detection_confidence = observation.confidence
        self.support = count
        if winner and count >= 2 and count * 3 >= len(candidates) * 2:
            agreeing = [item for item in candidates if item.reading.plate == winner]
            self.status = "confirmed"
            self.plate = winner
            self.recognition_confidence = mean(item.reading.confidence or 0 for item in agreeing)
            return

        self.plate = None
        self.status = "uncertain" if any(item.reading.plate or (item.reading.confidence or 0) >= MIN_OCR_CONFIDENCE
                                         for item in self.history) else "unreadable"
        scores = [item.reading.confidence for item in self.history if item.reading.confidence is not None]
        self.recognition_confidence = max(scores, default=None)


def visible_plate(plate: str | None, show_full: bool) -> str | None:
    if plate is None or show_full:
        return plate
    serial, letter, region = plate.split(" | ")
    return f"{'•' * len(serial)} | {letter} | {region}"


def _clip(box: Box, width: int, height: int) -> Box:
    left, top, right, bottom = box
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


@lru_cache(maxsize=8)
def _font(size: int):
    for path in ("arial.ttf", "DejaVuSans.ttf", "NotoSansArabic-Regular.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _label(frame: np.ndarray, box: Box, label: str, confirmed: bool) -> None:
    left, top, _, bottom = box
    font = _font(max(12, round(frame.shape[1] / 93)))
    layout = {"direction": "ltr"} if getattr(font, "layout_engine", None) == ImageFont.Layout.RAQM else {}
    try:
        text_box = font.getbbox(label, **layout)
    except UnicodeEncodeError:
        return
    width, height = min(frame.shape[1], text_box[2] + 12), text_box[3] - text_box[1] + 8
    label_left = min(left, frame.shape[1] - width)
    label_top = top - height if top >= height else min(bottom + 2, frame.shape[0] - height)
    label_top = max(0, label_top)
    image = Image.new("RGB", (width, height), (13, 45, 61) if confirmed else (46, 36, 21))
    ImageDraw.Draw(image).text((6, 4 - text_box[1]), label, font=font, fill=(240, 249, 255), **layout)
    frame[label_top:label_top + height, label_left:label_left + width] = np.asarray(image)[:, :, ::-1]


class PlateTracker:
    def __init__(self, detector: PlateDetector, ocr: PaddlePlateOCR, show_full: bool = False) -> None:
        self.detector = detector
        self.ocr = ocr
        self.show_full = show_full
        self.tracks: dict[int, PlateTrack] = {}

    def _sample(
        self, frame: np.ndarray, box: Box, neighbors: list[Box], state: PlateTrack, timestamp: float,
    ) -> None:
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        state.last_sample = timestamp
        state.relative_box = None
        if width < 48 or height < 28:
            return
        vehicle = frame[top:bottom, left:right]
        candidates = self.detector.detect(vehicle)
        if not candidates:
            return
        plate = candidates[0]
        x1, y1, x2, y2 = plate.coordinates
        center_x, center_y = left + (x1 + x2) / 2, top + (y1 + y2) / 2
        if any(nx1 <= center_x <= nx2 and ny1 <= center_y <= ny2 for nx1, ny1, nx2, ny2 in neighbors):
            return
        state.relative_box = (x1 / width, y1 / height, x2 / width, y2 / height)
        reading = self.ocr.read_box(vehicle, plate.coordinates)
        state.observe(Observation(timestamp, plate.confidence, reading))

    def annotate(
        self, frame: np.ndarray, annotated: np.ndarray, detections: list[VehicleDetection], timestamp: float,
    ) -> None:
        height, width = frame.shape[:2]
        tracked = {
            detection.track_id: _clip(detection.bounding_box, width, height)
            for detection in detections if detection.track_id is not None
        }
        for track_id in tracked:
            self.tracks.setdefault(track_id, PlateTrack())
        due = sorted(
            (track_id for track_id in tracked if timestamp - self.tracks[track_id].last_sample >= SAMPLE_INTERVAL),
            key=lambda track_id: self.tracks[track_id].last_sample,
        )
        for track_id in due[:3]:
            neighbors = [box for other, box in tracked.items() if other != track_id]
            self._sample(frame, tracked[track_id], neighbors, self.tracks[track_id], timestamp)
        for track_id, box in tracked.items():
            state = self.tracks[track_id]
            if state.relative_box is None or timestamp - state.last_sample > SAMPLE_INTERVAL * 1.5:
                continue
            left, top, right, bottom = box
            x1, y1, x2, y2 = state.relative_box
            plate_box = (
                left + round(x1 * (right - left)), top + round(y1 * (bottom - top)),
                left + round(x2 * (right - left)), top + round(y2 * (bottom - top)),
            )
            ax, ay, bx, by = plate_box
            if not self.show_full:
                annotated[ay:by, ax:bx] = (28, 31, 35)
            confirmed = state.status == "confirmed"
            color = (206, 221, 58) if confirmed else (65, 173, 253)
            cv2.rectangle(annotated, (ax, ay), (bx, by), color, 2, cv2.LINE_AA)
            plate = visible_plate(state.plate, self.show_full) or LABELS[state.status]
            score = f" · OCR {state.recognition_confidence:.0%}" if confirmed and state.recognition_confidence is not None else ""
            _label(annotated, plate_box, f"#{track_id} · {plate} · D {state.detection_confidence:.0%}{score}", confirmed)

    def results(self) -> list[dict]:
        rows = []
        for track_id, state in self.tracks.items():
            if state.observations:
                rows.append({
                    "track_id": track_id,
                    "timestamp": round(state.timestamp, 3),
                    "status": state.status,
                    "plate": visible_plate(state.plate, self.show_full),
                    "detection_confidence": round(state.detection_confidence, 4),
                    "ocr_confidence": round(state.recognition_confidence, 4) if state.recognition_confidence is not None else None,
                    "observations": state.observations,
                    "agreeing_frames": state.support,
                })
        return sorted(rows, key=lambda row: (row["timestamp"], row["track_id"]))
