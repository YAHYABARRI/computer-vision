"""CPU inference for the specialist YOLO and PaddleOCR exports."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

PLATE_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "plates"
MODEL_FILES = ("alpr_26n.onnx", "arabic_rec.onnx", "arabic_rec.yml")

Box = tuple[int, int, int, int]
MIN_OCR_CONFIDENCE = 0.72
_SEPARATORS = r"[\s|¦‖│:./\-–—]*"
_PLATE = re.compile(rf"([0-9]{{1,5}}){_SEPARATORS}([أابجدهوطيW]){_SEPARATORS}([0-9]{{1,2}})")
_COUNTRY_MARK = re.compile(rf"^MA{_SEPARATORS}|{_SEPARATORS}MA$", re.IGNORECASE)


def parse_moroccan_plate(text: str) -> str | None:
    """Normalize separators and digit forms, keeping the characters observed."""
    normalized = []
    for character in unicodedata.normalize("NFKC", text):
        if unicodedata.category(character) == "Cf" or character == "ـ":
            continue
        normalized.append(str(unicodedata.decimal(character)) if character.isdecimal() else character)
    cleaned = _COUNTRY_MARK.sub("", "".join(normalized).strip()).strip()
    match = _PLATE.fullmatch(cleaned)
    if not match:
        return None
    serial, letter, region = match.groups()
    if int(serial) == 0 or int(region) == 0:
        return None
    return f"{serial} | {letter} | {region}"


@dataclass(frozen=True)
class PlateBox:
    coordinates: Box
    confidence: float


def crop_plate(image: np.ndarray, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    padding = max(1, round((bottom - top) * 0.07))
    return image[max(0, top - padding):min(image.shape[0], bottom + padding),
                 max(0, left - padding):min(image.shape[1], right + padding)]


class PlateDetector:
    """Decode the single-class YOLO26 export with OpenCV DNN on CPU."""

    def __init__(self, path: Path, confidence: float = 0.35) -> None:
        self.model = cv2.dnn.readNetFromONNX(str(path))
        self.side = 640
        self.confidence = confidence

    def detect(self, image: np.ndarray) -> list[PlateBox]:
        height, width = image.shape[:2]
        if not height or not width:
            return []
        scale = self.side / max(height, width)
        scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.side - scaled_width) // 2, (self.side - scaled_height) // 2
        canvas = np.full((self.side, self.side, 3), 114, dtype=np.uint8)
        canvas[top:top + scaled_height, left:left + scaled_width] = cv2.resize(
            image, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR,
        )
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        self.model.setInput(tensor[None] / 255.0)
        output = self.model.forward()[0]
        if output.ndim != 2 or output.shape[0] != 5:
            raise ValueError("La sortie du détecteur de plaques ne correspond pas à l’export YOLO26 attendu.")

        plates = []
        for cx, cy, w, h, score in output[:, output[4] >= self.confidence].T:
            bounds = (
                max(0, round((float(cx - w / 2) - left) / scale)),
                max(0, round((float(cy - h / 2) - top) / scale)),
                min(width, round((float(cx + w / 2) - left) / scale)),
                min(height, round((float(cy + h / 2) - top) / scale)),
            )
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                plates.append(PlateBox(bounds, float(score)))
        if not plates:
            return []
        boxes = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in (plate.coordinates for plate in plates)]
        indices = cv2.dnn.NMSBoxes(boxes, [plate.confidence for plate in plates], self.confidence, 0.45)
        return [plates[int(index)] for index in indices]


@dataclass(frozen=True)
class PlateReading:
    plate: str | None
    confidence: float | None


def decode_ctc(scores: np.ndarray, characters: list[str]) -> tuple[str, float]:
    """Decode the visual sequence before any bidirectional rendering."""
    indices = scores.argmax(axis=1)
    previous = np.concatenate(([-1], indices[:-1]))
    accepted = (indices != 0) & (indices != previous)
    selected = indices[accepted]
    if not selected.size:
        return "", 0.0
    values = scores[np.flatnonzero(accepted), selected]
    return "".join(characters[index] for index in selected), float(np.mean(values))


def _enhance(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    width = gray.shape[1]
    lines = cv2.HoughLinesP(cv2.Canny(gray, 50, 130), 1, np.pi / 180, 18, minLineLength=max(12, width // 3))
    angles = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = math.degrees(math.atan2(int(y2) - int(y1), int(x2) - int(x1)))
            angle = (angle + 90) % 180 - 90
            if abs(angle) <= 18:
                angles.append(angle)
    if angles and abs(angle := float(np.median(angles))) >= 2:
        height, width = gray.shape
        center = (width / 2, height / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        gray = cv2.warpAffine(gray, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2)).apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _separator_pair(image: np.ndarray) -> tuple[int, int] | None:
    """Find two narrow, continuous vertical separators in the central area."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    band = gray[round(height * 0.31):round(height * 0.70)]
    if band.shape[0] < 6:
        return None
    _, dark = cv2.threshold(band, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(3, round(len(band) * 0.58)), 1), np.uint8))
    strength = vertical.mean(axis=0)
    columns = np.flatnonzero(strength >= 0.78)
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    centers = [
        round(float(group.mean()))
        for group in groups if 0 < len(group) <= max(2, round(width * 0.035))
    ]
    pairs = [(a, b) for a in centers for b in centers
             if 0.43 <= a / width <= 0.66 and 0.60 <= b / width <= 0.85
             and 0.11 <= (b - a) / width <= 0.29]
    return max(pairs, key=lambda pair: (strength[pair[0]] + strength[pair[1]],
                                       -abs(pair[0] / width - 0.54) - abs(pair[1] / width - 0.72)),
               default=None)


class PaddlePlateOCR:
    """Official PaddleOCR Arabic PP-OCRv5 recognizer, using its ONNX export."""

    def __init__(self, path: Path, config: Path) -> None:
        self.model = cv2.dnn.readNetFromONNX(str(path))
        specification = yaml.safe_load(config.read_text(encoding="utf-8"))
        self.characters = [""] + specification["PostProcess"]["character_dict"] + [" "]
        self.height = 48

    def _read_text(self, image: np.ndarray) -> tuple[str, float]:
        height, width = image.shape[:2]
        scaled_width = math.ceil(self.height * width / height)
        canvas_width = min(640, max(320, scaled_width))
        scaled_width = min(scaled_width, canvas_width)
        resized = cv2.resize(image, (scaled_width, self.height), interpolation=cv2.INTER_LINEAR)
        tensor = np.zeros((1, 3, self.height, canvas_width), dtype=np.float32)
        tensor[0, :, :, :scaled_width] = resized.transpose(2, 0, 1) / 127.5 - 1.0
        self.model.setInput(tensor)
        scores = self.model.forward()[0]
        if scores.shape[-1] != len(self.characters):
            raise ValueError("Le dictionnaire OCR ne correspond pas au modèle PaddleOCR.")
        return decode_ctc(scores, self.characters)

    def _read(self, image: np.ndarray) -> PlateReading:
        text, confidence = self._read_text(image)
        return PlateReading(parse_moroccan_plate(text), confidence if text else None)

    def _read_segments(self, image: np.ndarray) -> PlateReading | None:
        separators = _separator_pair(image)
        if separators is None:
            return None
        a, b = separators
        margin = max(1, image.shape[1] // 75)
        crops = (image[:, :a - margin], image[:, a + margin:b - margin], image[:, b + margin:])
        if any(crop.shape[1] < 4 for crop in crops):
            return None
        digits, letter, region = (self._read_text(crop) for crop in crops)
        texts = [value[0].strip(" |¦‖│:./-–—") for value in (digits, letter, region)]
        # Keep group membership from the plate geometry, not from a text guess.
        if not texts[0].isdecimal() or len(texts[1]) != 1 or not texts[2].isdecimal():
            return None
        plate = parse_moroccan_plate(" | ".join(texts))
        return PlateReading(plate, min(digits[1], letter[1], region[1])) if plate else None

    def read(self, image: np.ndarray) -> PlateReading:
        height, width = image.shape[:2]
        if min(height, width) < 8 or max(height, width) < 24:
            return PlateReading(None, None)
        if height > width:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_32F).var() < 18:
            return PlateReading(None, None)

        straight = self._read(image)
        if straight.plate and (straight.confidence or 0) >= 0.88:
            return straight
        enhanced = _enhance(image)
        candidates = [straight, self._read(enhanced), self._read(cv2.rotate(enhanced, cv2.ROTATE_180))]
        if not any(read.plate and (read.confidence or 0) >= 0.82 for read in candidates):
            segments = self._read_segments(enhanced)
            if segments is not None:
                candidates.append(segments)
        valid = sorted((read for read in candidates if read.plate), key=lambda read: read.confidence or 0, reverse=True)
        if not valid:
            return max(candidates, key=lambda read: read.confidence or 0)
        best = valid[0]
        if any(read.plate != best.plate and (best.confidence or 0) - (read.confidence or 0) < 0.10 for read in valid[1:]):
            return PlateReading(None, best.confidence)
        return best

    def read_box(self, image: np.ndarray, box: Box) -> PlateReading:
        left, top, right, bottom = box
        tight = self.read(image[max(0, top):bottom, max(0, left):right])
        if tight.plate and (tight.confidence or 0) >= MIN_OCR_CONFIDENCE:
            return tight
        padded = self.read(crop_plate(image, box))
        return max((tight, padded), key=lambda reading: (reading.plate is not None, reading.confidence or 0))


def plate_models_available() -> bool:
    return all((PLATE_MODEL_DIR / name).is_file() for name in MODEL_FILES)


@lru_cache(maxsize=1)
def load_plate_models() -> tuple[PlateDetector, PaddlePlateOCR]:
    if not plate_models_available():
        raise FileNotFoundError("Poids de plaques manquants. Exécutez uv run tools/setup_plate_models.py.")
    detector, recognition, config = (PLATE_MODEL_DIR / name for name in MODEL_FILES)
    return PlateDetector(detector), PaddlePlateOCR(recognition, config)
