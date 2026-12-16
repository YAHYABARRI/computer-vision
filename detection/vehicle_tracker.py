"""Suivi des vehicules avec YOLO et BoT-SORT."""

from __future__ import annotations

import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .vehicle_detector import VehicleDetection, VehicleDetector


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """Position horodatee d'un vehicule suivi."""

    frame_index: int
    timestamp_seconds: float
    position: tuple[int, int]


class TrackingHistoryRecorder:
    """Ecrit progressivement toutes les observations dans un fichier CSV."""

    FIELD_NAMES = (
        "frame_index",
        "timestamp_seconds",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
    )

    def __init__(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self._file = output_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELD_NAMES)
        self._writer.writeheader()

    def record(
        self,
        detections: list[VehicleDetection],
        frame_index: int,
        timestamp_seconds: float,
    ) -> None:
        """Ajoute une ligne par detection, meme si son ID est indisponible."""
        for detection in detections:
            x1, y1, x2, y2 = detection.bounding_box
            cx, cy = detection.bottom_center
            self._writer.writerow(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": f"{timestamp_seconds:.3f}",
                    "track_id": "" if detection.track_id is None else detection.track_id,
                    "class_id": detection.class_id,
                    "class_name": detection.class_name,
                    "confidence": f"{detection.confidence:.4f}",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "cx": cx,
                    "cy": cy,
                }
            )

    def close(self) -> None:
        """Vide le tampon puis ferme le fichier CSV."""
        if not self._file.closed:
            self._file.close()


class VehicleTracker(VehicleDetector):
    """Suit les vehicules et maintient leurs trajectoires recentes."""

    CROSSING_COLOR = (0, 0, 255)

    def __init__(
        self,
        model_path: Path,
        confidence: float = 0.25,
        tracker_config: str = "botsort.yaml",
        trail_length: int = 60,
    ) -> None:
        super().__init__(model_path=model_path, confidence=confidence)
        if trail_length < 2:
            raise ValueError("La longueur des trajectoires doit etre au moins egale a 2.")
        self.tracker_config = tracker_config
        self.trail_length = trail_length
        self.track_history: dict[int, deque[TrackPoint]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )

    def track(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> list[VehicleDetection]:
        """Execute YOLO + BoT-SORT et met a jour les positions par ID."""
        if frame is None or frame.size == 0:
            raise ValueError("La frame fournie est vide.")

        result = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=list(self.VEHICLE_CLASSES),
            conf=self.confidence,
            verbose=False,
        )[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids: list[int | None]
        if boxes.id is None:
            # Cela peut arriver pendant l'initialisation ou une perte de tracking.
            track_ids = [None] * len(boxes)
        else:
            track_ids = [int(value) for value in boxes.id.cpu().numpy()]

        detections: list[VehicleDetection] = []
        for box, score, class_id, track_id in zip(
            coordinates, confidences, class_ids, track_ids
        ):
            if class_id not in self.VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in box)
            detection = VehicleDetection(
                bounding_box=(x1, y1, x2, y2),
                class_id=class_id,
                class_name=self.CLASS_NAMES[class_id],
                confidence=float(score),
                track_id=track_id,
            )
            detections.append(detection)

            if track_id is not None:
                self.track_history[track_id].append(
                    TrackPoint(
                        frame_index=frame_index,
                        timestamp_seconds=timestamp_seconds,
                        position=detection.bottom_center,
                    )
                )

        return detections

    def annotate_tracking(
        self,
        frame: np.ndarray,
        detections: list[VehicleDetection],
        highlighted_track_ids: set[int] | None = None,
        draw_trajectories: bool = True,
    ) -> np.ndarray:
        """Dessine trajectoires, bounding boxes, classes, scores et IDs."""
        annotated = frame.copy()
        highlighted_track_ids = highlighted_track_ids or set()

        # Dessiner les trajectoires avant les boites les garde visibles sans masquer les labels.
        for detection in detections if draw_trajectories else ():
            if detection.track_id is None:
                continue
            points = self.track_history.get(detection.track_id)
            if not points:
                continue
            color = self.CLASS_COLORS[detection.class_id]
            path = np.array([point.position for point in points], dtype=np.int32)
            if len(path) >= 2:
                cv2.polylines(annotated, [path.reshape((-1, 1, 2))], False, color, 3)
            cv2.circle(annotated, detection.bottom_center, 5, color, cv2.FILLED)

        for detection in detections:
            x1, y1, x2, y2 = detection.bounding_box
            is_crossing = detection.track_id in highlighted_track_ids
            color = (
                self.CROSSING_COLOR
                if is_crossing
                else self.CLASS_COLORS[detection.class_id]
            )
            line_width = 4 if is_crossing else 2
            id_label = "ID ?" if detection.track_id is None else f"ID {detection.track_id}"
            label = f"{id_label} | {detection.class_name} {detection.confidence:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_left = max(0, x1)
            label_top = max(0, y1 - text_height - baseline - 8)
            label_right = min(annotated.shape[1] - 1, label_left + text_width + 8)
            label_bottom = min(annotated.shape[0] - 1, max(label_top, y1))
            cv2.rectangle(
                annotated,
                (label_left, label_top),
                (label_right, label_bottom),
                color,
                cv2.FILLED,
            )
            text_y = max(text_height + 2, y1 - baseline - 4)
            text_y = min(annotated.shape[0] - 1, text_y)
            cv2.putText(
                annotated,
                label,
                (label_left + 4, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        active_ids = {
            detection.track_id for detection in detections if detection.track_id is not None
        }
        count_label = f"Vehicules suivis : {len(active_ids)}"
        cv2.rectangle(annotated, (10, 10), (310, 52), (20, 20, 20), cv2.FILLED)
        cv2.putText(
            annotated,
            count_label,
            (20, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated

    def process_tracking_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> tuple[np.ndarray, list[VehicleDetection]]:
        """Suit puis annote une frame en conservant l'etat entre les appels."""
        detections = self.track(frame, frame_index, timestamp_seconds)
        return self.annotate_tracking(frame, detections), detections
