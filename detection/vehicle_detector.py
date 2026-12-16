"""Detection et annotation des vehicules avec Ultralytics YOLO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True, slots=True)
class VehicleDetection:
    """Une detection exploitable plus tard par le suivi, l'OCR ou l'analyse."""

    bounding_box: tuple[int, int, int, int]
    class_id: int
    class_name: str
    confidence: float
    track_id: int | None = None

    @property
    def bottom_center(self) -> tuple[int, int]:
        """Retourne le centre du bord inferieur de la bounding box."""
        x1, _y1, x2, y2 = self.bounding_box
        return (x1 + x2) // 2, y2


class VehicleDetector:
    """Charge YOLO une seule fois et detecte les vehicules frame par frame."""

    VEHICLE_CLASSES = (2, 3, 5, 7)
    CLASS_NAMES = {2: "voiture", 3: "moto", 5: "bus", 7: "camion"}
    CLASS_COLORS = {
        2: (40, 200, 40),
        3: (0, 200, 255),
        5: (255, 150, 30),
        7: (60, 60, 255),
    }

    def __init__(self, model_path: Path, confidence: float = 0.25) -> None:
        """Charge les poids YOLO et configure le seuil de confiance."""
        if not 0 <= confidence <= 1:
            raise ValueError("Le seuil de confiance doit etre compris entre 0 et 1.")
        self.confidence = confidence
        self.model = YOLO(str(model_path))

    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Execute YOLO sur une frame et retourne seulement les vehicules COCO."""
        if frame is None or frame.size == 0:
            raise ValueError("La frame fournie est vide.")

        result = self.model.predict(
            source=frame,
            classes=list(self.VEHICLE_CLASSES),
            conf=self.confidence,
            verbose=False,
        )[0]

        if result.boxes is None:
            return []

        coordinates = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        detections: list[VehicleDetection] = []
        for box, score, class_id in zip(coordinates, confidences, class_ids):
            # Filtre defensif : YOLO recoit deja la meme liste via l'option classes.
            if class_id not in self.VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (int(round(value)) for value in box)
            detections.append(
                VehicleDetection(
                    bounding_box=(x1, y1, x2, y2),
                    class_id=class_id,
                    class_name=self.CLASS_NAMES[class_id],
                    confidence=float(score),
                )
            )
        return detections

    def annotate(
        self, frame: np.ndarray, detections: list[VehicleDetection]
    ) -> np.ndarray:
        """Dessine les boites, les classes, les scores et le compteur."""
        annotated = frame.copy()

        for detection in detections:
            x1, y1, x2, y2 = detection.bounding_box
            color = self.CLASS_COLORS[detection.class_id]
            label = f"{detection.class_name} {detection.confidence:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_top = max(0, y1 - text_height - baseline - 8)
            label_right = min(annotated.shape[1] - 1, x1 + text_width + 8)
            cv2.rectangle(
                annotated,
                (max(0, x1), label_top),
                (label_right, max(label_top, y1)),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label,
                (max(0, x1) + 4, max(text_height + 2, y1 - baseline - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        count_label = f"Vehicules visibles : {len(detections)}"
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

    def process_frame(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[VehicleDetection]]:
        """Detecte puis annote une frame en un seul appel pratique pour la video."""
        detections = self.detect(frame)
        return self.annotate(frame, detections), detections
