"""Configuration persistante d'une ou plusieurs zones de chaussee."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np


Point: TypeAlias = tuple[int, int]
Polygon: TypeAlias = list[Point]


def _validate_polygons(polygons: list[Polygon]) -> None:
    if not polygons or any(len(polygon) < 3 for polygon in polygons):
        raise ValueError("La ROI doit contenir au moins un polygone de trois points.")
    for polygon in polygons:
        if len(set(polygon)) < 3:
            raise ValueError("Un polygone de ROI contient moins de trois points distincts.")


def save_road_roi_config(
    config_path: Path,
    polygons: list[Polygon],
    frame_size: tuple[int, int],
    video_name: str,
) -> None:
    """Sauvegarde les polygones avec leur resolution de reference."""
    _validate_polygons(polygons)
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("Dimensions de reference invalides.")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video": video_name,
        "frame_width": width,
        "frame_height": height,
        "polygons": [
            [[int(x), int(y)] for x, y in polygon]
            for polygon in polygons
        ],
    }
    config_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_road_roi_config(
    config_path: Path,
    frame_size: tuple[int, int],
) -> list[Polygon]:
    """Charge et redimensionne les polygones pour la video courante."""
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        saved_width = int(payload["frame_width"])
        saved_height = int(payload["frame_height"])
        polygons = [
            [(int(point[0]), int(point[1])) for point in polygon]
            for polygon in payload["polygons"]
        ]
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"Configuration de ROI routiere invalide : {config_path}") from error
    if saved_width <= 0 or saved_height <= 0:
        raise ValueError(f"Dimensions invalides dans : {config_path}")
    _validate_polygons(polygons)
    width, height = frame_size
    scale_x, scale_y = width / saved_width, height / saved_height
    return [
        [
            (
                min(width - 1, max(0, int(round(x * scale_x)))),
                min(height - 1, max(0, int(round(y * scale_y)))),
            )
            for x, y in polygon
        ]
        for polygon in polygons
    ]


def select_road_roi(frame: np.ndarray) -> list[Polygon]:
    """Selectionne interactivement une ou plusieurs zones de chaussee."""
    if frame is None or frame.size == 0:
        raise ValueError("Impossible de selectionner une ROI sur une frame vide.")
    height, width = frame.shape[:2]
    scale = min(1.0, 1280 / width, 720 / height)
    display_size = (int(round(width * scale)), int(round(height * scale)))
    polygons: list[Polygon] = []
    current: Polygon = []
    window = "Configurer la ROI de chaussee"

    def callback(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        point = (
            min(width - 1, max(0, int(round(x / scale)))),
            min(height - 1, max(0, int(round(y / scale)))),
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append(point)
        elif event == cv2.EVENT_RBUTTONDOWN and current:
            current.pop()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *display_size)
    cv2.setMouseCallback(window, callback)
    try:
        while True:
            preview = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            overlay = preview.copy()
            for polygon in polygons:
                points = np.asarray(
                    [(int(x * scale), int(y * scale)) for x, y in polygon],
                    dtype=np.int32,
                )
                cv2.fillPoly(overlay, [points], (40, 180, 40))
                cv2.polylines(preview, [points], True, (40, 255, 40), 3)
            display_current = [
                (int(x * scale), int(y * scale)) for x, y in current
            ]
            if len(display_current) >= 2:
                cv2.polylines(
                    preview,
                    [np.asarray(display_current, dtype=np.int32)],
                    False,
                    (0, 220, 255),
                    3,
                )
            for point in display_current:
                cv2.circle(preview, point, 5, (0, 220, 255), cv2.FILLED)
            preview = cv2.addWeighted(overlay, 0.18, preview, 0.82, 0)
            cv2.rectangle(preview, (0, 0), (display_size[0], 86), (15, 15, 15), cv2.FILLED)
            messages = (
                "Cliquez autour de la chaussee (exclure trottoirs et vegetation)",
                "N: terminer ce polygone | Entree: valider | R: recommencer",
                "Clic droit: annuler un point | Echap/Q: annuler",
            )
            for index, message in enumerate(messages):
                cv2.putText(preview, message, (12, 24 + index * 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(window, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("n"), ord("N")) and len(current) >= 3:
                polygons.append(current.copy())
                current.clear()
            elif key in (13, 10):
                if len(current) >= 3:
                    polygons.append(current.copy())
                    current.clear()
                _validate_polygons(polygons)
                return polygons
            elif key in (ord("r"), ord("R")):
                polygons.clear()
                current.clear()
            elif key in (27, ord("q"), ord("Q")):
                raise RuntimeError("Selection de la ROI annulee par l'utilisateur.")
    finally:
        cv2.destroyWindow(window)
