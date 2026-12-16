"""Selection interactive et persistance d'une polyligne routiere."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np


Point: TypeAlias = tuple[int, int]


def save_line_config(
    config_path: Path,
    points: list[Point],
    frame_size: tuple[int, int],
    video_name: str,
) -> None:
    """Sauvegarde les points et les dimensions de reference dans un JSON."""
    _validate_points(points)
    width, height = frame_size
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video": video_name,
        "frame_width": width,
        "frame_height": height,
        "points": [[x, y] for x, y in points],
    }
    config_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_line_config(
    config_path: Path,
    frame_size: tuple[int, int],
) -> list[Point]:
    """Charge la polyligne et l'adapte si la resolution a change."""
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        saved_width = int(payload["frame_width"])
        saved_height = int(payload["frame_height"])
        raw_points = payload["points"]
        points = [(int(point[0]), int(point[1])) for point in raw_points]
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"Configuration de ligne invalide : {config_path}") from error

    if saved_width <= 0 or saved_height <= 0:
        raise ValueError(f"Dimensions invalides dans : {config_path}")
    _validate_points(points)

    width, height = frame_size
    scale_x = width / saved_width
    scale_y = height / saved_height
    return [
        (int(round(x * scale_x)), int(round(y * scale_y)))
        for x, y in points
    ]


def select_polyline(frame: np.ndarray) -> list[Point]:
    """Laisse l'utilisateur tracer une polyligne sur la premiere frame."""
    if frame is None or frame.size == 0:
        raise ValueError("Impossible de selectionner une ligne sur une frame vide.")

    height, width = frame.shape[:2]
    display_scale = min(1.0, 1280 / width, 720 / height)
    display_size = (
        max(1, int(round(width * display_scale))),
        max(1, int(round(height * display_scale))),
    )
    points: list[Point] = []
    window_name = "Configurer la ligne routiere"

    def mouse_callback(event: int, x: int, y: int, _flags: int, _data: object) -> None:
        original_point = (
            int(round(x / display_scale)),
            int(round(y / display_scale)),
        )
        original_point = (
            min(max(original_point[0], 0), width - 1),
            min(max(original_point[1], 0), height - 1),
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            if not points or points[-1] != original_point:
                points.append(original_point)
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *display_size)
    cv2.setMouseCallback(window_name, mouse_callback)

    try:
        while True:
            preview = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            display_points = [
                (int(round(x * display_scale)), int(round(y * display_scale)))
                for x, y in points
            ]
            if len(display_points) >= 2:
                cv2.polylines(
                    preview,
                    [np.asarray(display_points, dtype=np.int32).reshape((-1, 1, 2))],
                    False,
                    (0, 220, 255),
                    3,
                    cv2.LINE_AA,
                )
            for index, point in enumerate(display_points, start=1):
                cv2.circle(preview, point, 6, (0, 220, 255), cv2.FILLED)
                cv2.putText(
                    preview,
                    str(index),
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.rectangle(preview, (0, 0), (display_size[0], 96), (20, 20, 20), cv2.FILLED)
            cv2.putText(
                preview,
                "Cliquez le long du marquage routier reel (plusieurs points)",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                "Clic gauche: ajouter | Clic droit: annuler le dernier point",
                (14, 57),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                "ENTREE: valider | R: recommencer | ECHAP/Q: annuler",
                (14, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(points) >= 2:
                return points.copy()
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (27, ord("q"), ord("Q")):
                raise RuntimeError("Selection de la ligne annulee par l'utilisateur.")
    finally:
        cv2.destroyWindow(window_name)


def _validate_points(points: list[Point]) -> None:
    if len(points) < 2:
        raise ValueError("Une polyligne doit contenir au moins deux points.")
    if any(start == end for start, end in zip(points, points[1:])):
        raise ValueError("Deux points consecutifs de la polyligne sont identiques.")
