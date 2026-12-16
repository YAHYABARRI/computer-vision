"""Detection geometrique du franchissement d'une ligne ou polyligne."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np


Point: TypeAlias = tuple[int, int]
FloatPoint: TypeAlias = tuple[float, float]


@dataclass(frozen=True, slots=True)
class LineCrossingEvent:
    """Franchissement confirme pour un ID de tracking."""

    track_id: int
    frame_index: int
    timestamp_seconds: float
    direction: str
    previous_position: Point
    current_position: Point
    crossing_point: FloatPoint
    segment_index: int = 0


@dataclass(slots=True)
class _TrackSideState:
    """Etat geometrique minimal conserve pour un ID."""

    stable_side: int | None
    stable_position: Point | None
    last_observation_seconds: float
    last_event_seconds: float | None = None


class LineCrossingDetector:
    """Detecte les changements de cote autour d'un segment oriente."""

    NEGATIVE_TO_POSITIVE = "NEGATIVE_TO_POSITIVE"
    POSITIVE_TO_NEGATIVE = "POSITIVE_TO_NEGATIVE"

    def __init__(
        self,
        line_start: Point,
        line_end: Point,
        tolerance_pixels: float = 8.0,
        debounce_seconds: float = 1.0,
        max_gap_seconds: float = 1.5,
        segment_margin_pixels: float = 0.0,
    ) -> None:
        if line_start == line_end:
            raise ValueError("Les deux points de la ligne doivent etre differents.")
        if tolerance_pixels < 0:
            raise ValueError("La tolerance doit etre positive ou nulle.")
        if debounce_seconds < 0:
            raise ValueError("Le delai anti-rebond doit etre positif ou nul.")
        if max_gap_seconds <= 0:
            raise ValueError("La perte maximale de tracking doit etre strictement positive.")
        if segment_margin_pixels < 0:
            raise ValueError("La marge du segment doit etre positive ou nulle.")

        self.line_start = line_start
        self.line_end = line_end
        self.tolerance_pixels = tolerance_pixels
        self.debounce_seconds = debounce_seconds
        self.max_gap_seconds = max_gap_seconds
        self.segment_margin_pixels = segment_margin_pixels
        self._states: dict[int, _TrackSideState] = {}
        self.event_count = 0

        self._line_dx = float(line_end[0] - line_start[0])
        self._line_dy = float(line_end[1] - line_start[1])
        self._line_length = math.hypot(self._line_dx, self._line_dy)
        self._line_length_squared = self._line_length**2

    @property
    def line_points(self) -> tuple[Point, Point]:
        """Expose les deux points pour un affichage uniforme avec une polyligne."""
        return self.line_start, self.line_end

    def signed_distance(self, point: Point) -> float:
        """Retourne la distance perpendiculaire signee a la ligne orientee."""
        relative_x = point[0] - self.line_start[0]
        relative_y = point[1] - self.line_start[1]
        cross_product = self._line_dx * relative_y - self._line_dy * relative_x
        return cross_product / self._line_length

    def side_of_line(self, point: Point) -> int:
        """Classe un point : -1, +1, ou 0 dans la bande de tolerance."""
        distance = self.signed_distance(point)
        if distance > self.tolerance_pixels:
            return 1
        if distance < -self.tolerance_pixels:
            return -1
        return 0

    def update(
        self,
        track_id: int | None,
        position: Point,
        frame_index: int,
        timestamp_seconds: float,
    ) -> LineCrossingEvent | None:
        """Met a jour un ID et retourne un evenement si le segment est franchi."""
        if track_id is None:
            return None

        current_side = self.side_of_line(position)
        state = self._states.get(track_id)
        if state is None:
            self._states[track_id] = _TrackSideState(
                stable_side=current_side or None,
                stable_position=position if current_side else None,
                last_observation_seconds=timestamp_seconds,
            )
            return None

        gap_seconds = timestamp_seconds - state.last_observation_seconds
        state.last_observation_seconds = timestamp_seconds
        if gap_seconds < 0 or gap_seconds > self.max_gap_seconds:
            # Apres une longue perte, le nouveau point devient une nouvelle reference.
            state.stable_side = current_side or None
            state.stable_position = position if current_side else None
            return None

        if current_side == 0:
            # La zone neutre absorbe le bruit sans effacer le dernier cote fiable.
            return None
        if state.stable_side is None or state.stable_position is None:
            state.stable_side = current_side
            state.stable_position = position
            return None
        if current_side == state.stable_side:
            state.stable_position = position
            return None

        previous_side = state.stable_side
        previous_position = state.stable_position
        crossing_point = self._intersection_with_line(previous_position, position)
        state.stable_side = current_side
        state.stable_position = position

        if crossing_point is None or not self._point_is_on_segment(crossing_point):
            return None
        if (
            state.last_event_seconds is not None
            and timestamp_seconds - state.last_event_seconds < self.debounce_seconds
        ):
            return None

        direction = (
            self.NEGATIVE_TO_POSITIVE
            if previous_side < current_side
            else self.POSITIVE_TO_NEGATIVE
        )
        event = LineCrossingEvent(
            track_id=track_id,
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            direction=direction,
            previous_position=previous_position,
            current_position=position,
            crossing_point=crossing_point,
        )
        state.last_event_seconds = timestamp_seconds
        self.event_count += 1
        return event

    def _intersection_with_line(
        self, previous_position: Point, current_position: Point
    ) -> FloatPoint | None:
        """Calcule l'intersection du mouvement avec la ligne infinie."""
        previous_distance = self.signed_distance(previous_position)
        current_distance = self.signed_distance(current_position)
        denominator = previous_distance - current_distance
        if math.isclose(denominator, 0.0):
            return None
        movement_ratio = previous_distance / denominator
        if not 0.0 <= movement_ratio <= 1.0:
            return None
        crossing_x = previous_position[0] + movement_ratio * (
            current_position[0] - previous_position[0]
        )
        crossing_y = previous_position[1] + movement_ratio * (
            current_position[1] - previous_position[1]
        )
        return crossing_x, crossing_y

    def _point_is_on_segment(self, point: FloatPoint) -> bool:
        """Verifie que l'intersection se trouve entre les deux extremites."""
        relative_x = point[0] - self.line_start[0]
        relative_y = point[1] - self.line_start[1]
        projection = (
            relative_x * self._line_dx + relative_y * self._line_dy
        ) / self._line_length_squared
        normalized_margin = self.segment_margin_pixels / self._line_length
        return -normalized_margin <= projection <= 1.0 + normalized_margin


class PolylineCrossingDetector:
    """Applique la detection de franchissement a chaque segment d'une polyligne."""

    def __init__(
        self,
        line_points: list[Point],
        tolerance_pixels: float = 8.0,
        debounce_seconds: float = 1.0,
        max_gap_seconds: float = 1.5,
        segment_margin_pixels: float = 0.0,
    ) -> None:
        if len(line_points) < 2:
            raise ValueError("Une polyligne doit contenir au moins deux points.")
        if any(start == end for start, end in zip(line_points, line_points[1:])):
            raise ValueError("Deux points consecutifs de la polyligne sont identiques.")

        self.line_points = tuple(line_points)
        self.tolerance_pixels = tolerance_pixels
        self.debounce_seconds = debounce_seconds
        self.max_gap_seconds = max_gap_seconds
        self.event_count = 0
        self._last_event_seconds: dict[int, float] = {}
        self._segment_detectors = [
            LineCrossingDetector(
                line_start=start,
                line_end=end,
                tolerance_pixels=tolerance_pixels,
                debounce_seconds=debounce_seconds,
                max_gap_seconds=max_gap_seconds,
                segment_margin_pixels=segment_margin_pixels,
            )
            for start, end in zip(line_points, line_points[1:])
        ]

    def update(
        self,
        track_id: int | None,
        position: Point,
        frame_index: int,
        timestamp_seconds: float,
    ) -> LineCrossingEvent | None:
        """Retourne au plus un evenement, meme pres d'une jonction de segments."""
        candidates: list[LineCrossingEvent] = []
        for segment_index, detector in enumerate(self._segment_detectors):
            event = detector.update(
                track_id=track_id,
                position=position,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
            )
            if event is None:
                continue
            candidates.append(
                LineCrossingEvent(
                    track_id=event.track_id,
                    frame_index=event.frame_index,
                    timestamp_seconds=event.timestamp_seconds,
                    direction=event.direction,
                    previous_position=event.previous_position,
                    current_position=event.current_position,
                    crossing_point=event.crossing_point,
                    segment_index=segment_index,
                )
            )

        if not candidates or track_id is None:
            return None
        last_event = self._last_event_seconds.get(track_id)
        if last_event is not None and timestamp_seconds - last_event < self.debounce_seconds:
            return None

        # Plusieurs segments peuvent se toucher au meme sommet : un seul evenement est emis.
        event = min(
            candidates,
            key=lambda candidate: (
                candidate.crossing_point[0] - position[0]
            ) ** 2
            + (candidate.crossing_point[1] - position[1]) ** 2,
        )
        self._last_event_seconds[track_id] = timestamp_seconds
        self.event_count += 1
        return event


class LineCrossingEventRecorder:
    """Ecrit progressivement les franchissements confirmes dans un CSV."""

    FIELD_NAMES = (
        "frame_index",
        "timestamp_seconds",
        "track_id",
        "direction",
        "segment_index",
        "previous_x",
        "previous_y",
        "current_x",
        "current_y",
        "crossing_x",
        "crossing_y",
    )

    def __init__(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self._file = output_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELD_NAMES)
        self._writer.writeheader()

    def record(self, event: LineCrossingEvent) -> None:
        """Ajoute un franchissement au fichier."""
        self._writer.writerow(
            {
                "frame_index": event.frame_index,
                "timestamp_seconds": f"{event.timestamp_seconds:.3f}",
                "track_id": event.track_id,
                "direction": event.direction,
                "segment_index": event.segment_index,
                "previous_x": event.previous_position[0],
                "previous_y": event.previous_position[1],
                "current_x": event.current_position[0],
                "current_y": event.current_position[1],
                "crossing_x": f"{event.crossing_point[0]:.2f}",
                "crossing_y": f"{event.crossing_point[1]:.2f}",
            }
        )

    def close(self) -> None:
        """Ferme le fichier CSV s'il est encore ouvert."""
        if not self._file.closed:
            self._file.close()


def draw_line_crossing_overlay(
    frame: np.ndarray,
    detector: LineCrossingDetector | PolylineCrossingDetector,
    recent_events: list[LineCrossingEvent],
) -> None:
    """Dessine la polyligne, sa tolerance, le compteur et les alertes recentes."""
    line_color = (0, 220, 255)
    points = list(detector.line_points)

    for start, end in zip(points, points[1:]):
        line_dx = float(end[0] - start[0])
        line_dy = float(end[1] - start[1])
        line_length = math.hypot(line_dx, line_dy)
        if detector.tolerance_pixels > 0:
            normal_x = -line_dy / line_length
            normal_y = line_dx / line_length
            for direction in (-1, 1):
                offset_x = int(round(normal_x * detector.tolerance_pixels * direction))
                offset_y = int(round(normal_y * detector.tolerance_pixels * direction))
                cv2.line(
                    frame,
                    (start[0] + offset_x, start[1] + offset_y),
                    (end[0] + offset_x, end[1] + offset_y),
                    (100, 100, 100),
                    1,
                    cv2.LINE_AA,
                )

    cv2.polylines(
        frame,
        [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))],
        False,
        line_color,
        3,
        cv2.LINE_AA,
    )
    for point in points:
        cv2.circle(frame, point, 6, line_color, cv2.FILLED)

    cv2.rectangle(frame, (10, 60), (310, 102), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        frame,
        f"Franchissements : {detector.event_count}",
        (20, 89),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for index, event in enumerate(recent_events[-3:]):
        message = f"LINE CROSSING - ID {event.track_id}"
        y = 132 + index * 38
        (text_width, _), _ = cv2.getTextSize(
            message, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2
        )
        cv2.rectangle(frame, (10, y - 27), (28 + text_width, y + 8), (0, 0, 210), cv2.FILLED)
        cv2.putText(
            frame,
            message,
            (19, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
