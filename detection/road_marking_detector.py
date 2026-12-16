"""Detection OpenCV et stabilisation temporelle des marquages routiers.

Le module ne depend pas de YOLO : il combine un masque de couleur, Canny et
Hough, puis ajuste une courbe x=f(y) pour chaque marquage.  Les boites des
vehicules peuvent toutefois etre masquees afin que leurs contours ne soient
pas pris pour des lignes de voie.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


SOLID = "continue"
DASHED = "discontinue"
UNKNOWN = "indeterminee"


@dataclass(frozen=True, slots=True)
class RoadMarking:
    """Un marquage routier represente par une courbe echantillonnee."""

    marking_id: int
    marking_type: str
    confidence: float
    points: tuple[tuple[int, int], ...]
    polynomial: tuple[float, float, float]
    support_ratio: float
    observed: bool = True


@dataclass(slots=True)
class _Candidate:
    marking_type: str
    confidence: float
    coefficients: np.ndarray
    y_min: float
    y_max: float
    support_ratio: float
    type_confidence: float
    spatial_continuity: float


@dataclass(slots=True)
class _Track:
    marking_id: int
    coefficients: np.ndarray
    y_min: float
    y_max: float
    confidence: float
    support_ratio: float
    hits: int = 1
    age: int = 1
    missed: int = 0
    type_observations: int = 0
    type_scores: dict[str, float] = field(
        default_factory=lambda: {SOLID: 0.0, DASHED: 0.0}
    )


@dataclass(slots=True)
class _DebugData:
    roi: np.ndarray
    road_surface: np.ndarray
    color_mask: np.ndarray
    edges: np.ndarray
    occlusion: np.ndarray
    accepted_segments: list[tuple[int, int, int, int]] = field(default_factory=list)
    rejected_segments: list[tuple[int, int, int, int]] = field(default_factory=list)


class RoadMarkingRecorder:
    """Enregistre une ligne CSV par marquage et par frame."""

    FIELD_NAMES = (
        "frame_index",
        "timestamp_seconds",
        "marking_id",
        "marking_type",
        "confidence",
        "support_ratio",
        "observed",
        "polynomial_x_of_y",
        "points",
    )

    def __init__(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self._file = output_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELD_NAMES)
        self._writer.writeheader()

    def record(
        self,
        markings: list[RoadMarking],
        frame_index: int,
        timestamp_seconds: float,
    ) -> None:
        for marking in markings:
            self._writer.writerow(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": f"{timestamp_seconds:.3f}",
                    "marking_id": marking.marking_id,
                    "marking_type": marking.marking_type,
                    "confidence": f"{marking.confidence:.4f}",
                    "support_ratio": f"{marking.support_ratio:.4f}",
                    "observed": int(marking.observed),
                    "polynomial_x_of_y": json.dumps(marking.polynomial),
                    "points": json.dumps(marking.points),
                }
            )

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class RoadMarkingDetector:
    """Detecte automatiquement les marquages avec OpenCV, frame par frame."""

    COLORS = {
        SOLID: (40, 220, 40),       # vert
        DASHED: (0, 200, 255),      # jaune
        UNKNOWN: (255, 120, 40),    # bleu
    }

    def __init__(
        self,
        roi_top: float = 0.30,
        temporal_alpha: float = 0.32,
        max_missed_frames: int = 5,
        minimum_confidence: float = 0.34,
        roi_polygons: list[list[tuple[int, int]]] | None = None,
        fixed_camera: bool = True,
        min_confirmed_frames: int = 3,
    ) -> None:
        if not 0.0 <= roi_top < 0.9:
            raise ValueError("roi_top doit etre compris entre 0 et 0.9.")
        if not 0.0 < temporal_alpha <= 1.0:
            raise ValueError("temporal_alpha doit etre compris entre 0 et 1.")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames doit etre positif ou nul.")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence doit etre compris entre 0 et 1.")
        if min_confirmed_frames < 1:
            raise ValueError("min_confirmed_frames doit etre au moins egal a 1.")
        if roi_polygons is not None and (
            not roi_polygons or any(len(polygon) < 3 for polygon in roi_polygons)
        ):
            raise ValueError("Chaque polygone de ROI doit contenir au moins trois points.")
        self.roi_top = roi_top
        self.temporal_alpha = temporal_alpha if fixed_camera else max(0.5, temporal_alpha)
        self.max_missed_frames = max_missed_frames
        self.minimum_confidence = minimum_confidence
        self.roi_polygons = roi_polygons
        self.fixed_camera = fixed_camera
        self.min_confirmed_frames = min_confirmed_frames
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._debug: _DebugData | None = None

    @staticmethod
    def _roi_mask(
        height: int,
        width: int,
        roi_top: float,
        polygons: list[list[tuple[int, int]]] | None = None,
    ) -> np.ndarray:
        """Construit la ROI configuree, ou un trapeze automatique de secours."""
        mask = np.zeros((height, width), dtype=np.uint8)
        if polygons:
            clipped: list[np.ndarray] = []
            for polygon in polygons:
                points = np.asarray(
                    [
                        (min(width - 1, max(0, x)), min(height - 1, max(0, y)))
                        for x, y in polygon
                    ],
                    dtype=np.int32,
                )
                clipped.append(points)
            cv2.fillPoly(mask, clipped, 255)
            return mask
        top_y = int(round(height * roi_top))
        inset = int(round(width * 0.08))
        polygon = np.array(
            [[(0, height - 1), (inset, top_y), (width - inset - 1, top_y),
              (width - 1, height - 1)]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, polygon, 255)
        return mask

    @staticmethod
    def _occlusion_mask(
        height: int,
        width: int,
        boxes: list[tuple[int, int, int, int]] | None,
    ) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        base_padding = max(8, int(round(min(height, width) * 0.018)))
        for x1, y1, x2, y2 in boxes or []:
            box_width, box_height = max(1, x2 - x1), max(1, y2 - y1)
            pad_x = max(base_padding, int(round(box_width * 0.10)))
            pad_top = max(base_padding, int(round(box_height * 0.08)))
            pad_bottom = max(base_padding, int(round(box_height * 0.18)))
            left = max(0, x1 - pad_x)
            top = max(0, y1 - pad_top)
            right = min(width - 1, x2 + pad_x)
            bottom = min(height - 1, y2 + pad_bottom)
            cv2.rectangle(mask, (left, top), (right, bottom), 255, cv2.FILLED)
        if boxes:
            mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        return mask

    def _feature_masks(
        self,
        frame: np.ndarray,
        boxes: list[tuple[int, int, int, int]] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = frame.shape[:2]
        roi = self._roi_mask(height, width, self.roi_top, self.roi_polygons)
        configured_roi = roi.copy()
        occlusion = self._occlusion_mask(height, width, boxes)

        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Estimation automatique de la chaussee : les grandes zones d'asphalte
        # sont peu saturees, de luminosite moyenne et rejoignent le bas de l'image.
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        neutral_values = value[(roi > 0) & (saturation <= 55) & (value >= 28)]
        road_value_limit = (
            int(max(120, min(180, np.percentile(neutral_values, 65) + 10)))
            if neutral_values.size
            else 170
        )
        surface = (
            (saturation <= 110)
            & (value >= 28)
            & (value <= road_value_limit)
        ).astype(np.uint8) * 255
        surface = cv2.bitwise_and(surface, roi)
        close_size = max(9, int(round(min(height, width) * 0.025)) | 1)
        surface = cv2.morphologyEx(
            surface,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)),
        )
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(surface, 8)
        road_surface = np.zeros_like(surface)
        minimum_area = height * width * 0.025
        bottom_start = int(height * 0.72)
        for label in range(1, count):
            component = labels == label
            bottom_pixels = int(np.count_nonzero(component[bottom_start:]))
            if stats[label, cv2.CC_STAT_AREA] >= minimum_area and bottom_pixels >= width * 2:
                road_surface[component] = 255
        dilation = max(9, int(round(min(height, width) * 0.022)) | 1)
        road_surface = cv2.dilate(
            road_surface,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)),
        )
        # Repli defensif pour une route atypique ou nocturne : conserver la ROI
        # generale plutot que de supprimer toutes les detections.
        if self.roi_polygons is None and np.count_nonzero(road_surface) >= height * width * 0.06:
            roi = cv2.bitwise_and(roi, road_surface)

        lightness = hls[:, :, 1]
        roi_values = lightness[roi > 0]
        adaptive_white = int(np.percentile(roi_values, 82)) if roi_values.size else 180
        white_threshold = max(145, min(225, adaptive_white))
        white = cv2.inRange(hls, (0, white_threshold, 0), (180, 255, 125))
        yellow = cv2.inRange(hsv, (12, 65, 100), (42, 255, 255))
        color_mask = cv2.bitwise_or(white, yellow)
        color_mask = cv2.bitwise_and(color_mask, roi)
        color_mask[occlusion > 0] = 0

        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7)),
        )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        median = float(np.median(gray[roi > 0])) if np.any(roi) else 100.0
        low = int(max(35, 0.55 * median))
        high = int(min(220, max(low + 35, 1.35 * median)))
        gray_edges = cv2.Canny(gray, low, high)
        color_edges = cv2.Canny(color_mask, 40, 120)
        expanded_color = cv2.dilate(color_mask, np.ones((5, 5), np.uint8))
        edges = cv2.bitwise_or(
            color_edges,
            cv2.bitwise_and(gray_edges, expanded_color),
        )
        edges = cv2.bitwise_and(edges, roi)
        edges[occlusion > 0] = 0
        self._debug = _DebugData(
            roi=configured_roi,
            road_surface=road_surface,
            color_mask=color_mask,
            edges=edges,
            occlusion=occlusion,
        )
        return color_mask, edges, occlusion

    @staticmethod
    def _presence_runs(values: list[bool]) -> list[tuple[bool, int]]:
        if not values:
            return []
        runs: list[tuple[bool, int]] = []
        state = values[0]
        length = 1
        for value in values[1:]:
            if value == state:
                length += 1
            else:
                runs.append((state, length))
                state, length = value, 1
        runs.append((state, length))
        return runs

    def _classify_curve(
        self,
        coefficients: np.ndarray,
        y_min: float,
        y_max: float,
        color_mask: np.ndarray,
        occlusion: np.ndarray,
    ) -> tuple[str, float, float, float]:
        height, width = color_mask.shape
        radius = max(2, int(round(width * 0.004)))
        presence: list[bool] = []
        for y in range(max(0, int(y_min)), min(height, int(y_max) + 1), 2):
            x = int(round(float(np.polyval(coefficients, y))))
            if x < 0 or x >= width or occlusion[y, x] > 0:
                continue
            left, right = max(0, x - radius), min(width, x + radius + 1)
            presence.append(bool(np.any(color_mask[y, left:right] > 0)))
        if len(presence) < 12:
            return UNKNOWN, 0.0, 0.0, 0.0

        # Nettoyage 1D : supprimer les micro-trous et les points isoles sans
        # relier les vrais espaces entre tirets.
        signal = np.asarray(presence, dtype=np.uint8).reshape(1, -1) * 255
        signal = cv2.morphologyEx(signal, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        signal = cv2.morphologyEx(signal, cv2.MORPH_OPEN, np.ones((1, 2), np.uint8))
        cleaned = [bool(value) for value in (signal.reshape(-1) > 0)]
        runs = self._presence_runs(cleaned)
        ratio = float(np.mean(cleaned))
        on_lengths = [length for state, length in runs if state]
        internal_runs = runs[1:-1] if len(runs) > 2 else []
        gap_lengths = [length for state, length in internal_runs if not state]
        longest_on_ratio = max(on_lengths, default=0) / len(cleaned)
        longest_gap_ratio = max(gap_lengths, default=0) / len(cleaned)
        spatial_continuity = max(ratio, longest_on_ratio)

        solid_score = 0.55 * ratio + 0.45 * longest_on_ratio
        if (
            solid_score >= 0.72
            and ratio >= 0.66
            and longest_gap_ratio <= 0.18
        ):
            confidence = min(1.0, (solid_score - 0.62) / 0.28)
            return SOLID, ratio, confidence, spatial_continuity

        if len(on_lengths) >= 3 and len(gap_lengths) >= 2 and 0.14 <= ratio <= 0.70:
            mean_on = float(np.mean(on_lengths))
            mean_gap = float(np.mean(gap_lengths))
            cv_on = float(np.std(on_lengths) / mean_on) if mean_on else 1.0
            cv_gap = float(np.std(gap_lengths) / mean_gap) if mean_gap else 1.0
            periodicity = 1.0 - min(1.0, (cv_on + cv_gap) / 2.0)
            dash_score = (
                0.30 * min(1.0, len(on_lengths) / 5.0)
                + 0.25 * min(1.0, len(gap_lengths) / 4.0)
                + 0.25 * periodicity
                + 0.20 * (1.0 - min(1.0, abs(ratio - 0.46) / 0.46))
            )
            if dash_score >= 0.54:
                return DASHED, ratio, dash_score, spatial_continuity
        return UNKNOWN, ratio, max(solid_score, 0.35), spatial_continuity

    def _extract_candidates(
        self,
        color_mask: np.ndarray,
        edges: np.ndarray,
        occlusion: np.ndarray,
    ) -> list[_Candidate]:
        height, width = edges.shape
        minimum_length = max(16, int(round(height * 0.035)))
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=max(20, int(round(height * 0.042))),
            minLineLength=minimum_length,
            maxLineGap=max(6, int(round(height * 0.016))),
        )
        if lines is None:
            return []

        reference_y = height * 0.88
        segments: list[tuple[float, tuple[int, int, int, int], float]] = []
        rejected_segments: list[tuple[int, int, int, int]] = []
        accepted_segments: list[tuple[int, int, int, int]] = []
        # OpenCV 4 renvoie souvent (N, 1, 4), OpenCV 5 peut renvoyer (N, 4).
        for raw in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = (int(value) for value in raw)
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            segment = (x1, y1, x2, y2)
            if length < minimum_length or abs(dy) / max(length, 1.0) < 0.50:
                rejected_segments.append(segment)
                continue
            if abs(dy) < 2:
                rejected_segments.append(segment)
                continue
            x_reference = x1 + (reference_y - y1) * dx / dy
            if -0.25 * width <= x_reference <= 1.25 * width:
                segments.append((float(x_reference), segment, length))
                accepted_segments.append(segment)
            else:
                rejected_segments.append(segment)
        if self._debug is not None:
            self._debug.accepted_segments = accepted_segments
            self._debug.rejected_segments = rejected_segments
        if not segments:
            return []

        segments.sort(key=lambda item: item[0])
        cluster_distance = max(12.0, width * 0.030)
        clusters: list[list[tuple[float, tuple[int, int, int, int], float]]] = []
        for segment in segments:
            if not clusters:
                clusters.append([segment])
                continue
            center = float(np.median([item[0] for item in clusters[-1]]))
            if abs(segment[0] - center) <= cluster_distance:
                clusters[-1].append(segment)
            else:
                clusters.append([segment])

        candidates: list[_Candidate] = []
        for cluster in clusters:
            points: list[tuple[float, float]] = []
            support_length = 0.0
            for _reference, (x1, y1, x2, y2), length in cluster:
                points.extend(((float(x1), float(y1)), (float(x2), float(y2))))
                support_length += length
            ys = np.array([point[1] for point in points], dtype=np.float64)
            xs = np.array([point[0] for point in points], dtype=np.float64)
            y_span = float(np.ptp(ys))
            if support_length < height * 0.12 or y_span < height * 0.14:
                continue

            degree = 2 if len(points) >= 8 and y_span >= height * 0.32 else 1
            fitted = np.polyfit(ys, xs, degree)
            residuals = np.abs(xs - np.polyval(fitted, ys))
            limit = max(5.0, width * 0.018, float(np.median(residuals) * 2.5))
            inliers = residuals <= limit
            if int(np.sum(inliers)) >= degree + 2:
                fitted = np.polyfit(ys[inliers], xs[inliers], degree)
                ys = ys[inliers]
                xs = xs[inliers]
            residuals = np.abs(xs - np.polyval(fitted, ys))
            coefficients = (
                np.array([0.0, fitted[0], fitted[1]], dtype=np.float64)
                if degree == 1
                else np.asarray(fitted, dtype=np.float64)
            )
            y_min = max(height * self.roi_top, float(np.min(ys)) - height * 0.025)
            y_max = min(height - 1.0, float(np.max(ys)) + height * 0.04)
            if y_max - y_min < height * 0.14:
                continue
            anchor_x = float(np.polyval(coefficients, height * 0.88))
            top_x = float(np.polyval(coefficients, max(y_min, height * 0.36)))
            if not 0.015 * width <= anchor_x <= 0.985 * width:
                continue
            # En perspective, un marquage s'oriente en general vers la zone de
            # fuite centrale. La marge reste large pour les virages et cameras
            # decalees, mais elimine les diagonales de vegetation et de mobilier.
            center = width * 0.5
            if anchor_x < center - width * 0.12 and top_x < anchor_x - width * 0.035:
                continue
            if anchor_x > center + width * 0.12 and top_x > anchor_x + width * 0.035:
                continue
            marking_type, support_ratio, type_confidence, spatial_continuity = self._classify_curve(
                coefficients, y_min, y_max, color_mask, occlusion
            )
            residual_score = 1.0 - min(1.0, float(np.median(residuals)) / max(6.0, width * 0.02))
            confidence = min(
                1.0,
                0.25 * min(1.0, support_length / (height * 0.75))
                + 0.40 * min(1.0, (y_max - y_min) / (height * 0.62))
                + 0.20 * residual_score
                + 0.15 * min(1.0, spatial_continuity * 1.4),
            )
            if confidence >= self.minimum_confidence:
                candidates.append(
                    _Candidate(
                        marking_type=marking_type,
                        confidence=confidence,
                        coefficients=coefficients,
                        y_min=y_min,
                        y_max=y_max,
                        support_ratio=support_ratio,
                        type_confidence=type_confidence,
                        spatial_continuity=spatial_continuity,
                    )
                )
        return self._suppress_duplicate_candidates(candidates, height, width)

    @staticmethod
    def _suppress_duplicate_candidates(
        candidates: list[_Candidate], height: int, width: int
    ) -> list[_Candidate]:
        """Supprime les ajustements multiples des deux bords d'une meme peinture."""
        ordered = sorted(candidates, key=lambda item: item.confidence, reverse=True)
        kept: list[_Candidate] = []
        reference_ys = (height * 0.62, height * 0.78, height * 0.90)
        for candidate in ordered:
            duplicate = False
            for existing in kept:
                distances = [
                    abs(
                        float(np.polyval(candidate.coefficients, y))
                        - float(np.polyval(existing.coefficients, y))
                    )
                    for y in reference_ys
                ]
                if float(np.mean(distances)) <= width * 0.038 and max(distances) <= width * 0.060:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return kept

    @staticmethod
    def _track_type(track: _Track) -> str:
        total = track.type_scores[SOLID] + track.type_scores[DASHED]
        if track.type_observations < 2 or total < 0.9:
            return UNKNOWN
        best = SOLID if track.type_scores[SOLID] >= track.type_scores[DASHED] else DASHED
        if track.type_scores[best] / total < 0.72:
            return UNKNOWN
        return best

    def _update_tracks(
        self, candidates: list[_Candidate], height: int, width: int
    ) -> list[tuple[_Track, bool]]:
        for track in self._tracks:
            track.age += 1
            track.missed += 1
            track.type_scores[SOLID] *= 0.94
            track.type_scores[DASHED] *= 0.94

        reference_ys = (height * 0.58, height * 0.88)
        pairs: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for candidate_index, candidate in enumerate(candidates):
                overlap = min(track.y_max, candidate.y_max) - max(track.y_min, candidate.y_min)
                if overlap < height * 0.08:
                    continue
                distances = [
                    abs(
                        float(np.polyval(track.coefficients, y))
                        - float(np.polyval(candidate.coefficients, y))
                    )
                    for y in reference_ys
                ]
                track_slope = float(2 * track.coefficients[0] * reference_ys[1] + track.coefficients[1])
                candidate_slope = float(
                    2 * candidate.coefficients[0] * reference_ys[1] + candidate.coefficients[1]
                )
                slope_penalty = abs(track_slope - candidate_slope) * width * 0.18
                pairs.append(
                    (float(np.mean(distances)) + slope_penalty, track_index, candidate_index)
                )
        pairs.sort()
        used_tracks: set[int] = set()
        used_candidates: set[int] = set()
        observed_ids: set[int] = set()
        maximum_distance = width * 0.060
        alpha = self.temporal_alpha
        for distance, track_index, candidate_index in pairs:
            if distance > maximum_distance:
                break
            if track_index in used_tracks or candidate_index in used_candidates:
                continue
            track = self._tracks[track_index]
            candidate = candidates[candidate_index]
            track.coefficients = (
                (1.0 - alpha) * track.coefficients + alpha * candidate.coefficients
            )
            track.y_min = (1.0 - alpha) * track.y_min + alpha * candidate.y_min
            track.y_max = (1.0 - alpha) * track.y_max + alpha * candidate.y_max
            track.confidence = (1.0 - alpha) * track.confidence + alpha * candidate.confidence
            track.support_ratio = (
                (1.0 - alpha) * track.support_ratio + alpha * candidate.support_ratio
            )
            track.missed = 0
            track.hits += 1
            if candidate.marking_type in (SOLID, DASHED) and candidate.type_confidence >= 0.50:
                track.type_scores[candidate.marking_type] += (
                    candidate.confidence * candidate.type_confidence
                )
                track.type_observations += 1
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)
            observed_ids.add(track.marking_id)

        for candidate_index, candidate in enumerate(candidates):
            if candidate_index in used_candidates:
                continue
            track = _Track(
                marking_id=self._next_id,
                coefficients=candidate.coefficients.copy(),
                y_min=candidate.y_min,
                y_max=candidate.y_max,
                confidence=candidate.confidence,
                support_ratio=candidate.support_ratio,
            )
            if candidate.marking_type in (SOLID, DASHED) and candidate.type_confidence >= 0.50:
                track.type_scores[candidate.marking_type] = (
                    candidate.confidence * candidate.type_confidence
                )
                track.type_observations = 1
            self._tracks.append(track)
            observed_ids.add(track.marking_id)
            self._next_id += 1

        self._tracks = [
            track for track in self._tracks if track.missed <= self.max_missed_frames
        ]
        return [(track, track.marking_id in observed_ids) for track in self._tracks]

    @staticmethod
    def _sample_points(
        coefficients: np.ndarray,
        y_min: float,
        y_max: float,
        height: int,
        width: int,
    ) -> tuple[tuple[int, int], ...]:
        count = max(8, int((y_max - y_min) / 18))
        points: list[tuple[int, int]] = []
        for y in np.linspace(y_min, y_max, count):
            x = int(round(float(np.polyval(coefficients, y))))
            iy = int(round(y))
            if 0 <= x < width and 0 <= iy < height:
                points.append((x, iy))
        return tuple(points)

    def detect(
        self,
        frame: np.ndarray,
        vehicle_boxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list[RoadMarking]:
        """Detecte et stabilise les marquages visibles dans une frame BGR."""
        if frame is None or frame.size == 0:
            raise ValueError("La frame fournie est vide.")
        height, width = frame.shape[:2]
        color_mask, edges, occlusion = self._feature_masks(frame, vehicle_boxes)
        candidates = self._extract_candidates(color_mask, edges, occlusion)
        tracks = self._update_tracks(candidates, height, width)

        markings: list[RoadMarking] = []
        visible_tracks = [
            (track, observed)
            for track, observed in tracks
            if track.hits >= self.min_confirmed_frames
            and track.missed <= min(2, self.max_missed_frames)
            and track.confidence * (0.82 ** track.missed) >= self.minimum_confidence
        ]
        visible_tracks.sort(key=lambda item: item[0].confidence, reverse=True)
        deduplicated_tracks: list[tuple[_Track, bool]] = []
        for track, observed in visible_tracks:
            is_duplicate = False
            for existing, _existing_observed in deduplicated_tracks:
                distances = [
                    abs(
                        float(np.polyval(track.coefficients, y))
                        - float(np.polyval(existing.coefficients, y))
                    )
                    for y in (height * 0.65, height * 0.82, height * 0.92)
                ]
                if float(np.mean(distances)) <= width * 0.040:
                    is_duplicate = True
                    break
            if not is_duplicate:
                deduplicated_tracks.append((track, observed))

        for track, observed in deduplicated_tracks:
            points = self._sample_points(
                track.coefficients, track.y_min, track.y_max, height, width
            )
            if len(points) < 2:
                continue
            confidence = track.confidence * (0.82 ** track.missed)
            markings.append(
                RoadMarking(
                    marking_id=track.marking_id,
                    marking_type=self._track_type(track),
                    confidence=max(0.0, min(1.0, confidence)),
                    points=points,
                    polynomial=tuple(float(value) for value in track.coefficients),
                    support_ratio=track.support_ratio,
                    observed=observed,
                )
            )
        return sorted(markings, key=lambda marking: marking.points[-1][0])

    @staticmethod
    def _draw_dashed_polyline(
        image: np.ndarray,
        points: tuple[tuple[int, int], ...],
        color: tuple[int, int, int],
        thickness: int,
    ) -> None:
        for index in range(len(points) - 1):
            if index % 2 == 0:
                cv2.line(image, points[index], points[index + 1], color, thickness, cv2.LINE_AA)

    def annotate(self, frame: np.ndarray, markings: list[RoadMarking]) -> np.ndarray:
        """Superpose les courbes et une legende sans modifier la frame source."""
        annotated = frame.copy()
        for marking in markings:
            color = self.COLORS[marking.marking_type]
            thickness = 4 if marking.observed else 2
            if marking.marking_type == DASHED:
                self._draw_dashed_polyline(annotated, marking.points, color, thickness)
            else:
                path = np.asarray(marking.points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [path], False, color, thickness, cv2.LINE_AA)
            anchor = marking.points[len(marking.points) // 2]
            label = f"M{marking.marking_id} {marking.marking_type} {marking.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (max(2, anchor[0] - 45), max(18, anchor[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

        # La courbe peut mathematiquement traverser une zone occultee. Restaurer
        # les pixels des vehicules garantit qu'aucun segment n'est dessine dans
        # une bounding box, meme si l'ajustement se prolonge derriere celle-ci.
        if self._debug is not None:
            occluded = self._debug.occlusion > 0
            annotated[occluded] = frame[occluded]

        labels = (("Continue", SOLID), ("Discontinue", DASHED), ("Indeterminee", UNKNOWN))
        x0 = max(8, annotated.shape[1] - 205)
        cv2.rectangle(annotated, (x0, 10), (annotated.shape[1] - 10, 92), (20, 20, 20), cv2.FILLED)
        for index, (label, marking_type) in enumerate(labels):
            y = 31 + index * 25
            cv2.line(annotated, (x0 + 9, y - 5), (x0 + 35, y - 5), self.COLORS[marking_type], 4)
            cv2.putText(annotated, label, (x0 + 44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return annotated

    @staticmethod
    def _debug_panel(image: np.ndarray, title: str, size: tuple[int, int]) -> np.ndarray:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        panel = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 26), (15, 15, 15), cv2.FILLED)
        cv2.putText(panel, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return panel

    def debug_view(self, frame: np.ndarray, markings: list[RoadMarking]) -> np.ndarray:
        """Retourne une mosaique ROI/masques/Canny/Hough/resultat."""
        if self._debug is None:
            raise RuntimeError("detect() doit etre appele avant debug_view().")
        debug = self._debug
        height, width = frame.shape[:2]
        roi_view = frame.copy()
        outside = debug.roi == 0
        roi_view[outside] = (roi_view[outside] * 0.22).astype(np.uint8)
        contours, _hierarchy = cv2.findContours(
            debug.roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(roi_view, contours, -1, (255, 180, 0), 3)

        hough_view = frame.copy()
        hough_view[debug.occlusion > 0] = (
            0.35 * hough_view[debug.occlusion > 0]
            + 0.65 * np.array((0, 0, 220))
        ).astype(np.uint8)
        for x1, y1, x2, y2 in debug.rejected_segments:
            cv2.line(hough_view, (x1, y1), (x2, y2), (0, 0, 255), 1, cv2.LINE_AA)
        for x1, y1, x2, y2 in debug.accepted_segments:
            cv2.line(hough_view, (x1, y1), (x2, y2), (40, 230, 40), 2, cv2.LINE_AA)

        result = self.annotate(frame, markings)
        panel_size = (width // 3, height // 2)
        panels = (
            self._debug_panel(roi_view, "1 ROI configuree", panel_size),
            self._debug_panel(debug.road_surface, "2 Surface routiere", panel_size),
            self._debug_panel(debug.color_mask, "3 Masque peinture", panel_size),
            self._debug_panel(debug.edges, "4 Contours Canny", panel_size),
            self._debug_panel(hough_view, "5 Hough: vert accepte / rouge rejete", panel_size),
            self._debug_panel(result, "6 Lignes confirmees", panel_size),
        )
        top = np.hstack(panels[:3])
        bottom = np.hstack(panels[3:])
        mosaic = np.vstack((top, bottom))
        return cv2.resize(mosaic, (width, height), interpolation=cv2.INTER_AREA)

