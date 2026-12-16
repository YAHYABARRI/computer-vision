"""Tests synthetiques deterministes de la detection des marquages."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from detection.road_marking_detector import (
    DASHED,
    SOLID,
    RoadMarkingDetector,
    RoadMarkingRecorder,
)
from analysis.road_roi import load_road_roi_config, save_road_roi_config


def synthetic_road() -> np.ndarray:
    frame = np.full((360, 640, 3), 65, dtype=np.uint8)
    cv2.line(frame, (165, 359), (270, 105), (245, 245, 245), 8, cv2.LINE_AA)
    for y_bottom in range(350, 120, -55):
        y_top = max(105, y_bottom - 20)
        x_bottom = int(round(470 + (350 - y_bottom) * -0.28))
        x_top = int(round(470 + (350 - y_top) * -0.28))
        cv2.line(
            frame,
            (x_bottom, y_bottom),
            (x_top, y_top),
            (245, 245, 245),
            8,
            cv2.LINE_AA,
        )
    return frame


class RoadMarkingDetectorTests(unittest.TestCase):
    def test_blank_frame_has_no_marking(self) -> None:
        detector = RoadMarkingDetector(roi_top=0.2, max_missed_frames=0)
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])

    def test_detects_solid_and_dashed_markings(self) -> None:
        detector = RoadMarkingDetector(
            roi_top=0.2, max_missed_frames=0, min_confirmed_frames=1
        )
        detector.detect(synthetic_road())
        markings = detector.detect(synthetic_road())
        types = {marking.marking_type for marking in markings}
        self.assertIn(SOLID, types)
        self.assertIn(DASHED, types)
        self.assertTrue(all(len(marking.points) >= 2 for marking in markings))

    def test_temporal_ids_are_stable(self) -> None:
        detector = RoadMarkingDetector(roi_top=0.2)
        detector.detect(synthetic_road())
        detector.detect(synthetic_road())
        first = detector.detect(synthetic_road())
        second = detector.detect(synthetic_road())
        self.assertTrue(first)
        self.assertEqual(
            {marking.marking_id for marking in first},
            {marking.marking_id for marking in second},
        )

    def test_recorder_writes_coordinates(self) -> None:
        detector = RoadMarkingDetector(
            roi_top=0.2, max_missed_frames=0, min_confirmed_frames=1
        )
        detector.detect(synthetic_road())
        markings = detector.detect(synthetic_road())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "markings.csv"
            recorder = RoadMarkingRecorder(path)
            recorder.record(markings, frame_index=3, timestamp_seconds=0.1)
            recorder.close()
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        self.assertEqual(rows[0]["frame_index"], "3")
        self.assertIn("[", rows[0]["points"])

    def test_polygon_roi_excludes_outside_line(self) -> None:
        frame = np.full((360, 640, 3), 65, dtype=np.uint8)
        cv2.line(frame, (100, 359), (180, 90), (245, 245, 245), 8)
        cv2.line(frame, (460, 359), (420, 90), (245, 245, 245), 8)
        detector = RoadMarkingDetector(
            roi_polygons=[[(300, 359), (300, 60), (600, 60), (600, 359)]],
            min_confirmed_frames=1,
        )
        detector.detect(frame)
        markings = detector.detect(frame)
        self.assertEqual(len(markings), 1)
        self.assertGreater(markings[0].points[-1][0], 300)

    def test_vehicle_box_masks_line_segments(self) -> None:
        frame = np.full((360, 640, 3), 65, dtype=np.uint8)
        cv2.line(frame, (330, 350), (330, 90), (245, 245, 245), 8)
        detector = RoadMarkingDetector(min_confirmed_frames=1, max_missed_frames=0)
        boxes = [(285, 70, 375, 359)]
        self.assertEqual(detector.detect(frame, boxes), [])
        self.assertEqual(detector.detect(frame, boxes), [])

    def test_annotation_never_draws_inside_vehicle_mask(self) -> None:
        frame = synthetic_road()
        boxes = [(240, 150, 390, 280)]
        detector = RoadMarkingDetector(min_confirmed_frames=1)
        detector.detect(frame, boxes)
        markings = detector.detect(frame, boxes)
        annotated = detector.annotate(frame, markings)
        assert detector._debug is not None
        occluded = detector._debug.occlusion > 0
        self.assertTrue(np.array_equal(annotated[occluded], frame[occluded]))

    def test_thick_marking_is_not_duplicated(self) -> None:
        frame = np.full((360, 640, 3), 65, dtype=np.uint8)
        cv2.line(frame, (330, 359), (360, 80), (245, 245, 245), 14)
        detector = RoadMarkingDetector(min_confirmed_frames=1)
        detector.detect(frame)
        markings = detector.detect(frame)
        self.assertLessEqual(len(markings), 1)

    def test_roi_config_scales_with_resolution(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "roi.json"
            save_road_roi_config(
                path,
                [[(10, 10), (90, 10), (50, 40)]],
                (100, 50),
                "test.mp4",
            )
            polygons = load_road_roi_config(path, (200, 100))
        self.assertEqual(polygons, [[(20, 20), (180, 20), (100, 80)]])

    def test_debug_view_contains_six_panels_at_video_size(self) -> None:
        frame = synthetic_road()
        detector = RoadMarkingDetector(min_confirmed_frames=1)
        detector.detect(frame)
        markings = detector.detect(frame)
        debug = detector.debug_view(frame, markings)
        self.assertEqual(debug.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(debug)), 0)


if __name__ == "__main__":
    unittest.main()

