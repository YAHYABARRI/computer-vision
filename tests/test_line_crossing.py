"""Tests deterministes du module de franchissement de ligne."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.line_crossing import LineCrossingDetector, PolylineCrossingDetector
from analysis.line_selector import load_line_config, save_line_config


class LineCrossingDetectorTests(unittest.TestCase):
    def create_detector(self, **overrides: float) -> LineCrossingDetector:
        options = {
            "tolerance_pixels": 0.5,
            "debounce_seconds": 1.0,
            "max_gap_seconds": 2.0,
        }
        options.update(overrides)
        return LineCrossingDetector((0, 0), (10, 0), **options)

    def test_negative_to_positive_crossing(self) -> None:
        detector = self.create_detector()
        self.assertIsNone(detector.update(7, (5, -3), 0, 0.0))
        self.assertIsNone(detector.update(7, (5, 0), 1, 0.1))
        event = detector.update(7, (5, 3), 2, 0.2)

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.direction, detector.NEGATIVE_TO_POSITIVE)
        self.assertAlmostEqual(event.crossing_point[0], 5.0)
        self.assertAlmostEqual(event.crossing_point[1], 0.0)

    def test_positive_to_negative_crossing(self) -> None:
        detector = self.create_detector()
        self.assertIsNone(detector.update(8, (4, 3), 0, 0.0))
        event = detector.update(8, (4, -3), 1, 0.2)

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.direction, detector.POSITIVE_TO_NEGATIVE)

    def test_parallel_movement_does_not_cross(self) -> None:
        detector = self.create_detector()
        positions = ((1, 3), (4, 3), (8, 3))
        events = [
            detector.update(9, position, index, index * 0.1)
            for index, position in enumerate(positions)
        ]
        self.assertEqual(events, [None, None, None])
        self.assertEqual(detector.event_count, 0)

    def test_crossing_outside_segment_is_ignored(self) -> None:
        detector = self.create_detector()
        detector.update(10, (20, -3), 0, 0.0)
        event = detector.update(10, (20, 3), 1, 0.2)
        self.assertIsNone(event)

    def test_tolerance_and_debounce_prevent_double_count(self) -> None:
        detector = self.create_detector(tolerance_pixels=1.0)
        detector.update(11, (5, -3), 0, 0.0)
        self.assertIsNone(detector.update(11, (5, -1), 1, 0.1))
        first_event = detector.update(11, (5, 3), 2, 0.2)
        self.assertIsNotNone(first_event)
        self.assertIsNone(detector.update(11, (5, -3), 3, 0.3))
        self.assertEqual(detector.event_count, 1)

    def test_long_tracking_loss_resets_reference_side(self) -> None:
        detector = self.create_detector(max_gap_seconds=0.5)
        detector.update(12, (5, -3), 0, 0.0)
        event = detector.update(12, (5, 3), 20, 2.0)
        self.assertIsNone(event)

    def test_crossing_on_second_polyline_segment(self) -> None:
        detector = PolylineCrossingDetector(
            [(0, 0), (10, 0), (10, 10)],
            tolerance_pixels=0.5,
        )
        self.assertIsNone(detector.update(13, (7, 5), 0, 0.0))
        event = detector.update(13, (13, 5), 1, 0.1)

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.segment_index, 1)
        self.assertEqual(event.direction, LineCrossingDetector.POSITIVE_TO_NEGATIVE)
        self.assertAlmostEqual(event.crossing_point[0], 10.0)
        self.assertAlmostEqual(event.crossing_point[1], 5.0)

    def test_saved_polyline_scales_with_resolution(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "line.json"
            save_line_config(
                config_path=config_path,
                points=[(10, 5), (50, 25), (90, 45)],
                frame_size=(100, 50),
                video_name="test.mp4",
            )
            points = load_line_config(config_path, frame_size=(200, 100))

        self.assertEqual(points, [(20, 10), (100, 50), (180, 90)])


if __name__ == "__main__":
    unittest.main()
