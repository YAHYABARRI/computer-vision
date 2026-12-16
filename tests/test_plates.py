import unittest
from unittest.mock import Mock

import numpy as np

from detection.plate_models import PaddlePlateOCR, PlateBox, PlateDetector, PlateReading, decode_ctc, parse_moroccan_plate
from detection.plate_tracking import Observation, PlateTrack, PlateTracker, visible_plate
from detection.vehicle_detector import VehicleDetection


class MoroccanPlateTests(unittest.TestCase):
    def test_normalizes_arabic_digits_and_separators(self):
        self.assertEqual(parse_moroccan_plate("MA ١٢٣٤٥ ـ│ ﺑ ‖ ٠٧"), "12345 | ب | 07")
        self.assertEqual(parse_moroccan_plate("87أ1"), "87 | أ | 1")

    def test_missing_ambiguous_or_extra_characters_are_rejected(self):
        for text in ("123|87", "123|أ", "123|? |8", "12I|ب|8", "8|ب|888", "12|ب|00", "12|ب|8 noise"):
            with self.subTest(text=text):
                self.assertIsNone(parse_moroccan_plate(text))

    def test_ctc_keeps_adjacent_digits_separated_by_a_blank(self):
        symbols = ["", "1", "ب"]
        scores = np.eye(len(symbols))[[1, 1, 0, 1, 2]]
        self.assertEqual(decode_ctc(scores, symbols), ("11ب", 1.0))

    def test_two_agreeing_frames_are_required_and_scores_remain_separate(self):
        state = PlateTrack()
        plate = "123 | ب | 5"
        state.observe(Observation(0, 0.98, PlateReading(plate, 0.76)))
        self.assertEqual(state.status, "uncertain")
        self.assertIsNone(state.plate)
        state.observe(Observation(0.4, 0.90, PlateReading(plate, 0.86)))
        self.assertEqual(state.status, "confirmed")
        self.assertEqual(state.plate, plate)
        self.assertEqual(state.detection_confidence, 0.90)
        self.assertAlmostEqual(state.recognition_confidence, 0.81)
        self.assertEqual(visible_plate(state.plate, show_full=False), "••• | ب | 5")
        self.assertEqual(visible_plate(state.plate, show_full=True), plate)

    def test_blur_and_conflicting_reads_do_not_emit_a_plate(self):
        state = PlateTrack()
        state.observe(Observation(0, 0.98, PlateReading(None, None)))
        self.assertEqual(state.status, "unreadable")
        state.observe(Observation(0.4, 0.95, PlateReading("123 | ب | 5", 0.90)))
        state.observe(Observation(0.8, 0.94, PlateReading("128 | ب | 5", 0.91)))
        self.assertEqual(state.status, "uncertain")
        self.assertIsNone(state.plate)

    def test_video_output_associates_and_masks_a_confirmed_plate(self):
        detector = Mock(spec=PlateDetector)
        detector.detect.return_value = [PlateBox((22, 42, 71, 60), 0.96)]
        ocr = Mock(spec=PaddlePlateOCR)
        ocr.read_box.return_value = PlateReading("12345 | ب | 17", 0.92)
        tracker = PlateTracker(detector, ocr)
        frame = np.full((120, 180, 3), 255, dtype=np.uint8)
        track = VehicleDetection((10, 10, 150, 100), 2, "voiture", 0.95, track_id=42)
        for time in (0.0, 0.4):
            annotated = frame.copy()
            tracker.annotate(frame, annotated, [track], time)
        [result] = tracker.results()
        self.assertEqual(result["track_id"], 42)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["plate"], "••••• | ب | 17")
        self.assertEqual(result["timestamp"], 0.4)
        self.assertEqual(tuple(annotated[60, 50]), (28, 31, 35))
        self.assertEqual(tuple(frame[60, 50]), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
