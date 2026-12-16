"""Evaluate plate boxes and optional transcriptions, emitting aggregate metrics."""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter

import cv2

from detection.plate_models import MIN_OCR_CONFIDENCE, Box, load_plate_models, parse_moroccan_plate


def overlap(a: Box, b: Box) -> float:
    intersect = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersect
    return intersect / union if union > 0 else 0.0


def load_boxes(path: Path, width: int, height: int, voc: dict[str, Path]) -> list[Box] | None:
    if xml := voc.get(path.stem):
        return [
            tuple(int(float(box.findtext(tag, "0"))) for tag in ("xmin", "ymin", "xmax", "ymax"))
            for box in ET.parse(xml).findall(".//bndbox")
        ]
    labels = path.with_suffix(".txt")
    if not labels.is_file():
        return None
    boxes = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _, x, y, w, h = map(float, line.split())
        boxes.append((round((x - w / 2) * width), round((y - h / 2) * height),
                      round((x + w / 2) * width), round((y + h / 2) * height)))
    return boxes


def percentage(numerator: int, denominator: int) -> float | None:
    return round(100 * numerator / denominator, 2) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Images avec annotations Pascal VOC ou YOLO adjacentes.")
    parser.add_argument("--transcriptions", type=Path, help="CSV facultatif avec colonnes image et plate.")
    args = parser.parse_args()
    truths = {}
    if args.transcriptions:
        with args.transcriptions.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                normalized = parse_moroccan_plate(row["plate"])
                if normalized is None:
                    raise ValueError("Le CSV contient une transcription hors du format pris en charge.")
                truths[row["image"]] = normalized

    cv2.setNumThreads(2)
    detector, ocr = load_plate_models()
    voc = {path.stem: path for path in args.dataset.rglob("*.xml")}
    tested = targets = predictions = matched = ocr_tested = ocr_correct = ocr_returned = assisted_correct = 0
    total_time = 0.0
    for path in sorted(args.dataset.rglob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        if path.stem not in voc and not path.with_suffix(".txt").is_file():
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        height, width = image.shape[:2]
        expected = load_boxes(path, width, height, voc)
        if expected is None:
            continue
        start = perf_counter()
        found = detector.detect(image)
        total_time += perf_counter() - start
        tested += 1
        targets += len(expected)
        predictions += len(found)
        assigned = []
        remaining = list(expected)
        for plate in found:
            if not remaining:
                break
            nearest = max(remaining, key=lambda box: overlap(box, plate.coordinates))
            if overlap(nearest, plate.coordinates) >= 0.5:
                matched += 1
                assigned.append(plate.coordinates)
                remaining.remove(nearest)
        if path.name in truths and len(expected) == 1:
            ocr_tested += 1
            assisted = ocr.read_box(image, expected[0])
            assisted_correct += assisted.plate == truths[path.name] and (assisted.confidence or 0) >= MIN_OCR_CONFIDENCE
            if assigned:
                result = ocr.read_box(image, assigned[0])
                if result.plate and (result.confidence or 0) >= MIN_OCR_CONFIDENCE:
                    ocr_returned += 1
                    ocr_correct += result.plate == truths[path.name]

    if not tested:
        parser.error("Aucune paire image et annotation lisible.")
    print(json.dumps({
        "images": tested, "ground_truth_plates": targets, "detections": predictions, "true_positives": matched,
        "precision_iou50_pct": percentage(matched, predictions), "recall_iou50_pct": percentage(matched, targets),
        "mean_detection_ms": round(total_time * 1000 / tested, 1),
        "transcribed_images": ocr_tested, "ocr_exact_from_annotated_crop_pct": percentage(assisted_correct, ocr_tested),
        "ocr_exact_end_to_end_pct": percentage(ocr_correct, ocr_tested),
        "ocr_returned": ocr_returned, "ocr_exact": ocr_correct,
    }, indent=2))


if __name__ == "__main__":
    main()
