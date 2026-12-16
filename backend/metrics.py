from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


class Metrics:
    def __init__(self) -> None:
        self.fps = 0.0
        self.categories = Counter()
        self.tracks = {}
        self.track_categories = defaultdict(Counter)
        self.seconds = {}
        self.peak_visible = 0
        self.frames = 0

    def record(self, processed, fps, detections) -> None:
        self.fps = fps
        self.frames = processed
        timestamp = (processed - 1) / fps
        second = int(timestamp)
        count = len(detections)
        self.peak_visible = max(self.peak_visible, count)
        sample = self.seconds.setdefault(second, {"second": second, "total": 0, "frames": 0, "peak": 0})
        sample["total"] += count
        sample["frames"] += 1
        sample["peak"] = max(sample["peak"], count)
        for detection in detections:
            self.categories[detection.class_name] += 1
            track_id = detection.track_id
            if track_id is None:
                continue
            self.track_categories[track_id][detection.class_name] += 1
            track = self.tracks.setdefault(
                track_id, {"id": track_id, "first": round(timestamp, 3), "observations": 0, "score": 0.0},
            )
            track["last"] = round(timestamp, 3)
            track["observations"] += 1
            track["score"] += detection.confidence

    def finish(self, events_path: Path, options: dict) -> dict:
        for track_id, track in self.tracks.items():
            track["category"] = self.track_categories[track_id].most_common(1)[0][0]
            track["confidence"] = round(track.pop("score") / track["observations"], 4)

        events = []
        if events_path.is_file():
            with events_path.open(encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    track_id = int(row["track_id"])
                    events.append({
                        "track_id": track_id,
                        "timestamp": float(row["timestamp_seconds"]),
                        "direction": row["direction"],
                        "segment": int(row["segment_index"]) + 1,
                        "category": self.tracks[track_id]["category"],
                    })

        detections = self.categories.total()
        return {
            "duration": round(self.frames / self.fps, 3),
            "fps": round(self.fps, 3),
            "frames": self.frames,
            "detections": detections if options["yolo"] else None,
            "peak_visible": self.peak_visible if options["yolo"] else None,
            "mean_visible": round(detections / self.frames, 2) if options["yolo"] else None,
            "distinct_ids": len(self.tracks) if options["tracking"] else None,
            "crossings": len(events) if options["crossing"] else None,
            "categories": dict(self.categories),
            "directions": dict(Counter(event["direction"] for event in events)),
            "tracks": list(self.tracks.values()),
            "events": events,
            "visibility": [
                {"second": sample["second"], "peak": sample["peak"],
                 "mean": round(sample["total"] / sample["frames"], 2)}
                for sample in self.seconds.values()
            ] if options["yolo"] else [],
        }
