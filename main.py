"""Detection, tracking et analyse video de Smart Vehicle Vision."""

from __future__ import annotations

import argparse
import math
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from analysis.line_crossing import (
    LineCrossingEvent,
    LineCrossingEventRecorder,
    PolylineCrossingDetector,
    draw_line_crossing_overlay,
)
from analysis.line_selector import load_line_config, save_line_config, select_polyline
from analysis.road_roi import (
    load_road_roi_config,
    save_road_roi_config,
    select_road_roi,
)
from detection.vehicle_detector import VehicleDetection, VehicleDetector
from detection.vehicle_tracker import TrackingHistoryRecorder, VehicleTracker
from detection.road_marking_detector import RoadMarkingDetector, RoadMarkingRecorder

if TYPE_CHECKING:
    from detection.plate_tracking import PlateTracker


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = Path("data/Videos/FrontVehcilesTraffic720p.mp4")
DEFAULT_OUTPUT = Path("outputs/road_marking_video.mp4")
DEFAULT_HISTORY = Path("outputs/tracking_history.csv")
DEFAULT_EVENTS = Path("outputs/line_crossing_events.csv")
DEFAULT_MARKINGS = Path("outputs/road_markings.csv")
DEFAULT_ROAD_DEBUG = Path("outputs/road_marking_debug.mp4")
DEFAULT_MODEL = Path("yolo26n.pt")
FALLBACK_FPS = 30.0


def project_path(path: Path) -> Path:
    """Retourne un chemin absolu, relatif au dossier du projet si necessaire."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def valid_fps(value: float) -> bool:
    """Indique si le FPS fourni par OpenCV peut etre utilise pour la sortie."""
    return math.isfinite(value) and value > 0


def resolve_line_points(
    frame: cv2.typing.MatLike,
    input_path: Path,
    coordinates: tuple[int, int, int, int] | None,
    config_path: Path,
    force_selection: bool,
    display: bool,
) -> list[tuple[int, int]]:
    """Charge, selectionne ou construit explicitement la polyligne routiere."""
    if coordinates is not None:
        x1, y1, x2, y2 = coordinates
        if (x1, y1) == (x2, y2):
            raise ValueError("Les deux points de --line doivent etre differents.")
        return [(x1, y1), (x2, y2)]

    frame_size = (frame.shape[1], frame.shape[0])
    if config_path.is_file() and not force_selection:
        return load_line_config(config_path, frame_size)
    if not display:
        raise RuntimeError(
            "Aucune ligne configuree. Lancez une fois sans --no-display pour la "
            "selectionner, ou utilisez --line X1 Y1 X2 Y2."
        )

    points = select_polyline(frame)
    save_line_config(
        config_path=config_path,
        points=points,
        frame_size=frame_size,
        video_name=input_path.name,
    )
    return points


def create_video_writer(output_path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Cree et verifie le fichier MP4 qui recevra les frames annotees."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size,
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Impossible de creer la video de sortie : {output_path}")
    return writer


def process_video(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    confidence: float = 0.25,
    display: bool = True,
    mode: str = "track",
    history_path: Path = DEFAULT_HISTORY,
    tracker_config: str = "botsort.yaml",
    trail_length: int = 60,
    line_crossing: bool = True,
    line_coordinates: tuple[int, int, int, int] | None = None,
    line_config_path: Path | None = None,
    select_line: bool = False,
    events_path: Path = DEFAULT_EVENTS,
    line_tolerance: float = 8.0,
    crossing_debounce: float = 1.0,
    tracking_max_gap: float = 1.5,
    event_display_seconds: float = 1.0,
    road_markings: bool = True,
    markings_path: Path = DEFAULT_MARKINGS,
    road_roi_top: float = 0.30,
    road_temporal_alpha: float = 0.32,
    road_max_missed: int = 5,
    road_roi_config_path: Path | None = None,
    select_road_roi_flag: bool = False,
    road_camera: str = "fixed",
    road_debug: bool = False,
    road_debug_output: Path = DEFAULT_ROAD_DEBUG,
    max_frames: int | None = None,
    detection_enabled: bool = True,
    draw_trajectories: bool = True,
    record_detections: bool = False,
    line_points_override: list[tuple[int, int]] | None = None,
    road_roi_override: list[list[tuple[int, int]]] | None = None,
    on_frame: Callable[[int, int | None, float, list[VehicleDetection]], None] | None = None,
    plate_tracker: PlateTracker | None = None,
) -> int:
    """Detecte ou suit les vehicules et retourne le nombre de frames traitees."""
    if mode not in {"track", "detect"}:
        raise ValueError("Le mode doit etre 'track' ou 'detect'.")

    input_path = project_path(input_path).resolve()
    output_path = project_path(output_path).resolve()
    model_path = project_path(model_path).resolve()
    history_path = project_path(history_path).resolve()
    events_path = project_path(events_path).resolve()
    markings_path = project_path(markings_path).resolve()
    road_debug_output = project_path(road_debug_output).resolve()
    if line_config_path is None:
        line_config_path = (
            PROJECT_ROOT / "configs" / "lines" / f"{input_path.stem}.json"
        ).resolve()
    else:
        line_config_path = project_path(line_config_path).resolve()
    if road_roi_config_path is None:
        road_roi_config_path = (
            PROJECT_ROOT / "configs" / "road_roi" / f"{input_path.stem}.json"
        ).resolve()
    else:
        road_roi_config_path = project_path(road_roi_config_path).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Video introuvable : {input_path}")
    if detection_enabled and not model_path.is_file():
        raise FileNotFoundError(f"Modele YOLO introuvable : {model_path}")
    if input_path == output_path:
        raise ValueError("La video de sortie ne doit pas remplacer la video d'entree.")
    if (mode == "track" or record_detections) and history_path in (input_path, output_path):
        raise ValueError("L'historique CSV doit avoir un chemin distinct des videos.")
    if road_markings and markings_path in (input_path, output_path, history_path, events_path):
        raise ValueError("Le CSV des marquages doit avoir un chemin de sortie distinct.")
    if road_debug and road_debug_output in (
        input_path, output_path, history_path, events_path, markings_path
    ):
        raise ValueError("La video debug doit avoir un chemin de sortie distinct.")
    if road_camera not in {"fixed", "moving"}:
        raise ValueError("road_camera doit etre 'fixed' ou 'moving'.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames doit etre strictement positif.")

    tracking_enabled = mode == "track" and detection_enabled
    if plate_tracker is not None and not tracking_enabled:
        raise ValueError("La reconnaissance des plaques nécessite le suivi des véhicules.")
    crossing_enabled = tracking_enabled and line_crossing
    if crossing_enabled and events_path in (input_path, output_path, history_path):
        raise ValueError("Le CSV des evenements doit avoir un chemin distinct des autres sorties.")
    if event_display_seconds <= 0:
        raise ValueError("La duree d'affichage des evenements doit etre positive.")
    processor: VehicleDetector | None = None
    if tracking_enabled:
        processor = VehicleTracker(
            model_path=model_path,
            confidence=confidence,
            tracker_config=tracker_config,
            trail_length=trail_length,
        )
    elif detection_enabled:
        processor = VehicleDetector(model_path=model_path, confidence=confidence)

    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    history_recorder: TrackingHistoryRecorder | None = None
    crossing_detector: PolylineCrossingDetector | None = None
    event_recorder: LineCrossingEventRecorder | None = None
    marking_detector: RoadMarkingDetector | None = None
    marking_recorder: RoadMarkingRecorder | None = None
    debug_writer: cv2.VideoWriter | None = None
    recent_events: deque[LineCrossingEvent] = deque(maxlen=10)
    highlight_until: dict[int, float] = {}
    processed_frames = 0

    try:
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la video d'entree : {input_path}")

        fps_from_video = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total_frames = int(frame_count) if math.isfinite(frame_count) and frame_count >= 1 else None
        if max_frames is not None:
            total_frames = min(total_frames, max_frames) if total_frames is not None else max_frames
        fps = fps_from_video if valid_fps(fps_from_video) else FALLBACK_FPS
        if fps == FALLBACK_FPS and not valid_fps(fps_from_video):
            print(f"FPS source invalide ({fps_from_video}). Utilisation de {FALLBACK_FPS:.0f} FPS.")

        # La premiere frame donne des dimensions fiables, meme si les metadonnees sont absentes.
        success, frame = capture.read()
        if not success or frame is None:
            raise RuntimeError("Impossible de lire la premiere frame de la video.")

        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError("Dimensions de video invalides.")

        if crossing_enabled:
            assert line_config_path is not None
            line_points = line_points_override or resolve_line_points(
                frame=frame,
                input_path=input_path,
                coordinates=line_coordinates,
                config_path=line_config_path,
                force_selection=select_line,
                display=display,
            )
            crossing_detector = PolylineCrossingDetector(
                line_points=line_points,
                tolerance_pixels=line_tolerance,
                debounce_seconds=crossing_debounce,
                max_gap_seconds=tracking_max_gap,
            )

        road_roi_polygons: list[list[tuple[int, int]]] | None = None
        if road_markings:
            assert road_roi_config_path is not None
            if road_roi_override:
                road_roi_polygons = road_roi_override
            elif select_road_roi_flag:
                if not display:
                    raise RuntimeError("--select-road-roi necessite une interface graphique.")
                road_roi_polygons = select_road_roi(frame)
                save_road_roi_config(
                    road_roi_config_path,
                    road_roi_polygons,
                    (width, height),
                    input_path.name,
                )
            elif road_roi_config_path.is_file():
                road_roi_polygons = load_road_roi_config(
                    road_roi_config_path, (width, height)
                )

        writer = create_video_writer(output_path, fps, (width, height))
        if road_debug:
            debug_writer = create_video_writer(road_debug_output, fps, (width, height))
        if tracking_enabled or (record_detections and detection_enabled):
            history_recorder = TrackingHistoryRecorder(history_path)
        if crossing_enabled:
            event_recorder = LineCrossingEventRecorder(events_path)
        if road_markings:
            marking_detector = RoadMarkingDetector(
                roi_top=road_roi_top,
                temporal_alpha=road_temporal_alpha,
                max_missed_frames=road_max_missed,
                roi_polygons=road_roi_polygons,
                fixed_camera=road_camera == "fixed",
            )
            marking_recorder = RoadMarkingRecorder(markings_path)
        print(f"Entree : {input_path}")
        print(f"Sortie : {output_path}")
        print(f"Format : {width}x{height} a {fps:.2f} FPS")
        if tracking_enabled:
            print(f"Tracking : BoT-SORT ({tracker_config})")
            print(f"Historique : {history_path}")
        if crossing_enabled:
            assert crossing_detector is not None
            print(f"Polyligne routiere : {list(crossing_detector.line_points)}")
            if line_coordinates is None:
                print(f"Configuration : {line_config_path}")
            print(f"Evenements : {events_path}")
            print(
                "Note : le franchissement est experimental pour une camera embarquee "
                "sans compensation de mouvement."
            )
        if road_markings:
            print("Marquages routiers : OpenCV (couleur + Canny + Hough + courbes)")
            print(f"Resultats des marquages : {markings_path}")
            if road_roi_polygons:
                print(f"ROI de chaussee : {road_roi_config_path}")
            else:
                print("ROI de chaussee : automatique (aucune configuration video trouvee)")
            print(f"Camera : {road_camera}")
            if road_debug:
                print(f"Video debug : {road_debug_output}")
        if display:
            print("Appuyez sur Q dans la fenetre video pour arreter le traitement.")

        while success and frame is not None:
            if max_frames is not None and processed_frames >= max_frames:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError("Les dimensions des frames changent pendant la video.")

            road_debug_frame: cv2.typing.MatLike | None = None
            if tracking_enabled:
                assert isinstance(processor, VehicleTracker)
                timestamp_seconds = processed_frames / fps
                detections = processor.track(
                    frame=frame,
                    frame_index=processed_frames,
                    timestamp_seconds=timestamp_seconds,
                )
                assert history_recorder is not None
                history_recorder.record(
                    detections=detections,
                    frame_index=processed_frames,
                    timestamp_seconds=timestamp_seconds,
                )

                if crossing_enabled:
                    assert crossing_detector is not None
                    assert event_recorder is not None
                    for detection in detections:
                        event = crossing_detector.update(
                            track_id=detection.track_id,
                            position=detection.bottom_center,
                            frame_index=processed_frames,
                            timestamp_seconds=timestamp_seconds,
                        )
                        if event is None:
                            continue
                        event_recorder.record(event)
                        recent_events.append(event)
                        highlight_until[event.track_id] = (
                            timestamp_seconds + event_display_seconds
                        )

                    while (
                        recent_events
                        and timestamp_seconds - recent_events[0].timestamp_seconds
                        > event_display_seconds
                    ):
                        recent_events.popleft()
                    highlight_until = {
                        track_id: expiration
                        for track_id, expiration in highlight_until.items()
                        if expiration >= timestamp_seconds
                    }

                base_frame = frame
                if marking_detector is not None:
                    markings = marking_detector.detect(
                        frame,
                        [detection.bounding_box for detection in detections],
                    )
                    assert marking_recorder is not None
                    marking_recorder.record(markings, processed_frames, timestamp_seconds)
                    if road_debug:
                        road_debug_frame = marking_detector.debug_view(frame, markings)
                    base_frame = marking_detector.annotate(frame, markings)

                annotated_frame = processor.annotate_tracking(
                    base_frame,
                    detections,
                    highlighted_track_ids=set(highlight_until),
                    draw_trajectories=draw_trajectories,
                )
                if crossing_enabled:
                    assert crossing_detector is not None
                    draw_line_crossing_overlay(
                        annotated_frame,
                        crossing_detector,
                        list(recent_events),
                    )
            else:
                detections = processor.detect(frame) if processor is not None else []
                timestamp_seconds = processed_frames / fps
                if history_recorder is not None:
                    history_recorder.record(detections, processed_frames, timestamp_seconds)
                base_frame = frame
                if marking_detector is not None:
                    markings = marking_detector.detect(
                        frame,
                        [detection.bounding_box for detection in detections],
                    )
                    assert marking_recorder is not None
                    marking_recorder.record(markings, processed_frames, timestamp_seconds)
                    if road_debug:
                        road_debug_frame = marking_detector.debug_view(frame, markings)
                    base_frame = marking_detector.annotate(frame, markings)
                annotated_frame = processor.annotate(base_frame, detections) if processor is not None else base_frame
            if plate_tracker is not None:
                plate_tracker.annotate(frame, annotated_frame, detections, processed_frames / fps)
            writer.write(annotated_frame)
            if debug_writer is not None:
                assert road_debug_frame is not None
                debug_writer.write(road_debug_frame)
            processed_frames += 1
            if on_frame is not None:
                on_frame(processed_frames, total_frames, fps, detections)

            if display:
                window_title = (
                    "Smart Vehicle Vision - V4 Road Markings"
                    if road_markings
                    else (
                        "Smart Vehicle Vision - Tracking"
                        if tracking_enabled
                        else "Smart Vehicle Vision - Detection"
                    )
                )
                cv2.imshow(window_title, annotated_frame)
                if road_debug_frame is not None:
                    cv2.imshow("Smart Vehicle Vision - Road Debug", road_debug_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    print("Arret demande par l'utilisateur.")
                    break

            success, frame = capture.read()

        if processed_frames == 0:
            raise RuntimeError("Aucune frame n'a ete traitee.")

        print(f"Traitement termine : {processed_frames} frame(s) enregistree(s).")
        if crossing_detector is not None:
            print(f"Franchissements detectes : {crossing_detector.event_count}")
        return processed_frames
    finally:
        # Ce bloc s'execute aussi lorsqu'une erreur se produit.
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if history_recorder is not None:
            history_recorder.close()
        if event_recorder is not None:
            event_recorder.close()
        if marking_recorder is not None:
            marking_recorder.close()
        if debug_writer is not None:
            debug_writer.release()
        if display:
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Lit les options de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=(
            "Detecter et suivre les vehicules, puis detecter automatiquement les "
            "marquages routiers avec YOLO26n, BoT-SORT et OpenCV."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_VIDEO, help="Video MP4 a traiter.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Video MP4 annotee.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Poids du modele YOLO.")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Seuil de confiance entre 0 et 1 (defaut : 0.25).",
    )
    parser.add_argument(
        "--mode",
        choices=("track", "detect"),
        default="track",
        help="Mode de traitement (defaut : track).",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=DEFAULT_HISTORY,
        help="Historique CSV des positions suivies.",
    )
    parser.add_argument(
        "--tracker",
        default="botsort.yaml",
        help="Configuration Ultralytics du tracker (defaut : botsort.yaml).",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=60,
        help="Nombre de positions recentes dessinees par trajectoire.",
    )
    parser.add_argument(
        "--line",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Segment explicite en pixels, sans utiliser la selection sauvegardee.",
    )
    parser.add_argument(
        "--line-config",
        type=Path,
        help="JSON de polyligne. Par defaut : configs/lines/<nom_video>.json.",
    )
    parser.add_argument(
        "--select-line",
        action="store_true",
        help="Forcer une nouvelle selection interactive sur la premiere frame.",
    )
    parser.add_argument(
        "--line-tolerance",
        type=float,
        default=8.0,
        help="Demi-largeur en pixels de la zone neutre autour de la ligne.",
    )
    parser.add_argument(
        "--crossing-debounce",
        type=float,
        default=1.0,
        help="Delai anti-rebond en secondes pour un meme ID.",
    )
    parser.add_argument(
        "--tracking-max-gap",
        type=float,
        default=1.5,
        help="Perte maximale en secondes avant de reinitialiser le cote d'un ID.",
    )
    parser.add_argument(
        "--event-display-seconds",
        type=float,
        default=1.0,
        help="Duree de l'alerte et de la bounding box rouge.",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=DEFAULT_EVENTS,
        help="CSV des franchissements confirmes.",
    )
    crossing_group = parser.add_mutually_exclusive_group()
    crossing_group.add_argument(
        "--line-crossing",
        action="store_true",
        help="Activer l'ancienne analyse par rapport a une polyligne manuelle.",
    )
    crossing_group.add_argument(
        "--no-line-crossing",
        action="store_false",
        dest="line_crossing",
        help="Conserver seulement le tracking et les marquages automatiques (defaut).",
    )
    parser.set_defaults(line_crossing=False)
    parser.add_argument(
        "--no-road-markings",
        action="store_true",
        help="Desactiver la detection automatique des marquages routiers.",
    )
    parser.add_argument(
        "--markings",
        type=Path,
        default=DEFAULT_MARKINGS,
        help="CSV des marquages detectes frame par frame.",
    )
    parser.add_argument(
        "--road-roi-top",
        type=float,
        default=0.30,
        help="Limite haute normalisee de la ROI routiere (defaut : 0.30).",
    )
    parser.add_argument(
        "--road-temporal-alpha",
        type=float,
        default=0.32,
        help="Reactivite du lissage temporel entre 0 et 1 (defaut camera fixe : 0.32).",
    )
    parser.add_argument(
        "--road-max-missed",
        type=int,
        default=5,
        help="Frames sans observation conservees pour stabiliser une ligne.",
    )
    parser.add_argument(
        "--road-roi-config",
        type=Path,
        help="JSON de ROI. Par defaut : configs/road_roi/<nom_video>.json.",
    )
    parser.add_argument(
        "--select-road-roi",
        action="store_true",
        help="Selectionner interactivement la chaussee sur la premiere frame.",
    )
    parser.add_argument(
        "--road-camera",
        choices=("fixed", "moving"),
        default="fixed",
        help="Profil temporel de la camera (defaut : fixed).",
    )
    parser.add_argument(
        "--road-debug",
        action="store_true",
        help="Afficher et enregistrer ROI, masques, Canny et segments Hough.",
    )
    parser.add_argument(
        "--road-debug-output",
        type=Path,
        default=DEFAULT_ROAD_DEBUG,
        help="Video mosaique du mode debug.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Limiter le traitement a N frames (utile pour les essais).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Traiter la video sans ouvrir de fenetre OpenCV.",
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence doit etre compris entre 0 et 1.")
    if args.trail_length < 2:
        parser.error("--trail-length doit etre au moins egal a 2.")
    if args.line_tolerance < 0:
        parser.error("--line-tolerance doit etre positif ou nul.")
    if args.crossing_debounce < 0:
        parser.error("--crossing-debounce doit etre positif ou nul.")
    if args.tracking_max_gap <= 0:
        parser.error("--tracking-max-gap doit etre strictement positif.")
    if args.event_display_seconds <= 0:
        parser.error("--event-display-seconds doit etre strictement positif.")
    if not 0 <= args.road_roi_top < 0.9:
        parser.error("--road-roi-top doit etre compris entre 0 et 0.9.")
    if not 0 < args.road_temporal_alpha <= 1:
        parser.error("--road-temporal-alpha doit etre compris entre 0 et 1.")
    if args.road_max_missed < 0:
        parser.error("--road-max-missed doit etre positif ou nul.")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames doit etre strictement positif.")
    if args.select_line and args.no_display:
        parser.error("--select-line ne peut pas etre utilise avec --no-display.")
    if args.select_line and args.line is not None:
        parser.error("Utilisez --select-line ou --line, pas les deux.")
    if args.select_road_roi and args.no_display:
        parser.error("--select-road-roi ne peut pas etre utilise avec --no-display.")
    return args


def main() -> None:
    """Orchestre le traitement a partir des arguments utilisateur."""
    args = parse_args()
    process_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        confidence=args.confidence,
        display=not args.no_display,
        mode=args.mode,
        history_path=args.history,
        tracker_config=args.tracker,
        trail_length=args.trail_length,
        line_crossing=args.line_crossing,
        line_coordinates=tuple(args.line) if args.line is not None else None,
        line_config_path=args.line_config,
        select_line=args.select_line,
        events_path=args.events,
        line_tolerance=args.line_tolerance,
        crossing_debounce=args.crossing_debounce,
        tracking_max_gap=args.tracking_max_gap,
        event_display_seconds=args.event_display_seconds,
        road_markings=not args.no_road_markings,
        markings_path=args.markings,
        road_roi_top=args.road_roi_top,
        road_temporal_alpha=args.road_temporal_alpha,
        road_max_missed=args.road_max_missed,
        road_roi_config_path=args.road_roi_config,
        select_road_roi_flag=args.select_road_roi,
        road_camera=args.road_camera,
        road_debug=args.road_debug,
        road_debug_output=args.road_debug_output,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
