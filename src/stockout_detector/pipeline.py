"""End-to-end detection, zone analysis, annotation, and alerting pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .alerts import AlertEvent, AlertManager
from .config import resolve_path
from .detector import DetectionFrame, IMAGE_EXTENSIONS, StockoutDetector
from .shelf_zones import ShelfZoneAnalyzer, ZoneStatus


@dataclass
class FrameResult:
    """Combined detection, shelf-zone status, and alert output for one frame."""

    detection_frame: DetectionFrame
    zones: list[ZoneStatus]
    events: list[AlertEvent] = field(default_factory=list)
    annotated_bgr: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 3), dtype=np.uint8))

    @property
    def annotated_rgb(self) -> np.ndarray:
        """Return annotated image in RGB for display in PIL/Matplotlib/Streamlit."""
        return cv2.cvtColor(self.annotated_bgr, cv2.COLOR_BGR2RGB)


class StockoutPipeline:
    """Orchestrates StockoutDetector -> ShelfZoneAnalyzer -> AlertManager."""

    def __init__(
        self,
        detector: StockoutDetector | None = None,
        zone_analyzer: ShelfZoneAnalyzer | None = None,
        alert_manager: AlertManager | None = None,
    ) -> None:
        self.detector = detector or StockoutDetector()
        self.zone_analyzer = zone_analyzer or ShelfZoneAnalyzer.from_yaml()
        self.alert_manager = alert_manager or AlertManager()

    def process_frame(
        self,
        det_frame: DetectionFrame,
        *,
        show_zones: bool = True,
        emit_alerts: bool = True,
    ) -> FrameResult:
        """Filter detections by shelf zones, render overlay, and update alert state."""
        filtered_dets, zone_statuses = self.zone_analyzer.analyze(
            det_frame.detections, det_frame.image_bgr.shape
        )
        scoped_frame = DetectionFrame(
            frame_index=det_frame.frame_index,
            source=det_frame.source,
            image_bgr=det_frame.image_bgr,
            detections=filtered_dets,
            inference_ms=det_frame.inference_ms,
        )
        annotated = scoped_frame.annotate(zone_statuses, show_zones=show_zones)

        events: list[AlertEvent] = []
        if emit_alerts:
            events = self.alert_manager.update(
                zone_statuses,
                source=det_frame.source,
                frame_index=det_frame.frame_index,
                annotated_bgr=annotated,
            )

        return FrameResult(
            detection_frame=scoped_frame,
            zones=zone_statuses,
            events=events,
            annotated_bgr=annotated,
        )

    def run(
        self,
        source: str | int,
        *,
        conf: float | None = None,
        iou: float | None = None,
        frame_stride: int = 1,
        max_frames: int | None = None,
        output_path: str | Path | None = None,
        show_zones: bool = True,
        show_window: bool = False,
        emit_alerts: bool = True,
    ) -> list[FrameResult]:
        """Run the full pipeline over an image, folder, video, webcam, or RTSP stream."""
        results: list[FrameResult] = []
        writer: cv2.VideoWriter | None = None
        out_resolved = resolve_path(output_path) if output_path is not None else None
        is_image_batch = _is_image_or_folder(source)

        try:
            for det_frame in self.detector.iter_source(
                source,
                conf=conf,
                iou=iou,
                frame_stride=frame_stride,
                max_frames=max_frames,
            ):
                res = self.process_frame(
                    det_frame,
                    show_zones=show_zones,
                    emit_alerts=emit_alerts,
                )
                results.append(res)

                for ev in res.events:
                    print(
                        f"[{ev.event_type}] {ev.timestamp} | {ev.zone_name} ({ev.severity}) "
                        f"voids={ev.void_count} ({ev.void_pct:.1f}%)"
                    )

                if out_resolved is not None:
                    if is_image_batch:
                        _save_image_result(res, out_resolved)
                    else:
                        writer = _write_video_frame(writer, res.annotated_bgr, out_resolved)

                if show_window:
                    cv2.imshow("Retail Shelf Stockout Detector", res.annotated_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

        return results


def _is_image_or_folder(source: str | int) -> bool:
    if isinstance(source, int) or str(source).strip().isdigit():
        return False
    s = str(source).strip()
    if s.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        return False
    p = resolve_path(s)
    return p.is_dir() or p.suffix.lower() in IMAGE_EXTENSIONS


def _save_image_result(res: FrameResult, output_target: Path) -> None:
    src_name = Path(res.detection_frame.source).name
    if output_target.suffix.lower() in IMAGE_EXTENSIONS:
        dest = output_target
    else:
        dest = output_target / src_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), res.annotated_bgr)


def _write_video_frame(
    writer: cv2.VideoWriter | None, frame_bgr: np.ndarray, out_file: Path
) -> cv2.VideoWriter:
    if writer is None:
        dest = out_file if out_file.suffix.lower() == ".mp4" else (out_file / "annotated.mp4")
        dest.parent.mkdir(parents=True, exist_ok=True)
        h, w = frame_bgr.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dest), fourcc, 15.0, (w, h))
    writer.write(frame_bgr)
    return writer
