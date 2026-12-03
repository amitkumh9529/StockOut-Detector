"""YOLO11 inference engine for images, folders, videos, and live camera/RTSP streams."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import cv2
import numpy as np
from ultralytics import YOLO

from .config import PROJECT_ROOT, load_yaml, resolve_path

if TYPE_CHECKING:
    from .shelf_zones import ZoneStatus

DEFAULT_INFER_CONFIG = PROJECT_ROOT / "configs" / "infer.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class VoidDetection:
    """Single detected shelf void bounding box."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    area_px: float
    center_xy: tuple[float, float]


@dataclass
class DetectionFrame:
    """Inference result for a single image or video frame."""

    frame_index: int
    source: str
    image_bgr: np.ndarray
    detections: list[VoidDetection] = field(default_factory=list)
    inference_ms: float = 0.0

    def to_rgb(self) -> np.ndarray:
        """Return an RGB copy suitable for PIL, Matplotlib, or Streamlit display."""
        return cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)

    def annotate(
        self,
        zones: list[ZoneStatus] | None = None,
        *,
        show_zones: bool = True,
    ) -> np.ndarray:
        """Render concise bounding boxes and optional shelf zone overlays on a BGR copy."""
        canvas = self.image_bgr.copy()

        if zones and show_zones:
            overlay = canvas.copy()
            for zone in zones:
                color = _severity_color_bgr(zone.severity)
                pts = zone.polygon_px.reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [pts], color)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

                x0, y0 = int(zone.polygon_px[0][0]), max(20, int(zone.polygon_px[0][1]) + 22)
                badge = f"{zone.name}: {zone.void_count} voids ({zone.void_pct:.1f}%) [{zone.severity}]"
                _draw_label(canvas, badge, (x0 + 4, y0), color)
            canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0)

        for det in self.detections:
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
            box_color = (0, 69, 255)  # Orange-red in BGR
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            label = f"void {det.confidence:.2f}"
            _draw_label(canvas, label, (x1, max(18, y1 - 6)), box_color)

        return canvas


def _severity_color_bgr(severity: str) -> tuple[int, int, int]:
    if severity == "CRITICAL_STOCKOUT":
        return (0, 0, 220)
    if severity == "LOW_STOCK":
        return (0, 165, 255)
    return (40, 180, 60)


def _draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    y_top = max(0, y - th - baseline - 4)
    cv2.rectangle(image, (x, y_top), (x + tw + 6, y + 2), bg_color, -1)
    cv2.putText(
        image,
        text,
        (x + 3, max(th + 2, y - 2)),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _is_stream_source(source: str | int) -> bool:
    if isinstance(source, int):
        return True
    s = str(source).strip()
    return s.isdigit() or s.startswith(("rtsp://", "rtmp://", "http://", "https://"))


class StockoutDetector:
    """Wrapper around Ultralytics YOLO11 for retail shelf void detection."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        imgsz: int | None = None,
        conf: float | None = None,
        iou: float | None = None,
        max_det: int | None = None,
        device: str | int | None = None,
        config_path: str | Path = DEFAULT_INFER_CONFIG,
    ) -> None:
        cfg = load_yaml(config_path) if resolve_path(config_path).exists() else {}
        resolved_weights = resolve_path(weights_path or cfg.get("weights", "models/best.pt"))
        if not resolved_weights.exists():
            raise FileNotFoundError(f"Model weights not found: {resolved_weights}")

        self.weights_path = resolved_weights
        self.imgsz = int(imgsz if imgsz is not None else cfg.get("imgsz", 640))
        self.conf = float(conf if conf is not None else cfg.get("conf", 0.25))
        self.iou = float(iou if iou is not None else cfg.get("iou", 0.50))
        self.max_det = int(max_det if max_det is not None else cfg.get("max_det", 300))
        self.device = device if device is not None else cfg.get("device")
        self.model = YOLO(str(resolved_weights))

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
        frame_index: int = 0,
        source: str = "frame",
    ) -> DetectionFrame:
        """Run inference on a single BGR image array."""
        kwargs: dict[str, object] = {
            "imgsz": self.imgsz,
            "conf": self.conf if conf is None else conf,
            "iou": self.iou if iou is None else iou,
            "max_det": self.max_det,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        results = self.model.predict(source=frame_bgr, **kwargs)
        res = results[0]
        names = res.names or {0: "shelf_void"}
        detections: list[VoidDetection] = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            conf_arr = res.boxes.conf.cpu().numpy()
            cls_arr = res.boxes.cls.cpu().numpy().astype(int)

            for box, score, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                x1, y1, x2, y2 = (float(v) for v in box)
                width = max(0.0, x2 - x1)
                height = max(0.0, y2 - y1)
                detections.append(
                    VoidDetection(
                        bbox_xyxy=(x1, y1, x2, y2),
                        confidence=float(score),
                        class_id=int(cls_id),
                        class_name=str(names.get(int(cls_id), "shelf_void")),
                        area_px=width * height,
                        center_xy=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    )
                )

        infer_ms = float(res.speed.get("inference", 0.0)) if getattr(res, "speed", None) else 0.0
        return DetectionFrame(
            frame_index=frame_index,
            source=source,
            image_bgr=frame_bgr,
            detections=detections,
            inference_ms=infer_ms,
        )

    def iter_source(
        self,
        source: str | int,
        *,
        conf: float | None = None,
        iou: float | None = None,
        frame_stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[DetectionFrame]:
        """Yield DetectionFrame objects from an image, folder, video, webcam, or RTSP URL."""
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")

        if _is_stream_source(source):
            cap_src: int | str = int(source) if str(source).strip().isdigit() else str(source)
            yield from self._iter_capture(
                cap_src,
                source_label=str(source),
                conf=conf,
                iou=iou,
                frame_stride=frame_stride,
                max_frames=max_frames,
            )
            return

        path = resolve_path(source)
        if not path.exists():
            raise FileNotFoundError(f"Input source not found: {path}")

        if path.is_dir():
            image_files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_files:
                raise ValueError(f"No supported images found in directory: {path}")
            for idx, img_path in enumerate(image_files):
                if max_frames is not None and idx >= max_frames:
                    break
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                yield self.predict_frame(
                    frame, conf=conf, iou=iou, frame_index=idx, source=str(img_path)
                )
            return

        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Failed to read image: {path}")
            yield self.predict_frame(frame, conf=conf, iou=iou, frame_index=0, source=str(path))
            return

        if suffix in VIDEO_EXTENSIONS:
            yield from self._iter_capture(
                str(path),
                source_label=str(path),
                conf=conf,
                iou=iou,
                frame_stride=frame_stride,
                max_frames=max_frames,
            )
            return

        raise ValueError(f"Unsupported input source format: {path}")

    def _iter_capture(
        self,
        cap_source: str | int,
        *,
        source_label: str,
        conf: float | None,
        iou: float | None,
        frame_stride: int,
        max_frames: int | None,
    ) -> Iterator[DetectionFrame]:
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video/camera stream: {cap_source}")

        raw_idx = 0
        yielded = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if raw_idx % frame_stride == 0:
                    yield self.predict_frame(
                        frame,
                        conf=conf,
                        iou=iou,
                        frame_index=raw_idx,
                        source=source_label,
                    )
                    yielded += 1
                    if max_frames is not None and yielded >= max_frames:
                        break
                raw_idx += 1
        finally:
            cap.release()
