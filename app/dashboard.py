"""Streamlit UI for Retail Store Shelf Stockout Detector."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stockout_detector.alerts import AlertManager
from src.stockout_detector.detector import StockoutDetector
from src.stockout_detector.pipeline import StockoutPipeline
from src.stockout_detector.shelf_zones import DEFAULT_ZONES_CONFIG, ShelfZoneAnalyzer

st.set_page_config(
    page_title="Retail Shelf Stockout Detector",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def load_detector(weights_path: str, imgsz: int) -> StockoutDetector:
    return StockoutDetector(weights_path=weights_path, imgsz=imgsz)


def _decode_uploaded_image(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not decode uploaded image: {uploaded_file.name}")
    return img_bgr


def _zones_to_dataframe(zones) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Zone": z.name,
                "Zone ID": z.zone_id,
                "Void Count": z.void_count,
                "Void Area (%)": z.void_pct,
                "Severity": z.severity,
            }
            for z in zones
        ]
    )


def main() -> None:
    st.title("Retail Store Shelf Stockout Detector")
    st.caption("YOLO11 shelf void detection, shelf-zone coverage, and temporal alert monitoring.")

    with st.sidebar:
        st.header("Detector Settings")
        weights_path = st.text_input("Weights path", value="models/best.pt")
        imgsz = st.selectbox("Image size", options=[416, 640], index=1)
        conf = st.slider("Confidence threshold", min_value=0.05, max_value=0.90, value=0.25, step=0.05)
        iou = st.slider("NMS IoU threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

        st.header("Shelf Zones & Alerts")
        use_zones = st.checkbox("Enable shelf-row ROI zones", value=False)
        zones_config_path = st.text_input("Zones config", value=str(DEFAULT_ZONES_CONFIG))
        persistence_frames = st.number_input("Persistence frames (N)", min_value=1, max_value=60, value=5)
        cooldown_seconds = st.number_input(
            "Alert cooldown (seconds)", min_value=0, max_value=3600, value=300
        )

    try:
        detector = load_detector(weights_path, int(imgsz))
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    zone_analyzer = ShelfZoneAnalyzer.from_yaml(
        zones_config_path,
        force_enable=True if use_zones else False,
    )
    alert_manager = AlertManager(
        persistence_frames=int(persistence_frames),
        cooldown_seconds=float(cooldown_seconds),
    )
    pipeline = StockoutPipeline(detector, zone_analyzer, alert_manager)

    tab_img, tab_stream, tab_alerts = st.tabs(
        ["Image Inspection", "Video / Live Stream", "Alert History"]
    )

    with tab_img:
        uploaded = st.file_uploader(
            "Upload shelf image(s)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        sample_dir = PROJECT_ROOT / "data" / "merged" / "test" / "images"
        use_sample = st.button("Load sample test image") if sample_dir.exists() else False

        images_to_run: list[tuple[str, np.ndarray]] = []
        if uploaded:
            for item in uploaded:
                images_to_run.append((item.name, _decode_uploaded_image(item)))
        elif use_sample:
            sample_files = sorted(sample_dir.glob("*"))
            if sample_files:
                sample_img = cv2.imread(str(sample_files[0]))
                if sample_img is not None:
                    images_to_run.append((sample_files[0].name, sample_img))

        for name, img_bgr in images_to_run:
            det_frame = detector.predict_frame(img_bgr, conf=conf, iou=iou, source=name)
            res = pipeline.process_frame(det_frame, show_zones=use_zones, emit_alerts=False)

            col1, col2, col3 = st.columns(3)
            col1.metric("Detected Voids", len(res.detection_frame.detections))
            worst_pct = max((z.void_pct for z in res.zones), default=0.0)
            col2.metric("Max Zone Void %", f"{worst_pct:.1f}%")
            col3.metric("Inference (ms)", f"{res.detection_frame.inference_ms:.1f}")

            left, right = st.columns(2)
            left.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption=f"Original: {name}", use_container_width=True)
            right.image(res.annotated_rgb, caption=f"Detections: {name}", use_container_width=True)
            st.dataframe(_zones_to_dataframe(res.zones), use_container_width=True, hide_index=True)

    with tab_stream:
        source_mode = st.radio(
            "Stream source",
            options=["Upload Video File", "Webcam / RTSP URL"],
            horizontal=True,
        )
        frame_stride = st.slider("Process every Nth frame", min_value=1, max_value=30, value=3)
        max_frames = st.number_input("Max processed frames", min_value=1, max_value=1000, value=60)

        stream_source: str | None = None
        temp_video_path: Path | None = None

        if source_mode == "Upload Video File":
            vid_file = st.file_uploader("Upload shelf video", type=["mp4", "avi", "mov", "mkv"])
            if vid_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid_file.name).suffix) as tmp:
                    tmp.write(vid_file.read())
                    temp_video_path = Path(tmp.name)
                stream_source = str(temp_video_path)
        else:
            stream_source = st.text_input("Webcam index (e.g. 0) or RTSP URL", value="0")

        if st.button("Start Monitoring", type="primary") and stream_source is not None:
            frame_slot = st.empty()
            metrics_slot = st.empty()
            events_log: list[dict[str, object]] = []

            try:
                for det_frame in detector.iter_source(
                    stream_source,
                    conf=conf,
                    iou=iou,
                    frame_stride=int(frame_stride),
                    max_frames=int(max_frames),
                ):
                    res = pipeline.process_frame(det_frame, show_zones=use_zones, emit_alerts=True)
                    frame_slot.image(
                        res.annotated_rgb,
                        caption=f"Frame {det_frame.frame_index} | {len(res.detection_frame.detections)} voids",
                        use_container_width=True,
                    )
                    metrics_slot.dataframe(
                        _zones_to_dataframe(res.zones),
                        use_container_width=True,
                        hide_index=True,
                    )
                    for ev in res.events:
                        events_log.append(
                            {
                                "timestamp": ev.timestamp,
                                "type": ev.event_type,
                                "zone": ev.zone_name,
                                "severity": ev.severity,
                                "void_pct": ev.void_pct,
                            }
                        )
                if events_log:
                    st.success(f"Emitted {len(events_log)} alert/resolution event(s).")
                    st.dataframe(pd.DataFrame(events_log), use_container_width=True, hide_index=True)
                else:
                    st.info("Stream processing finished with no alert transitions.")
            except Exception as exc:
                st.error(f"Stream error: {exc}")
            finally:
                if temp_video_path is not None and temp_video_path.exists():
                    temp_video_path.unlink(missing_ok=True)

    with tab_alerts:
        if st.button("Refresh Alert Log"):
            st.rerun()

        records = alert_manager.recent_events(limit=100)
        if not records:
            st.info("No alert events recorded yet in logs/alerts.db.")
        else:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Alert History CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="stockout_alerts.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
