"""Unified CLI entrypoint for the Retail Store Shelf Stockout Detector."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.stockout_detector.alerts import AlertManager
from src.stockout_detector.config import DEFAULT_TRAIN_CONFIG, PROJECT_ROOT
from src.stockout_detector.data_utils import (
    audit_dataset,
    format_audit_report,
    package_for_colab,
)
from src.stockout_detector.detector import DEFAULT_INFER_CONFIG, StockoutDetector
from src.stockout_detector.evaluate import evaluate_model
from src.stockout_detector.pipeline import StockoutPipeline
from src.stockout_detector.shelf_zones import DEFAULT_ZONES_CONFIG, ShelfZoneAnalyzer
from src.stockout_detector.train import train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stockout-detector",
        description="Retail Store Shelf Stockout Detector CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # audit-data
    p_audit = sub.add_parser("audit-data", help="Validate dataset images and YOLO labels.")
    p_audit.add_argument("--data", default="data/merged/data.yaml")
    p_audit.add_argument("--skip-image-verify", action="store_true")

    # package-data
    p_pkg = sub.add_parser("package-data", help="Zip data/merged for Colab GPU training.")
    p_pkg.add_argument("--dataset-dir", default="data/merged")
    p_pkg.add_argument("--output", default="outputs/merged_dataset.zip")

    # train
    p_train = sub.add_parser("train", help="Train YOLO11 model.")
    p_train.add_argument("--config", default=str(DEFAULT_TRAIN_CONFIG))
    p_train.add_argument("--model", default=None)
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--imgsz", type=int, default=None)
    p_train.add_argument("--batch", type=int, default=None)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--name", default=None)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate model weights on a dataset split.")
    p_eval.add_argument("--weights", default="models/best.pt")
    p_eval.add_argument("--data", default="data/merged/data.yaml")
    p_eval.add_argument("--split", default="test", choices=["train", "val", "test"])
    p_eval.add_argument("--imgsz", type=int, default=640)
    p_eval.add_argument("--conf", type=float, default=0.001)
    p_eval.add_argument("--iou", type=float, default=0.60)
    p_eval.add_argument("--device", default=None)

    # infer
    p_infer = sub.add_parser(
        "infer",
        help="Run detection on an image, folder, video, webcam index, or RTSP stream.",
    )
    p_infer.add_argument("--source", required=True, help="Image/folder/video path, '0', or RTSP URL")
    p_infer.add_argument("--weights", default=None, help="Path to model weights (.pt)")
    p_infer.add_argument("--config", default=str(DEFAULT_INFER_CONFIG))
    p_infer.add_argument("--conf", type=float, default=None)
    p_infer.add_argument("--iou", type=float, default=None)
    p_infer.add_argument("--imgsz", type=int, default=None)
    p_infer.add_argument("--zones", default=str(DEFAULT_ZONES_CONFIG))
    p_infer.add_argument(
        "--enable-zones",
        action="store_true",
        help="Force-enable shelf ROI zones even if disabled in shelf_zones.yaml",
    )
    p_infer.add_argument("--frame-stride", type=int, default=1)
    p_infer.add_argument("--max-frames", type=int, default=None)
    p_infer.add_argument("--persistence", type=int, default=5, help="Consecutive alert frames")
    p_infer.add_argument("--cooldown", type=float, default=300.0, help="Alert cooldown seconds")
    p_infer.add_argument("--output", default=None, help="Save annotated image(s) or video here")
    p_infer.add_argument("--show", action="store_true", help="Show live OpenCV window")
    p_infer.add_argument("--no-alerts", action="store_true", help="Disable alert persistence/DB")

    # dashboard
    p_dash = sub.add_parser("dashboard", help="Launch the Streamlit web dashboard.")
    p_dash.add_argument("--port", type=int, default=8501)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "audit-data":
        report = audit_dataset(args.data, verify_images=not args.skip_image_verify)
        print(format_audit_report(report))
        if not report.is_clean:
            raise SystemExit(1)

    elif args.command == "package-data":
        out = package_for_colab(args.dataset_dir, args.output)
        print(f"Packaged dataset to {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")

    elif args.command == "train":
        train_model(
            config_path=args.config,
            model_override=args.model,
            epochs_override=args.epochs,
            imgsz_override=args.imgsz,
            batch_override=args.batch,
            device_override=args.device,
            name_override=args.name,
        )

    elif args.command == "evaluate":
        evaluate_model(
            weights_path=args.weights,
            data_yaml=args.data,
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
        )

    elif args.command == "infer":
        detector = StockoutDetector(
            weights_path=args.weights,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            config_path=args.config,
        )
        zone_analyzer = ShelfZoneAnalyzer.from_yaml(
            args.zones,
            force_enable=True if args.enable_zones else None,
        )
        alert_manager = AlertManager(
            persistence_frames=args.persistence,
            cooldown_seconds=args.cooldown,
        )
        pipeline = StockoutPipeline(detector, zone_analyzer, alert_manager)
        results = pipeline.run(
            args.source,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            output_path=args.output,
            show_window=args.show,
            emit_alerts=not args.no_alerts,
        )
        total_voids = sum(len(r.detection_frame.detections) for r in results)
        total_events = sum(len(r.events) for r in results)
        print(
            f"Processed {len(results)} frame(s) | "
            f"Total voids detected: {total_voids} | Alerts/Resolved emitted: {total_events}"
        )

    elif args.command == "dashboard":
        app_path = Path(PROJECT_ROOT) / "app" / "dashboard.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
        ]
        raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
