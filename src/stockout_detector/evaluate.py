"""Test-split evaluation and confidence/IoU sweep for Retail Shelf Stockout Detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import PROJECT_ROOT, load_yaml, resolve_path

DEFAULT_INFER_CONFIG = PROJECT_ROOT / "configs" / "infer.yaml"


def evaluate_model(
    weights_path: str | Path = "models/best.pt",
    data_yaml: str | Path = "data/merged/data.yaml",
    *,
    split: str = "test",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.60,
    device: str | int | None = None,
    output_json: str | Path = "outputs/eval/test_metrics.json",
) -> dict[str, Any]:
    """Run Ultralytics validation on the target split and save metrics to JSON."""
    weights = resolve_path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    data = resolve_path(data_yaml)
    if not data.exists():
        raise FileNotFoundError(f"Dataset config not found: {data}")

    model = YOLO(str(weights))
    val_kwargs: dict[str, Any] = {
        "data": str(data),
        "split": split,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "project": str(PROJECT_ROOT / "outputs" / "eval"),
        "name": f"{split}_eval",
        "exist_ok": True,
        "plots": True,
        "verbose": True,
    }
    if device is not None:
        val_kwargs["device"] = device

    metrics = model.val(**val_kwargs)
    box = metrics.box

    precision = float(box.mp)
    recall = float(box.mr)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    summary: dict[str, Any] = {
        "weights": str(weights),
        "data": str(data),
        "split": split,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
        "save_dir": str(metrics.save_dir),
    }

    out_path = resolve_path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(f"Split      : {summary['split']}")
    print(f"Weights    : {summary['weights']}")
    print(f"Precision  : {summary['precision']:.4f}")
    print(f"Recall     : {summary['recall']:.4f}")
    print(f"F1         : {summary['f1']:.4f}")
    print(f"mAP@50     : {summary['mAP50']:.4f}")
    print(f"mAP@50-95  : {summary['mAP50_95']:.4f}")
    print(f"Speed (ms) : {summary['speed_ms']}")
    print(f"Saved JSON : {out_path}")
    return summary


def _main() -> None:
    cfg = load_yaml(DEFAULT_INFER_CONFIG) if DEFAULT_INFER_CONFIG.exists() else {}

    parser = argparse.ArgumentParser(description="Evaluate YOLO11 stockout weights on a split.")
    parser.add_argument("--weights", default=cfg.get("weights", "models/best.pt"))
    parser.add_argument("--data", default=cfg.get("data", "data/merged/data.yaml"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=int(cfg.get("imgsz", 640)))
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="Confidence threshold for val mAP computation (Ultralytics default: 0.001)",
    )
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    parser.add_argument("--device", default=cfg.get("device"))
    parser.add_argument("--output-json", default="outputs/eval/test_metrics.json")

    args = parser.parse_args()
    evaluate_model(
        weights_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    _main()
