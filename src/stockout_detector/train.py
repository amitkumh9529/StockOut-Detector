"""Training entrypoint for the Retail Shelf Stockout Detector (YOLO11)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from .config import DEFAULT_TRAIN_CONFIG, PROJECT_ROOT, TrainConfig, resolve_path


def train_model(
    config_path: str | Path = DEFAULT_TRAIN_CONFIG,
    *,
    model_override: str | None = None,
    epochs_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | None = None,
    name_override: str | None = None,
    models_dir: str | Path = "models",
) -> Path:
    """Train YOLO11 using `configs/train.yaml` and copy `best.pt` to `models/best.pt`."""
    cfg = TrainConfig.from_yaml(config_path)

    if model_override is not None:
        cfg.model = model_override
    if epochs_override is not None:
        cfg.epochs = epochs_override
    if imgsz_override is not None:
        cfg.imgsz = imgsz_override
    if batch_override is not None:
        cfg.batch = batch_override
    if device_override is not None:
        cfg.device = device_override
    if name_override is not None:
        cfg.name = name_override

    model = YOLO(cfg.model)
    results = model.train(**cfg.to_ultralytics_kwargs())

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights}")

    target_models_dir = resolve_path(models_dir)
    target_models_dir.mkdir(parents=True, exist_ok=True)
    dest_best = target_models_dir / "best.pt"
    shutil.copy2(best_weights, dest_best)

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        training_out_dir = PROJECT_ROOT / "outputs" / "training"
        training_out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_csv, training_out_dir / f"{save_dir.name}_results.csv")

    print(f"Training complete. Run directory: {save_dir}")
    print(f"Copied best weights to: {dest_best}")
    return dest_best


def _main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 for retail shelf void detection.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_TRAIN_CONFIG),
        help="Path to training YAML config (default: configs/train.yaml)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override base weights (e.g. yolo11n.pt or yolo11s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size (e.g. 640)")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--device", default=None, help="Override device (e.g. cpu, 0)")
    parser.add_argument("--name", default=None, help="Override run name")
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Directory to copy best.pt into (default: models)",
    )

    args = parser.parse_args()
    train_model(
        config_path=args.config,
        model_override=args.model,
        epochs_override=args.epochs,
        imgsz_override=args.imgsz,
        batch_override=args.batch,
        device_override=args.device,
        name_override=args.name,
        models_dir=args.models_dir,
    )


if __name__ == "__main__":
    _main()
