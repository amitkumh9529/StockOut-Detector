"""Configuration loading and path resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"


def resolve_path(path: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to `base` unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (base / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its dictionary contents."""
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved}, got {type(data).__name__}")
    return data


@dataclass
class TrainConfig:
    """Typed wrapper around `configs/train.yaml` for Ultralytics YOLO11."""

    model: str = "yolo11n.pt"
    data: str = "data/merged/data.yaml"
    epochs: int = 60
    patience: int = 15
    imgsz: int = 640
    batch: int = 16
    device: str | int | None = None
    workers: int = 4
    seed: int = 42
    optimizer: str = "auto"
    lr0: float = 0.01
    lrf: float = 0.01
    cos_lr: bool = True
    mosaic: float = 1.0
    close_mosaic: int = 10
    fliplr: float = 0.5
    flipud: float = 0.0
    degrees: float = 0.0
    scale: float = 0.5
    translate: float = 0.1
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    erasing: float = 0.4
    project: str = "runs/detect"
    name: str = "shelf_void_yolo11n"
    exist_ok: bool = False
    val: bool = True
    plots: bool = True
    save: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_TRAIN_CONFIG) -> TrainConfig:
        """Load TrainConfig from a YAML file, preserving any extra Ultralytics keys."""
        raw = load_yaml(path)
        known_fields = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in raw.items() if k in known_fields}
        extra = {k: v for k, v in raw.items() if k not in known_fields}
        return cls(**kwargs, extra=extra)

    def to_ultralytics_kwargs(self) -> dict[str, Any]:
        """Convert config into keyword arguments for `YOLO.train(...)`."""
        kwargs: dict[str, Any] = {
            "data": str(resolve_path(self.data)),
            "epochs": self.epochs,
            "patience": self.patience,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "workers": self.workers,
            "seed": self.seed,
            "optimizer": self.optimizer,
            "lr0": self.lr0,
            "lrf": self.lrf,
            "cos_lr": self.cos_lr,
            "mosaic": self.mosaic,
            "close_mosaic": self.close_mosaic,
            "fliplr": self.fliplr,
            "flipud": self.flipud,
            "degrees": self.degrees,
            "scale": self.scale,
            "translate": self.translate,
            "hsv_h": self.hsv_h,
            "hsv_s": self.hsv_s,
            "hsv_v": self.hsv_v,
            "erasing": self.erasing,
            "project": str(resolve_path(self.project)),
            "name": self.name,
            "exist_ok": self.exist_ok,
            "val": self.val,
            "plots": self.plots,
            "save": self.save,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        kwargs.update(self.extra)
        return kwargs
