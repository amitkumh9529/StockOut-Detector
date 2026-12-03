"""Shelf-row ROI polygon filtering and stockout area percentage computation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .config import PROJECT_ROOT, load_yaml, resolve_path
from .detector import VoidDetection

DEFAULT_ZONES_CONFIG = PROJECT_ROOT / "configs" / "shelf_zones.yaml"
Severity = Literal["OK", "LOW_STOCK", "CRITICAL_STOCKOUT"]


@dataclass(frozen=True)
class ShelfZoneConfig:
    """Normalized ROI polygon and severity thresholds for one shelf zone."""

    zone_id: str
    name: str
    polygon_norm: tuple[tuple[float, float], ...]
    low_stock_pct: float = 10.0
    critical_pct: float = 25.0
    min_void_count: int = 1


@dataclass
class ZoneStatus:
    """Computed stockout metrics for a single shelf zone on a given frame."""

    zone_id: str
    name: str
    polygon_px: np.ndarray
    void_count: int
    void_area_px: float
    zone_area_px: float
    void_pct: float
    severity: Severity
    detections: list[VoidDetection] = field(default_factory=list)


class ShelfZoneAnalyzer:
    """Filters void detections by shelf ROI polygons and computes stockout area %."""

    def __init__(self, zones: list[ShelfZoneConfig] | None = None) -> None:
        self.zones = zones or [_full_frame_zone()]
        self._mask_cache: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray, float]]] = {}

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path = DEFAULT_ZONES_CONFIG,
        *,
        force_enable: bool | None = None,
    ) -> ShelfZoneAnalyzer:
        """Load shelf zones from YAML; falls back to full-frame zone when disabled."""
        path = resolve_path(config_path)
        if not path.exists():
            return cls()

        raw = load_yaml(path)
        enabled = bool(raw.get("enabled", False)) if force_enable is None else force_enable
        if not enabled:
            return cls()

        defaults = raw.get("defaults", {}) or {}
        raw_zones = raw.get("zones", []) or []
        if not raw_zones:
            return cls()

        parsed: list[ShelfZoneConfig] = []
        for idx, item in enumerate(raw_zones):
            poly = tuple((float(pt[0]), float(pt[1])) for pt in item.get("polygon", []))
            if len(poly) < 3:
                continue
            parsed.append(
                ShelfZoneConfig(
                    zone_id=str(item.get("id", f"zone_{idx + 1}")),
                    name=str(item.get("name", f"Zone {idx + 1}")),
                    polygon_norm=poly,
                    low_stock_pct=float(
                        item.get("low_stock_pct", defaults.get("low_stock_pct", 10.0))
                    ),
                    critical_pct=float(
                        item.get("critical_pct", defaults.get("critical_pct", 25.0))
                    ),
                    min_void_count=int(
                        item.get("min_void_count", defaults.get("min_void_count", 1))
                    ),
                )
            )

        return cls(parsed or None)

    def _get_compiled_zones(
        self, height: int, width: int
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        key = (height, width)
        if key not in self._mask_cache:
            compiled: list[tuple[np.ndarray, np.ndarray, float]] = []
            for zone in self.zones:
                pts = np.array(
                    [
                        [
                            int(round(min(max(x, 0.0), 1.0) * width)),
                            int(round(min(max(y, 0.0), 1.0) * height)),
                        ]
                        for x, y in zone.polygon_norm
                    ],
                    dtype=np.int32,
                )
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 1)
                area = float(mask.sum())
                compiled.append((pts, mask, area))
            self._mask_cache[key] = compiled
        return self._mask_cache[key]

    def analyze(
        self,
        detections: list[VoidDetection],
        frame_shape: tuple[int, ...],
    ) -> tuple[list[VoidDetection], list[ZoneStatus]]:
        """Assign detections to shelf zones and compute union-area void percentages."""
        height, width = int(frame_shape[0]), int(frame_shape[1])
        compiled = self._get_compiled_zones(height, width)

        kept_indices: set[int] = set()
        statuses: list[ZoneStatus] = []

        for zone, (pts, zone_mask, zone_area) in zip(self.zones, compiled):
            zone_dets: list[VoidDetection] = []
            void_union_mask = np.zeros((height, width), dtype=np.uint8)

            for idx, det in enumerate(detections):
                x1, y1, x2, y2 = det.bbox_xyxy
                ix1 = max(0, min(width, int(round(x1))))
                iy1 = max(0, min(height, int(round(y1))))
                ix2 = max(0, min(width, int(round(x2))))
                iy2 = max(0, min(height, int(round(y2))))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                cx = max(0, min(width - 1, int(round(det.center_xy[0]))))
                cy = max(0, min(height - 1, int(round(det.center_xy[1]))))
                overlap_region = zone_mask[iy1:iy2, ix1:ix2]
                if zone_mask[cy, cx] == 0 and int(overlap_region.sum()) == 0:
                    continue

                zone_dets.append(det)
                kept_indices.add(idx)
                void_union_mask[iy1:iy2, ix1:ix2] |= overlap_region

            void_area = float(void_union_mask.sum())
            void_pct = (void_area / zone_area * 100.0) if zone_area > 0 else 0.0
            severity = _classify_severity(
                void_count=len(zone_dets),
                void_pct=void_pct,
                cfg=zone,
            )

            statuses.append(
                ZoneStatus(
                    zone_id=zone.zone_id,
                    name=zone.name,
                    polygon_px=pts,
                    void_count=len(zone_dets),
                    void_area_px=void_area,
                    zone_area_px=zone_area,
                    void_pct=round(void_pct, 2),
                    severity=severity,
                    detections=zone_dets,
                )
            )

        filtered_detections = [detections[i] for i in sorted(kept_indices)]
        return filtered_detections, statuses


def _full_frame_zone() -> ShelfZoneConfig:
    return ShelfZoneConfig(
        zone_id="full_shelf",
        name="Full Shelf",
        polygon_norm=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        low_stock_pct=10.0,
        critical_pct=25.0,
        min_void_count=1,
    )


def _classify_severity(
    *,
    void_count: int,
    void_pct: float,
    cfg: ShelfZoneConfig,
) -> Severity:
    if void_count < cfg.min_void_count:
        return "OK"
    if void_pct >= cfg.critical_pct:
        return "CRITICAL_STOCKOUT"
    if void_pct >= cfg.low_stock_pct:
        return "LOW_STOCK"
    return "OK"
