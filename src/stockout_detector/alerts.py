"""Temporal smoothing, per-zone cooldowns, and SQLite/JSONL alert logging."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .config import PROJECT_ROOT, resolve_path
from .shelf_zones import ZoneStatus

EventType = Literal["ALERT", "RESOLVED"]


@dataclass
class AlertEvent:
    """Structured stockout alert or resolution event."""

    timestamp: str
    event_type: EventType
    zone_id: str
    zone_name: str
    severity: str
    void_count: int
    void_pct: float
    source: str
    frame_index: int
    snapshot_path: str | None = None


@dataclass
class _ZoneTrackState:
    alert_streak: int = 0
    ok_streak: int = 0
    active: bool = False
    last_alert_monotonic: float | None = None
    last_severity: str = "OK"


class AlertManager:
    """Debounces shelf zone detections across N frames and persists alert events."""

    def __init__(
        self,
        *,
        persistence_frames: int = 5,
        resolve_frames: int = 3,
        cooldown_seconds: float = 300.0,
        db_path: str | Path = "logs/alerts.db",
        jsonl_path: str | Path = "logs/alerts.jsonl",
        snapshots_dir: str | Path = "outputs/snapshots",
        save_snapshots: bool = True,
    ) -> None:
        if persistence_frames < 1:
            raise ValueError("persistence_frames must be >= 1")
        if resolve_frames < 1:
            raise ValueError("resolve_frames must be >= 1")

        self.persistence_frames = persistence_frames
        self.resolve_frames = resolve_frames
        self.cooldown_seconds = cooldown_seconds
        self.db_path = resolve_path(db_path, PROJECT_ROOT)
        self.jsonl_path = resolve_path(jsonl_path, PROJECT_ROOT)
        self.snapshots_dir = resolve_path(snapshots_dir, PROJECT_ROOT)
        self.save_snapshots = save_snapshots
        self._states: dict[str, _ZoneTrackState] = {}

        self._init_storage()

    def _init_storage(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if self.save_snapshots:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    void_count INTEGER NOT NULL,
                    void_pct REAL NOT NULL,
                    source TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    snapshot_path TEXT
                )
                """
            )
            conn.commit()

    def update(
        self,
        zones: list[ZoneStatus],
        *,
        source: str,
        frame_index: int,
        annotated_bgr: np.ndarray | None = None,
        now_monotonic: float | None = None,
    ) -> list[AlertEvent]:
        """Advance temporal smoothing state for each zone and emit triggered events."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        events: list[AlertEvent] = []

        for zone in zones:
            state = self._states.setdefault(zone.zone_id, _ZoneTrackState())

            if zone.severity != "OK":
                state.alert_streak += 1
                state.ok_streak = 0

                if state.alert_streak >= self.persistence_frames:
                    cooldown_elapsed = (
                        state.last_alert_monotonic is None
                        or (now - state.last_alert_monotonic) >= self.cooldown_seconds
                    )
                    escalated = (
                        state.active
                        and state.last_severity == "LOW_STOCK"
                        and zone.severity == "CRITICAL_STOCKOUT"
                    )
                    if (not state.active and cooldown_elapsed) or escalated:
                        snap_path = (
                            self._save_snapshot(zone.zone_id, frame_index, annotated_bgr)
                            if (self.save_snapshots and annotated_bgr is not None)
                            else None
                        )
                        event = AlertEvent(
                            timestamp=_utc_now_iso(),
                            event_type="ALERT",
                            zone_id=zone.zone_id,
                            zone_name=zone.name,
                            severity=zone.severity,
                            void_count=zone.void_count,
                            void_pct=zone.void_pct,
                            source=source,
                            frame_index=frame_index,
                            snapshot_path=snap_path,
                        )
                        self._persist_event(event)
                        events.append(event)
                        state.active = True
                        state.last_alert_monotonic = now
                        state.last_severity = zone.severity
            else:
                state.ok_streak += 1
                state.alert_streak = 0

                if state.active and state.ok_streak >= self.resolve_frames:
                    event = AlertEvent(
                        timestamp=_utc_now_iso(),
                        event_type="RESOLVED",
                        zone_id=zone.zone_id,
                        zone_name=zone.name,
                        severity="OK",
                        void_count=zone.void_count,
                        void_pct=zone.void_pct,
                        source=source,
                        frame_index=frame_index,
                        snapshot_path=None,
                    )
                    self._persist_event(event)
                    events.append(event)
                    state.active = False
                    state.last_severity = "OK"

        return events

    def _save_snapshot(
        self, zone_id: str, frame_index: int, image_bgr: np.ndarray
    ) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_file = self.snapshots_dir / f"{stamp}_{zone_id}_f{frame_index}.jpg"
        cv2.imwrite(str(out_file), image_bgr)
        return str(out_file)

    def _persist_event(self, event: AlertEvent) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                INSERT INTO alert_events (
                    timestamp, event_type, zone_id, zone_name, severity,
                    void_count, void_pct, source, frame_index, snapshot_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.timestamp,
                    event.event_type,
                    event.zone_id,
                    event.zone_name,
                    event.severity,
                    event.void_count,
                    event.void_pct,
                    event.source,
                    event.frame_index,
                    event.snapshot_path,
                ),
            )
            conn.commit()

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    def recent_events(self, limit: int = 100) -> list[dict[str, object]]:
        """Return the most recent alert/resolution records from SQLite."""
        if not self.db_path.exists():
            return []
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, timestamp, event_type, zone_id, zone_name, severity,
                       void_count, void_pct, source, frame_index, snapshot_path
                FROM alert_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
