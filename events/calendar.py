"""Economic event calendar.

Loads events from YAML:

    events:
      - name: "RBI MPC April 2026"
        scheduled_at: "2026-04-09T10:00:00+05:30"   # ISO 8601 with tz
        severity: high
        category: RBI
        blackout_hours_before: 24
        blackout_hours_after: 0

Fields:
  name                  human label
  scheduled_at          ISO 8601 timestamp (tz-aware). Stored internally as
                        tz-aware datetime in IST (Asia/Kolkata).
  severity              {low|medium|high}
  category              {RBI|BUDGET|FED|CPI|NFP|OTHER}
  blackout_hours_before float; default 24
  blackout_hours_after  float; default 0

Callers should keep the source YAML under version control. The loader is
strict — missing required fields raise.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import yaml


log = logging.getLogger(__name__)

# IST is UTC+5:30 (no DST). No system tz DB dependency needed.
IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(frozen=True)
class Event:
    name: str
    scheduled_at: datetime
    severity: str = "high"
    category: str = "OTHER"
    blackout_hours_before: float = 24.0
    blackout_hours_after: float = 0.0

    def blackout_window(self) -> tuple[datetime, datetime]:
        start = self.scheduled_at - timedelta(hours=self.blackout_hours_before)
        end = self.scheduled_at + timedelta(hours=self.blackout_hours_after)
        return start, end

    def covers(self, ts: datetime) -> bool:
        start, end = self.blackout_window()
        ts_aware = _ensure_aware(ts)
        return start <= ts_aware <= end


def _ensure_aware(ts: datetime) -> datetime:
    """Treat naive datetimes as IST."""
    return ts if ts.tzinfo else ts.replace(tzinfo=IST)


@dataclass
class EconomicCalendar:
    events: list[Event] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EconomicCalendar":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        items = raw.get("events", [])
        events: list[Event] = []
        for i, item in enumerate(items):
            required = {"name", "scheduled_at"}
            missing = required - item.keys()
            if missing:
                raise ValueError(f"events[{i}] missing fields: {missing}")
            ts = _parse_iso(item["scheduled_at"])
            events.append(Event(
                name=item["name"],
                scheduled_at=ts,
                severity=item.get("severity", "high"),
                category=item.get("category", "OTHER"),
                blackout_hours_before=float(item.get("blackout_hours_before", 24.0)),
                blackout_hours_after=float(item.get("blackout_hours_after", 0.0)),
            ))
        events.sort(key=lambda e: e.scheduled_at)
        log.info("Loaded %d events from %s", len(events), path)
        return cls(events=events)

    def within_window(self, start: datetime, end: datetime) -> list[Event]:
        s = _ensure_aware(start)
        e = _ensure_aware(end)
        return [ev for ev in self.events if s <= ev.scheduled_at <= e]

    def next_event(self, as_of: datetime, category: str | None = None) -> Event | None:
        now = _ensure_aware(as_of)
        for ev in self.events:
            if ev.scheduled_at < now:
                continue
            if category is None or ev.category == category:
                return ev
        return None


def _parse_iso(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return _ensure_aware(value)
    ts = datetime.fromisoformat(value)
    return _ensure_aware(ts)


def events_from_list(items: Iterable[dict]) -> EconomicCalendar:
    """Alternative loader — list of dicts (e.g. from a DB query)."""
    evts = [
        Event(
            name=i["name"],
            scheduled_at=_parse_iso(i["scheduled_at"]),
            severity=i.get("severity", "high"),
            category=i.get("category", "OTHER"),
            blackout_hours_before=float(i.get("blackout_hours_before", 24.0)),
            blackout_hours_after=float(i.get("blackout_hours_after", 0.0)),
        )
        for i in items
    ]
    evts.sort(key=lambda e: e.scheduled_at)
    return EconomicCalendar(events=evts)
