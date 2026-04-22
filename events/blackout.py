"""Blackout-window manager.

    is_blackout(ts) -> (bool, reason)

Wires into:
  - RiskManager.pre_trade_check (blocks new entries)
  - BaseStrategy.next (force-flattens open positions when entering a window)

The manager is stateless beyond its event list; event data comes from the
EconomicCalendar.
"""
from __future__ import annotations

import logging
from datetime import datetime

from events.calendar import EconomicCalendar, Event, _ensure_aware


log = logging.getLogger(__name__)


class BlackoutManager:
    def __init__(self, calendar: EconomicCalendar,
                 allowed_categories_override: set[str] | None = None):
        """
        Args:
            calendar: event source.
            allowed_categories_override: categories to *ignore* (never trigger
                blackout). Use with caution; default = enforce all events.
        """
        self.calendar = calendar
        self._ignored = set(allowed_categories_override or ())

    def is_blackout(self, ts: datetime) -> tuple[bool, str]:
        ts_aware = _ensure_aware(ts)
        for event in self.calendar.events:
            if event.category in self._ignored:
                continue
            if event.covers(ts_aware):
                start, end = event.blackout_window()
                return True, (
                    f"{event.category}:{event.name} blackout "
                    f"[{start.isoformat()} → {end.isoformat()}]"
                )
        return False, ""

    def next_blackout_start(self, ts: datetime) -> tuple[datetime, Event] | None:
        """Return the start time + event of the next upcoming blackout window."""
        ts_aware = _ensure_aware(ts)
        upcoming: list[tuple[datetime, Event]] = []
        for event in self.calendar.events:
            if event.category in self._ignored:
                continue
            start, end = event.blackout_window()
            if end >= ts_aware:
                upcoming.append((start, event))
        if not upcoming:
            return None
        upcoming.sort(key=lambda pair: pair[0])
        return upcoming[0]
