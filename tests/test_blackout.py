"""Tests for the economic event calendar + blackout manager."""
import tempfile
import textwrap
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from events.blackout import BlackoutManager
from events.calendar import IST, EconomicCalendar, Event, events_from_list


def _make_event(name, when_ist, hours_before=24.0, hours_after=0.0, category="RBI"):
    return Event(
        name=name,
        scheduled_at=when_ist.replace(tzinfo=IST) if when_ist.tzinfo is None else when_ist,
        category=category,
        severity="high",
        blackout_hours_before=hours_before,
        blackout_hours_after=hours_after,
    )


class TestCalendar(unittest.TestCase):
    def test_from_yaml_strict_missing_fields(self):
        bad_yaml = textwrap.dedent("""
        events:
          - name: "No scheduled_at"
            category: RBI
        """)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(bad_yaml)
            path = Path(f.name)
        try:
            with self.assertRaises(ValueError):
                EconomicCalendar.from_yaml(path)
        finally:
            path.unlink()

    def test_from_yaml_parses_iso_and_sorts(self):
        yaml_body = textwrap.dedent("""
        events:
          - name: "Event B"
            scheduled_at: "2026-04-15T10:00:00+05:30"
            category: FED
            blackout_hours_before: 12
          - name: "Event A"
            scheduled_at: "2026-04-01T10:00:00+05:30"
            category: RBI
        """)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(yaml_body)
            path = Path(f.name)
        try:
            cal = EconomicCalendar.from_yaml(path)
        finally:
            path.unlink()
        self.assertEqual([e.name for e in cal.events], ["Event A", "Event B"])

    def test_events_from_list_accepts_datetimes(self):
        cal = events_from_list([
            {"name": "X", "scheduled_at": datetime(2026, 5, 1, 10, 0)},
        ])
        self.assertEqual(len(cal.events), 1)


class TestBlackoutManager(unittest.TestCase):
    def setUp(self):
        event = _make_event("RBI April", datetime(2026, 4, 9, 10, 0))
        self.cal = EconomicCalendar(events=[event])
        self.mgr = BlackoutManager(self.cal)

    def test_inside_window_blocks(self):
        # 23 hours before event → inside 24h window
        ts = datetime(2026, 4, 8, 11, 0, tzinfo=IST)
        blocked, reason = self.mgr.is_blackout(ts)
        self.assertTrue(blocked)
        self.assertIn("RBI", reason)

    def test_outside_window_allowed(self):
        # 25 hours before event
        ts = datetime(2026, 4, 8, 9, 0, tzinfo=IST)
        blocked, _ = self.mgr.is_blackout(ts)
        self.assertFalse(blocked)

    def test_event_exact_time_is_inside_window(self):
        ts = datetime(2026, 4, 9, 10, 0, tzinfo=IST)
        blocked, _ = self.mgr.is_blackout(ts)
        self.assertTrue(blocked)

    def test_naive_timestamp_treated_as_ist(self):
        ts = datetime(2026, 4, 8, 12, 0)  # naive; should be treated as IST
        blocked, _ = self.mgr.is_blackout(ts)
        self.assertTrue(blocked)

    def test_next_blackout_start(self):
        ts = datetime(2026, 4, 1, 9, 0, tzinfo=IST)
        result = self.mgr.next_blackout_start(ts)
        self.assertIsNotNone(result)
        start, event = result
        # Start should be event time minus 24h
        self.assertEqual(start, datetime(2026, 4, 8, 10, 0, tzinfo=IST))
        self.assertEqual(event.name, "RBI April")

    def test_ignored_category(self):
        # Add a FED event, ignore FED category
        fed = _make_event("Fed June", datetime(2026, 6, 18, 23, 30), category="FED")
        cal = EconomicCalendar(events=[fed])
        mgr = BlackoutManager(cal, allowed_categories_override={"FED"})
        ts = datetime(2026, 6, 18, 14, 0, tzinfo=IST)
        blocked, _ = mgr.is_blackout(ts)
        self.assertFalse(blocked)


class TestRiskManagerIntegration(unittest.TestCase):
    def test_risk_manager_blocks_on_blackout(self):
        from portfolio import StaticPortfolio
        from risk_management import RiskManager, TradeIntent

        ev = _make_event("Fed", datetime(2026, 3, 19, 23, 30), category="FED")
        mgr = BlackoutManager(EconomicCalendar(events=[ev]))
        portfolio = StaticPortfolio(cash=1_000_000)
        rm = RiskManager({"risk": {
            "max_portfolio_drawdown_percent": 50,
            "max_trade_risk_percent": 50,
            "circuit_breaker_threshold_percent": 50,
            "var_confidence_level": 0.95,
        }}, portfolio, blackout_manager=mgr)

        # 1h before event → blocked
        ts = datetime(2026, 3, 19, 22, 30, tzinfo=IST)
        intent = TradeIntent("NIFTY25000CE", "sell", 75, 100.0, 7500.0, as_of=ts)
        allow, reason = rm.pre_trade_check(intent)
        self.assertFalse(allow)
        self.assertIn("BLACKOUT", reason)

        # 3 days before → allowed
        ts2 = datetime(2026, 3, 16, 10, 0, tzinfo=IST)
        intent2 = TradeIntent("NIFTY25000CE", "sell", 75, 100.0, 7500.0, as_of=ts2)
        allow, _ = rm.pre_trade_check(intent2)
        self.assertTrue(allow)


if __name__ == "__main__":
    unittest.main()
