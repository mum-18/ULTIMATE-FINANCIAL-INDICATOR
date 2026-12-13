"""
Live Market Monitoring Engine:
- Market session awareness & market closure detection
- API rate-limit management
- Data freshness validation & alert generation
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from database.db_manager import DatabaseManager
from data.registry import InstrumentSpec


def session_info(now: Optional[datetime] = None) -> Tuple[str, str]:
    now = now or datetime.now(timezone.utc)
    h = now.hour + now.minute / 60.0
    active = []
    if h >= 23 or h < 8:
        active.append("Asia")
    if 7 <= h < 16:
        active.append("London")
    if 12 <= h < 21:
        active.append("New York")
    if not active:
        active = ["Rollover / Quiet"]
    if {"London", "New York"} <= set(active):
        tip = "London-NY Overlap: peak institutional liquidity for Gold & FX."
    elif active == ["Asia"] or active == ["Rollover / Quiet"]:
        tip = "Lower liquidity window: watch for range-bound sweeps & wider spreads."
    else:
        tip = "Active regional session."
    return " + ".join(active), tip


def is_market_open(spec: InstrumentSpec, now: Optional[datetime] = None) -> str:
    if spec.category == "Crypto":
        return "OPEN (24/7)"
    now = now or datetime.now(timezone.utc)
    wd = now.weekday()
    h = now.hour + now.minute / 60.0
    if wd == 5 or (wd == 4 and h >= 22.0) or (wd == 6 and h < 22.0):
        return "CLOSED (Weekend)"
    if 21.9 <= h <= 22.1:
        return "ROLLOVER"
    return "OPEN"


class RateLimitManager:
    """Tracks per-provider request timestamps to prevent exceeding free-tier quotas."""

    def __init__(self, max_per_minute: int = 30):
        self.max_per_minute = max_per_minute
        self._calls: Dict[str, List[float]] = {}
        self._lock = threading.Lock()

    def allow(self, provider: str) -> bool:
        now = time.time()
        with self._lock:
            hist = [t for t in self._calls.get(provider, []) if (now - t) < 60.0]
            if len(hist) >= self.max_per_minute:
                self._calls[provider] = hist
                return False
            hist.append(now)
            self._calls[provider] = hist
            return True


class MarketMonitor:
    """Evaluates data freshness, session transitions, and records alerts."""

    def __init__(self, db: DatabaseManager):
        self.db = db
        self.rate_limiter = RateLimitManager()

    def check_freshness(self, spec: InstrumentSpec, last_bar_ts: float, max_age_sec: float = 3600.0) -> Dict[str, Any]:
        mkt = is_market_open(spec)
        age = max(0.0, time.time() - last_bar_ts) if last_bar_ts else 1e9
        is_stale = (age > max_age_sec) and ("CLOSED" not in mkt)
        if is_stale:
            self.db.add_alert(spec.symbol, "WARN", "MarketMonitor", f"Stale price data detected ({age:.0f}s old) while market is {mkt}.")
        return {
            "symbol": spec.symbol,
            "market_state": mkt,
            "age_seconds": round(age, 1),
            "is_stale": is_stale,
        }
