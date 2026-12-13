"""
Thread-safe SQLite persistence layer for MacroPilot AI.
Stores OHLCV candles, KV cache, API audit logs, trade journal,
agent execution reports, workflow audit trails, hypothetical positions, and alerts.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("MacroPilot.Database")
DB_PATH = os.environ.get("TERMINAL_DB_PATH", "macropilot_v4.db")


class DatabaseManager:
    """Thread-safe SQLite storage for market data, agent reports, and audit logs."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        if db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS ohlcv_cache (
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        ts INTEGER NOT NULL,
                        open REAL, high REAL, low REAL, close REAL,
                        volume REAL, delta REAL,
                        updated_at REAL,
                        PRIMARY KEY (symbol, tf, ts)
                    );
                    CREATE TABLE IF NOT EXISTS kv_cache (
                        k TEXT PRIMARY KEY,
                        v TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS api_audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        provider TEXT NOT NULL,
                        status TEXT NOT NULL,
                        detail TEXT
                    );
                    CREATE TABLE IF NOT EXISTS trade_journal (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        side TEXT NOT NULL,
                        entry REAL NOT NULL,
                        sl REAL NOT NULL,
                        tp1 REAL NOT NULL,
                        tp2 REAL NOT NULL,
                        units REAL NOT NULL,
                        score REAL NOT NULL,
                        status TEXT NOT NULL DEFAULT 'OPEN',
                        pnl_r REAL DEFAULT 0.0,
                        notes TEXT DEFAULT ''
                    );
                    CREATE TABLE IF NOT EXISTS agent_reports (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        agent_name TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        status TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        duration_ms REAL NOT NULL,
                        output_json TEXT NOT NULL,
                        warnings_json TEXT NOT NULL,
                        error TEXT DEFAULT '',
                        ts REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS workflow_runs (
                        run_id TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        tf TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        duration_ms REAL NOT NULL,
                        summary_json TEXT NOT NULL,
                        ts REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS hypothetical_positions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        stop_loss REAL NOT NULL,
                        take_profit REAL NOT NULL,
                        units REAL NOT NULL,
                        tx_cost REAL DEFAULT 0.0,
                        status TEXT NOT NULL DEFAULT 'OPEN',
                        opened_at REAL NOT NULL,
                        notes TEXT DEFAULT ''
                    );
                    CREATE TABLE IF NOT EXISTS monitoring_alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        symbol TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        source_agent TEXT NOT NULL,
                        message TEXT NOT NULL
                    );
                """)

    def save_candles(self, symbol: str, tf: str, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        now = time.time()
        rows = []
        for _, r in df.tail(500).iterrows():
            ts = int(pd.Timestamp(r["time"]).timestamp())
            delta_val = None if pd.isna(r.get("delta", np.nan)) else float(r["delta"])
            rows.append((
                symbol, tf, ts, float(r["open"]), float(r["high"]),
                float(r["low"]), float(r["close"]), float(r["volume"]), delta_val, now
            ))
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.executemany(
                        """INSERT OR REPLACE INTO ohlcv_cache
                           (symbol, tf, ts, open, high, low, close, volume, delta, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        rows,
                    )
            except Exception as ex:
                logger.warning("SQLite save_candles failed: %s", ex)

    def load_candles(self, symbol: str, tf: str, limit: int = 500) -> Optional[pd.DataFrame]:
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        """SELECT ts, open, high, low, close, volume, delta
                           FROM ohlcv_cache WHERE symbol=? AND tf=?
                           ORDER BY ts DESC LIMIT ?""",
                        (symbol, tf, limit),
                    ).fetchall()
                if not rows:
                    return None
                rows.reverse()
                df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume", "delta"])
                df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True)
                return df[["time", "open", "high", "low", "close", "volume", "delta"]]
            except Exception:
                return None

    def save_kv(self, key: str, payload: Any) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO kv_cache (k, v, updated_at) VALUES (?, ?, ?)",
                        (key, json.dumps(payload, default=str), time.time()),
                    )
            except Exception:
                pass

    def load_kv(self, key: str, max_age_sec: float = 86400.0) -> Optional[Any]:
        with self._lock:
            try:
                with self._connect() as conn:
                    row = conn.execute("SELECT v, updated_at FROM kv_cache WHERE k=?", (key,)).fetchone()
                if not row or (time.time() - row[1] > max_age_sec):
                    return None
                return json.loads(row[0])
            except Exception:
                return None

    def log_event(self, provider: str, status: str, detail: str = "") -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT INTO api_audit_log (ts, provider, status, detail) VALUES (?, ?, ?, ?)",
                        (time.time(), provider, status, detail[:400]),
                    )
            except Exception:
                pass

    def save_agent_report(
        self, run_id: str, agent_name: str, symbol: str, tf: str,
        status: str, confidence: float, duration_ms: float,
        output_data: Dict[str, Any], warnings: List[str], error: str = ""
    ) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """INSERT INTO agent_reports
                           (run_id, agent_name, symbol, tf, status, confidence, duration_ms,
                            output_json, warnings_json, error, ts)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            run_id, agent_name, symbol, tf, status, float(confidence),
                            float(duration_ms), json.dumps(output_data, default=str),
                            json.dumps(warnings, default=str), error[:400], time.time()
                        ),
                    )
            except Exception as ex:
                logger.warning("save_agent_report failed: %s", ex)

    def save_workflow_run(self, run_id: str, symbol: str, tf: str, decision: str, duration_ms: float, summary: Dict[str, Any]) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """INSERT OR REPLACE INTO workflow_runs
                           (run_id, symbol, tf, decision, duration_ms, summary_json, ts)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (run_id, symbol, tf, decision, float(duration_ms), json.dumps(summary, default=str), time.time()),
                    )
            except Exception as ex:
                logger.warning("save_workflow_run failed: %s", ex)

    def get_recent_workflow_runs(self, limit: int = 25) -> pd.DataFrame:
        cols = ["run_id", "symbol", "tf", "decision", "duration_ms", "ts"]
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT run_id, symbol, tf, decision, duration_ms, ts FROM workflow_runs ORDER BY ts DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                if not rows:
                    return pd.DataFrame(columns=cols)
                df = pd.DataFrame(rows, columns=cols)
                df["time_utc"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
                return df
            except Exception:
                return pd.DataFrame(columns=cols)

    def add_hypothetical_position(
        self, symbol: str, side: str, entry_price: float, stop_loss: float,
        take_profit: float, units: float, tx_cost: float = 0.0, notes: str = ""
    ) -> int:
        with self._lock:
            try:
                with self._connect() as conn:
                    cur = conn.execute(
                        """INSERT INTO hypothetical_positions
                           (symbol, side, entry_price, stop_loss, take_profit, units, tx_cost, status, opened_at, notes)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)""",
                        (symbol, side.upper(), float(entry_price), float(stop_loss),
                         float(take_profit), float(units), float(tx_cost), time.time(), notes[:300]),
                    )
                    return int(cur.lastrowid or 0)
            except Exception:
                return 0

    def get_hypothetical_positions(self, status: Optional[str] = "OPEN") -> List[Dict[str, Any]]:
        with self._lock:
            try:
                with self._connect() as conn:
                    if status:
                        rows = conn.execute(
                            """SELECT id, symbol, side, entry_price, stop_loss, take_profit, units, tx_cost, status, opened_at, notes
                               FROM hypothetical_positions WHERE status=? ORDER BY opened_at DESC""",
                            (status,),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """SELECT id, symbol, side, entry_price, stop_loss, take_profit, units, tx_cost, status, opened_at, notes
                               FROM hypothetical_positions ORDER BY opened_at DESC""",
                        ).fetchall()
                return [
                    {
                        "id": r[0], "symbol": r[1], "side": r[2], "entry_price": r[3],
                        "stop_loss": r[4], "take_profit": r[5], "units": r[6],
                        "tx_cost": r[7], "status": r[8], "opened_at": r[9], "notes": r[10],
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def close_hypothetical_position(self, pos_id: int, status: str = "CLOSED") -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute("UPDATE hypothetical_positions SET status=? WHERE id=?", (status, int(pos_id)))
            except Exception:
                pass

    def add_alert(self, symbol: str, severity: str, source_agent: str, message: str) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT INTO monitoring_alerts (ts, symbol, severity, source_agent, message) VALUES (?, ?, ?, ?, ?)",
                        (time.time(), symbol, severity, source_agent, message[:400]),
                    )
            except Exception:
                pass

    def get_alerts(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT id, ts, symbol, severity, source_agent, message FROM monitoring_alerts ORDER BY ts DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [
                    {
                        "id": r[0], "time_utc": pd.to_datetime(r[1], unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S"),
                        "symbol": r[2], "severity": r[3], "source_agent": r[4], "message": r[5],
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def add_journal_entry(
        self, symbol: str, tf: str, side: str, entry: float, sl: float,
        tp1: float, tp2: float, units: float, score: float, notes: str = ""
    ) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        """INSERT INTO trade_journal
                           (ts, symbol, tf, side, entry, sl, tp1, tp2, units, score, status, pnl_r, notes)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 0.0, ?)""",
                        (time.time(), symbol, tf, side, entry, sl, tp1, tp2, units, score, notes[:300]),
                    )
            except Exception as ex:
                logger.warning("SQLite add_journal_entry failed: %s", ex)

    def get_journal_entries(self, limit: int = 50) -> pd.DataFrame:
        cols = ["id", "ts", "symbol", "tf", "side", "entry", "sl", "tp1", "tp2", "units", "score", "status", "pnl_r", "notes"]
        with self._lock:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT id, ts, symbol, tf, side, entry, sl, tp1, tp2, units, score, status, pnl_r, notes "
                        "FROM trade_journal ORDER BY ts DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                if not rows:
                    return pd.DataFrame(columns=cols)
                df = pd.DataFrame(rows, columns=cols)
                df["time_utc"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M")
                return df
            except Exception:
                return pd.DataFrame(columns=cols)

    def update_journal_status(self, entry_id: int, status: str, pnl_r: float) -> None:
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE trade_journal SET status=?, pnl_r=? WHERE id=?",
                        (status, float(pnl_r), int(entry_id)),
                    )
            except Exception:
                pass
