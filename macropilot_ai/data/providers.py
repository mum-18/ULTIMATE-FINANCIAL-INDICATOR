"""
Multi-provider market data connectors and validation layer.
Supports Binance WS/REST, TickDB WS, Yahoo Finance, Twelve Data, Alpha Vantage,
Finnhub, Financial Modeling Prep (FMP), FRED, and US Treasury XML.
"""
from __future__ import annotations

import json
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime, timezone
from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from database.db_manager import DatabaseManager
from data.registry import (
    DataStatus,
    InstrumentSpec,
    MACRO_TICKERS,
    SourceProvenance,
    YF_INTERVAL_MAP,
    get_secret,
    httpx_get_with_retry,
    ttl_cached,
)

try:
    import websocket
except Exception:
    websocket = None

try:
    import yfinance as yf
except Exception:
    yf = None

BINANCE_REST_HOSTS = [
    "https://api.binance.com",
    "https://data-api.binance.vision",
    "https://api1.binance.com",
]
BINANCE_WS_HOSTS = [
    "wss://stream.binance.com:9443",
    "wss://data-stream.binance.vision",
]


def binance_http_get(path: str, params: Optional[dict] = None) -> Any:
    last_err = None
    for host in BINANCE_REST_HOSTS:
        try:
            r = httpx_get_with_retry(host + path, params=params, timeout=6.0, retries=1)
            return r.json()
        except Exception as ex:
            last_err = ex
    raise RuntimeError(f"All Binance REST hosts failed: {last_err}")


class BinanceLiveFeed:
    """Persistent Binance WebSocket (@aggTrade + @bookTicker) with REST fallback."""

    def __init__(self, symbols: List[str], autostart: bool = True):
        self.symbols = list(dict.fromkeys(symbols))
        self.trades: Dict[str, deque] = {s: deque(maxlen=80000) for s in self.symbols}
        self.quote: Dict[str, Dict[str, Any]] = {s: {} for s in self.symbols}
        self.last: Dict[str, Optional[Tuple[float, float, str]]] = {s: None for s in self.symbols}
        self.lock = threading.Lock()
        self.status: Dict[str, Any] = {
            "ws": "idle", "host": "-", "msgs": 0, "last_msg": 0.0,
            "err": "", "reconnects": 0, "rest_polls": 0,
        }
        self._started = False
        if autostart:
            self.start()

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.status["ws"] = "starting"
        threading.Thread(target=self._ws_loop, daemon=True, name="BinanceWS").start()
        threading.Thread(target=self._rest_fallback_loop, daemon=True, name="BinanceREST").start()
        threading.Thread(target=self._seed_recent_trades, daemon=True, name="BinanceSeed").start()

    def _on_msg(self, raw: str) -> None:
        try:
            j = json.loads(raw)
            d = j.get("data", j)
            s = d.get("s")
            if s not in self.trades:
                return
            now = time.time()
            if d.get("e") == "aggTrade":
                price, qty = float(d["p"]), float(d["q"])
                side = -1 if d["m"] else 1
                ts = d["T"] / 1000.0
                with self.lock:
                    self.trades[s].append((ts, price, qty, side))
                    self.last[s] = (ts, price, "ws")
            elif "b" in d and "a" in d:
                with self.lock:
                    self.quote[s] = {
                        "bid": float(d["b"]), "ask": float(d["a"]),
                        "bq": float(d["B"]), "aq": float(d["A"]), "ts": now,
                    }
            self.status["msgs"] += 1
            self.status["last_msg"] = now
        except Exception:
            pass

    def _ws_loop(self) -> None:
        if websocket is None:
            self.status["ws"] = "websocket-client missing"
            return
        idx = 0
        streams = "/".join(f"{s.lower()}@aggTrade/{s.lower()}@bookTicker" for s in self.symbols)
        while True:
            host = BINANCE_WS_HOSTS[idx % len(BINANCE_WS_HOSTS)]
            idx += 1
            st_ref = self.status
            app = websocket.WebSocketApp(
                f"{host}/stream?streams={streams}",
                on_open=lambda ws, h=host: st_ref.update(ws="connected", host=h, err=""),
                on_message=lambda ws, m: self._on_msg(m),
                on_error=lambda ws, err: st_ref.__setitem__("err", str(err)[:180]),
                on_close=lambda ws, code, msg: st_ref.__setitem__("ws", "disconnected"),
            )
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as ex:
                st_ref["err"] = str(ex)[:180]
            st_ref["ws"] = "reconnecting"
            st_ref["reconnects"] += 1
            time.sleep(min(30, 2 + st_ref["reconnects"]))

    def _rest_fallback_loop(self) -> None:
        while True:
            time.sleep(1.5)
            if time.time() - self.status["last_msg"] < 5.0:
                continue
            try:
                resp = binance_http_get("/api/v3/ticker/price", {
                    "symbols": json.dumps(self.symbols, separators=(",", ":"))
                })
                now = time.time()
                with self.lock:
                    for item in resp:
                        sym = item["symbol"]
                        if sym in self.last:
                            self.last[sym] = (now, float(item["price"]), "rest")
                self.status["rest_polls"] += 1
            except Exception as ex:
                self.status["err"] = str(ex)[:180]

    def _seed_recent_trades(self) -> None:
        for s in self.symbols:
            try:
                arr = binance_http_get("/api/v3/aggTrades", {"symbol": s, "limit": 1000})
                rows = [(a["T"] / 1000.0, float(a["p"]), float(a["q"]), -1 if a["m"] else 1) for a in arr]
                with self.lock:
                    existing = list(self.trades[s])
                    first_ts = existing[0][0] if existing else 1e18
                    seed = [r for r in rows if r[0] < first_ts]
                    self.trades[s].extendleft(reversed(seed))
            except Exception:
                pass

    def get_price(self, sym: str) -> Optional[Tuple[float, float, str]]:
        with self.lock:
            return self.last.get(sym)

    def get_quote(self, sym: str) -> Dict[str, Any]:
        with self.lock:
            return dict(self.quote.get(sym, {}))

    def get_trades_since(self, sym: str, seconds: float) -> List[Tuple[float, float, float, int]]:
        cutoff = time.time() - seconds
        out = []
        with self.lock:
            for t in reversed(self.trades[sym]):
                if t[0] < cutoff:
                    break
                out.append(t)
        out.reverse()
        return out

    def get_tape(self, sym: str, n: int = 20) -> List[Tuple[float, float, float, int]]:
        with self.lock:
            return list(self.trades[sym])[-n:][::-1]

    def get_all_trades(self, sym: str) -> List[Tuple[float, float, float, int]]:
        with self.lock:
            return list(self.trades[sym])

    def flow_window(self, sym: str, seconds: float) -> Dict[str, float]:
        tr = self.get_trades_since(sym, seconds)
        buy = sum(t[2] for t in tr if t[3] > 0)
        sell = sum(t[2] for t in tr if t[3] < 0)
        tot = buy + sell
        return {
            "buy": buy, "sell": sell, "delta": buy - sell,
            "ratio": (buy - sell) / tot if tot > 0 else 0.0, "n": len(tr),
        }


class TickDBLiveFeed:
    """TickDB Real-Time WebSocket connector for FX/Metals/Crypto when TICKDB_API_KEY is set."""

    def __init__(self, symbols: List[str], autostart: bool = True):
        self.symbols = list(dict.fromkeys(symbols))
        self.api_key = get_secret("TICKDB_API_KEY") or get_secret("MARKET_DATA_API_KEY")
        self.quotes: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.status: Dict[str, Any] = {
            "ws": "unconfigured" if not self.api_key else "starting",
            "msgs": 0, "last_msg": 0.0, "err": "", "reconnects": 0,
        }
        self._started = False
        if autostart and self.api_key:
            self.start()

    def start(self) -> None:
        if self._started or not self.api_key:
            return
        self._started = True
        threading.Thread(target=self._ws_loop, daemon=True, name="TickDBWS").start()

    def _on_msg(self, raw: str) -> None:
        try:
            j = json.loads(raw)
            d = j.get("data", j)
            if isinstance(d, dict) and "symbol" in d:
                sym = str(d["symbol"]).upper()
                now = time.time()
                with self.lock:
                    self.quotes[sym] = {
                        "last": float(d.get("last_price") or d.get("price") or 0.0),
                        "bid": float(d.get("bid_price") or 0.0),
                        "ask": float(d.get("ask_price") or 0.0),
                        "spread": float(d.get("spread") or 0.0),
                        "ts": float(d.get("timestamp") or now * 1000) / 1000.0,
                    }
                self.status["msgs"] += 1
                self.status["last_msg"] = now
        except Exception:
            pass

    def _ws_loop(self) -> None:
        if websocket is None or not self.api_key:
            self.status["ws"] = "unavailable"
            return
        url = f"wss://api.tickdb.ai/v1/realtime?api_key={self.api_key}"
        while True:
            st_ref = self.status

            def on_open(ws):
                st_ref.update(ws="connected", err="")
                ws.send(json.dumps({"cmd": "subscribe", "data": {"channel": "ticker", "symbols": self.symbols}}))

            app = websocket.WebSocketApp(
                url,
                on_open=on_open,
                on_message=lambda ws, m: self._on_msg(m),
                on_error=lambda ws, err: st_ref.__setitem__("err", str(err)[:180]),
                on_close=lambda ws, code, msg: st_ref.__setitem__("ws", "disconnected"),
            )
            try:
                app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as ex:
                st_ref["err"] = str(ex)[:180]
            st_ref["ws"] = "reconnecting"
            st_ref["reconnects"] += 1
            time.sleep(min(30, 3 + st_ref["reconnects"]))

    def get_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            q = self.quotes.get(symbol.upper())
            return dict(q) if q else None


class OrderBookHeatmapTracker:
    """Captures L2 Order Book depth snapshots from Binance for resting liquidity heatmaps."""

    def __init__(self, max_snapshots: int = 40):
        self.snapshots: Dict[str, deque] = {}
        self.max_snapshots = max_snapshots
        self.lock = threading.Lock()

    def poll_depth(self, binance_sym: str, bin_size: float) -> Optional[Dict[str, Any]]:
        try:
            raw = binance_http_get("/api/v3/depth", {"symbol": binance_sym, "limit": 100})
            ts = time.time()
            bids = [(float(p), float(q)) for p, q in raw.get("bids", [])]
            asks = [(float(p), float(q)) for p, q in raw.get("asks", [])]
            levels: Dict[float, float] = {}
            for p, q in bids + asks:
                lvl = round(p / bin_size) * bin_size
                levels[lvl] = levels.get(lvl, 0.0) + q
            snap = {"ts": ts, "bids": bids[:15], "asks": asks[:15], "levels": levels}
            with self.lock:
                dq = self.snapshots.setdefault(binance_sym, deque(maxlen=self.max_snapshots))
                if not dq or (ts - dq[-1]["ts"]) >= 1.5:
                    dq.append(snap)
            return snap
        except Exception:
            return None

    def get_heatmap_df(self, binance_sym: str) -> Optional[pd.DataFrame]:
        with self.lock:
            dq = list(self.snapshots.get(binance_sym, []))
        if not dq:
            return None
        rows = []
        for s in dq:
            t_lbl = datetime.fromtimestamp(s["ts"], tz=timezone.utc).strftime("%H:%M:%S")
            for lvl, qty in s["levels"].items():
                rows.append({"time": t_lbl, "price": lvl, "size": qty})
        if not rows:
            return None
        return pd.DataFrame(rows).pivot_table(index="price", columns="time", values="size", fill_value=0.0).sort_index()


def fetch_binance_klines(symbol: str, tf: str, limit: int = 500) -> pd.DataFrame:
    raw = binance_http_get("/api/v3/klines", {"symbol": symbol, "interval": tf, "limit": limit})
    df = pd.DataFrame(raw, columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "x"])
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume", "tb"):
        df[col] = df[col].astype(float)
    df["delta"] = 2.0 * df["tb"] - df["volume"]
    return df[["time", "open", "high", "low", "close", "volume", "delta"]].reset_index(drop=True)


def fetch_yf_klines(ticker: str, tf: str) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance package not installed")
    interval, period = YF_INTERVAL_MAP.get(tf, ("60m", "3mo"))
    h = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
    if h is None or h.empty:
        raise RuntimeError(f"Yahoo Finance returned empty data for {ticker}")
    h = h.reset_index()
    tcol = h.columns[0]
    h["time"] = pd.to_datetime(h[tcol], utc=True)
    h = h.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    h = h[["time", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    if tf == "4h":
        h = (
            h.set_index("time")
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
    h["delta"] = np.nan
    return h.reset_index(drop=True)


def fetch_fred_csv_series(series_id: str) -> pd.DataFrame:
    fred_key = get_secret("FRED_API_KEY")
    if fred_key:
        url = "https://api.stlouisfed.org/fred/series/observations"
        r = httpx_get_with_retry(url, params={"series_id": series_id, "api_key": fred_key, "file_type": "json"})
        obs = r.json().get("observations", [])
        rows = []
        for o in obs[-400:]:
            try:
                rows.append((pd.to_datetime(o["date"], utc=True), float(o["value"])))
            except Exception:
                continue
        df = pd.DataFrame(rows, columns=["time", "close"])
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        r = httpx_get_with_retry(url, timeout=8.0)
        raw = pd.read_csv(StringIO(r.text))
        raw.columns = ["date", "val"]
        raw["val"] = pd.to_numeric(raw["val"], errors="coerce")
        raw = raw.dropna(subset=["val"]).tail(400)
        df = pd.DataFrame({"time": pd.to_datetime(raw["date"], utc=True), "close": raw["val"].astype(float)})
    if df.empty:
        raise RuntimeError(f"FRED series {series_id} returned no valid observations")
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = np.maximum(df["open"], df["close"])
    df["low"] = np.minimum(df["open"], df["close"])
    df["volume"] = 0.0
    df["delta"] = np.nan
    return df[["time", "open", "high", "low", "close", "volume", "delta"]].reset_index(drop=True)


def fetch_twelvedata_quote(spec: InstrumentSpec) -> Optional[Dict[str, Any]]:
    key = get_secret("TWELVEDATA_API_KEY")
    if not key or not spec.td_symbol:
        return None
    try:
        r = httpx_get_with_retry("https://api.twelvedata.com/price", params={"symbol": spec.td_symbol, "apikey": key}, timeout=6.0, retries=1)
        data = r.json()
        if "price" in data:
            return {"provider": "Twelve Data", "price": float(data["price"]), "ts": time.time(), "status": "OK"}
    except Exception as ex:
        return {"provider": "Twelve Data", "price": None, "ts": time.time(), "status": f"ERROR: {type(ex).__name__}"}
    return None


def fetch_alphavantage_quote(spec: InstrumentSpec) -> Optional[Dict[str, Any]]:
    key = get_secret("ALPHAVANTAGE_API_KEY")
    if not key or not (spec.av_from and spec.av_to):
        return None
    try:
        r = httpx_get_with_retry(
            "https://www.alphavantage.co/query",
            params={"function": "CURRENCY_EXCHANGE_RATE", "from_currency": spec.av_from, "to_currency": spec.av_to, "apikey": key},
            timeout=7.0, retries=1,
        )
        rate_obj = r.json().get("Realtime Currency Exchange Rate", {})
        if "5. Exchange Rate" in rate_obj:
            return {
                "provider": "Alpha Vantage",
                "price": float(rate_obj["5. Exchange Rate"]),
                "bid": float(rate_obj.get("8. Bid Price") or 0.0),
                "ask": float(rate_obj.get("9. Ask Price") or 0.0),
                "ts": time.time(),
                "status": "OK",
            }
    except Exception as ex:
        return {"provider": "Alpha Vantage", "price": None, "ts": time.time(), "status": f"ERROR: {type(ex).__name__}"}
    return None


def fetch_finnhub_quote(spec: InstrumentSpec) -> Optional[Dict[str, Any]]:
    key = get_secret("FINNHUB_API_KEY")
    if not key:
        return None
    try:
        sym = f"OANDA:{spec.symbol[:3]}_{spec.symbol[3:]}" if spec.category == "Forex" and len(spec.symbol) == 6 else spec.ticker
        r = httpx_get_with_retry("https://finnhub.io/api/v1/quote", params={"symbol": sym, "token": key}, timeout=6.0, retries=1)
        data = r.json()
        if data.get("c", 0) > 0:
            return {"provider": "Finnhub", "price": float(data["c"]), "ts": float(data.get("t") or time.time()), "status": "OK"}
    except Exception as ex:
        return {"provider": "Finnhub", "price": None, "ts": time.time(), "status": f"ERROR: {type(ex).__name__}"}
    return None


def fetch_fmp_quote(spec: InstrumentSpec) -> Optional[Dict[str, Any]]:
    key = get_secret("FMP_API_KEY")
    if not key:
        return None
    try:
        r = httpx_get_with_retry(f"https://financialmodelingprep.com/api/v3/quote/{spec.symbol}", params={"apikey": key}, timeout=6.0, retries=1)
        arr = r.json()
        if isinstance(arr, list) and arr and arr[0].get("price"):
            return {"provider": "FMP", "price": float(arr[0]["price"]), "ts": float(arr[0].get("timestamp") or time.time()), "status": "OK"}
    except Exception as ex:
        return {"provider": "FMP", "price": None, "ts": time.time(), "status": f"ERROR: {type(ex).__name__}"}
    return None


def compare_providers(spec: InstrumentSpec, primary_price: float) -> Dict[str, Any]:
    """Compare primary price against configured secondary providers to detect abnormal discrepancies."""
    quotes: List[Dict[str, Any]] = [{"provider": spec.source.upper(), "price": primary_price, "status": "OK"}]
    for fn in (fetch_twelvedata_quote, fetch_alphavantage_quote, fetch_finnhub_quote, fetch_fmp_quote):
        q = fn(spec)
        if q is not None:
            quotes.append(q)
    valid_prices = [q["price"] for q in quotes if q.get("price") and q["price"] > 0]
    max_dev_pct = 0.0
    discrepancy_detected = False
    if len(valid_prices) >= 2:
        med = float(np.median(valid_prices))
        max_dev_pct = max(abs(p - med) / med * 100.0 for p in valid_prices)
        discrepancy_detected = max_dev_pct > 0.75
    return {
        "quotes": quotes,
        "providers_checked": len(quotes),
        "valid_prices": len(valid_prices),
        "max_deviation_pct": round(max_dev_pct, 4),
        "discrepancy_detected": discrepancy_detected,
    }


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    d = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    d = d[d["close"] > 0].copy()
    d["high"] = np.maximum(d["high"], np.maximum(d["open"], d["close"]))
    d["low"] = np.minimum(d["low"], np.minimum(d["open"], d["close"]))
    return d.reset_index(drop=True)


def get_candles_with_provenance(
    spec: InstrumentSpec, tf: str, db: DatabaseManager, limit: int = 500
) -> Tuple[pd.DataFrame, SourceProvenance]:
    key = f"ohlcv:{spec.symbol}:{tf}"
    ttl = 3.0 if spec.source == "binance" else (25.0 if spec.source == "yf" else 1800.0)
    try:
        if spec.source == "binance":
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_binance_klines(spec.ticker, tf, limit)))
            prov = SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider="Binance Public API",
                source_url=f"https://api.binance.com/api/v3/klines?symbol={spec.ticker}&interval={tf}",
                status=DataStatus.CACHED if is_stale else DataStatus.LIVE,
                data_type="Exchange OHLCV + Taker Buy/Sell Volume",
                refresh_freq="Real-time WS / 3s REST",
                limitations=spec.note,
            )
        elif spec.source == "yf":
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_yf_klines(spec.ticker, tf)))
            prov = SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider="Yahoo Finance",
                source_url=f"https://finance.yahoo.com/quote/{spec.ticker}",
                status=DataStatus.CACHED if is_stale else DataStatus.DELAYED,
                data_type="Polled OHLCV (No Aggressor Volume)",
                refresh_freq="20-30s polled",
                limitations="Delayed feed; no tick-level bid/ask order flow.",
            )
        else:
            df, is_stale = ttl_cached(key, ttl, lambda: validate_ohlcv(fetch_fred_csv_series(spec.ticker)))
            prov = SourceProvenance(
                component=f"Series ({spec.symbol})",
                provider="Federal Reserve Economic Data (FRED)",
                source_url=f"https://fred.stlouisfed.org/series/{spec.ticker}",
                status=DataStatus.CACHED if is_stale else DataStatus.HISTORICAL,
                data_type="Daily Official Yield Series",
                refresh_freq="Daily",
                limitations="Daily close only; intraday timeframes not applicable.",
            )
        db.save_candles(spec.symbol, tf, df)
        return df, prov
    except Exception as ex:
        cached_df = db.load_candles(spec.symbol, tf, limit)
        db.log_event(spec.source, "ERROR", str(ex))
        if cached_df is not None and not cached_df.empty:
            return cached_df, SourceProvenance(
                component=f"OHLCV ({spec.symbol} {tf})",
                provider=spec.source.upper(),
                source_url="",
                status=DataStatus.CACHED,
                data_type="SQLite Fallback Cache",
                refresh_freq="Paused (Upstream Error)",
                limitations="Showing last persisted SQLite candles.",
                error=str(ex),
            )
        return pd.DataFrame(), SourceProvenance(
            component=f"OHLCV ({spec.symbol} {tf})",
            provider=spec.source.upper(),
            source_url="",
            status=DataStatus.UNAVAILABLE,
            data_type="None",
            refresh_freq="n/a",
            error=str(ex),
        )


def apply_live_tick(df: pd.DataFrame, price: Optional[float], tf_sec: int, now: Optional[float] = None) -> pd.DataFrame:
    if price is None or df is None or df.empty:
        return df
    d = df.copy()
    now = now or time.time()
    last_open = d["time"].iloc[-1].timestamp()
    if now >= last_open + tf_sec and tf_sec < 2_000_000:
        t = pd.to_datetime(int(now // tf_sec * tf_sec), unit="s", utc=True)
        row = {
            "time": t, "open": float(d["close"].iloc[-1]), "high": price, "low": price,
            "close": price, "volume": 0.0, "delta": 0.0 if d["delta"].notna().any() else np.nan,
        }
        d = pd.concat([d, pd.DataFrame([row])], ignore_index=True)
    else:
        idx = d.index[-1]
        d.loc[idx, "close"] = price
        d.loc[idx, "high"] = max(float(d.loc[idx, "high"]), price)
        d.loc[idx, "low"] = min(float(d.loc[idx, "low"]), price)
    return d


def fetch_macro_snapshot() -> Tuple[Dict[str, Optional[Dict[str, Any]]], SourceProvenance]:
    def _load():
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        if yf is None:
            return out
        for label, tk in MACRO_TICKERS.items():
            try:
                fi = yf.Ticker(tk).fast_info
                last = float(fi["last_price"])
                prev = float(fi["previous_close"])
                out[label] = {"last": last, "prev": prev, "chg": (last / prev - 1.0) * 100.0}
            except Exception:
                out[label] = None
        return out

    try:
        data, stale = ttl_cached("macro_snapshot", 60.0, _load)
        return data, SourceProvenance(
            component="Cross-Asset Macro",
            provider="Yahoo Finance",
            source_url="https://finance.yahoo.com",
            status=DataStatus.CACHED if stale else DataStatus.DELAYED,
            data_type="DXY, US10Y, VIX, GC=F, SPX, WTI",
            refresh_freq="60s",
        )
    except Exception as ex:
        return {}, SourceProvenance("Cross-Asset Macro", "Yahoo Finance", "", DataStatus.UNAVAILABLE, "Macro", "60s", error=str(ex))


def fetch_treasury_yield_curve() -> Tuple[Dict[str, Any], SourceProvenance]:
    ym = datetime.now(timezone.utc).strftime("%Y%m")
    url = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value_month={ym}"

    def _load():
        r = httpx_get_with_retry(url, timeout=8.0)
        root = ET.fromstring(r.text)
        entries = root.findall(".//{http://www.w3.org/2005/Atom}entry")
        if not entries:
            return {}
        props = entries[-1].find(".//{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties")
        if props is None:
            return {}
        out: Dict[str, Any] = {}
        mapping = {"BC_2YEAR": "2Y", "BC_5YEAR": "5Y", "BC_10YEAR": "10Y", "BC_30YEAR": "30Y", "NEW_DATE": "DATE"}
        for child in props:
            tag = child.tag.split("}")[-1]
            if tag in mapping and child.text:
                out[mapping[tag]] = child.text[:10] if tag == "NEW_DATE" else float(child.text)
        return out

    try:
        data, stale = ttl_cached("treasury_curve", 3600.0, _load)
        return data, SourceProvenance(
            component="US Treasury Yield Curve",
            provider="U.S. Department of the Treasury",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.HISTORICAL,
            data_type="Daily Par Yield Curve XML",
            refresh_freq="Daily",
        )
    except Exception as ex:
        return {}, SourceProvenance("US Treasury Yield Curve", "US Treasury", url, DataStatus.UNAVAILABLE, "XML", "Daily", error=str(ex))
