"""
Instrument registry, secrets helper, TTL cache, and HTTPX retry layer.
Never exposes API keys in logs or outputs.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

import httpx

try:
    import streamlit as st
except Exception:
    st = None


class DataStatus(str, Enum):
    LIVE = "LIVE"
    DELAYED = "DELAYED"
    CACHED = "CACHED"
    HISTORICAL = "HISTORICAL"
    ESTIMATED = "ESTIMATED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class SourceProvenance:
    component: str
    provider: str
    source_url: str
    status: DataStatus
    data_type: str
    refresh_freq: str
    timestamp: float = field(default_factory=time.time)
    limitations: str = ""
    error: str = ""

    def age_str(self) -> str:
        if not self.timestamp:
            return "n/a"
        diff = max(0.0, time.time() - self.timestamp)
        if diff < 60:
            return f"{diff:.0f}s ago"
        if diff < 3600:
            return f"{diff / 60:.1f}m ago"
        return f"{diff / 3600:.1f}h ago"


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    name: str
    category: str
    source: str    # "binance", "yf", "fred_csv"
    ticker: str
    digits: int
    fp_bin: float
    unit: str
    contract_size: float
    cot_keyword: str = ""
    cot_dataset: str = "72hh-3qpy"
    options_ticker: str = ""
    td_symbol: str = ""
    av_from: str = ""
    av_to: str = ""
    note: str = ""


INSTRUMENTS: Dict[str, InstrumentSpec] = {
    # Commodities
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD", name="Gold / US Dollar", category="Commodities",
        source="binance", ticker="PAXGUSDT", digits=2, fp_bin=1.0, unit="oz", contract_size=100.0,
        cot_keyword="GOLD - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy",
        td_symbol="XAU/USD", av_from="XAU", av_to="USD",
        note="Live ticks & real aggressor order flow via PAXG/USDT proxy on Binance; COMEX GC futures for COT.",
    ),
    "XAGUSD": InstrumentSpec(
        symbol="XAGUSD", name="Silver / US Dollar", category="Commodities",
        source="yf", ticker="SI=F", digits=3, fp_bin=0.05, unit="oz", contract_size=5000.0,
        cot_keyword="SILVER - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy",
        td_symbol="XAG/USD", av_from="XAG", av_to="USD",
        note="COMEX Silver Futures (SI=F) via Yahoo Finance (delayed).",
    ),
    "USOIL": InstrumentSpec(
        symbol="USOIL", name="WTI Crude Oil", category="Commodities",
        source="yf", ticker="CL=F", digits=2, fp_bin=0.10, unit="bbl", contract_size=1000.0,
        cot_keyword="CRUDE OIL, LIGHT SWEET", cot_dataset="72hh-3qpy",
        td_symbol="WTI/USD",
        note="NYMEX WTI Crude Oil Futures (CL=F) via Yahoo Finance (delayed).",
    ),
    "BRENT": InstrumentSpec(
        symbol="BRENT", name="Brent Crude Oil", category="Commodities",
        source="yf", ticker="BZ=F", digits=2, fp_bin=0.10, unit="bbl", contract_size=1000.0,
        cot_keyword="BRENT CRUDE OIL", cot_dataset="72hh-3qpy",
        td_symbol="BRENT/USD",
        note="ICE Brent Crude Oil Futures (BZ=F) via Yahoo Finance (delayed).",
    ),
    "NATGAS": InstrumentSpec(
        symbol="NATGAS", name="Natural Gas", category="Commodities",
        source="yf", ticker="NG=F", digits=3, fp_bin=0.01, unit="MMBtu", contract_size=10000.0,
        cot_keyword="NAT GAS NYME", cot_dataset="72hh-3qpy",
        td_symbol="NG/USD",
        note="Henry Hub Natural Gas Futures (NG=F) via Yahoo Finance (delayed).",
    ),
    "COPPER": InstrumentSpec(
        symbol="COPPER", name="Copper Futures", category="Commodities",
        source="yf", ticker="HG=F", digits=4, fp_bin=0.01, unit="lbs", contract_size=25000.0,
        cot_keyword="COPPER- #1 - COMMODITY EXCHANGE INC.", cot_dataset="72hh-3qpy",
        note="COMEX High-Grade Copper Futures (HG=F) via Yahoo Finance (delayed).",
    ),
    # Forex Majors & Crosses
    "EURUSD": InstrumentSpec(
        symbol="EURUSD", name="Euro / US Dollar", category="Forex",
        source="yf", ticker="EURUSD=X", digits=5, fp_bin=0.0005, unit="EUR", contract_size=100000.0,
        cot_keyword="EURO FX - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="EUR/USD", av_from="EUR", av_to="USD",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage (polled/delayed).",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD", name="British Pound / USD", category="Forex",
        source="yf", ticker="GBPUSD=X", digits=5, fp_bin=0.0005, unit="GBP", contract_size=100000.0,
        cot_keyword="BRITISH POUND - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="GBP/USD", av_from="GBP", av_to="USD",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "USDJPY": InstrumentSpec(
        symbol="USDJPY", name="US Dollar / Japanese Yen", category="Forex",
        source="yf", ticker="USDJPY=X", digits=3, fp_bin=0.05, unit="USD", contract_size=100000.0,
        cot_keyword="JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="USD/JPY", av_from="USD", av_to="JPY",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "USDCHF": InstrumentSpec(
        symbol="USDCHF", name="US Dollar / Swiss Franc", category="Forex",
        source="yf", ticker="USDCHF=X", digits=5, fp_bin=0.0005, unit="USD", contract_size=100000.0,
        cot_keyword="SWISS FRANC - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="USD/CHF", av_from="USD", av_to="CHF",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "AUDUSD": InstrumentSpec(
        symbol="AUDUSD", name="Australian Dollar / USD", category="Forex",
        source="yf", ticker="AUDUSD=X", digits=5, fp_bin=0.0005, unit="AUD", contract_size=100000.0,
        cot_keyword="AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="AUD/USD", av_from="AUD", av_to="USD",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "NZDUSD": InstrumentSpec(
        symbol="NZDUSD", name="New Zealand Dollar / USD", category="Forex",
        source="yf", ticker="NZDUSD=X", digits=5, fp_bin=0.0005, unit="NZD", contract_size=100000.0,
        cot_keyword="NZ DOLLAR - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="NZD/USD", av_from="NZD", av_to="USD",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "USDCAD": InstrumentSpec(
        symbol="USDCAD", name="US Dollar / Canadian Dollar", category="Forex",
        source="yf", ticker="USDCAD=X", digits=5, fp_bin=0.0005, unit="USD", contract_size=100000.0,
        cot_keyword="CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="USD/CAD", av_from="USD", av_to="CAD",
        note="Spot FX rate via Yahoo Finance / Twelve Data / Alpha Vantage.",
    ),
    "EURGBP": InstrumentSpec(
        symbol="EURGBP", name="Euro / British Pound", category="Forex",
        source="yf", ticker="EURGBP=X", digits=5, fp_bin=0.0005, unit="EUR", contract_size=100000.0,
        td_symbol="EUR/GBP", av_from="EUR", av_to="GBP",
        note="Spot FX cross rate via Yahoo Finance (delayed).",
    ),
    "EURJPY": InstrumentSpec(
        symbol="EURJPY", name="Euro / Japanese Yen", category="Forex",
        source="yf", ticker="EURJPY=X", digits=3, fp_bin=0.05, unit="EUR", contract_size=100000.0,
        td_symbol="EUR/JPY", av_from="EUR", av_to="JPY",
        note="Spot FX cross rate via Yahoo Finance (delayed).",
    ),
    "DXY": InstrumentSpec(
        symbol="DXY", name="US Dollar Index", category="Forex",
        source="yf", ticker="DX-Y.NYB", digits=3, fp_bin=0.05, unit="idx", contract_size=1000.0,
        cot_keyword="U.S. DOLLAR INDEX - ICE FUTURES U.S.", cot_dataset="6dca-aqww",
        note="ICE US Dollar Index via Yahoo Finance (delayed).",
    ),
    # Crypto
    "BTCUSD": InstrumentSpec(
        symbol="BTCUSD", name="Bitcoin / US Dollar", category="Crypto",
        source="binance", ticker="BTCUSDT", digits=2, fp_bin=10.0, unit="BTC", contract_size=1.0,
        cot_keyword="BITCOIN - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="BTC/USD",
        note="Live Binance BTC/USDT WebSocket trades with genuine aggressor flags.",
    ),
    "ETHUSD": InstrumentSpec(
        symbol="ETHUSD", name="Ethereum / US Dollar", category="Crypto",
        source="binance", ticker="ETHUSDT", digits=2, fp_bin=1.0, unit="ETH", contract_size=1.0,
        cot_keyword="ETHER CASH SETTLED - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        td_symbol="ETH/USD",
        note="Live Binance ETH/USDT WebSocket trades.",
    ),
    "SOLUSD": InstrumentSpec(
        symbol="SOLUSD", name="Solana / US Dollar", category="Crypto",
        source="binance", ticker="SOLUSDT", digits=2, fp_bin=0.25, unit="SOL", contract_size=1.0,
        td_symbol="SOL/USD",
        note="Live Binance SOL/USDT WebSocket trades.",
    ),
    # Indices & Bonds
    "SPX": InstrumentSpec(
        symbol="SPX", name="S&P 500 Index", category="Indices",
        source="yf", ticker="^GSPC", digits=2, fp_bin=2.0, unit="idx", contract_size=50.0,
        cot_keyword="E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE", cot_dataset="6dca-aqww",
        options_ticker="^SPX",
        note="S&P 500 Index via Yahoo Finance (delayed).",
    ),
    "VIX": InstrumentSpec(
        symbol="VIX", name="Cboe Volatility Index", category="Indices",
        source="yf", ticker="^VIX", digits=2, fp_bin=0.25, unit="vol", contract_size=1000.0,
        cot_keyword="VIX FUTURES - CBOE FUTURES EXCHANGE", cot_dataset="6dca-aqww",
        note="Cboe VIX via Yahoo Finance (delayed).",
    ),
    "US10Y": InstrumentSpec(
        symbol="US10Y", name="US 10-Year Treasury Yield", category="Bonds",
        source="yf", ticker="^TNX", digits=3, fp_bin=0.01, unit="%", contract_size=1.0,
        cot_keyword="UST 10Y NOTE - CHICAGO BOARD OF TRADE", cot_dataset="6dca-aqww",
        note="Cboe 10-Year Treasury Note Yield (^TNX) via Yahoo Finance (delayed).",
    ),
    "US10Y_REAL": InstrumentSpec(
        symbol="US10Y_REAL", name="US 10Y Real Yield (TIPS)", category="Bonds",
        source="fred_csv", ticker="DFII10", digits=2, fp_bin=0.01, unit="%", contract_size=1.0,
        note="10-Year Treasury Inflation-Indexed Security (DFII10) from FRED (daily historical).",
    ),
}

TIMEFRAMES: Dict[str, int] = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800, "1M": 2592000,
}

YF_INTERVAL_MAP: Dict[str, Tuple[str, str]] = {
    "1m": ("1m", "2d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "5d"),
    "30m": ("30m", "1mo"),
    "1h": ("60m", "3mo"),
    "4h": ("60m", "6mo"),
    "1d": ("1d", "2y"),
    "1w": ("1wk", "5y"),
    "1M": ("1mo", "10y"),
}

MACRO_TICKERS: Dict[str, str] = {
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
    "GOLD_FUT": "GC=F",
    "SPX": "^GSPC",
    "WTI": "CL=F",
}


def get_secret(key: str, default: str = "") -> str:
    """Safely read configuration from environment variables or Streamlit secrets."""
    val = os.environ.get(key, "")
    if val:
        return val
    try:
        if st is not None and hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


_mem_cache: Dict[str, Tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def ttl_cached(key: str, ttl: float, fn: Callable[[], Any], allow_stale: bool = True) -> Tuple[Any, bool]:
    """Returns (value, is_stale). Refreshes on expiry; returns stale on transient error if allowed."""
    now = time.time()
    with _cache_lock:
        entry = _mem_cache.get(key)
        if entry and (now - entry[0]) < ttl:
            return entry[1], False
    try:
        val = fn()
        with _cache_lock:
            _mem_cache[key] = (now, val)
        return val, False
    except Exception:
        with _cache_lock:
            entry = _mem_cache.get(key)
        if allow_stale and entry is not None:
            return entry[1], True
        raise


def httpx_get_with_retry(
    url: str, params: Optional[dict] = None, headers: Optional[dict] = None,
    timeout: float = 8.0, retries: int = 2
) -> httpx.Response:
    """HTTPX GET with exponential backoff and rate-limit (429) handling."""
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url, params=params, headers=headers)
                if resp.status_code == 429:
                    time.sleep(min(4.0, 0.8 * (attempt + 1)))
                    continue
                resp.raise_for_status()
                return resp
        except Exception as ex:
            last_err = ex
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"HTTPX GET failed for {url.split('?')[0]}: {type(last_err).__name__}")
