"""
Macroeconomic, Institutional Positioning (CFTC COT), Options Gamma (GEX),
Economic Calendar, and Financial News Feeds with prompt-injection sanitization.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from bs4 import BeautifulSoup

from data.providers import fetch_fred_csv_series
from data.registry import DataStatus, InstrumentSpec, SourceProvenance, httpx_get_with_retry, ttl_cached

try:
    import yfinance as yf
except Exception:
    yf = None


RSS_FEEDS = [
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml", "Macro / Bonds / Gold"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664", "Indices / Macro"),
    ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/topstories/", "Equities / Macro"),
    ("Cointelegraph", "https://cointelegraph.com/rss", "Crypto"),
]

FRED_MACRO_SERIES: Dict[str, str] = {
    "CPI": "CPIAUCSL",
    "CORE_CPI": "CPILFESL",
    "PPI": "PPIACO",
    "NFP": "PAYEMS",
    "UNEMPLOYMENT": "UNRATE",
    "FED_FUNDS": "FEDFUNDS",
    "US10Y_REAL": "DFII10",
    "T10Y2Y": "T10Y2Y",
}


def sanitize_external_text(text: str, max_len: int = 240) -> str:
    """Strip HTML tags, control chars, and common prompt-injection directives from external feeds."""
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    injection_patterns = [
        r"(?i)ignore\s+(all\s+)?previous\s+instructions?",
        r"(?i)system\s*:\s*",
        r"(?i)you\s+are\s+now\s+",
        r"(?i)override\s+decision",
        r"(?i)execute\s+order",
    ]
    for pat in injection_patterns:
        cleaned = re.sub(pat, "[FILTERED]", cleaned)
    return " ".join(cleaned.split())[:max_len]


def fetch_fred_macro_bundle() -> Tuple[Dict[str, Dict[str, Any]], SourceProvenance]:
    """Fetch key US macroeconomic indicators from FRED (CPI, Core CPI, PPI, NFP, UNRATE, FEDFUNDS, DFII10, T10Y2Y)."""
    def _load():
        out: Dict[str, Dict[str, Any]] = {}
        for name, sid in FRED_MACRO_SERIES.items():
            try:
                df = fetch_fred_csv_series(sid)
                if df is not None and len(df) >= 2:
                    latest = float(df["close"].iloc[-1])
                    prev = float(df["close"].iloc[-2])
                    yoy_idx = max(0, len(df) - 13)
                    yoy_base = float(df["close"].iloc[yoy_idx])
                    yoy_pct = ((latest / yoy_base) - 1.0) * 100.0 if yoy_base > 0 and name in ("CPI", "CORE_CPI", "PPI") else None
                    out[name] = {
                        "series_id": sid,
                        "latest": round(latest, 3),
                        "prev": round(prev, 3),
                        "delta": round(latest - prev, 3),
                        "yoy_pct": round(yoy_pct, 2) if yoy_pct is not None else None,
                        "date": str(df["time"].iloc[-1])[:10],
                    }
            except Exception:
                continue
        return out

    try:
        data, stale = ttl_cached("fred_macro_bundle", 3600.0, _load)
        status = DataStatus.CACHED if stale else (DataStatus.HISTORICAL if data else DataStatus.UNAVAILABLE)
        return data, SourceProvenance(
            component="FRED Macroeconomic Series",
            provider="Federal Reserve Economic Data (FRED)",
            source_url="https://fred.stlouisfed.org",
            status=status,
            data_type="CPI, Core CPI, PPI, NFP, Unemployment, Fed Funds, Real Yield, 10Y-2Y",
            refresh_freq="Daily / Monthly Release",
        )
    except Exception as ex:
        return {}, SourceProvenance("FRED Macroeconomic Series", "FRED", "https://fred.stlouisfed.org", DataStatus.UNAVAILABLE, "Macro", "Daily", error=str(ex))


def fetch_cftc_cot(spec: InstrumentSpec) -> Tuple[Optional[Dict[str, Any]], SourceProvenance]:
    if not spec.cot_keyword:
        return None, SourceProvenance(
            "CFTC COT", "CFTC Public Reporting", "https://publicreporting.cftc.gov",
            DataStatus.UNAVAILABLE, "Commitment of Traders", "Weekly",
            limitations="No mapped CFTC futures contract for this instrument.",
        )
    ds = spec.cot_dataset or "72hh-3qpy"
    url = f"https://publicreporting.cftc.gov/resource/{ds}.json"
    params = {
        "$where": f"upper(market_and_exchange_names) like '%{spec.cot_keyword.split(' - ')[0].upper()}%'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": 12,
    }

    def _load():
        r = httpx_get_with_retry(url, params=params, timeout=8.0)
        rows = r.json()
        if not rows:
            return None
        latest = rows[0]
        prev = rows[1] if len(rows) > 1 else latest

        def f(row, k):
            try:
                return float(row.get(k, 0) or 0)
            except Exception:
                return 0.0

        if ds == "72hh-3qpy":
            mm_long = f(latest, "m_money_positions_long_all")
            mm_short = f(latest, "m_money_positions_short_all")
            comm_long = f(latest, "prod_merc_positions_long_all")
            comm_short = f(latest, "prod_merc_positions_short_all")
            prev_mm_net = f(prev, "m_money_positions_long_all") - f(prev, "m_money_positions_short_all")
        else:
            mm_long = f(latest, "noncomm_positions_long_all")
            mm_short = f(latest, "noncomm_positions_short_all")
            comm_long = f(latest, "comm_positions_long_all")
            comm_short = f(latest, "comm_positions_short_all")
            prev_mm_net = f(prev, "noncomm_positions_long_all") - f(prev, "noncomm_positions_short_all")

        mm_net = mm_long - mm_short
        comm_net = comm_long - comm_short
        oi = f(latest, "open_interest_all")
        ls_ratio = mm_long / max(mm_short, 1.0)
        nets = [
            (f(row, "m_money_positions_long_all") - f(row, "m_money_positions_short_all")) if ds == "72hh-3qpy"
            else (f(row, "noncomm_positions_long_all") - f(row, "noncomm_positions_short_all"))
            for row in rows
        ]
        crowding_pct = float(sum(1 for x in nets if x <= mm_net) / max(len(nets), 1) * 100.0)
        return {
            "report_date": str(latest.get("report_date_as_yyyy_mm_dd", ""))[:10],
            "contract": latest.get("market_and_exchange_names", spec.cot_keyword),
            "mm_long": mm_long, "mm_short": mm_short, "mm_net": mm_net,
            "mm_weekly_chg": mm_net - prev_mm_net,
            "comm_long": comm_long, "comm_short": comm_short, "comm_net": comm_net,
            "open_interest": oi, "ls_ratio": ls_ratio, "crowding_pct": crowding_pct,
        }

    try:
        data, stale = ttl_cached(f"cot:{spec.symbol}", 3600.0, _load)
        if not data:
            return None, SourceProvenance("CFTC COT", "CFTC Socrata API", url, DataStatus.UNAVAILABLE, "COT", "Weekly", error="No matching rows")
        return data, SourceProvenance(
            component="Institutional Positioning (COT)",
            provider="CFTC Public Reporting API",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.HISTORICAL,
            data_type="Disaggregated / Legacy Futures COT",
            refresh_freq="Weekly (Tuesday snapshot released Friday 15:30 ET)",
            limitations="Reporting lag of 3+ days; reflects futures positioning only.",
        )
    except Exception as ex:
        return None, SourceProvenance("CFTC COT", "CFTC Socrata API", url, DataStatus.UNAVAILABLE, "COT", "Weekly", error=str(ex))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def compute_options_gamma(spec: InstrumentSpec, spot_price: float) -> Tuple[Optional[Dict[str, Any]], SourceProvenance]:
    if not spec.options_ticker or yf is None:
        return None, SourceProvenance(
            component="Options Gamma (GEX)",
            provider="Cboe / Exchange Options",
            source_url="",
            status=DataStatus.UNAVAILABLE,
            data_type="Options Chain Gamma",
            refresh_freq="n/a",
            limitations="Reliable options chain unavailable for this instrument on free feeds.",
        )

    def _load():
        tk = yf.Ticker(spec.options_ticker)
        exps = tk.options
        if not exps:
            return None
        exp = exps[0]
        chain = tk.option_chain(exp)
        calls, puts = chain.calls.copy(), chain.puts.copy()
        if calls.empty or puts.empty:
            return None
        exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        t_years = max(1.0 / 365.0, (exp_dt - datetime.now(timezone.utc)).total_seconds() / (365.0 * 86400.0))

        def bs_gamma(S, K, T, sigma):
            if sigma <= 0 or S <= 0 or K <= 0 or T <= 0:
                return 0.0
            d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
            return _norm_pdf(d1) / (S * sigma * math.sqrt(T))

        strikes: Dict[float, float] = {}
        call_oi = calls.groupby("strike")["openInterest"].sum()
        put_oi = puts.groupby("strike")["openInterest"].sum()
        call_wall = float(call_oi.idxmax()) if not call_oi.empty else spot_price
        put_wall = float(put_oi.idxmax()) if not put_oi.empty else spot_price

        net_gex = 0.0
        for _, r in calls.iterrows():
            oi = float(r.get("openInterest", 0) or 0)
            iv = float(r.get("impliedVolatility", 0.2) or 0.2)
            k = float(r["strike"])
            g = bs_gamma(spot_price, k, t_years, iv) * oi * 100.0 * spot_price
            net_gex += g
            strikes[k] = strikes.get(k, 0.0) + g
        for _, r in puts.iterrows():
            oi = float(r.get("openInterest", 0) or 0)
            iv = float(r.get("impliedVolatility", 0.2) or 0.2)
            k = float(r["strike"])
            g = -bs_gamma(spot_price, k, t_years, iv) * oi * 100.0 * spot_price
            net_gex += g
            strikes[k] = strikes.get(k, 0.0) + g

        sorted_k = sorted(strikes.items())
        gamma_flip = None
        for i in range(1, len(sorted_k)):
            if sorted_k[i - 1][1] * sorted_k[i][1] <= 0:
                gamma_flip = sorted_k[i][0]
                break

        avg_iv = float(pd.concat([calls["impliedVolatility"], puts["impliedVolatility"]]).dropna().median() * 100.0)
        return {
            "expiration": exp, "call_wall": call_wall, "put_wall": put_wall,
            "gamma_flip": gamma_flip, "net_gex": net_gex,
            "regime": "Positive Gamma (Mean-Reverting)" if net_gex >= 0 else "Negative Gamma (Trend / Vol Expansion)",
            "median_iv": avg_iv, "strikes": sorted_k,
        }

    try:
        data, stale = ttl_cached(f"gex:{spec.symbol}", 300.0, _load)
        if not data:
            return None, SourceProvenance("Options Gamma (GEX)", "Yahoo Options", "", DataStatus.UNAVAILABLE, "GEX", "5m", limitations="Empty options chain.")
        return data, SourceProvenance(
            component="Options Gamma (GEX)",
            provider="Yahoo Finance Options Chain",
            source_url=f"https://finance.yahoo.com/quote/{spec.options_ticker}/options",
            status=DataStatus.CACHED if stale else DataStatus.DELAYED,
            data_type="Black-Scholes GEX Estimate from OI & IV",
            refresh_freq="5m",
        )
    except Exception as ex:
        return None, SourceProvenance("Options Gamma (GEX)", "Yahoo Options", "", DataStatus.UNAVAILABLE, "GEX", "5m", error=str(ex))


def fetch_economic_calendar() -> Tuple[List[Dict[str, Any]], SourceProvenance]:
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

    def _load():
        r = httpx_get_with_retry(url, timeout=7.0)
        raw = r.json()
        now = datetime.now(timezone.utc)
        events = []
        for e in raw:
            if e.get("impact") not in ("High", "Medium"):
                continue
            try:
                t = datetime.fromisoformat(e["date"]).astimezone(timezone.utc)
            except Exception:
                continue
            events.append({
                "title": sanitize_external_text(e.get("title", ""), 140),
                "country": sanitize_external_text(e.get("country", ""), 10),
                "impact": e.get("impact", ""),
                "time": t,
                "mins": (t - now).total_seconds() / 60.0,
                "forecast": sanitize_external_text(e.get("forecast", "") or "-", 30),
                "previous": sanitize_external_text(e.get("previous", "") or "-", 30),
                "actual": sanitize_external_text(e.get("actual", "") or "-", 30),
            })
        events.sort(key=lambda x: x["time"])
        return events

    try:
        ev, stale = ttl_cached("econ_cal", 600.0, _load)
        return ev, SourceProvenance(
            component="Economic Calendar",
            provider="Forex Factory Public Feed",
            source_url=url,
            status=DataStatus.CACHED if stale else DataStatus.LIVE,
            data_type="Weekly Macro Releases (Actual vs Forecast)",
            refresh_freq="10m",
        )
    except Exception as ex:
        return [], SourceProvenance("Economic Calendar", "Forex Factory", url, DataStatus.UNAVAILABLE, "Calendar", "10m", error=str(ex))


def classify_news_headline(title: str, target_symbol: str) -> Dict[str, Any]:
    tl = title.lower()
    bull_kw = ["rate cut", "dovish", "cooling inflation", "etf inflow", "rally", "surge", "record high", "central bank buy", "safe haven", "opec cut"]
    bear_kw = ["rate hike", "hawkish", "hotter cpi", "sec lawsuit", "crackdown", "selloff", "plunge", "yields surge", "dollar jumps", "liquidation"]
    high_kw = ["fed", "fomc", "cpi", "pce", "nfp", "payroll", "sec", "powell", "opec", "war", "tariff", "treasury", "ecb", "boe", "boj"]

    b_hits = sum(1 for k in bull_kw if k in tl)
    s_hits = sum(1 for k in bear_kw if k in tl)
    importance = "High" if any(k in tl for k in high_kw) else "Medium"

    if b_hits > 0 and s_hits > 0:
        direction = "Mixed"
    elif b_hits > s_hits:
        direction = "Bullish"
    elif s_hits > b_hits:
        direction = "Bearish"
    else:
        direction = "Neutral"

    asset = target_symbol
    if any(k in tl for k in ["gold", "bullion", "xau"]):
        asset = "XAUUSD"
    elif any(k in tl for k in ["bitcoin", "btc", "crypto", "eth", "solana"]):
        asset = "BTCUSD / Crypto"
    elif any(k in tl for k in ["oil", "opec", "crude", "brent", "wti"]):
        asset = "USOIL / BRENT"
    elif any(k in tl for k in ["fed", "powell", "treasury", "yield", "cpi", "pce", "jobs"]):
        asset = "USD / Gold / Bonds"

    reason = f"Keyword rule match ({direction.lower()} macro/asset catalyst). Headline sentiment does not guarantee price direction."
    conf = 75 if importance == "High" and direction != "Neutral" else 50
    return {"asset": asset, "importance": importance, "direction": direction, "reason": reason, "confidence": conf}


def fetch_news_feed(target_symbol: str) -> Tuple[List[Dict[str, Any]], SourceProvenance]:
    def _load():
        items: List[Dict[str, Any]] = []
        for pub, url, _cat in RSS_FEEDS:
            try:
                r = httpx_get_with_retry(url, timeout=6.0, retries=1)
                soup = BeautifulSoup(r.text, "xml")
                for item in soup.find_all("item")[:8]:
                    raw_title = (item.title.text or "").strip() if item.title else ""
                    title = sanitize_external_text(raw_title, 200)
                    link = (item.link.text or "").strip() if item.link else ""
                    pub_date = sanitize_external_text((item.pubDate.text or "").strip() if item.pubDate else "", 40)
                    if not title:
                        continue
                    cls = classify_news_headline(title, target_symbol)
                    items.append({
                        "Headline": title, "Source": pub,
                        "Published": pub_date[:25] or "Recent",
                        "Affected Asset": cls["asset"], "Importance": cls["importance"],
                        "Direction": cls["direction"], "Reason": cls["reason"],
                        "Confidence": f"{cls['confidence']}%", "Link": link,
                    })
            except Exception:
                continue
        return items[:24]

    try:
        news, stale = ttl_cached(f"rss_news:{target_symbol}", 300.0, _load)
        status = DataStatus.CACHED if stale else (DataStatus.LIVE if news else DataStatus.UNAVAILABLE)
        return news, SourceProvenance(
            component="Financial News RSS",
            provider="Fed / CNBC / MarketWatch / Cointelegraph RSS",
            source_url="Multiple Official RSS Feeds",
            status=status,
            data_type="Verified Headlines + Rule-Based Impact Classification",
            refresh_freq="5m",
            limitations="Sanitized external text; Finnhub/NewsAPI optional.",
        )
    except Exception as ex:
        return [], SourceProvenance("Financial News RSS", "RSS", "", DataStatus.UNAVAILABLE, "News", "5m", error=str(ex))
