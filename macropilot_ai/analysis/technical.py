"""
Deterministic Quantitative Technical & SMC/ICT Analysis Engine.
All indicators and market-structure events are calculated in Python/NumPy/Pandas.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from database.db_manager import DatabaseManager
from data.providers import get_candles_with_provenance
from data.registry import InstrumentSpec


@dataclass
class SMCStructure:
    kind: str
    timeframe: str
    price_low: float
    price_high: float
    bar_idx: int
    timestamp: str
    status: str
    invalidation: float


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    d = df.copy()
    c, h, l = d["close"], d["high"], d["low"]

    for n in (9, 20, 50, 100, 200):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    d["sma20"] = c.rolling(20, min_periods=1).mean()
    d["sma50"] = c.rolling(50, min_periods=1).mean()
    d["sma200"] = c.rolling(200, min_periods=1).mean()

    delta_c = c.diff()
    up = delta_c.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta_c.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_safe = d["atr"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=d.index).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    bb_std = c.rolling(20, min_periods=1).std().fillna(0)
    d["bb_mid"] = d["sma20"]
    d["bb_up"] = d["bb_mid"] + 2.0 * bb_std
    d["bb_dn"] = d["bb_mid"] - 2.0 * bb_std

    tp = (h + l + c) / 3.0
    day = d["time"].dt.floor("D")
    vv = d["volume"].replace(0, np.nan)
    d["vwap"] = (tp * d["volume"]).groupby(day).cumsum() / vv.groupby(day).cumsum()

    d["roc10"] = c.pct_change(10) * 100.0
    d["vol_ann"] = c.pct_change().rolling(20, min_periods=5).std() * np.sqrt(252) * 100.0
    d["cvd"] = d["delta"].fillna(0.0).cumsum()
    return d


def compute_pivots_and_fib(d: pd.DataFrame) -> Dict[str, float]:
    if d is None or len(d) < 20:
        return {}
    recent = d.tail(min(100, len(d)))
    hi, lo, cl = float(recent["high"].max()), float(recent["low"].min()), float(recent["close"].iloc[-1])
    p = (hi + lo + cl) / 3.0
    rng = hi - lo
    return {
        "P": p, "R1": 2 * p - lo, "S1": 2 * p - hi,
        "R2": p + rng, "S2": p - rng,
        "swing_hi": hi, "swing_lo": lo,
        "fib_382": hi - 0.382 * rng,
        "fib_50": lo + 0.5 * rng,
        "fib_618": hi - 0.618 * rng,
        "fib_786": hi - 0.786 * rng,
    }


def find_confirmed_swings(d: pd.DataFrame, n: int = 3) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    hi, lo = d["high"].values, d["low"].values
    sh, sl = [], []
    for i in range(n, len(d) - n):
        wh = hi[i - n : i + n + 1]
        if hi[i] == wh.max() and int(np.argmax(wh)) == n:
            sh.append((i, float(hi[i])))
        wl = lo[i - n : i + n + 1]
        if lo[i] == wl.min() and int(np.argmin(wl)) == n:
            sl.append((i, float(lo[i])))
    return sh, sl


def label_swings(sh: List[Tuple[int, float]], sl: List[Tuple[int, float]]) -> List[Tuple[int, float, str, str]]:
    out = []
    for lst, kind in ((sh, "H"), (sl, "L")):
        for k, (i, p) in enumerate(lst):
            if k == 0:
                continue
            up = p > lst[k - 1][1]
            lbl = ("HH" if up else "LH") if kind == "H" else ("HL" if up else "LL")
            out.append((i, p, lbl, kind))
    return sorted(out)


def analyze_smc(d: pd.DataFrame, tf: str) -> Dict[str, Any]:
    if d is None or len(d) < 30:
        return {
            "trend": "range", "structures": [], "swings": [], "fvg_bull": [], "fvg_bear": [],
            "ob_bull": [], "ob_bear": [], "bsl": [], "ssl": [], "sweep": None, "pdh": None, "pdl": None,
            "sh": [], "sl": [], "struct": None, "ifvg": [], "breakers": [], "eqh": [], "eql": [],
            "daily_open": None, "eq_price": None,
        }

    atr = float(d["atr"].iloc[-1]) if not pd.isna(d["atr"].iloc[-1]) else float((d["high"] - d["low"]).mean())
    sh, sl = find_confirmed_swings(d, n=3)
    swings = label_swings(sh, sl)
    closes, highs, lows, opens = d["close"].values, d["high"].values, d["low"].values, d["open"].values
    times = d["time"].dt.strftime("%Y-%m-%d %H:%M").values

    trend = "range"
    if len(sh) >= 2 and len(sl) >= 2:
        hh, hl = sh[-1][1] > sh[-2][1], sl[-1][1] > sl[-2][1]
        trend = "bull" if (hh and hl) else "bear" if (not hh and not hl) else "range"

    struct_event = None
    cands = []
    if sh:
        seg = np.where(closes[sh[-1][0] + 1:] > sh[-1][1])[0]
        if len(seg):
            cands.append((int(sh[-1][0] + 1 + seg[0]), "up", sh[-1]))
    if sl:
        seg = np.where(closes[sl[-1][0] + 1:] < sl[-1][1])[0]
        if len(seg):
            cands.append((int(sl[-1][0] + 1 + seg[0]), "down", sl[-1]))
    if cands:
        b_idx, way, (origin_idx, lv) = max(cands)
        kind = ("BOS" if trend != "bear" else "CHoCH") if way == "up" else ("BOS" if trend != "bull" else "CHoCH")
        struct_event = {
            "event": f"{kind} {'up' if way == 'up' else 'down'}",
            "bars_ago": len(d) - 1 - b_idx,
            "break_idx": b_idx,
            "origin": origin_idx,
            "level": lv,
        }

    fvg_bull, fvg_bear, ifvg = [], [], []
    for i in range(2, len(d)):
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) > 0.1 * atr:
            lo_z, hi_z = float(highs[i - 2]), float(lows[i])
            if not bool((lows[i + 1:] <= lo_z).any()):
                fvg_bull.append((i - 2, lo_z, hi_z))
            elif (closes[i + 1:] < lo_z).any():
                ifvg.append(("iFVG_BEAR", i - 2, lo_z, hi_z))
        if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) > 0.1 * atr:
            lo_z, hi_z = float(highs[i]), float(lows[i - 2])
            if not bool((highs[i + 1:] >= hi_z).any()):
                fvg_bear.append((i - 2, lo_z, hi_z))
            elif (closes[i + 1:] > hi_z).any():
                ifvg.append(("iFVG_BULL", i - 2, lo_z, hi_z))

    ob_bull, ob_bear, breakers = [], [], []
    start = max(2, len(d) - 100)
    for i in range(start, len(d) - 1):
        rng = highs[i] - lows[i]
        if rng < 1.35 * atr:
            continue
        if closes[i] > opens[i] and (closes[i] - lows[i]) > 0.65 * rng:
            for j in range(i - 1, max(i - 6, 0), -1):
                if closes[j] < opens[j]:
                    if not (closes[i + 1:] < lows[j]).any():
                        ob_bull.append((j, float(lows[j]), float(highs[j])))
                    else:
                        breakers.append(("BREAKER_BEAR", j, float(lows[j]), float(highs[j])))
                    break
        if closes[i] < opens[i] and (highs[i] - closes[i]) > 0.65 * rng:
            for j in range(i - 1, max(i - 6, 0), -1):
                if closes[j] > opens[j]:
                    if not (closes[i + 1:] > highs[j]).any():
                        ob_bear.append((j, float(lows[j]), float(highs[j])))
                    else:
                        breakers.append(("BREAKER_BULL", j, float(lows[j]), float(highs[j])))
                    break

    bsl, ssl = sh[-4:], sl[-4:]
    sweep = None
    for k in range(1, 5):
        idx = len(d) - k
        if idx < 1:
            break
        for s_idx, p in bsl:
            if idx > s_idx and highs[idx] > p and closes[idx] < p:
                sweep = ("bear", p, k - 1)
                break
        if sweep:
            break
        for s_idx, p in ssl:
            if idx > s_idx and lows[idx] < p and closes[idx] > p:
                sweep = ("bull", p, k - 1)
                break
        if sweep:
            break

    eqh = [p for a, (_, p) in enumerate(bsl) for _, q in bsl[a + 1:] if abs(p - q) < 0.12 * atr]
    eql = [p for a, (_, p) in enumerate(ssl) for _, q in ssl[a + 1:] if abs(p - q) < 0.12 * atr]

    d_day = d.assign(_day=d["time"].dt.floor("D"))
    days = d_day["_day"].unique()
    pdh = pdl = daily_open = None
    if len(days) >= 2:
        prev_day = d_day[d_day["_day"] == days[-2]]
        curr_day = d_day[d_day["_day"] == days[-1]]
        pdh, pdl = float(prev_day["high"].max()), float(prev_day["low"].min())
        daily_open = float(curr_day["open"].iloc[0])

    eq_price = (max(p for _, p in sh[-2:]) + min(p for _, p in sl[-2:])) / 2.0 if (sh and sl) else None

    structures: List[SMCStructure] = []
    for idx, lo_z, hi_z in fvg_bull[-4:]:
        structures.append(SMCStructure("FVG_BULL", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", lo_z))
    for idx, lo_z, hi_z in fvg_bear[-4:]:
        structures.append(SMCStructure("FVG_BEAR", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", hi_z))
    for idx, lo_z, hi_z in ob_bull[-2:]:
        structures.append(SMCStructure("OB_BULL", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", lo_z))
    for idx, lo_z, hi_z in ob_bear[-2:]:
        structures.append(SMCStructure("OB_BEAR", tf, lo_z, hi_z, idx, times[idx], "CONFIRMED", hi_z))

    return {
        "trend": trend, "sh": sh, "sl": sl, "swings": swings, "struct": struct_event,
        "fvg_bull": fvg_bull[-4:], "fvg_bear": fvg_bear[-4:], "ifvg": ifvg[-3:],
        "ob_bull": ob_bull[-2:], "ob_bear": ob_bear[-2:], "breakers": breakers[-2:],
        "bsl": bsl, "ssl": ssl, "eqh": eqh, "eql": eql, "sweep": sweep,
        "pdh": pdh, "pdl": pdl, "daily_open": daily_open, "eq_price": eq_price,
        "structures": structures,
    }


def compute_mtf_bias_matrix(spec: InstrumentSpec, db: DatabaseManager) -> Dict[str, str]:
    tfs = ["15m", "1h", "4h", "1d", "1w"] if spec.source != "fred_csv" else ["1d"]
    out: Dict[str, str] = {}
    for tf in tfs:
        try:
            df, _ = get_candles_with_provenance(spec, tf, db, limit=220)
            if df is None or len(df) < 55:
                out[tf] = "N/A"
                continue
            ind = compute_indicators(df)
            last = ind.iloc[-1]
            c = float(last["close"])
            e20, e50, e200 = float(last["ema20"]), float(last["ema50"]), float(last["ema200"])
            if c > e50 and e20 > e50 and e50 > e200:
                out[tf] = "BULLISH"
            elif c < e50 and e20 < e50 and e50 < e200:
                out[tf] = "BEARISH"
            elif c > e50:
                out[tf] = "LEAN BULL"
            elif c < e50:
                out[tf] = "LEAN BEAR"
            else:
                out[tf] = "NEUTRAL"
        except Exception:
            out[tf] = "N/A"
    return out
