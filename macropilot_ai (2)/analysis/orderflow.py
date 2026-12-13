"""
Volume Profile, Real Exchange Order Flow, Footprint, and Imbalance Engine.
Never fabricates institutional order flow when delta data is unavailable.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_volume_profile(d: pd.DataFrame, bins: int = 48, window: int = 250) -> Optional[Dict[str, Any]]:
    if d is None or d.empty or d["volume"].sum() <= 0:
        return None
    w = d.tail(window)
    lo, hi = float(w["low"].min()), float(w["high"].max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for h_, l_, v_ in zip(w["high"].values, w["low"].values, w["volume"].values):
        a = max(0, int(np.searchsorted(edges, l_, "right") - 1))
        b = min(bins - 1, int(np.searchsorted(edges, h_, "right") - 1))
        vol[a : b + 1] += v_ / max(1, b - a + 1)

    mid = (edges[:-1] + edges[1:]) / 2.0
    poc_idx = int(vol.argmax())
    tot = float(vol.sum())
    if tot <= 0:
        return None
    acc, a, b = float(vol[poc_idx]), poc_idx, poc_idx
    while acc < 0.70 * tot and (a > 0 or b < bins - 1):
        up = vol[b + 1] if b < bins - 1 else -1.0
        dn = vol[a - 1] if a > 0 else -1.0
        if up >= dn:
            b += 1
            acc += float(vol[b])
        else:
            a -= 1
            acc += float(vol[a])

    hvn = [float(mid[i]) for i in range(1, bins - 1)
           if vol[i] > vol[i - 1] and vol[i] >= vol[i + 1] and vol[i] > 0.60 * vol.max() and i != poc_idx][:3]
    lvn = [float(mid[i]) for i in range(1, bins - 1)
           if vol[i] < vol[i - 1] and vol[i] <= vol[i + 1] and vol[i] < 0.35 * vol.max()][:3]

    last_price = float(w["close"].iloc[-1])
    vah, val, poc = float(mid[b]), float(mid[a]), float(mid[poc_idx])
    if val <= last_price <= vah:
        state = "Acceptance inside Value Area (Rotation / Balance)"
    elif last_price > vah:
        state = "Acceptance above VAH (Bullish Imbalance)"
    else:
        state = "Acceptance below VAL (Bearish Imbalance)"

    return {
        "mid": mid, "vol": vol, "poc": poc, "vah": vah, "val": val,
        "hvn": hvn, "lvn": lvn, "step": float(edges[1] - edges[0]), "state": state,
    }


def analyze_order_flow(d: pd.DataFrame, feed_stats: Optional[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "available": False, "volume_type": "UNAVAILABLE", "pts": 0.0,
        "ratio10": 0.0, "div": None, "absorb": None, "cvd_last": 0.0,
    }
    if d is None or d.empty:
        return res
    has_delta = bool(d["delta"].notna().any())
    has_vol = bool((d["volume"] > 0).any())
    if not has_delta:
        res["volume_type"] = "POLLED_EXCHANGE_OR_TICK_VOLUME_ONLY" if has_vol else "NO_VOLUME"
        return res

    res["available"] = True
    res["volume_type"] = "ACTUAL_EXCHANGE_AGGRESSOR_VOLUME"
    r = d.tail(10)
    vs = float(r["volume"].sum())
    res["ratio10"] = float(r["delta"].sum() / vs) if vs > 0 else 0.0
    res["cvd_last"] = float(d["cvd"].iloc[-1])

    w = d.tail(20)
    if len(w) >= 10:
        last3 = w.tail(3)
        prev = w.iloc[:-3]
        if last3["high"].max() >= w["high"].max() and last3["cvd"].max() < prev["cvd"].max():
            res["div"] = "bear"
        elif last3["low"].min() <= w["low"].min() and last3["cvd"].min() > prev["cvd"].min():
            res["div"] = "bull"

    avgv = float(d["volume"].tail(20).mean())
    for k in range(1, 4):
        c = d.iloc[-k]
        atr_c = float(c["atr"]) if "atr" in c and not pd.isna(c["atr"]) else 1e-6
        if c["volume"] > 1.5 * avgv and (c["high"] - c["low"]) < 0.75 * atr_c and c["volume"] > 0:
            rt = float(c["delta"] / c["volume"])
            if rt < -0.20:
                res["absorb"] = "bull"
                break
            if rt > 0.20:
                res["absorb"] = "bear"
                break

    pts = float(np.clip(res["ratio10"] * 20.0, -6.0, 6.0))
    if feed_stats and feed_stats.get("60"):
        pts += float(np.clip(feed_stats["60"]["ratio"] * 14.0, -8.0, 8.0))
    pts += {"bull": 4.0, "bear": -4.0}.get(res["div"], 0.0)
    pts += {"bull": 4.0, "bear": -4.0}.get(res["absorb"], 0.0)
    res["pts"] = float(np.clip(pts, -20.0, 20.0))
    return res


def build_footprint(trades: List[Tuple[float, float, float, int]], bin_size: float, minutes: int = 12) -> Optional[pd.DataFrame]:
    if not trades:
        return None
    a = np.array(trades)
    start = (a[-1, 0] // 60) * 60 - (minutes - 1) * 60
    a = a[a[:, 0] >= start]
    if len(a) == 0:
        return None
    df = pd.DataFrame({
        "m": (a[:, 0] // 60 * 60).astype(int),
        "lvl": np.round(a[:, 1] / bin_size) * bin_size,
        "q": a[:, 2],
        "side": a[:, 3].astype(int),
    })
    g = df.groupby(["m", "lvl", "side"])["q"].sum().unstack("side", fill_value=0).reindex(columns=[1, -1], fill_value=0)
    g.columns = ["ask", "bid"]
    return g.reset_index()


def detect_stacked_imbalances(fp: Optional[pd.DataFrame], bin_size: float, ratio: float = 3.0, run: int = 3) -> List[Tuple[int, str, float, float]]:
    out = []
    if fp is None or fp.empty:
        return out
    for m, g in fp.groupby("m"):
        g = g.sort_values("lvl").reset_index(drop=True)
        buy_f = [False] * len(g)
        sell_f = [False] * len(g)
        for i in range(len(g)):
            if i > 0 and abs(g.lvl[i] - g.lvl[i - 1] - bin_size) < bin_size * 0.15:
                if g.ask[i] > 0 and g.ask[i] >= ratio * max(float(g.bid[i - 1]), 1e-12):
                    buy_f[i] = True
            if i < len(g) - 1 and abs(g.lvl[i + 1] - g.lvl[i] - bin_size) < bin_size * 0.15:
                if g.bid[i] > 0 and g.bid[i] >= ratio * max(float(g.ask[i + 1]), 1e-12):
                    sell_f[i] = True
        for flags, side in ((buy_f, "buy"), (sell_f, "sell")):
            i = 0
            while i < len(flags):
                if flags[i]:
                    j = i
                    while j + 1 < len(flags) and flags[j + 1]:
                        j += 1
                    if j - i + 1 >= run:
                        out.append((int(m), side, float(g.lvl[i]), float(g.lvl[j])))
                    i = j + 1
                else:
                    i += 1
    return out
