"""
No-lookahead Backtesting, Walk-Forward Analysis, and Out-of-Sample Calibration Engine.
Models spread, commission, and slippage explicitly.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from analysis.technical import compute_indicators


def _simulate_slice(
    d: pd.DataFrame, start_i: int, end_i: int,
    spread_bps: float, commission_bps: float, slippage_bps: float, threshold: float
) -> Dict[str, Any]:
    cost_pct = (spread_bps + commission_bps + slippage_bps) / 10000.0
    trades_r: List[float] = []
    rr_achieved: List[float] = []
    i = max(55, start_i)

    while i < end_i - 5:
        row = d.iloc[i]
        c, e20, e50, e200, rsi, atr = (
            float(row["close"]), float(row["ema20"]), float(row["ema50"]),
            float(row["ema200"]), float(row["rsi"]), float(row["atr"]),
        )
        if np.isnan(atr) or atr <= 0 or np.isnan(rsi):
            i += 1
            continue
        score = (15 if c > e50 else -15) + (15 if e20 > e50 else -15) + (10 if e50 > e200 else -10)
        score += 10 if 52 <= rsi <= 70 else (-10 if 30 <= rsi <= 48 else 0)
        if abs(score) < threshold:
            i += 1
            continue

        side = 1 if score > 0 else -1
        entry = c * (1.0 + side * cost_pct)
        sl_d = 1.5 * atr
        sl = entry - side * sl_d
        tp = entry + side * 2.0 * sl_d

        exit_r = 0.0
        j = i + 1
        while j < end_i:
            hi_j, lo_j = float(d.iloc[j]["high"]), float(d.iloc[j]["low"])
            if side > 0:
                if lo_j <= sl:
                    exit_r = -1.0 - (cost_pct * entry / sl_d)
                    break
                if hi_j >= tp:
                    exit_r = 2.0 - (cost_pct * entry / sl_d)
                    break
            else:
                if hi_j >= sl:
                    exit_r = -1.0 - (cost_pct * entry / sl_d)
                    break
                if lo_j <= tp:
                    exit_r = 2.0 - (cost_pct * entry / sl_d)
                    break
            j += 1
        else:
            exit_r = ((float(d.iloc[end_i - 1]["close"]) - entry) * side) / sl_d

        trades_r.append(exit_r)
        rr_achieved.append(exit_r)
        i = j + 1

    if not trades_r:
        return {
            "trades": 0, "win_rate": 0.0, "pf": 0.0, "expectancy": 0.0,
            "avg_r": 0.0, "max_dd_r": 0.0, "sharpe": 0.0,
            "max_win_streak": 0, "max_loss_streak": 0, "equity_r": [],
        }

    arr = np.array(trades_r)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else float(len(wins))
    sharpe = float(arr.mean() / arr.std() * np.sqrt(len(arr))) if arr.std() > 0 else 0.0

    mw = ml = cw = cl = 0
    for r in arr:
        if r > 0:
            cw += 1; cl = 0; mw = max(mw, cw)
        else:
            cl += 1; cw = 0; ml = max(ml, cl)

    return {
        "trades": len(arr),
        "win_rate": round(float(len(wins) / len(arr) * 100.0), 2),
        "pf": round(pf, 3),
        "expectancy": round(float(arr.mean()), 3),
        "avg_r": round(float(np.mean(rr_achieved)), 3),
        "max_dd_r": round(dd, 3),
        "sharpe": round(sharpe, 3),
        "max_win_streak": mw,
        "max_loss_streak": ml,
        "equity_r": [round(float(x), 3) for x in eq],
    }


def run_backtest(
    df: pd.DataFrame, spread_bps: float = 2.0, commission_bps: float = 0.5,
    slippage_bps: float = 1.0, is_split: float = 0.7, threshold: float = 30.0
) -> Dict[str, Any]:
    if df is None or len(df) < 120:
        return {"error": "Need at least 120 candles for In-Sample / Out-of-Sample backtest."}
    d = compute_indicators(df).reset_index(drop=True)
    split_idx = int(len(d) * is_split)
    return {
        "in_sample": _simulate_slice(d, 55, split_idx, spread_bps, commission_bps, slippage_bps, threshold),
        "out_of_sample": _simulate_slice(d, split_idx, len(d), spread_bps, commission_bps, slippage_bps, threshold),
    }


def run_walk_forward_backtest(
    df: pd.DataFrame, folds: int = 3, spread_bps: float = 2.0,
    commission_bps: float = 0.5, slippage_bps: float = 1.0, threshold: float = 30.0
) -> Dict[str, Any]:
    """Rolling walk-forward out-of-sample validation across multiple chronological folds."""
    if df is None or len(df) < 180:
        return {"error": "Need at least 180 candles for walk-forward analysis."}
    d = compute_indicators(df).reset_index(drop=True)
    n = len(d)
    step = (n - 60) // folds
    fold_results: List[Dict[str, Any]] = []
    for k in range(folds):
        s_idx = 60 + k * step
        e_idx = n if k == folds - 1 else (60 + (k + 1) * step)
        res = _simulate_slice(d, s_idx, e_idx, spread_bps, commission_bps, slippage_bps, threshold)
        res["fold"] = k + 1
        res["bars"] = f"{s_idx}..{e_idx}"
        fold_results.append(res)

    oos_trades = sum(f["trades"] for f in fold_results)
    avg_wr = float(np.mean([f["win_rate"] for f in fold_results if f["trades"] > 0])) if oos_trades else 0.0
    avg_exp = float(np.mean([f["expectancy"] for f in fold_results if f["trades"] > 0])) if oos_trades else 0.0
    return {
        "folds": fold_results,
        "total_oos_trades": oos_trades,
        "mean_oos_win_rate": round(avg_wr, 2),
        "mean_oos_expectancy_r": round(avg_exp, 3),
    }


def calibrate_probability(oos_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calibrate empirical probability from out-of-sample backtest results.
    Never treats an untested AI confidence score as a win probability.
    """
    trades = int(oos_metrics.get("trades", 0))
    if trades < 10:
        return {
            "calibrated": False,
            "empirical_win_prob": None,
            "sample_size": trades,
            "note": "Insufficient out-of-sample trades (<10) for statistical probability calibration.",
        }
    wr = float(oos_metrics.get("win_rate", 0.0)) / 100.0
    # Laplace-smoothed empirical probability
    smoothed = (wr * trades + 1.0) / (trades + 2.0)
    return {
        "calibrated": True,
        "empirical_win_prob": round(smoothed * 100.0, 1),
        "sample_size": trades,
        "note": f"Empirically calibrated on {trades} out-of-sample trades (Laplace-smoothed).",
    }
