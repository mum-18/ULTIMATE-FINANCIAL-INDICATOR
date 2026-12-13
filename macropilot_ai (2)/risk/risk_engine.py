"""
Deterministic Risk Management & Position Sizing Engine.
Default analytical settings: 0.5% risk/trade, 2.0% max daily risk,
max 3 simultaneous hypothetical positions, minimum 1:2 reward/risk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from data.registry import InstrumentSpec


@dataclass
class RiskConfig:
    account_balance: float = 10_000.0
    risk_per_trade_pct: float = 0.5
    max_daily_risk_pct: float = 2.0
    max_simultaneous_positions: int = 3
    min_reward_risk: float = 2.0
    max_spread_atr_ratio: float = 0.25


CORRELATION_GROUPS: Dict[str, str] = {
    "EURUSD": "USD_INVERSE", "GBPUSD": "USD_INVERSE", "AUDUSD": "USD_INVERSE", "NZDUSD": "USD_INVERSE",
    "USDCHF": "USD_DIRECT", "USDJPY": "USD_DIRECT", "USDCAD": "USD_DIRECT",
    "XAUUSD": "PRECIOUS_METALS", "XAGUSD": "PRECIOUS_METALS",
    "USOIL": "ENERGY", "BRENT": "ENERGY", "NATGAS": "ENERGY",
    "BTCUSD": "CRYPTO", "ETHUSD": "CRYPTO", "SOLUSD": "CRYPTO",
}


def compute_risk_plan(cfg: RiskConfig, spec: InstrumentSpec, setup: Dict[str, Any]) -> Dict[str, Any]:
    risk_amt = cfg.account_balance * (cfg.risk_per_trade_pct / 100.0)
    max_daily_amt = cfg.account_balance * (cfg.max_daily_risk_pct / 100.0)
    dist = max(float(setup.get("risk_dist", 0.0)), 1e-9)
    units = risk_amt / dist
    lots = units / spec.contract_size if spec.contract_size > 0 else units
    side_dir = 1 if setup.get("decision") == "BUY" else -1
    be_price = float(setup.get("entry", 0.0)) + side_dir * 0.5 * dist
    return {
        "risk_amt": round(risk_amt, 2),
        "max_daily_amt": round(max_daily_amt, 2),
        "units": round(units, 4),
        "lots": round(lots, 4),
        "breakeven_trigger": round(be_price, spec.digits),
        "sl_distance": round(dist, spec.digits),
    }


def evaluate_risk_veto(
    cfg: RiskConfig,
    spec: InstrumentSpec,
    setup: Dict[str, Any],
    open_positions: List[Dict[str, Any]],
    spread: float = 0.0,
    data_is_stale: bool = False,
    news_risk: str = "",
) -> Dict[str, Any]:
    """Independent deterministic risk veto evaluation."""
    veto_reasons: List[str] = []
    warnings: List[str] = []

    decision = setup.get("decision", "NO TRADE")
    rr2 = float(setup.get("rr2", 0.0))
    atr = float(setup.get("atr", 0.0))
    sl = setup.get("sl")
    entry = setup.get("entry")

    if data_is_stale:
        veto_reasons.append("Critical market data is stale or unavailable.")
    if sl is None or entry is None or abs(float(entry) - float(sl)) <= 0:
        veto_reasons.append("Missing or invalid stop-loss distance.")
    if decision in ("BUY", "SELL") and rr2 < cfg.min_reward_risk:
        veto_reasons.append(f"Reward/Risk 1:{rr2:.2f} below minimum required 1:{cfg.min_reward_risk:.2f}.")
    if len(open_positions) >= cfg.max_simultaneous_positions and decision in ("BUY", "SELL"):
        veto_reasons.append(f"Maximum simultaneous hypothetical positions reached ({len(open_positions)}/{cfg.max_simultaneous_positions}).")

    # Daily risk exposure check
    open_risk_pct = len(open_positions) * cfg.risk_per_trade_pct
    if decision in ("BUY", "SELL") and (open_risk_pct + cfg.risk_per_trade_pct) > cfg.max_daily_risk_pct:
        veto_reasons.append(f"Projected daily risk ({open_risk_pct + cfg.risk_per_trade_pct:.2f}%) exceeds max daily risk ({cfg.max_daily_risk_pct:.2f}%).")

    # Correlation check
    grp = CORRELATION_GROUPS.get(spec.symbol)
    if grp:
        corr_matches = [p["symbol"] for p in open_positions if CORRELATION_GROUPS.get(p["symbol"]) == grp]
        if corr_matches:
            warnings.append(f"Correlated exposure in {grp}: {', '.join(corr_matches)}")

    if atr > 0 and spread > 0 and (spread / atr) > cfg.max_spread_atr_ratio:
        veto_reasons.append(f"Spread/ATR ratio ({spread / atr:.2f}) exceeds {cfg.max_spread_atr_ratio:.2f} threshold.")

    if news_risk:
        veto_reasons.append(f"High-impact news exposure: {news_risk}")

    return {
        "approved": len(veto_reasons) == 0 and decision in ("BUY", "SELL"),
        "veto": len(veto_reasons) > 0,
        "veto_reasons": veto_reasons,
        "warnings": warnings,
        "projected_daily_risk_pct": round(open_risk_pct + (cfg.risk_per_trade_pct if decision in ("BUY", "SELL") else 0.0), 2),
    }
