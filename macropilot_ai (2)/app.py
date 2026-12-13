"""
MACROPILOT AI — AUTONOMOUS MULTI-AGENT FINANCIAL INTELLIGENCE PLATFORM
Launch: streamlit run app.py

Analytical & Decision-Support Platform Only:
- 12 Independent Specialized AI Agents (Stage A -> E + Continuous Monitoring)
- No broker connections, no MT5, no automated order execution.
- Live Binance WS/REST order flow where genuinely available; explicit DELAYED/HISTORICAL
  attribution for Yahoo Finance, FRED, US Treasury, and CFTC COT feeds.
"""
from __future__ import annotations

import os
import sys
_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from analysis.backtester import calibrate_probability, run_backtest, run_walk_forward_backtest
from analysis.orderflow import build_footprint, detect_stacked_imbalances
from analysis.technical import analyze_smc, compute_indicators
from data.providers import BinanceLiveFeed, OrderBookHeatmapTracker, TickDBLiveFeed
from data.registry import INSTRUMENTS, TIMEFRAMES, get_secret
from database.db_manager import DB_PATH, DatabaseManager
from llm.multi_provider import MultiProviderLLMClient
from risk.risk_engine import RiskConfig
from workflow import MacroPilotWorkflow

APP_TITLE = "MACROPILOT AI · MULTI-AGENT TERMINAL"
C_BG = "#0B1016"
C_PANEL = "#121922"
C_BORDER = "#22303F"
C_TEXT = "#E6EDF3"
C_MUTED = "#8A9AA8"
C_BUY = "#2BC48A"
C_SELL = "#F0605D"
C_WARN = "#E3B341"
C_INFO = "#58A6FF"
C_PURPLE = "#C792EA"

NAV_PAGES = [
    "1. Executive Dashboard",
    "2. Live Forex",
    "3. Commodities",
    "4. Macroeconomic Intelligence",
    "5. Technical Analysis",
    "6. Order Flow",
    "7. Market Sentiment",
    "8. AI Trading Setups",
    "9. Reversal Detection",
    "10. Profit Protection",
    "11. Risk Management",
    "12. Multi-Agent Command Center",
    "13. Multi-LLM Consensus",
    "14. News Intelligence",
    "15. Backtesting",
    "16. Performance Analytics",
    "17. Data Provider Health",
    "18. Application Settings",
]


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager(DB_PATH)


@st.cache_resource
def get_workflow() -> MacroPilotWorkflow:
    return MacroPilotWorkflow(DB_PATH)


@st.cache_resource
def get_live_feed() -> BinanceLiveFeed:
    syms = [s.ticker for s in INSTRUMENTS.values() if s.source == "binance"]
    return BinanceLiveFeed(syms, autostart=True)


@st.cache_resource
def get_tickdb_feed() -> TickDBLiveFeed:
    return TickDBLiveFeed(["XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSDT", "ETHUSDT"], autostart=True)


@st.cache_resource
def get_heatmap_tracker() -> OrderBookHeatmapTracker:
    return OrderBookHeatmapTracker(max_snapshots=40)


def inject_css() -> None:
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');
    html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}
    .stApp {{ background: {C_BG}; color: {C_TEXT}; }}
    .block-container {{ padding-top: 1rem; padding-bottom: 1.2rem; max-width: 1750px; }}
    section[data-testid="stSidebar"] {{ background: {C_PANEL}; border-right: 1px solid {C_BORDER}; }}
    .mono {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
    .panel {{ background:{C_PANEL}; border:1px solid {C_BORDER}; border-radius:6px; padding:12px 14px; margin-bottom:10px; }}
    .badge {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:600; }}
    .topbar {{
        display:flex; gap:18px; align-items:center; justify-content:space-between; flex-wrap:wrap;
        padding:10px 16px; background:{C_PANEL}; border:1px solid {C_BORDER}; border-radius:6px; margin-bottom:12px;
    }}
    </style>
    """, unsafe_allow_html=True)


def build_chart(d: pd.DataFrame, symbol: str, tf: str, height: int = 600) -> go.Figure:
    spec = INSTRUMENTS[symbol]
    v = d.tail(140).copy()
    x = v["time"].dt.tz_localize(None)
    smc = analyze_smc(v.reset_index(drop=True), tf)
    flow_ok = bool(v["delta"].notna().any())

    rows = 3 if flow_ok else 2
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.64, 0.16, 0.20] if flow_ok else [0.78, 0.22],
        specs=[[{}], [{}], [{"secondary_y": True}]][:rows],
    )
    fig.add_trace(
        go.Candlestick(
            x=x, open=v["open"], high=v["high"], low=v["low"], close=v["close"], name="OHLC",
            increasing_line_color=C_BUY, decreasing_line_color=C_SELL,
            increasing_fillcolor=C_BUY, decreasing_fillcolor=C_SELL,
        ),
        row=1, col=1,
    )
    for col, clr, lbl in (("ema20", C_INFO, "EMA20"), ("ema50", C_PURPLE, "EMA50"), ("ema200", "#E6EDF3", "EMA200")):
        if col in v:
            fig.add_trace(go.Scatter(x=x, y=v[col], name=lbl, line=dict(width=1.1, color=clr)), row=1, col=1)

    vol_colors = np.where(v["close"] >= v["open"], C_BUY, C_SELL)
    fig.add_trace(go.Bar(x=x, y=v["volume"], marker_color=vol_colors, opacity=0.55, name="Volume"), row=2, col=1)

    if flow_ok:
        fig.add_trace(go.Bar(x=x, y=v["delta"], marker_color=np.where(v["delta"] >= 0, C_BUY, C_SELL), name="Delta"), row=3, col=1)
        fig.add_trace(go.Scatter(x=x, y=v["cvd"] - v["cvd"].iloc[0], name="CVD", line=dict(color=C_WARN, width=1.4)), row=3, col=1, secondary_y=True)

    fig.update_layout(
        height=height, margin=dict(l=8, r=60, t=10, b=8),
        paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color=C_TEXT),
        xaxis_rangeslider_visible=False, showlegend=False, hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=C_BORDER)
    fig.update_yaxes(gridcolor="#18222D", linecolor=C_BORDER, side="right")
    return fig


def render_app() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide", initial_sidebar_state="expanded")
    inject_css()

    db = get_db()
    wf = get_workflow()
    feed = get_live_feed()
    tickdb = get_tickdb_feed()
    heatmap_tracker = get_heatmap_tracker()

    with st.sidebar:
        st.markdown("### MACROPILOT AI")
        st.caption("Autonomous Multi-Agent Financial Intelligence (No Broker / No Execution)")
        page = st.radio("Navigation", NAV_PAGES, index=0)

        st.markdown("---")
        symbol = st.selectbox("Primary Instrument", list(INSTRUMENTS.keys()), format_func=lambda k: f"{k} · {INSTRUMENTS[k].name}")
        tf = st.select_slider("Timeframe", list(TIMEFRAMES.keys()), value="15m")
        enable_llm = st.checkbox("Enable Multi-LLM Critics (Stage D)", value=True)

        with st.expander("Risk Parameters", expanded=False):
            bal = st.number_input("Analytical Account ($)", 100.0, 10_000_000.0, 10_000.0, 500.0)
            rpt = st.slider("Risk per Trade (%)", 0.1, 3.0, 0.5, 0.1)
            mdr = st.slider("Max Daily Risk (%)", 0.5, 10.0, 2.0, 0.5)
            max_pos = st.slider("Max Hypothetical Positions", 1, 10, 3)
            min_rr = st.slider("Min Reward/Risk", 1.0, 5.0, 2.0, 0.25)

        run_all = st.button("Run All Workflow (Stages A–E)", type="primary", use_container_width=True)
        auto_monitor = st.checkbox("Stage F Continuous Monitoring", value=False)
        refresh_sec = st.select_slider("Monitor Interval (s)", [5, 10, 30, 60], value=30) if auto_monitor else None

    risk_cfg = RiskConfig(
        account_balance=bal, risk_per_trade_pct=rpt, max_daily_risk_pct=mdr,
        max_simultaneous_positions=max_pos, min_reward_risk=min_rr,
    )

    state_key = f"wf_run:{symbol}:{tf}"
    if run_all or state_key not in st.session_state:
        with st.spinner(f"Running 12-agent workflow for {symbol} ({tf})..."):
            st.session_state[state_key] = wf.execute(
                symbol=symbol, timeframe=tf, risk_config=risk_cfg, enable_llm=enable_llm,
                extra_context={"live_feed": feed, "tickdb_feed": tickdb},
            )

    bundle = st.session_state[state_key]
    summary = bundle["summary"]
    results = bundle["results"]
    conflicts = bundle["conflicts"]
    ctx = bundle["context"]

    md = results["MarketDataAgent"].output if "MarketDataAgent" in results else {}
    sup = results["SupervisorAgent"].output if "SupervisorAgent" in results else {}
    strat = results["StrategyAgent"].output if "StrategyAgent" in results else {}
    tech = results["TechnicalAgent"].output if "TechnicalAgent" in results else {}
    macro = results["MacroAgent"].output if "MacroAgent" in results else {}
    of = results["OrderFlowAgent"].output if "OrderFlowAgent" in results else {}
    sent = results["SentimentAgent"].output if "SentimentAgent" in results else {}
    rev = results["ReversalAgent"].output if "ReversalAgent" in results else {}
    pp = results["ProfitProtectionAgent"].output if "ProfitProtectionAgent" in results else {}
    risk = results["RiskAgent"].output if "RiskAgent" in results else {}
    news = results["NewsAgent"].output if "NewsAgent" in results else {}
    llm_rev = results["LLMReviewAgent"].output if "LLMReviewAgent" in results else {}

    # Top Bar
    dec = sup.get("decision", "NO TRADE")
    dec_clr = C_BUY if "BUY" in dec else (C_SELL if ("SELL" in dec or "REJECT" in dec or "EXIT" in dec) else C_WARN)
    st.markdown(f"""
    <div class="topbar">
        <div>
            <div style="font-size:11px;color:{C_MUTED}">SUPERVISOR DECISION · {symbol} ({tf})</div>
            <div class="mono" style="font-size:22px;font-weight:700;color:{dec_clr}">{dec}</div>
        </div>
        <div><div style="font-size:11px;color:{C_MUTED}">Price</div><div class="mono" style="font-size:18px">{md.get('current_price', '-')}</div></div>
        <div><div style="font-size:11px;color:{C_MUTED}">Feed Status</div><div class="mono">{md.get('feed_status', '-')} ({md.get('provider', '-')})</div></div>
        <div><div style="font-size:11px;color:{C_MUTED}">Session</div><div>{md.get('session', '-')}</div></div>
        <div><div style="font-size:11px;color:{C_MUTED}">Workflow Time</div><div class="mono">{summary.get('duration_ms', 0):.0f} ms</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- PAGE ROUTING ----------------
    if page == "1. Executive Dashboard":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Supervisor Decision", dec)
        c2.metric("Strategy Score", f"{strat.get('score', 0):+.1f}/100")
        c3.metric("Reversal Warning", rev.get("warning_level", "NONE"))
        c4.metric("Risk Gate", "APPROVED" if risk.get("approved") else "VETOED / WAIT")

        st.info(f"**Supervisor Rationale:** {sup.get('explanation', '')}")
        if conflicts:
            st.warning("**Cross-Agent Conflicts Detected:** " + " | ".join(conflicts))

        ind_df = ctx.get("indicators_df")
        if ind_df is not None and not ind_df.empty:
            st.plotly_chart(build_chart(ind_df, symbol, tf, height=560), use_container_width=True)

    elif page == "2. Live Forex":
        st.subheader("Live / Delayed Forex Monitor")
        fx_syms = [k for k, v in INSTRUMENTS.items() if v.category == "Forex"]
        rows = []
        for s in fx_syms:
            r_df, prov = wf.engine.registry.get("MarketDataAgent").__class__, None
            q = tickdb.get_quote(s)
            rows.append({
                "Pair": s, "Name": INSTRUMENTS[s].name,
                "TickDB Live": q["last"] if q else "Polled YF/TD",
                "Spread": q["spread"] if q else "N/A",
                "Note": INSTRUMENTS[s].note,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    elif page == "3. Commodities":
        st.subheader("Commodities Intelligence (Gold, Silver, WTI, Brent, Natural Gas, Copper)")
        comm_syms = [k for k, v in INSTRUMENTS.items() if v.category == "Commodities"]
        st.dataframe(pd.DataFrame([
            {"Symbol": s, "Name": INSTRUMENTS[s].name, "Source": INSTRUMENTS[s].source.upper(), "Note": INSTRUMENTS[s].note}
            for s in comm_syms
        ]), hide_index=True, use_container_width=True)

    elif page == "4. Macroeconomic Intelligence":
        st.subheader("Agent 2 — Macroeconomic Intelligence Report")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fundamental Bias", macro.get("fundamental_bias", "-"))
        m2.metric("USD Strength", macro.get("usd_strength", "-"))
        m3.metric("Gold Macro Bias", macro.get("gold_macro_bias", "-"))
        m4.metric("10Y-2Y Spread", f"{macro.get('yield_curve_2s10s', 'N/A')}")
        st.write("**Rate Expectations:**", macro.get("rate_expectations", "-"))
        st.write("**Key Macro Drivers:**")
        for drv in macro.get("drivers", []):
            st.write(f"- {drv}")
        if macro.get("fred_indicators"):
            st.dataframe(pd.DataFrame.from_dict(macro["fred_indicators"], orient="index"), use_container_width=True)

    elif page == "5. Technical Analysis":
        st.subheader("Agent 3 — Quantitative Technical & SMC Analysis")
        st.json({"trend": tech.get("trend"), "momentum": tech.get("momentum"), "volatility": tech.get("volatility_state"), "mtf_bias": tech.get("mtf_bias")})
        st.write("**Indicators:**", tech.get("indicators", {}))
        st.write("**Pivots & Fibonacci:**", tech.get("pivots_fib", {}))
        if tech.get("smc_summary", {}).get("structures"):
            st.dataframe(pd.DataFrame(tech["smc_summary"]["structures"]), hide_index=True, use_container_width=True)

    elif page == "6. Order Flow":
        st.subheader("Agent 4 — Order Flow & Liquidity Intelligence")
        st.write(f"**Volume Classification:** `{of.get('volume_classification', 'UNAVAILABLE')}`")
        if not of.get("order_flow_available"):
            st.info("Real exchange aggressor order flow is unavailable for this feed. No synthetic delta is fabricated.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Delta Ratio (10b)", f"{of.get('delta_ratio_10', 0)*100:+.1f}%")
            c2.metric("CVD", f"{of.get('cvd_last', 0):+,.1f}")
            c3.metric("Flow Score", f"{of.get('flow_score', 0):+.1f}")
            spec = INSTRUMENTS[symbol]
            fp = build_footprint(feed.get_all_trades(spec.ticker), spec.fp_bin, minutes=12)
            if fp is not None:
                st.dataframe(fp.tail(30), hide_index=True, use_container_width=True)
            heatmap_tracker.poll_depth(spec.ticker, spec.fp_bin)
            hm = heatmap_tracker.get_heatmap_df(spec.ticker)
            if hm is not None:
                st.plotly_chart(go.Figure(go.Heatmap(z=hm.values, x=list(hm.columns), y=list(hm.index), colorscale="Viridis")), use_container_width=True)
        if of.get("volume_profile"):
            st.write("**Volume Profile:**", of["volume_profile"])

    elif page == "7. Market Sentiment":
        st.subheader("Agent 5 — Market Sentiment & CFTC COT Positioning")
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Regime", sent.get("risk_regime", "-"))
        c2.metric("Institutional Bias (COT)", sent.get("institutional_bias", "-"))
        c3.metric("12W Crowding Percentile", f"{sent.get('crowding_percentile', 'N/A')}")
        st.caption(f"Limitations: {sent.get('data_limitations', '')}")
        if sent.get("cot_report"):
            st.json(sent["cot_report"])

    elif page == "8. AI Trading Setups":
        st.subheader("Agent 6 — Independent Trading Strategy Opportunity Report")
        st.write(f"**Direction:** `{strat.get('direction')}` | **Score:** `{strat.get('score')}` | **Expiry:** `{strat.get('setup_expiry_utc')}`")
        st.json({
            "entry": strat.get("entry"), "entry_zone": strat.get("entry_zone"),
            "stop_loss": strat.get("sl"), "tp1": strat.get("tp1"), "tp2": strat.get("tp2"), "tp3": strat.get("tp3"),
            "invalidation": strat.get("invalidation_level"), "analytical_confidence": strat.get("analytical_confidence"),
        })
        st.write("**Evidence:**", strat.get("reasons", []))

    elif page == "9. Reversal Detection":
        st.subheader("Agent 7 — Reversal Detection & Early-Warning Intelligence")
        st.warning(f"**Warning Level:** {rev.get('warning_level', 'NONE')} | **Potential Direction:** {rev.get('potential_reversal_direction', 'NONE')}")
        st.write(f"**Bull Reversal Score:** {rev.get('bull_reversal_score', 0)}/100 | **Bear Reversal Score:** {rev.get('bear_reversal_score', 0)}/100")
        st.write("**Evidence:**", rev.get("evidence", []))
        st.info(f"**Suggested Protective Action:** {rev.get('suggested_protective_action', '')}")

    elif page == "10. Profit Protection":
        st.subheader("Agent 8 — Smart Profit Protection (Hypothetical / Manual Positions)")
        with st.expander("Record Hypothetical Position for Monitoring", expanded=False):
            p_side = st.selectbox("Side", ["BUY", "SELL"])
            p_entry = st.number_input("Entry Price", value=float(md.get("current_price") or 100.0))
            p_sl = st.number_input("Stop Loss", value=float(strat.get("sl") or 95.0))
            p_tp = st.number_input("Take Profit", value=float(strat.get("tp2") or 110.0))
            p_units = st.number_input("Units", value=10.0, min_value=0.01)
            p_cost = st.number_input("Est. Transaction Cost ($)", value=2.0, min_value=0.0)
            if st.button("Add Hypothetical Position"):
                db.add_hypothetical_position(symbol, p_side, p_entry, p_sl, p_tp, p_units, p_cost)
                st.success("Hypothetical position recorded. Click 'Run All Workflow' to refresh recommendations.")

        st.caption(pp.get("slippage_gap_disclosure", ""))
        if pp.get("recommendations"):
            st.dataframe(pd.DataFrame(pp["recommendations"]), hide_index=True, use_container_width=True)
        else:
            st.info("No open hypothetical positions recorded for this symbol.")

    elif page == "11. Risk Management":
        st.subheader("Agent 9 — Independent Risk Management & Veto Authority")
        st.write(f"**Approved:** `{risk.get('approved')}` | **Veto:** `{risk.get('veto')}` | **Projected Daily Risk:** `{risk.get('projected_daily_risk_pct')}%`")
        if risk.get("veto_reasons"):
            st.error("Veto Reasons: " + "; ".join(risk["veto_reasons"]))
        st.json(risk.get("risk_plan", {}))

    elif page == "12. Multi-Agent Command Center":
        st.subheader("Multi-Agent Command Center (12 Independent Agents)")
        dep_graph = bundle.get("dependency_graph", {})
        for ag_name, ag_res in results.items():
            deps = dep_graph.get(ag_name, {}).get("dependencies", [])
            st_clr = C_BUY if ag_res.status.value == "COMPLETED" else (C_WARN if ag_res.status.value == "DEGRADED" else C_SELL)
            with st.expander(f"[{ag_res.stage}] {ag_name} — {ag_res.status.value} ({ag_res.duration_ms:.1f} ms | Conf {ag_res.confidence:.0f}%)", expanded=False):
                c_a, c_b = st.columns([3, 1])
                with c_a:
                    st.write(f"**Role:** {ag_res.role}")
                    st.write(f"**Dependencies:** {', '.join(deps) if deps else 'None (Root Stage)'}")
                    st.write(f"**Last Execution:** {ag_res.execution_timestamp} | **Sources:** {', '.join(ag_res.data_sources) or 'N/A'}")
                    if ag_res.warnings:
                        st.warning("Warnings: " + " | ".join(ag_res.warnings))
                    if ag_res.error:
                        st.error("Error: " + ag_res.error)
                    st.json(ag_res.output)
                with c_b:
                    if st.button(f"Re-run {ag_name}", key=f"rerun:{ag_name}"):
                        single_res = wf.execute_agent(ag_name, symbol, tf, prior_results=results, extra_context=ctx)
                        results[ag_name] = single_res
                        st.toast(f"{ag_name} finished: {single_res.status.value}")

    elif page == "13. Multi-LLM Consensus":
        st.subheader("Agent 11 — Multi-LLM Independent Review (Reviewers A–F)")
        st.write(f"**Mode:** `{llm_rev.get('mode')}` | **Providers Used:** `{llm_rev.get('providers_used')}` | **Consensus:** `{llm_rev.get('consensus_recommendation')}`")
        st.caption(llm_rev.get("statistical_disclaimer", ""))
        for r_key, r_val in llm_rev.get("reviewers", {}).items():
            with st.expander(f"{r_val.get('title', r_key)} -> {r_val.get('recommendation')} ({r_val.get('provider')} / {r_val.get('model')})", expanded=True):
                st.json(r_val)

    elif page == "14. News Intelligence":
        st.subheader("Agent 10 — Financial News & Economic Calendar Intelligence")
        if news.get("high_impact_risk"):
            st.error(f"HIGH-IMPACT NEWS WINDOW: {news['high_impact_risk']}")
        if news.get("upcoming_events"):
            st.markdown("**Economic Calendar**")
            st.dataframe(pd.DataFrame(news["upcoming_events"]), hide_index=True, use_container_width=True)
        if news.get("headlines"):
            st.markdown("**Verified Headlines**")
            st.dataframe(pd.DataFrame(news["headlines"]), hide_index=True, use_container_width=True)

    elif page == "15. Backtesting":
        st.subheader("Historical Backtesting, Walk-Forward & Probability Calibration")
        ind_df = ctx.get("indicators_df")
        if ind_df is not None and len(ind_df) >= 120:
            sp = st.number_input("Spread (bps)", 0.0, 50.0, 2.0, 0.5)
            cm = st.number_input("Commission (bps)", 0.0, 50.0, 0.5, 0.5)
            slp = st.number_input("Slippage (bps)", 0.0, 50.0, 1.0, 0.5)
            bt = run_backtest(ind_df, spread_bps=sp, commission_bps=cm, slippage_bps=slp)
            wf_bt = run_walk_forward_backtest(ind_df, folds=3, spread_bps=sp, commission_bps=cm, slippage_bps=slp)
            cal = calibrate_probability(bt.get("out_of_sample", {}))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**In-Sample (70%)**")
                st.json(bt.get("in_sample", {}))
            with c2:
                st.markdown("**Out-of-Sample (30%)**")
                st.json(bt.get("out_of_sample", {}))
            st.markdown("**Walk-Forward Validation & Empirical Calibration**")
            st.json({"walk_forward": wf_bt, "probability_calibration": cal})
        else:
            st.info("Need at least 120 candles for backtesting.")

    elif page == "16. Performance Analytics":
        st.subheader("Workflow Audit History & Trade Journal")
        st.markdown("**Recent Multi-Agent Workflow Runs**")
        st.dataframe(db.get_recent_workflow_runs(25), hide_index=True, use_container_width=True)
        st.markdown("**Paper Trade Journal**")
        st.dataframe(db.get_journal_entries(30), hide_index=True, use_container_width=True)

    elif page == "17. Data Provider Health":
        st.subheader("Data Provider Health, Freshness & Multi-Provider Comparison")
        st.write("**Binance WS:**", feed.status)
        st.write("**TickDB WS:**", tickdb.status)
        st.write("**Provider Cross-Check:**", md.get("provider_comparison", {}))
        st.markdown("**Monitoring Alerts**")
        st.dataframe(pd.DataFrame(db.get_alerts(20)), hide_index=True, use_container_width=True)

    elif page == "18. Application Settings":
        st.subheader("Application Settings & Provider Configuration")
        client = MultiProviderLLMClient()
        st.write("**Configured Free-Tier LLM Providers:**", client.available_providers() or ["None (Deterministic mode active)"])
        for p in client.available_providers():
            st.write(f"- `{p}` discovered models:", client.discover_models(p)[:10])
        st.info("Configure API keys via environment variables or `.streamlit/secrets.toml` (see `.env.example`). Keys are never logged or displayed.")

    if refresh_sec:
        time.sleep(refresh_sec)
        st.rerun()


if __name__ == "__main__":
    render_app()
