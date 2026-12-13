"""
AGENT 10 — NEWS & EVENT INTELLIGENCE AGENT
Monitors economic calendar, central bank statements, inflation/employment releases,
and financial RSS headlines without fabricating breaking news.
"""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel

from agents.base_agent import BaseAgent
from data.macro_news import fetch_economic_calendar, fetch_news_feed


class NewsOutput(BaseModel):
    high_impact_risk: str
    event_count: int
    headline_count: int
    upcoming_events: List[Dict[str, Any]]
    headlines: List[Dict[str, Any]]
    news_sentiment: str
    confidence: float
    data_sources: List[str]
    _warnings: List[str] = []


class NewsAgent(BaseAgent):
    name = "NewsAgent"
    role = "Dedicated financial news and economic-event researcher"
    stage = "A"
    dependencies = []
    essential = False
    output_schema = NewsOutput

    def execute(self, ctx: Dict[str, Any], logs: List[str]) -> Dict[str, Any]:
        symbol = ctx["symbol"]
        warnings: List[str] = []
        sources: List[str] = []

        if ctx.get("mock_events") is not None or ctx.get("mock_news") is not None:
            events = ctx.get("mock_events", [])
            news = ctx.get("mock_news", [])
            sources.append("Injected News/Calendar Fixture")
        else:
            events, cal_prov = fetch_economic_calendar()
            news, news_prov = fetch_news_feed(symbol)
            for p in (cal_prov, news_prov):
                if p.status.value != "UNAVAILABLE":
                    sources.append(p.provider)
                elif p.error:
                    warnings.append(f"{p.component}: {p.error}")

        news_risk = ""
        for ev in events:
            if ev.get("country") in ("USD", "EUR", "GBP", "JPY") and ev.get("impact") == "High" and -15 <= ev.get("mins", 999) <= 30:
                mins = int(ev["mins"])
                news_risk = f"{ev['country']} {ev['title']} ({'in ' + str(mins) + 'm' if mins > 0 else str(abs(mins)) + 'm ago'})"
                break

        bull_cnt = sum(1 for n in news if n.get("Direction") == "Bullish")
        bear_cnt = sum(1 for n in news if n.get("Direction") == "Bearish")
        sent = "BULLISH" if bull_cnt > bear_cnt + 1 else ("BEARISH" if bear_cnt > bull_cnt + 1 else "NEUTRAL")

        upcoming = [
            {
                "title": e["title"], "country": e["country"], "impact": e["impact"],
                "mins_until": round(float(e["mins"]), 1),
                "forecast": e.get("forecast", "-"), "previous": e.get("previous", "-"), "actual": e.get("actual", "-"),
            }
            for e in events[:15]
        ]

        conf = 82.0 if (events or news) else 40.0
        logs.append(f"NewsAgent: {len(events)} calendar events, {len(news)} headlines, risk='{news_risk or 'Clear'}'")
        return {
            "high_impact_risk": news_risk,
            "event_count": len(events),
            "headline_count": len(news),
            "upcoming_events": upcoming,
            "headlines": news[:20],
            "news_sentiment": sent,
            "confidence": conf,
            "data_sources": list(dict.fromkeys(sources)),
            "_warnings": warnings,
        }
