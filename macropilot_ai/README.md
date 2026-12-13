# MacroPilot AI — Multi-Agent Financial Intelligence Platform

MacroPilot AI is an autonomous, deterministic-first multi-agent financial intelligence, market analysis, and hypothetical position-management platform for Forex, Commodities, Crypto, Indices, and Bonds.

> **Disclaimer:** MacroPilot AI is strictly an analytical and decision-support platform. It does **not** connect to MetaTrader 5 or any broker, does **not** place or modify live orders, and does **not** promise accuracy or profitability.

## Architecture Overview (12 Independent Agents)
- **Stage A (Parallel Data & Research):** `MarketDataAgent`, `MacroAgent`, `NewsAgent`, `SentimentAgent`
- **Stage B (Parallel Market Analysis):** `TechnicalAgent`, `OrderFlowAgent`, `ReversalAgent`
- **Stage C (Strategy, Risk & Profit Protection):** `StrategyAgent`, `ProfitProtectionAgent`, `RiskAgent` (independent veto authority)
- **Stage D (Multi-LLM Independent Review):** `LLMReviewAgent` (Reviewers A–F across Groq, Google Gemini, OpenRouter with automatic deterministic fallback)
- **Stage E (Final Decision Authority):** `SupervisorAgent` (9 official decision outcomes with mandatory validation gates)
- **Stage F (Continuous Monitoring):** Session awareness, freshness checks, alert logging

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Running Tests
```bash
python -m unittest discover -s tests -v
```
