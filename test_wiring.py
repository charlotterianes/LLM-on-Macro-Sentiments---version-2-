"""
test_wiring.py — exercises step-6 wiring against the REAL PerspectiveEngine and
SignalAggregator using stubbed post-analysis inputs. No LLM API key required.
"""
import json
from dataclasses import asdict

from polymarket_client import MacroPrior
from central_bank_analyzer import CBSignal
from earnings_analyzer import EarningsSignal
from perspectives import PerspectiveEngine
from signal_aggregator import SignalAggregator
from main import build_brief_artifacts

cb_composite = {"composite_stance": 0.05, "composite_delta": -0.12, "cb_dispersion": 0.38,
                "dominant_guidance": "data_dependent", "guidance_breakdown": {},
                "dissenting_banks": ["FED", "BOE"], "per_bank": {}}
earnings_agg = {
    "by_sector": {"Information_Technology": {"mean_sentiment": 0.18, "n_companies": 1, "min": 0.18, "max": 0.18},
                  "Financials": {"mean_sentiment": -0.05, "n_companies": 1, "min": -0.05, "max": -0.05},
                  "Energy": {"mean_sentiment": 0.22, "n_companies": 1, "min": 0.22, "max": 0.22}},
    "rotation_ranking": ["Energy", "Information_Technology", "Financials"],
    "geo_demand": {"US": 0.20, "China": -0.30, "Europe": 0.05}}
geo_demand = earnings_agg["geo_demand"]
informal_dict = {"composite_score": 0.12, "confidence": 0.55, "top_themes": ["soft_landing"], "weight_map": {}}

macro_prior = MacroPrior(fed_cut_next_meeting=0.38, fed_cut_3m=0.62, fed_cut_6m=0.74, ecb_cut_next=0.65,
                         boj_hike_next=0.42, us_recession_12m=0.34, inflation_resurgence=0.41, soft_landing=0.72,
                         geopolitical_risk=0.35, oil_spike=0.28, risk_off_score=0.33, avg_conviction=0.55, raw_signals=[])
cb_signals = [
    CBSignal("FED", "Federal Reserve", "USD", 0.26, stance_score=0.20, stance_delta=-0.15,
             rate_guidance="hold", dissent_flag=True, confidence=0.8),
    CBSignal("ECB", "European Central Bank", "EUR", 0.19, stance_score=-0.10, stance_delta=-0.10,
             rate_guidance="cut", confidence=0.75),
    CBSignal("BOJ", "Bank of Japan", "JPY", 0.075, stance_score=0.15, stance_delta=0.10,
             rate_guidance="tightening_bias", confidence=0.7)]
earnings_signals = [
    EarningsSignal("AAPL", "Apple", "Information_Technology", "2025-05-01", beat_miss="beat", composite_sentiment=0.18, confidence=0.8),
    EarningsSignal("JPM", "JPMorgan", "Financials", "2025-04-11", beat_miss="in_line", composite_sentiment=-0.05, confidence=0.75),
    EarningsSignal("XOM", "ExxonMobil", "Energy", "2025-05-02", beat_miss="beat", composite_sentiment=0.22, confidence=0.7)]

perspectives = PerspectiveEngine(cb_composite, earnings_agg, macro_prior, informal_dict).build_all(
    cb_signals=cb_signals, earnings_signals=earnings_signals,
    sector_rotation=earnings_agg["rotation_ranking"], geo_demand=geo_demand)
portfolio = SignalAggregator().aggregate(cb_composite=cb_composite, earnings_aggregate=earnings_agg,
                                         macro_prior=macro_prior, cb_signals=cb_signals, earnings_signals=earnings_signals)

indicators, ideas, rec, brief_md = build_brief_artifacts(perspectives, portfolio, macro_prior, live_indicators=False)

print("Regime        :", portfolio.macro_regime.label)
print("Hard-data     :", indicators.cycle_phase, f"({indicators.hard_data_score:+.2f})")
print("Reconciliation:", rec.agreement, f"(conf {rec.final_confidence:.0%})")
print("Perspectives  :", [p.name for p in perspectives])
print("Ideas         :", len(ideas), "| HIGH:", sum(i.tier == "HIGH" for i in ideas),
      "MEDIUM:", sum(i.tier == "MEDIUM" for i in ideas), "WATCH:", sum(i.tier == "WATCH" for i in ideas))
for i in ideas[:3]:
    print(f"  #{i.rank} [{i.tier}] {i.direction} {i.instrument}  conv {i.base_conviction:.2f}->{i.adj_conviction:.2f} ({i.hard_data_check})")
payload = {"macro_regime": asdict(portfolio.macro_regime), "hard_data_track": asdict(indicators),
           "reconciliation": asdict(rec), "trade_ideas": [asdict(i) for i in ideas]}
print(f"\nJSON serialization: OK ({len(json.dumps(payload, default=str)):,} bytes)")
assert "Quadrant" not in " ".join(i.instrument for i in ideas), "non-tradeable filter failed"
print("Non-tradeable filter: OK")
