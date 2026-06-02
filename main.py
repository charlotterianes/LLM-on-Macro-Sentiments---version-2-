"""
main.py
Orchestrator for the macro LLM signal pipeline v2.1.

  python main.py                      # demo mode (stub data)
  python main.py --live-polymarket    # live Polymarket priors
  python main.py --live-indicators    # live FRED indicator data (needs FRED_API_KEY)
  python main.py --brief              # also echo the rendered morning brief
  python main.py --enable reddit --weight reddit 0.15

Every run writes signal_<ts>.json and brief_<ts>.md to ./outputs.
See README.md for data sources and API keys.
"""

import os
import json
import argparse
from dataclasses import asdict
from datetime import datetime

from config import SENTIMENT_SOURCES, set_sentiment_weight, toggle_source, SIGNAL_WEIGHTS
from central_bank_analyzer import CentralBankAnalyzer, CENTRAL_BANKS, CBSignal
from earnings_analyzer import EarningsAnalyzer
from language_processor import LanguageProcessor
from polymarket_client import PolymarketClient, MacroPrior
from sentiment_sources import InformalSentimentAggregator
from perspectives import PerspectiveEngine
from signal_aggregator import SignalAggregator
from indicator_engine import IndicatorEngine
from trade_idea_engine import TradeIdeaEngine
from macro_brief import reconcile, render_brief


# ── Sample data (replace with live feeds in production) ───────────────────────
SAMPLE_CB_DOCUMENTS = [
    {"bank_code": "FED", "doc_type": "statement", "date": "2025-05-07", "prior_stance": 0.35, "text": """
The Federal Open Market Committee decided to maintain the target range for the federal funds rate
at 4-1/4 to 4-1/2 percent. Recent indicators suggest that economic activity has continued to expand
at a solid pace. Inflation has made progress toward 2% but remains somewhat elevated.
Two members dissented, preferring a 25bp cut given moderating inflation and rising unemployment claims."""},
    {"bank_code": "ECB", "doc_type": "statement", "date": "2025-04-17", "prior_stance": 0.10, "text": """
The Governing Council decided to lower the three key ECB interest rates by 25 basis points.
Incoming information confirms the disinflation process is well on track. Economic growth in the
euro area remains subdued. We are data-dependent and will keep rates sufficiently restrictive."""},
    {"bank_code": "PBOC", "doc_type": "statement", "date": "2025-05-01", "prior_stance": -0.30, "text": """
中国人民银行将继续实施稳健的货币政策，加大跨周期调节力度，保持流动性合理充裕。
引导信贷资金更好地支持实体经济发展，重点加大对制造业、小微企业、绿色发展等领域的支持力度。
当前国内需求仍需进一步提振。房地产市场持续调整，居民消费信心有待恢复。
人民银行将综合运用多种货币政策工具，维护人民币汇率在合理均衡水平上的基本稳定。
物价总体处于低位，需防范通货紧缩风险。"""},
    {"bank_code": "BOJ", "doc_type": "statement", "date": "2025-04-30", "prior_stance": -0.10, "text": """
日本銀行は、政策金利を0.5%程度に維持することを決定した。
わが国の経済は緩やかに回復している。消費者物価の前年比は2%程度となっている。
賃金と物価の好循環が強まっており、政策金利の引き上げについては段階的に対応していく方針である。
先行きリスクとして、海外経済の動向、資源価格、為替レートの動向が挙げられる。"""},
    {"bank_code": "BOE", "doc_type": "minutes", "date": "2025-05-08", "prior_stance": 0.15, "text": """
The MPC voted 7-2 to reduce Bank Rate by 25 basis points to 4.25%. UK inflation remains above
target at 3.4%. Services inflation is proving persistent. A gradual and careful approach to
removing policy restraint remains appropriate given heightened uncertainty."""},
    {"bank_code": "RBA", "doc_type": "statement", "date": "2025-05-06", "prior_stance": 0.20, "text": """
The Reserve Bank Board decided to reduce the cash rate target by 25 basis points to 3.85 percent.
Inflation has fallen substantially and is back within the target band. Labour market conditions
remain tight. Global trade policy uncertainty remains a key risk to the outlook."""},
]

SAMPLE_EARNINGS_TRANSCRIPTS = [
    {"ticker": "AAPL", "company": "Apple Inc.", "sector": "Information_Technology", "date": "2025-05-01", "text": """
[PREPARED REMARKS] Revenue $95.4B up 5% YoY. Services all-time high. Strong India growth.
[ANALYST Q&A] Analyst: Greater China deceleration is meaningful. Cook: Yes, we saw softness.
CFO: Tariff headwinds pressured margins ~50bps; persists two more quarters.
Analyst: Is AI driving device replacement? Cook: Timing is uncertain."""},
    {"ticker": "JPM", "company": "JPMorgan Chase", "sector": "Financials", "date": "2025-04-11", "text": """
[PREPARED REMARKS] NII $23.2B. Increased loan loss reserves as precaution. Economy resilient.
[ANALYST Q&A] Dimon: Lower-income consumer savings buffers depleted. Next 6-12 months need monitoring.
Deposit betas higher than expected — NIM guidance cut twice. Buybacks paused on Basel III uncertainty."""},
    {"ticker": "XOM", "company": "ExxonMobil", "sector": "Energy", "date": "2025-05-02", "text": """
[PREPARED REMARKS] Earnings $7.7B. Guyana ahead of schedule. Permian volumes record.
[ANALYST Q&A] Analyst: Guyana returns at $70 oil? CEO: Breakeven sub-$35/bbl — not changing capital plans.
Q2 working capital headwind unwinds. Not chasing uneconomic energy transition projects."""},
]

MANUAL_LINKEDIN_POSTS: list[str] = []   # paste LinkedIn post text here if linkedin source enabled


# ── CB analysis (English + multilingual in one path) ──────────────────────────
def _cb_signal_from_ml(code: str, meta: dict, ml: dict) -> CBSignal:
    return CBSignal(
        bank_code=code, bank_name=meta.get("name", code), currency=meta.get("currency", ""),
        gdp_weight=meta.get("gdp_weight", 0.05),
        stance_score=float(ml.get("stance_score", 0.0)), stance_delta=float(ml.get("stance_delta", 0.0)),
        key_themes=ml.get("key_themes", []), rate_guidance=ml.get("rate_guidance", "hold"),
        dissent_flag=bool(ml.get("dissent_flag", False)), uncertainty_score=float(ml.get("uncertainty_score", 0.5)),
        reasoning=ml.get("reasoning", ""), confidence=float(ml.get("confidence", 0.5)),
    )


def analyze_cb_documents(docs, cb_analyzer, lang_proc) -> list[CBSignal]:
    signals = []
    for doc in docs:
        code, text, prior = doc["bank_code"], doc["text"], doc.get("prior_stance")
        meta = CENTRAL_BANKS.get(code, {})
        lang = lang_proc.detect_language(text).detected_language
        try:
            if lang != "en":
                ml = lang_proc.analyze_multilingual(text=text, bank_code=code,
                                                    bank_name=meta.get("name", code), prior_stance=prior or 0.0)
                sig = _cb_signal_from_ml(code, meta, ml)
            else:
                sig = cb_analyzer.analyze(bank_code=code, text=text, doc_type=doc.get("doc_type", "statement"),
                                          date=doc.get("date", "unknown"), prior_stance=prior)
            signals.append(sig)
            print(f"  [CB] {code}: stance={sig.stance_score:+.2f}  guidance={sig.rate_guidance}  ({lang})")
        except Exception as e:
            print(f"  [CB] ERROR {code}: {e}")
    return signals


def build_brief_artifacts(perspectives, portfolio, macro_prior, live_indicators=False):
    """Step 6, factored out so it is testable without the LLM API. Runs the hard-data
    track, gates trade-idea conviction by it, reconciles the tracks, renders the brief."""
    indicators = IndicatorEngine(live=live_indicators).run()
    ideas = TradeIdeaEngine(portfolio.macro_regime, macro_prior, indicators).generate(perspectives, top_n=8)
    rec = reconcile(portfolio.macro_regime, indicators)
    brief = render_brief(rec, ideas, indicators, key_risks=portfolio.key_risks,
                         poly_highlights=portfolio.polymarket_highlights, data_quality=portfolio.data_quality)
    return indicators, ideas, rec, brief


def run_pipeline(args) -> dict:
    print("\n" + "=" * 65 + f"\n  MACRO LLM SIGNAL PIPELINE v2.1\n  {datetime.utcnow().isoformat()}Z\n" + "=" * 65)

    print("\n[1/6] Central banks (multilingual)...")
    cb_analyzer, lang_proc = CentralBankAnalyzer(), LanguageProcessor()
    cb_signals = analyze_cb_documents(SAMPLE_CB_DOCUMENTS, cb_analyzer, lang_proc)
    cb_composite = cb_analyzer.compute_composite(cb_signals)

    print("\n[2/6] Earnings...")
    earn = EarningsAnalyzer()
    earnings_signals = earn.analyze_batch(SAMPLE_EARNINGS_TRANSCRIPTS)
    earnings_agg = earn.aggregate_by_sector(earnings_signals)
    geo_demand = earn.aggregate_geo_demand(earnings_signals)
    earnings_agg["geo_demand"] = geo_demand

    print("\n[3/6] Polymarket...")
    poly = PolymarketClient()
    if args.live_polymarket:
        macro_prior = poly.build_macro_prior(poly.fetch_macro_signals())
    else:
        print("  Stub priors (--live-polymarket for live)")
        macro_prior = MacroPrior(
            fed_cut_next_meeting=0.38, fed_cut_3m=0.52, fed_cut_6m=0.74, ecb_cut_next=0.65,
            boj_hike_next=0.42, us_recession_12m=0.34, inflation_resurgence=0.41, soft_landing=0.58,
            geopolitical_risk=0.35, oil_spike=0.28, risk_off_score=0.33, avg_conviction=0.55, raw_signals=[])

    print("\n[4/6] Informal sentiment...")
    informal = InformalSentimentAggregator().aggregate(macro_prior, MANUAL_LINKEDIN_POSTS)
    informal_dict = {"composite_score": informal.composite_score, "confidence": informal.confidence,
                     "top_themes": informal.top_themes, "weight_map": informal.weight_map}

    print("\n[5/6] Perspectives + aggregation...")
    perspectives = PerspectiveEngine(cb_composite, earnings_agg, macro_prior, informal_dict).build_all(
        cb_signals=cb_signals, earnings_signals=earnings_signals,
        sector_rotation=earnings_agg.get("rotation_ranking", []), geo_demand=geo_demand)
    portfolio = SignalAggregator().aggregate(
        cb_composite=cb_composite, earnings_aggregate=earnings_agg, macro_prior=macro_prior,
        cb_signals=cb_signals, earnings_signals=earnings_signals)

    print("\n[6/6] Hard-data track + trade ideas + brief...")
    indicators, trade_ideas, rec, brief_md = build_brief_artifacts(
        perspectives, portfolio, macro_prior, live_indicators=getattr(args, "live_indicators", False))
    print(f"  [IND]   {indicators.cycle_phase}  hard={indicators.hard_data_score:+.2f}  ({indicators.data_mode})")
    print(f"  [REC]   {rec.agreement} (conf {rec.final_confidence:.0%})")
    print(f"  [IDEAS] {len(trade_ideas)} generated, {sum(i.tier == 'HIGH' for i in trade_ideas)} HIGH")

    full_output = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "macro_regime": asdict(portfolio.macro_regime),
        "perspectives": {p.name: asdict(p) for p in perspectives},
        "asset_signals": [asdict(s) for s in portfolio.asset_signals],
        "fx_matrix": portfolio.fx_matrix,
        "sector_rotation": earnings_agg.get("rotation_ranking", []),
        "key_risks": portfolio.key_risks,
        "polymarket_highlights": portfolio.polymarket_highlights,
        "informal_sentiment": {
            "composite": informal_dict,
            "source_breakdown": {
                k: {"score": v.sentiment_score, "confidence": v.confidence, "weight": v.raw_weight,
                    "enabled": v.enabled, "themes": v.top_themes}
                for k, v in informal.source_breakdown.items()},
        },
        "data_quality": portfolio.data_quality,
        "signal_weights": SIGNAL_WEIGHTS,
        "active_sources": {k: v.enabled for k, v in SENTIMENT_SOURCES.items()},
        # ── Hard-data track (step 6) ──
        "hard_data_track": asdict(indicators),
        "reconciliation": asdict(rec),
        "trade_ideas": [asdict(i) for i in trade_ideas],
    }

    _print_summary(full_output, perspectives)
    if getattr(args, "brief", False):
        print("\n" + "=" * 65 + "\n" + brief_md)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path, brief_path = os.path.join(out_dir, f"signal_{ts}.json"), os.path.join(out_dir, f"brief_{ts}.md")
    with open(json_path, "w") as f:
        json.dump(full_output, f, indent=2, default=str)
    with open(brief_path, "w") as f:
        f.write(brief_md)
    print(f"\nJSON  → {json_path}\nBrief → {brief_path}")
    return full_output


def _print_summary(output: dict, perspectives: list):
    r = output["macro_regime"]
    print("\n" + "=" * 65 + f"\nREGIME: {r['label']}  ({r['confidence']:.0%})\n        {r['description']}")
    print("\nPERSPECTIVES:")
    for p in perspectives:
        print(f"  {p.name:<14} score={p.overall_signal:+.3f} [{'█' * int(abs(p.overall_signal) * 8)}]")
        for v in p.views[:2]:
            print(f"               · {v.instrument[:38]}: {v.direction}")
    print("\nFX MATRIX:")
    for pair, view in output["fx_matrix"].items():
        print(f"  {pair:<10} {view['direction']:<20} {view['relative_hawkishness']:+.3f}")
    print(f"\nSECTOR ROTATION: {' > '.join(output['sector_rotation'][:5])}")
    print("\nKEY RISKS:")
    for r in output["key_risks"]:
        print(f"  ⚠  {r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macro LLM Signal Pipeline v2.1")
    parser.add_argument("--live-polymarket", action="store_true")
    parser.add_argument("--live-indicators", action="store_true", help="Live FRED data (needs FRED_API_KEY)")
    parser.add_argument("--brief", action="store_true", help="Echo the rendered brief (always written to file)")
    parser.add_argument("--enable", metavar="SOURCE")
    parser.add_argument("--disable", metavar="SOURCE")
    parser.add_argument("--weight", nargs=2, metavar=("SOURCE", "WEIGHT"))
    args = parser.parse_args()

    if args.enable:
        toggle_source(args.enable, True)
    if args.disable:
        toggle_source(args.disable, False)
    if args.weight:
        set_sentiment_weight(args.weight[0], float(args.weight[1]))

    run_pipeline(args)
