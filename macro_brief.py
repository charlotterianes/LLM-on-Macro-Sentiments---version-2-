"""
macro_brief.py
Reconciles the two tracks (soft/forward LLM+prediction-market vs hard/measured
indicators) and renders a one-screen PM morning brief.

Reconciliation principle (the answer to 'should I merge?'): do NOT collapse the
tracks into one scalar. Report both, score their AGREEMENT, let agreement drive
confidence. When they diverge, the divergence is the headline.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

# LLM regime label -> expansion-positive scalar, for comparison only.
_REGIME_SCALAR = {
    "Goldilocks": 0.60, "Dovish Pivot": 0.25, "Late Cycle": 0.10,
    "Late-cycle / Approaching Peak": 0.05, "Uncertain / Mixed": 0.0,
    "Transition / Inconclusive": 0.0, "Earnings Downturn / Slowdown": -0.50,
    "Risk-Off": -0.60, "Stagflation Risk": -0.70,
}


@dataclass
class Reconciliation:
    soft_label: str
    soft_scalar: float
    hard_phase: str
    hard_scalar: float
    agreement: str          # Converging | Mild tension | Diverging
    final_confidence: float
    headline: str
    divergence_note: str


def reconcile(llm_regime, ind_summary, soft_confidence: float = None) -> Reconciliation:
    soft = _REGIME_SCALAR.get(llm_regime.label, 0.0)
    hard = ind_summary.hard_data_score
    base = soft_confidence if soft_confidence is not None else getattr(llm_regime, "confidence", 0.5)
    gap, same_dir = abs(soft - hard), (soft >= 0) == (hard >= 0)

    def out(agreement, conf, headline, note):
        return Reconciliation(llm_regime.label, round(soft, 3), ind_summary.cycle_phase,
                              round(hard, 3), agreement, round(conf, 3), headline, note)

    # Turn override: benign forward read while LEADING rolls over is the highest-
    # information setup. Scalars can both be positive (coincident masks it), so
    # check the leading bucket directly before classifying.
    if soft > 0.20 and ind_summary.leading.composite < -0.15:
        return out("Diverging", max(0.30, base * 0.70),
                   f"DIVERGENCE: forward read benign ({llm_regime.label}) but LEADING indicators "
                   f"rolling over ({ind_summary.leading.composite:+.2f}).",
                   "Firm coincident data is masking a leading-indicator downturn. Classic late-cycle "
                   "warning: keep risk-on expressions but shorten leash, pre-position hedges, treat the "
                   "leading composite as the early-warning line.")

    if same_dir and gap < 0.35:
        return out("Converging", min(0.95, base * 1.15),
                   f"{llm_regime.label}: forward read and hard data agree.",
                   "Both tracks point the same way; conviction reinforced.")
    if same_dir and gap < 0.55:
        return out("Mild tension", base,
                   f"{llm_regime.label}, broadly confirmed by hard data with some magnitude tension.",
                   "Same direction but different magnitude; size with normal discipline.")
    leader = "forward/sentiment track" if abs(soft) > abs(hard) else "hard-data track"
    lead_txt = "soft track leads at turns" if abs(soft) > abs(hard) else "hard data anchors when sentiment overshoots"
    return out("Diverging", max(0.25, base * 0.70),
               f"DIVERGENCE: forward read ({llm_regime.label}) vs hard data ({ind_summary.cycle_phase}).",
               f"Forward says '{llm_regime.label}' ({soft:+.2f}) while hard data reads "
               f"'{ind_summary.cycle_phase}' ({hard:+.2f}). The gap is the trade ({lead_txt}); "
               f"treat the {leader} as higher-information and watch for the laggard to catch up.")


def _bar(x: float, w: int = 10) -> str:
    n = int(round(abs(x) * w))
    return f"{'+' if x >= 0 else '-'}{'█' * n}{'·' * (w - n)}"


def render_brief(rec, ideas, ind, key_risks, poly_highlights, data_quality: dict = None) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L = [f"# Macro Morning Brief — {now}", "", f"**{rec.headline}**", "",
         f"Regime confidence (agreement-adjusted): **{rec.final_confidence:.0%}**  |  Tracks: **{rec.agreement}**", ""]

    top = next((i for i in ideas if i.tier == "HIGH"), ideas[0] if ideas else None)
    L += ["## TL;DR",
          f"- **Regime:** forward = {rec.soft_label} ({rec.soft_scalar:+.2f}); hard = {ind.cycle_phase} ({rec.hard_scalar:+.2f})."]
    if top:
        L.append(f"- **Top idea:** {top.direction} {top.instrument} ({top.tier}, conv {top.adj_conviction:.2f}, hard data {top.hard_data_check}).")
    L += [f"- **Watch:** {rec.divergence_note}", "",
          "## Two-Track Read", "| Track | Read | Score |", "|---|---|---|",
          f"| Forward (LLM + prediction markets) | {rec.soft_label} | `{_bar(rec.soft_scalar)}` {rec.soft_scalar:+.2f} |",
          f"| Hard data (leading/coincident/lagging) | {rec.hard_phase} | `{_bar(rec.hard_scalar)}` {rec.hard_scalar:+.2f} |", "",
          "## Business-Cycle Position"]
    for b in (ind.leading, ind.coincident, ind.lagging):
        L.append(f"- **{b.bucket.title()}** `{_bar(b.composite)}` {b.composite:+.2f} (diffusion {b.diffusion:+.2f}, {b.n_components} series)")
    L += [f"- **Coincident/Lagging ratio** (a leading construct): {ind.coincident_lagging_ratio_z:+.2f}",
          f"- *{ind.phase_rationale}*", "", "## Trade Ideas (ranked)"]
    for i in ideas:
        tag = {"HIGH": "🟢", "MEDIUM": "🟡", "WATCH": "⚪"}.get(i.tier, "")
        L += [f"### {tag} #{i.rank} {i.direction.upper()} {i.instrument}  ·  {i.tier}",
              f"- *Thesis:* {i.thesis.split('—', 1)[-1].strip()}",
              f"- *Conviction:* {i.base_conviction:.2f} → **{i.adj_conviction:.2f}** (hard data {i.hard_data_check}); timeframe {i.timeframe}",
              f"- *Size:* {i.sizing}", f"- *Invalidation:* {i.invalidation}", f"- *Catalyst:* {i.catalyst}"]
        if "No obvious crowding" not in i.crowding:
            L.append(f"- *Crowding:* {i.crowding}")
        L.append("")
    if key_risks:
        L += ["## Key Risks"] + [f"- {k}" for k in key_risks] + [""]
    if poly_highlights:
        L += ["## Prediction-Market Highlights"] + [f"- {h}" for h in poly_highlights] + [""]

    foot = f"---\nIndicator track: **{ind.data_mode}** mode ({len(ind.readings)} series)."
    if data_quality:
        foot += (f"  Soft track quality: {data_quality.get('overall_signal_quality', 'n/a')}; "
                 f"CB banks {data_quality.get('cb_banks_covered', '?')}, "
                 f"earnings names {data_quality.get('earnings_companies_covered', '?')}.")
    L.append(foot)
    return "\n".join(L)


if __name__ == "__main__":
    import os
    from indicator_engine import IndicatorEngine
    from trade_idea_engine import TradeIdeaEngine

    class _V:
        def __init__(self, instrument, direction, score, conv, rationale, tf="2-6 weeks"):
            self.instrument, self.direction, self.signal_score = instrument, direction, score
            self.conviction, self.rationale, self.timeframe, self.risk_flags = conv, rationale, tf, []

    class _P:
        def __init__(self, name, views): self.name, self.views = name, views

    class _Regime: label, confidence = "Goldilocks", 0.70
    class _Prior: fed_cut_3m, soft_landing, oil_spike = 0.62, 0.74, 0.30

    perspectives = [
        _P("Equities", [_V("US Equities (SPX)", "long", 0.42, 0.58, "Earnings firm; soft-landing odds high"),
                        _V("US Banks", "overweight", 0.28, 0.40, "Steeper curve + resilient credit support NIM")]),
        _P("Rates", [_V("US 2Y", "long", 0.36, 0.52, "Fed cut probability rising into next meeting")]),
        _P("Commodities", [_V("Gold", "long", 0.31, 0.46, "Risk-off hedge; real-rate path lower", "4-12 weeks"),
                           _V("Copper", "long", 0.22, 0.38, "China demand stabilising; growth beta")]),
    ]
    key_risks = ["US recession odds at 34% (Polymarket) above hard-data signal — asymmetric downside if leading keeps rolling.",
                 "Soft-landing consensus crowded; unwind risk if next CPI surprises hot."]
    poly = ["Market pricing 62% Fed cut within 3 months — front-end rally bias.",
            "Soft-landing consensus at 74% — backed but limited repricing edge."]
    dq = {"overall_signal_quality": 0.68, "cb_banks_covered": 6, "earnings_companies_covered": 3}

    ind = IndicatorEngine(live=False).run()
    ideas = TradeIdeaEngine(_Regime(), _Prior(), ind).generate(perspectives, top_n=8)
    brief = render_brief(reconcile(_Regime(), ind), ideas, ind, key_risks, poly, dq)
    print(brief)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "morning_brief_demo.md"), "w") as f:
        f.write(brief)
