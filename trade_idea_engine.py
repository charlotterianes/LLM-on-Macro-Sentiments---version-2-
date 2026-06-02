"""
trade_idea_engine.py
Turns perspective ViewItems into ranked, decision-ready trade ideas (thesis,
instrument, sizing, catalyst, and a defined invalidation).

This is where the two tracks meet WITHOUT being averaged: the hard-data track
does not add to the signal score, it MODULATES CONVICTION and gates the tier.
A soft-track view the hard data confirms is high conviction; one it contradicts
is demoted with the conflict flagged. The divergence is preserved, not smoothed.

Light imports (no anthropic) so this runs standalone.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from signal_aggregator import MacroRegime
    from polymarket_client import MacroPrior
    from indicator_engine import IndicatorSummary

MIN_SIGNAL = 0.12          # below this |signal_score| no idea is generated
CONFIRM_MULT = 1.20        # conviction boost when hard data confirms
CONFLICT_MULT = 0.65       # conviction haircut when hard data contradicts
TIER_HIGH = 0.45
TIER_MEDIUM = 0.25
# Context views that describe the regime rather than a tradeable instrument:
_NON_TRADEABLE = ("quadrant", "risk appetite", "trajectory", "regime", "policy path")

_CATALYST = {
    "rates":       "Next FOMC/ECB decision; CPI and NFP prints; quarterly refunding",
    "fx":          "Relative CB meeting calendar; CPI differentials; risk-event flow",
    "equities":    "Earnings season cadence; CPI/Fed reaction function; guidance revisions",
    "credit":      "Primary issuance calendar; earnings (issuer fundamentals); recession data",
    "commodities": "OPEC+ meetings; weekly inventory (EIA/API); China activity data; geopolitics",
    "macro":       "Next CB decisions; CPI/NFP/PMI cluster; prediction-market repricing",
}
_SIZING = {
    "HIGH":   "Full sleeve unit (~1.0x risk budget); can lead the book's macro tilt.",
    "MEDIUM": "Half unit (~0.5x); add the second half only on hard-data confirmation.",
    "WATCH":  "No position yet; set an alert and revisit on next refresh / confirmation.",
}


@dataclass
class TradeIdea:
    rank: int
    thesis: str
    perspective: str
    instrument: str
    direction: str
    signal_score: float
    base_conviction: float
    adj_conviction: float
    tier: str                 # HIGH | MEDIUM | WATCH
    sizing: str
    drivers: list             # top-3 [(driver, weight)]
    invalidation: str
    catalyst: str
    timeframe: str
    hard_data_check: str      # confirms | conflicts | neutral
    crowding: str
    risk_flags: list = field(default_factory=list)


def _macro_beta(perspective_name: str, view) -> int:
    """Does this view profit from expansion (+1) or slowdown/risk-off (-1)?"""
    name, instr, s = perspective_name.lower(), view.instrument.lower(), view.signal_score
    pos = 1 if s > 0 else -1                                  # default: +score = growth-positive
    if "rates" in name:                                       # long duration profits from slowdown
        return -pos
    if "commod" in name and "gold" in instr:                  # gold = risk-off / lower real rates
        return -pos
    if "fx" in name and ("usd" in instr or "dollar" in instr):  # long USD = safe haven
        return -pos
    return pos                                                # credit/equities/cyclicals/EM FX/macro


def _hard_data_gate(macro_beta: int, ind: "IndicatorSummary") -> tuple[str, float]:
    hd = ind.hard_data_score
    if abs(hd) < 0.10:
        return "neutral", 1.0
    return ("confirms", CONFIRM_MULT) if (1 if hd > 0 else -1) == macro_beta else ("conflicts", CONFLICT_MULT)


def _catalyst_for(perspective_name: str) -> str:
    n = perspective_name.lower()
    return next((v for k, v in _CATALYST.items() if k in n), _CATALYST["macro"])


def _invalidation(view, drivers: list) -> str:
    top = (drivers[0][0] if drivers else view.rationale).lower()
    rules = [
        (("fed cut", "rate path", "cut probability"),
         "Prediction-market cut odds reprice >15pp against the view, or a CB member pushes back on the priced path."),
        (("stance", "hawkish", "pivot", "delta"),
         "CB communication turns materially more hawkish/dovish than priced (stance delta flips on next meeting)."),
        (("earnings", "guidance"),
         "Forward earnings revisions turn negative for two weeks, or the next bellwether misses on guidance."),
        (("recession", "soft landing"),
         "Recession/soft-landing odds move >15pp against the view on the next refresh."),
        (("geo", "oil"),
         "Geopolitical premium unwinds (ceasefire / supply normalisation) or inventories build sharply."),
        (("china", "demand"),
         "China activity data (credit impulse, PMIs) inflects against the demand assumption."),
    ]
    for keys, msg in rules:
        if any(k in top for k in keys):
            return msg
    return f"Signal score crosses zero or conviction falls below {MIN_SIGNAL:.2f} on the next refresh."


def _crowding(perspective_name: str, prior: "MacroPrior") -> str:
    n = perspective_name.lower()
    if ("rates" in n or "macro" in n) and (prior.fed_cut_3m > 0.80 or prior.fed_cut_3m < 0.20):
        return f"Crowded: market prices fed-cut path at {prior.fed_cut_3m:.0%}; limited repricing edge."
    if "equit" in n and prior.soft_landing > 0.70:
        return f"Consensus-heavy: soft-landing at {prior.soft_landing:.0%}; asymmetric risk is to disappointment."
    if "commod" in n and prior.oil_spike > 0.55:
        return f"Oil-spike odds elevated at {prior.oil_spike:.0%}; some premium already in the curve."
    return "No obvious crowding flag from prediction-market positioning."


class TradeIdeaEngine:
    def __init__(self, regime: "MacroRegime", prior: "MacroPrior", indicators: "IndicatorSummary"):
        self.regime, self.prior, self.ind = regime, prior, indicators

    def _from_view(self, pname: str, view) -> Optional[TradeIdea]:
        if abs(view.signal_score) < MIN_SIGNAL:
            return None
        if any(tok in view.instrument.lower() for tok in _NON_TRADEABLE):
            return None  # context/regime view, not a tradeable expression

        # ViewItem carries no attribution weights; synthesise from its rationale.
        drivers = view.drivers[:3] if getattr(view, "drivers", None) else [(view.rationale[:90], 1.0)]
        check, mult = _hard_data_gate(_macro_beta(pname, view), self.ind)
        adj = max(0.0, min(1.0, view.conviction * mult))
        tier = "HIGH" if (adj >= TIER_HIGH and check != "conflicts") else ("MEDIUM" if adj >= TIER_MEDIUM else "WATCH")

        return TradeIdea(
            rank=0,
            thesis=f"{view.direction.upper()} {view.instrument} — {view.rationale[:110]}",
            perspective=pname, instrument=view.instrument, direction=view.direction,
            signal_score=round(view.signal_score, 3),
            base_conviction=round(view.conviction, 3), adj_conviction=round(adj, 3),
            tier=tier, sizing=_SIZING[tier], drivers=drivers,
            invalidation=_invalidation(view, drivers), catalyst=_catalyst_for(pname),
            timeframe=getattr(view, "timeframe", "2-6 weeks"),
            hard_data_check=check, crowding=_crowding(pname, self.prior),
            risk_flags=list(getattr(view, "risk_flags", []) or []),
        )

    def generate(self, perspectives: list, top_n: int = 8) -> list[TradeIdea]:
        ideas = [i for p in perspectives for v in p.views if (i := self._from_view(p.name, v))]
        # Dedup: keep highest adj_conviction per (instrument, direction).
        best: dict = {}
        for i in ideas:
            key = (i.instrument, i.direction)
            if key not in best or i.adj_conviction > best[key].adj_conviction:
                best[key] = i
        ranked = sorted(best.values(), key=lambda x: x.adj_conviction, reverse=True)
        for n, i in enumerate(ranked, 1):
            i.rank = n
        return ranked[:top_n]


if __name__ == "__main__":
    from indicator_engine import IndicatorEngine

    class _V:
        def __init__(self, instrument, direction, score, conv, rationale, tf="2-6 weeks"):
            self.instrument, self.direction, self.signal_score = instrument, direction, score
            self.conviction, self.rationale, self.timeframe, self.risk_flags = conv, rationale, tf, []

    class _P:
        def __init__(self, name, views): self.name, self.views = name, views

    class _Regime: label, confidence = "Goldilocks", 0.70
    class _Prior: fed_cut_3m, soft_landing, oil_spike = 0.62, 0.72, 0.30

    perspectives = [
        _P("Equities", [_V("US Equities (SPX)", "long", 0.42, 0.55, "Earnings firm; soft-landing priced high")]),
        _P("Rates", [_V("US 2Y", "long", 0.38, 0.50, "Fed cut probability rising into next meeting")]),
        _P("Commodities", [_V("Gold", "long", 0.30, 0.45, "Risk-off hedge; real-rate path lower", "4-12 weeks")]),
    ]
    ind = IndicatorEngine(live=False).run()
    for idea in TradeIdeaEngine(_Regime(), _Prior(), ind).generate(perspectives):
        print(f"\n#{idea.rank} [{idea.tier}] {idea.thesis}")
        print(f"    conv {idea.base_conviction:.2f} -> {idea.adj_conviction:.2f} (hard {idea.hard_data_check})")
        print(f"    invalidation: {idea.invalidation}")
