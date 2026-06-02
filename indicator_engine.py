"""
indicator_engine.py
The HARD-DATA track: pulls macro series (FRED), classifies each as leading /
coincident / lagging, and compiles per-bucket composites, diffusion, a business-
cycle phase, and a single hard-data score. Kept separate from the LLM/forward
track on purpose: the divergence between measured and expected is the signal.

Live mode uses the free FRED API (key in config); falls back to a deterministic
stub scenario when no key is set, matching the --live-polymarket pattern. Stdlib only.
"""

import json
import math
import random
import urllib.request
import urllib.parse
from dataclasses import dataclass, field, asdict
from typing import Optional

try:
    from config import API_KEYS
    FRED_KEY = API_KEYS.get("FRED_API_KEY", "")
except Exception:
    FRED_KEY = ""

# Registry. invert=True when a HIGHER value is contractionary (we flip the sign so
# a positive contribution always means expansionary). transform: sym6 = 6m symmetric
# % change (Conference Board style), yoy = 12m % change, lvl = z-score of the level
# (spreads/curve), lvlchg = level change vs 6m ago (rates/unemployment).
INDICATOR_REGISTRY = {
    "yield_curve_10y2y": {"fred": "T10Y2Y",  "bucket": "leading",    "invert": False, "transform": "lvl",    "name": "10Y-2Y Treasury spread"},
    "initial_claims":    {"fred": "ICSA",     "bucket": "leading",    "invert": True,  "transform": "sym6",   "name": "Initial jobless claims"},
    "building_permits":  {"fred": "PERMIT",   "bucket": "leading",    "invert": False, "transform": "sym6",   "name": "Building permits"},
    "consumer_sentiment":{"fred": "UMCSENT",  "bucket": "leading",    "invert": False, "transform": "sym6",   "name": "U.Mich consumer sentiment"},
    "capex_new_orders":  {"fred": "NEWORDER", "bucket": "leading",    "invert": False, "transform": "sym6",   "name": "Core capital goods new orders"},
    "equity_index":      {"fred": "SP500",    "bucket": "leading",    "invert": False, "transform": "sym6",   "name": "S&P 500 level"},
    "credit_spread_baa": {"fred": "BAA10Y",   "bucket": "leading",    "invert": True,  "transform": "lvl",    "name": "BAA-10Y credit spread"},
    "nonfarm_payrolls":  {"fred": "PAYEMS",   "bucket": "coincident", "invert": False, "transform": "sym6",   "name": "Nonfarm payrolls"},
    "industrial_prod":   {"fred": "INDPRO",   "bucket": "coincident", "invert": False, "transform": "sym6",   "name": "Industrial production"},
    "real_income":       {"fred": "W875RX1",  "bucket": "coincident", "invert": False, "transform": "sym6",   "name": "Real personal income ex-transfers"},
    "real_retail_sales": {"fred": "RRSFS",    "bucket": "coincident", "invert": False, "transform": "sym6",   "name": "Real retail & food sales"},
    "unemployment_rate": {"fred": "UNRATE",   "bucket": "lagging",    "invert": True,  "transform": "lvlchg", "name": "Unemployment rate"},
    "core_cpi":          {"fred": "CPILFESL", "bucket": "lagging",    "invert": False, "transform": "yoy",    "name": "Core CPI (YoY)"},
    "unemp_duration":    {"fred": "UEMPMEAN", "bucket": "lagging",    "invert": True,  "transform": "sym6",   "name": "Avg duration of unemployment"},
}


@dataclass
class IndicatorReading:
    key: str
    name: str
    bucket: str
    latest_value: float
    transform: str
    roc: float           # transformed reading (raw)
    z_score: float       # momentum vs trailing mean (diagnostic)
    contribution: float  # sign-adjusted, squashed to [-1, +1] (expansion = +)
    trend: str           # improving | deteriorating | flat
    n_obs: int


@dataclass
class BucketComposite:
    bucket: str
    composite: float       # [-1, +1], expansion-positive
    diffusion: float       # [-1, +1]: (2 * frac_improving) - 1
    n_components: int
    components: list = field(default_factory=list)


@dataclass
class IndicatorSummary:
    leading: BucketComposite
    coincident: BucketComposite
    lagging: BucketComposite
    coincident_lagging_ratio_z: float   # CEI/LAG ratio: itself a leading signal
    cycle_phase: str
    phase_confidence: float
    phase_rationale: str
    hard_data_score: float              # single hard-data read [-1,+1], expansion-positive
    readings: dict = field(default_factory=dict)
    data_mode: str = "stub"             # live | stub


# ── FRED client + deterministic stub ──────────────────────────────────────────
class FredClient:
    BASE = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key: str = FRED_KEY, timeout: int = 15):
        self.api_key, self.timeout = api_key, timeout

    def series(self, fred_id: str, n: int = 36) -> list[float]:
        params = urllib.parse.urlencode({"series_id": fred_id, "api_key": self.api_key,
                                         "file_type": "json", "sort_order": "desc", "limit": n})
        req = urllib.request.Request(f"{self.BASE}?{params}", headers={"User-Agent": "macro-signal/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            obs = json.loads(resp.read().decode()).get("observations", [])
        vals = [float(o["value"]) for o in obs if o.get("value") not in (".", "", None)]
        return list(reversed(vals))   # oldest -> newest


def _stub_series() -> dict[str, list[float]]:
    """'Late-cycle with cracks': leading rolling over, coincident still positive,
    lagging sticky. Designed to diverge from a benign LLM regime. Seeded."""
    rng = random.Random(7)
    # (base, monthly_trend, recent_bend_last6, noise_sd). Only leading bends down.
    spec = {
        "T10Y2Y":  (-0.40, 0.018, 0.05, 0.05), "ICSA": (215000, 1500, 6000, 4000),
        "PERMIT":  (1480, -6, -22, 14),         "UMCSENT": (69, -0.5, -1.4, 1.1),
        "NEWORDER":(73500, 60, -180, 260),      "SP500": (5300, 28, 30, 70),
        "BAA10Y":  (1.55, 0.004, 0.04, 0.05),   "PAYEMS": (158000, 150, 0, 30),
        "INDPRO":  (102.6, 0.10, 0, 0.10),      "W875RX1": (16550, 16, 0, 12),
        "RRSFS":   (228000, 210, 0, 150),       "UNRATE": (3.9, 0.012, 0.03, 0.04),
        "CPILFESL":(312, 0.9, 0.7, 0.4),        "UEMPMEAN": (20.5, 0.06, 0.18, 0.25),
    }
    out, n = {}, 30
    for fid, (base, trend, bend, sd) in spec.items():
        vals = []
        for i in range(n):
            v = base + trend * i + rng.gauss(0, sd)
            if i >= n - 6:
                v += bend * (i - (n - 7))
            vals.append(round(v, 2))
        out[fid] = vals
    return out


# ── Transforms + standardisation ──────────────────────────────────────────────
def _sym6(v):   return [200.0 * (v[t] - v[t-6]) / (v[t] + v[t-6]) if (v[t] + v[t-6]) else 0.0 for t in range(6, len(v))]
def _yoy(v):    return [100.0 * (v[t] - v[t-12]) / v[t-12] if v[t-12] else 0.0 for t in range(12, len(v))]
def _lvlchg(v): return [v[t] - v[t-6] for t in range(6, len(v))]

def _transform(v, kind):
    return {"sym6": _sym6, "yoy": _yoy, "lvlchg": _lvlchg}.get(kind, lambda x: list(x))(v)

def _std(s):
    if len(s) < 2: return 0.0
    mu = sum(s) / len(s)
    return math.sqrt(sum((x - mu) ** 2 for x in s) / len(s))

def _zscore(s):
    sd = _std(s)
    return (s[-1] - sum(s) / len(s)) / sd if (len(s) >= 4 and sd > 1e-9) else 0.0

def _squash(z): return math.tanh(z / 1.5)


class IndicatorEngine:
    def __init__(self, live: bool = False):
        self.live = live and bool(FRED_KEY)
        self.fred = FredClient() if self.live else None
        self._stub = None if self.live else _stub_series()

    def _raw_series(self, fred_id: str) -> list[float]:
        if self.live:
            try:
                return self.fred.series(fred_id, n=36)
            except Exception as e:
                print(f"  [IND] FRED fetch failed for {fred_id}: {e}. Using stub.")
                self._stub = self._stub or _stub_series()
        return (self._stub or {}).get(fred_id, [])

    def read_indicator(self, key: str) -> Optional[IndicatorReading]:
        meta = INDICATOR_REGISTRY[key]
        raw = self._raw_series(meta["fred"])
        if len(raw) < 8:
            return None
        transformed = _transform(raw, meta["transform"])
        if len(transformed) < 4:
            return None

        roc, z = transformed[-1], _zscore(transformed)
        # Level indicators (curve/spread) use deviation from normal (mean-subtracted z).
        # Growth rates are vol-scaled WITHOUT mean subtraction, so a steady grower
        # stays positive instead of decaying toward zero (Conference Board approach).
        if meta["transform"] == "lvl":
            standardized = z
        else:
            sd = _std(transformed)
            standardized = (roc / sd) if sd > 1e-9 else 0.0
        contribution = _squash(standardized)

        if meta["invert"]:
            contribution, z = -contribution, -z

        slope = transformed[-1] - transformed[-3] if len(transformed) >= 3 else 0.0
        if meta["invert"]:
            slope = -slope
        trend = "improving" if slope > 0.05 else ("deteriorating" if slope < -0.05 else "flat")

        return IndicatorReading(key, meta["name"], meta["bucket"], round(raw[-1], 2),
                                meta["transform"], round(roc, 3), round(z, 3),
                                round(contribution, 3), trend, len(raw))

    def _bucket(self, readings: list, bucket: str) -> BucketComposite:
        members = [r for r in readings if r.bucket == bucket]
        if not members:
            return BucketComposite(bucket, 0.0, 0.0, 0)
        composite = sum(r.contribution for r in members) / len(members)
        diffusion = 2 * (sum(r.contribution > 0 for r in members) / len(members)) - 1
        return BucketComposite(bucket, round(composite, 4), round(diffusion, 4),
                               len(members), [r.key for r in members])

    def _infer_phase(self, lead, coin, lag) -> tuple[str, float, str]:
        """Phase from leading/coincident; lagging turns LAST so 'lagging firm while
        leading rolls over' is the textbook late-cycle fingerprint."""
        L, C, G, t = lead.composite, coin.composite, lag.composite, 0.10
        if L > t and C > t:
            return "Mid-cycle Expansion", round(min(0.5 + 0.5 * min(abs(L), abs(C)), 0.9), 3), \
                   "Leading and coincident both expanding; cycle has runway."
        if L < -t and C > t:
            tail = "still firm confirms" if G > 0 else "softening, transition advancing"
            return "Late-cycle / Approaching Peak", round(min(0.55 + 0.4 * min(abs(L), abs(C)), 0.9), 3), \
                   f"Leading rolling over while coincident still positive. Late-cycle warning; lagging {tail}."
        if L < -t and C < -t:
            return "Contraction", round(min(0.5 + 0.5 * min(abs(L), abs(C)), 0.9), 3), \
                   "Leading and coincident both contracting; recessionary dynamics in train."
        if L > t and C < -t:
            return "Early-cycle / Recovery", round(min(0.55 + 0.4 * min(abs(L), abs(C)), 0.9), 3), \
                   "Leading turning up ahead of still-weak coincident; trough behind us."
        return "Transition / Inconclusive", 0.35, "Buckets near neutral or mixed; no clean cyclical read."

    def run(self) -> IndicatorSummary:
        readings = [r for r in (self.read_indicator(k) for k in INDICATOR_REGISTRY) if r]
        lead = self._bucket(readings, "leading")
        coin = self._bucket(readings, "coincident")
        lag = self._bucket(readings, "lagging")
        phase, conf, rat = self._infer_phase(lead, coin, lag)
        # Leading weighted highest (forward edge); lagging discounted (confirms the past).
        hard = round(max(-1.0, min(1.0, 0.50 * lead.composite + 0.35 * coin.composite + 0.15 * lag.composite)), 4)
        return IndicatorSummary(
            leading=lead, coincident=coin, lagging=lag,
            coincident_lagging_ratio_z=round(coin.composite - lag.composite, 4),
            cycle_phase=phase, phase_confidence=conf, phase_rationale=rat,
            hard_data_score=hard, readings={r.key: asdict(r) for r in readings},
            data_mode="live" if self.live else "stub",
        )


if __name__ == "__main__":
    s = IndicatorEngine(live=False).run()
    print(f"\nHARD-DATA TRACK ({s.data_mode})\n" + "=" * 60)
    for b in (s.leading, s.coincident, s.lagging):
        print(f"  {b.bucket:<11} composite={b.composite:+.3f}  diffusion={b.diffusion:+.2f}  (n={b.n_components})")
    print(f"  CEI/LAG ratio: {s.coincident_lagging_ratio_z:+.3f}")
    print(f"\n  PHASE: {s.cycle_phase}  (conf {s.phase_confidence:.0%})\n         {s.phase_rationale}")
    print(f"  HARD-DATA SCORE: {s.hard_data_score:+.3f}\n")
    for r in s.readings.values():
        print(f"    {r['name']:<34} contrib={r['contribution']:+.2f}  z={r['z_score']:+.2f}  {r['trend']}")
