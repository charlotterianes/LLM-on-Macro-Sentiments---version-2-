# Macro LLM Signal Pipeline — v2.0

LLM-powered macro sentiment aggregation for quantitative portfolio management teams.
Processes central bank communications (in native languages), earnings calls, prediction
market data, and informal sentiment into structured 6-perspective portfolio signals.

---

## Architecture

```
config.py               ← All API keys, weights, toggles — EDIT THIS FIRST
language_processor.py   ← Multilingual CB analysis (zh/de/ja/fr/ko...)
central_bank_analyzer.py← 10 CB statements → hawkish/dovish scores
earnings_analyzer.py    ← Earnings transcripts → sector sentiment
polymarket_client.py    ← Prediction market probabilities
sentiment_sources.py    ← LinkedIn / Reddit / Twitter / Stocktwits / NewsAPI
perspectives.py         ← 6-perspective signal decomposition
signal_aggregator.py    ← Final portfolio signal + regime classification
indicator_engine.py     ← HARD-DATA track: leading/coincident/lagging (FRED)
trade_idea_engine.py    ← Ranked, decision-ready trade ideas (conviction-gated)
macro_brief.py          ← Two-track reconciliation + PM morning brief
main.py                 ← Orchestrator (run this)
```

## Two tracks, not one number

The pipeline runs two parallel reads and reconciles them rather than blending them.
The SOFT/forward track (CB tone, earnings, Polymarket, informal sentiment) measures
expectations; the HARD track (`indicator_engine.py`) measures what the economy has
actually printed. `macro_brief.py` scores their agreement and lets it drive confidence.
When they diverge (for example a benign forward regime while leading indicators roll
over), the divergence is the headline insight, not an averaged-away middle. The hard
track never adds to a signal score; it modulates trade-idea conviction and gates the tier.

Every run writes `outputs/signal_<ts>.json` (now including `hard_data_track`,
`reconciliation`, and ranked `trade_ideas`) plus `outputs/brief_<ts>.md`, the
one-screen PM brief.

---

## Quick Start

```bash
pip install anthropic

export ANTHROPIC_API_KEY=sk-ant-...   # required
python main.py                        # demo mode, stub data

# Live indicator data (free FRED key) and echo the morning brief
export FRED_API_KEY=...               # fred.stlouisfed.org
python main.py --live-indicators --brief

# With live Polymarket
python main.py --live-polymarket

# Enable Reddit sentiment
export REDDIT_CLIENT_ID=...
export REDDIT_CLIENT_SECRET=...
python main.py --enable reddit

# Adjust weights at runtime
python main.py --enable reddit --weight reddit 0.15 --weight polymarket 0.40
```

---

## Data Sources

### Where Each Input Comes From

| Data Type | Default Source | Where Configured | Cost |
|---|---|---|---|
| CB statements | Scraper (CB websites) | `config.py` DATA_SOURCES["cb_statements"]["active"] | Free |
| Earnings transcripts | Manual paste / Seeking Alpha | `config.py` DATA_SOURCES["earnings_transcripts"]["active"] | Free–$239/yr |
| Macro data (CPI/NFP) | FRED API | `config.py` DATA_SOURCES["macro_data"]["FRED"] | Free |
| BLS data | BLS public API | `config.py` DATA_SOURCES["macro_data"]["BLS"] | Free |
| Prediction markets | Polymarket public API | No config needed | Free |
| News headlines | NewsAPI | `config.py` / env var | Free (100/day) |
| Reddit | Reddit public API | env var | Free |
| Twitter/X | Twitter API v2 | env var | $100/mo |
| LinkedIn | Manual paste | `main.py` MANUAL_LINKEDIN_POSTS | Free (manual) |
| Stocktwits | Public API | No config needed | Free |

### Central Bank Document URLs (Scraper Mode)

The scraper pulls directly from official CB websites. No credentials needed.

| CB | Primary Language | Source URL |
|---|---|---|
| FED | English | https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm |
| ECB | English / German | https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html |
| PBOC | **Chinese** | https://www.pbc.gov.cn/en/3688229/3688335/ |
| BOJ | **Japanese** | https://www.boj.or.jp/en/mopo/mpmdeci/ |
| BOE | English | https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes |
| RBA | English | https://www.rba.gov.au/monetary-policy/rba-board-minutes/ |
| BOC | English / French | https://www.bankofcanada.ca/core-functions/monetary-policy/key-interest-rate/ |
| SNB | German / French | https://www.snb.ch/en/the-snb/mandates-goals/monetary-policy |
| RBI | English | https://rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx |
| RBNZ | English | https://www.rbnz.govt.nz/monetary-policy/official-cash-rate-decisions |

Chinese (PBOC) and Japanese (BOJ) documents are automatically detected and
routed to the multilingual analyzer in `language_processor.py`.
The LLM reads them natively — no translation API needed.

### Bloomberg (Premium — Swap In Here)

Requires: Active Bloomberg Terminal licence + blpapi Python SDK.

```python
# In central_bank_analyzer.py, replace text loading with:
import blpapi
session = blpapi.Session()
session.start()
session.openService("//blp/news")
service = session.getService("//blp/news")
request = service.createRequest("NewsSearchRequest")
request.set("query", "FOMC statement monetary policy")
request.set("dateFrom", "2025-01-01T00:00:00")
# Set config.py DATA_SOURCES["cb_statements"]["active"] = "bloomberg"
```

Contact: Bloomberg sales team → request BLPAPI access for your terminal.
No public registration URL — done through your institutional relationship.

### Refinitiv / LSEG (Premium — Swap In Here)

Requires: LSEG Workspace licence + refinitiv-data Python SDK.

```bash
pip install refinitiv-data
```

```python
# In earnings_analyzer.py, replace text loading with:
import refinitiv.data as rd
rd.open_session(app_key=os.getenv("REFINITIV_APP_KEY"))
# StreetEvents product for earnings transcripts:
transcript = rd.get_data("TR.TranscriptText", universe=["AAPL.O"])
# Set config.py DATA_SOURCES["earnings_transcripts"]["active"] = "refinitiv"
```

Register: https://developers.lseg.com → create an app → copy App Key
Set env var: `export REFINITIV_APP_KEY=your-key-here`

### FRED API (Free — US Macro Data)

Register: https://fred.stlouisfed.org/docs/api/api_key.html (free, instant)
Set env var: `export FRED_API_KEY=your-key-here`

Series used (see `config.py` DATA_SOURCES["macro_data"]["FRED"]["series"]):

| Series ID | Indicator | Release Schedule |
|---|---|---|
| CPIAUCSL | CPI All Urban | Monthly (mid-month) |
| PCEPILFE | Core PCE (Fed's preferred) | Monthly |
| UNRATE | Unemployment rate | Monthly |
| PAYEMS | Non-farm payrolls | Monthly (first Friday) |
| GDP | GDP | Quarterly |
| FEDFUNDS | Fed funds rate | Monthly |
| DGS10 | 10Y Treasury yield | Daily |
| DGS2 | 2Y Treasury yield | Daily |
| VIXCLS | VIX | Daily |
| DCOILWTICO | WTI crude oil price | Daily |

### BLS API (Free — Bureau of Labor Statistics)

No API key required for basic access.
URL: https://api.bls.gov/publicAPI/v2/timeseries/data/
Data: CPI, PPI, JOLTS (job openings), employment by sector.

### IMF Data Mapper (Free)

URL: https://www.imf.org/external/datamapper/api/v1/
No key needed. GDP growth, inflation, CA balance by country.
Useful for cross-country growth differentials in macro perspective.

---

## API Key Configuration

### Step 1: Set environment variables (recommended)

```bash
# Core (required)
export ANTHROPIC_API_KEY=sk-ant-...

# Free sources
export FRED_API_KEY=...              # fred.stlouisfed.org
export REDDIT_CLIENT_ID=...          # reddit.com/prefs/apps → script type
export REDDIT_CLIENT_SECRET=...
export NEWSAPI_KEY=...               # newsapi.org

# Paid sources
export TWITTER_BEARER_TOKEN=...      # developer.twitter.com, $100/mo Basic
export REFINITIV_APP_KEY=...         # developers.lseg.com
export UNUSUAL_WHALES_TOKEN=...      # unusualwhales.com/api, ~$50/mo
```

### Step 2: Toggle sources in config.py

```python
# config.py — SENTIMENT_SOURCES section
SENTIMENT_SOURCES = {
    "polymarket": SourceConfig(enabled=True,  weight=0.35, ...),  # always recommended on
    "linkedin":   SourceConfig(enabled=False, weight=0.25, ...),  # manual paste only
    "twitter_x":  SourceConfig(enabled=False, weight=0.20, ...),  # needs paid API
    "reddit":     SourceConfig(enabled=False, weight=0.10, ...),  # free, flip to True
    "stocktwits": SourceConfig(enabled=False, weight=0.05, ...),  # free contrarian signal
    "newsapi":    SourceConfig(enabled=False, weight=0.05, ...),  # 100 req/day free
}
```

### Step 3: Adjust signal weights in config.py

```python
# config.py — SIGNAL_WEIGHTS section
SIGNAL_WEIGHTS = {
    "central_bank":       0.40,   # increase for macro focus
    "earnings":           0.30,   # increase for equity-driven team
    "informal_sentiment": 0.30,   # decrease if you distrust soft signals
}
```

---

## Sentiment Sources Guide

### Polymarket (Recommended ON)
Real-money prediction market probabilities. Treated as calibrated Bayesian priors,
not sentiment. Highest credibility of all informal sources. No API key needed.
URL: https://polymarket.com | API: https://clob.polymarket.com

Markets tracked: Fed cut timing (per quarter), ECB/BOJ path, US recession 12m,
inflation >3%, soft landing, Taiwan/China geo risk, oil >$100.

### LinkedIn (High Quality, Manual Only)
LinkedIn prohibits automated scraping (ToS Section 8.2). Two compliant approaches:
- Manual: copy post text into `MANUAL_LINKEDIN_POSTS` in `main.py`
- RapidAPI: ~$10/mo, search: https://rapidapi.com/search/linkedin

Accounts to watch (pre-configured in `config.py` LINKEDIN_NOTABLE_ACCOUNTS):
Ray Dalio, Howard Marks, Mohamed El-Erian, Larry Fink, Jamie Dimon, David Tepper,
Bill Ackman, Scott Bessent, Cathie Wood, Nouriel Roubini.

Weight: 0.25 (high — these are informed market participants with reputational skin in game).

### Twitter/X (Good, Paid)
Requires Twitter API v2 Basic tier ($100/mo).
Register: https://developer.twitter.com → Projects & Apps → Keys and Tokens

Accounts monitored (see `config.py` TWITTER_MACRO_ACCOUNTS):
@NickTimiraos (WSJ/Fed reporter — near-primary source), @federalreserve, @ecb,
@elerian, @JustinWolfers, @TheStalwart, macro economists and journalists.

Weight: 0.20. Note: @zerohedge included at low weight as contrarian signal.

### Reddit (Noisy, Tiered Quality, Free)
Register app: https://www.reddit.com/prefs/apps (choose "script" type)
No cost. Uses direct JSON API without PRAW dependency.

Quality tiers (see `config.py` REDDIT_SOURCES):
- High (1.5x weight): r/MacroEconomics, r/investing, r/SecurityAnalysis
- Medium (1.0x): r/stocks, r/StockMarket, r/economics
- Contrarian (0.3x, FLIPPED): r/wallstreetbets, r/Superstonk

Weight: 0.10 (low — Reddit is noisy; WSB is explicitly used as contrarian).

### Stocktwits (Free, Contrarian Signal)
No API key needed. Retail trader bull/bear sentiment on: SPY, QQQ, GLD, TLT, USO, DXY.
Treated as contrarian — retail crowding is a fading signal for institutional PMs.
Weight: 0.05.

### NewsAPI (Free Tier, Aggregated Headlines)
Register: https://newsapi.org (free: 100 req/day)
Queries: Fed/ECB monetary policy, recession risk, CPI data, China/PBOC, energy prices.
Weight: 0.05.

### Suggested Additional Sources (Not Yet Implemented)

| Source | What It Adds | API Access | Cost |
|---|---|---|---|
| CFTC CoT Reports | Institutional futures positioning (non-commercial longs/shorts) | https://www.cftc.gov/MarketReports/CommitmentsofTraders/ | Free |
| Unusual Whales | Options flow — large unusual trades signal informed positioning | https://unusualwhales.com/api | ~$50/mo |
| Google Trends | Retail search interest: "recession", "inflation", "bank run" as fear proxy | https://pytrends.readthedocs.io/ | Free |
| EPFR Fund Flows | Cross-border capital flows by asset class and geography | EPFR Global API | Institutional ($) |
| BofA Bull/Bear | BofA's proprietary sentiment indicator — widely followed | Bloomberg terminal | Premium |
| SentimenTrader | Quantified sentiment across multiple sources, options, surveys | sentimentrader.com | ~$150/mo |
| Quandl/Nasdaq Data Link | Alt data: shipping, satellite, credit card spending | data.nasdaq.com | Tiered |

---

## Six Perspectives Output

Each pipeline run produces structured signals across:

| Perspective | Key Signals | Primary Inputs |
|---|---|---|
| **Macro** | Regime quadrant, global risk appetite, CB trajectory | All three layers |
| **Rates** | 2Y, 10Y, curve shape, breakevens, JGB, Bund | CB composite, Polymarket rate path |
| **FX** | G10 pairs, EM basket, safe havens, carry | CB per-bank stance differentials |
| **Equities** | Regional (US/EU/JP/EM/CN), sector rotation, style | Earnings composite, Polymarket |
| **Credit** | IG, HY, EM sovereign, iTraxx | Earnings composite, recession probability |
| **Commodities** | Oil, nat gas, copper, iron ore, gold, agriculture | Geo risk, China demand, oil spike probability |

---

## Multilingual Support

Native LLM analysis (no external translation API) for:

| Language | CB | Key Nuance Handled |
|---|---|---|
| Chinese (Simplified) | PBOC | 精准/灵活/稳健 qualifier shifts; 跨周期 framing |
| Japanese | BOJ | 緩やかに回復 vs 堅調; YCC flexibility language |
| German | Bundesbank / ECB | angemessen vs restriktiv; Preisstabilität emphasis |
| French | ECB / BOC | suffisamment restrictif; graduellement pace signals |
| Korean | BOK | 기준금리 direction; 가계부채 constraint language |

To add a new language: add guidance to `LANGUAGE_GUIDANCE` dict in `language_processor.py`.

---

## Output Schema

```json
{
  "generated_at": "2025-05-12T10:00:00Z",
  "macro_regime": {
    "label": "Goldilocks",
    "confidence": 0.70,
    "description": "...",
    "cb_composite": -0.05,
    "earnings_composite": 0.25,
    "polymarket_risk_off": 0.33
  },
  "perspectives": {
    "Macro": { "overall_signal": 0.3, "views": [...] },
    "Rates": { "overall_signal": 0.4, "views": [...] },
    "FX":   { "overall_signal": -0.2, "views": [...] },
    "Equities":   { "overall_signal": 0.3, "views": [...] },
    "Credit":     { "overall_signal": 0.2, "views": [...] },
    "Commodities":{ "overall_signal": 0.1, "views": [...] }
  },
  "fx_matrix": {
    "USD/EUR": { "direction": "long EUR", "relative_hawkishness": -0.18 }
  },
  "sector_rotation": ["Energy", "Financials", "Industrials", ...],
  "informal_sentiment": {
    "composite": { "composite_score": 0.12, "confidence": 0.55 },
    "source_breakdown": {
      "polymarket": { "score": 0.18, "enabled": true, "weight": 0.35 },
      "reddit":     { "score": -0.05, "enabled": false, "weight": 0.10 }
    }
  },
  "key_risks": ["...", "..."],
  "data_quality": { "overall_signal_quality": 0.68 }
}
```

---

## Production Deployment Checklist

1. Wire Bloomberg/Refinitiv feeds (replace SAMPLE_CB_DOCUMENTS, SAMPLE_EARNINGS_TRANSCRIPTS)
2. Set up a scheduler (cron / Airflow): CB analysis post-meeting, earnings on report dates, Polymarket continuous (hourly)
3. Connect a database (PostgreSQL) for signal history — enables regime change alerting and signal decay analysis
4. Build a regime change alerter: notify when `macro_regime.label` changes or any perspective crosses conviction threshold
5. Run a 6-month backtest: compare generated signals to subsequent market returns for calibration
6. Add FRED API calls for coincident macro data (CPI, NFP) to enrich CB document context
