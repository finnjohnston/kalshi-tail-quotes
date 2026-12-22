# Do tail strikes lag? Intraday information flow across Kalshi Fed-rate markets

**Question.** When CPI or jobs-report data is released, do the tail strikes of Kalshi's
Fed-rate threshold markets ("will the rate be above X% after meeting M?") reprice more
slowly than the central strikes?

**Design.** Event study at 1-minute resolution around 8:30 ET releases. CPI is the
discovery sample; jobs reports (NFP) are an untouched replication sample.
Full spec: [`notes/05-research-spec.md`](notes/05-research-spec.md).

*Status: data pipeline and strike labels done; completion ratios and the main test next.*

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.release_calendar   # → data/processed/releases.csv
.venv/bin/python -m src.market_map         # → data/processed/markets.csv, events.csv
.venv/bin/python -m src.pull_kalshi        # demo: Sept 6, 2024 jobs report
.venv/bin/python -m src.bulk_pull          # → data/processed/pairs.csv, candles_1m.parquet (~20 min first run)
.venv/bin/python -m src.clean              # → data/processed/panel.parquet
.venv/bin/python -m src.strike_labels      # → data/processed/strikes.parquet, meetings.parquet
.venv/bin/python -m pytest                 # checks (add -m "not network" to stay offline)
```

All data comes from public, keyless APIs: ALFRED (St. Louis Fed) for release dates and
the Kalshi trade API for markets and candles. Raw responses are cached in `data/raw/`
(gitignored).

## Layout

```
src/release_calendar.py  CPI/NFP release times (8:30 ET → UTC), same-morning contamination flags
src/market_map.py        every KXFED/FED event → strike tickers, and which endpoint serves them
src/pull_kalshi.py       1-minute candle fetcher (historical + live endpoints, cached)
src/bulk_pull.py         candles for every (release, strike): next 3 meetings, -30 to +120 min
src/clean.py             sparse candles → full minute grid of bid/ask/mid with quality flags
src/strike_labels.py     sample rules, implied rate distribution (difference matrix, isotonic fix), central/tail labels
src/http.py              throttled GET with retries
tests/                   one test file per module
notes/                   literature review, gap ranking, research spec
```

## Data notes

- **Releases:** 66 CPI + 66 NFP, Jun 2021–Dec 2026. Includes the delayed 2025-shutdown
  releases. ALFRED also logs revision-only publications (February seasonal-factor
  revisions, a 2024 benchmark preview); these are excluded by hand in
  `release_calendar.NOT_HEADLINE`, with a reason for each.
- **Markets:** 52 events, 660 strike markets. 2021–early-2022 events have only 1–4
  strikes and will fall out of the sample. Events settled before Kalshi's historical
  cutoff are served by `/historical/...`, newer ones by `/series/KXFED/...`.
- **Candles are sparse:** Kalshi emits a candle only in minutes when something changed,
  so quotes must be forward-filled onto a full minute grid.
