# Do tail strikes lag? Intraday information flow across Kalshi Fed-rate markets

**Question.** When CPI or jobs-report data is released, do the tradable quotes of tail
strikes in Kalshi's Fed-rate threshold markets ("will the rate be above X% after meeting M?")
update more slowly than those of central strikes?

**Design.** Event study at 1-minute resolution around 8:30 ET releases. CPI is the
discovery sample; jobs reports (NFP) are an untouched replication sample.
Full spec: [`notes/research-spec.md`](notes/research-spec.md).

*Status: data, estimators, simulation and power analysis done (six major 8:30 releases); the pre-registration is next.*

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.release_calendar   # → data/processed/releases.csv
.venv/bin/python -m src.market_map         # → data/processed/markets.csv, events.csv
.venv/bin/python -m src.pull_kalshi        # demo: Sept 6, 2024 jobs report
.venv/bin/python -m src.bulk_pull          # → data/processed/pairs.csv, candles_1m.parquet (~20 min first run)
.venv/bin/python -m src.clean              # → data/processed/panel.parquet
.venv/bin/python -m src.strike_labels      # → data/processed/strikes.parquet, meetings.parquet
.venv/bin/python -m src.moves              # → data/processed/moves.parquet
# placebo: quiet 8:30 windows, same pipeline with --placebo (→ placebo_*.parquet)
.venv/bin/python -m src.placebo            # → data/processed/placebo_days.csv
.venv/bin/python -m src.bulk_pull --placebo && .venv/bin/python -m src.clean --placebo
.venv/bin/python -m src.strike_labels --placebo && .venv/bin/python -m src.moves --placebo

# the main test (run once, after the freeze commit)
.venv/bin/python -m src.simulation      # equal-speed benchmark, versions a/b/q, 500 runs each (~2-3 h, 3 workers)
.venv/bin/python -m src.main_test       # → results/main_test/ (T1 verdict, T2, secondary, consistency, robustness)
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
src/moves.py             per-strike starting level, moves by minute, eventual moves, completion ratios, spread rule
src/weights.py           precision of each price: spread noise + staleness (drift variance x quote age)
src/first_update.py      time to first quote change after the release, with censoring
src/placebo.py           quiet days (no 8:30 news) matched to each release by weekday and date
src/completion.py        measure 1: completion regression (per-release slopes, distance term, weights, clustering, Holm, bands, leave-one-out, errors-in-variables correction)
src/simulation.py        equal-speed simulation: common completion path + real spreads, ticks, floor; (b) real update times; (q) simulated quote refresh times
src/main_test.py         the main test: everything in the analysis plan, one run, tables in results/main_test/
src/power.py             power analysis: slow-value and late-quote fake lags, every candidate test (`python -m src.power`, ~40 min, 3 workers on 8 GB)
src/survival.py          measure 2: time to first update (Kaplan-Meier, log-rank, Cox with liquidity controls, Cox vs placebo, proportional-hazards check)
src/http.py              throttled GET with retries
tests/                   one test file per module
notes/                   research spec (plan, methods, checks, related work, findings)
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
