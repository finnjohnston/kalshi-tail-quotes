# Macroeconomic News and Tail-Strike Update Speed in Kalshi’s Fed-Rate Markets

**Question.** When major U.S. economic data comes out at 8:30 a.m. ET, do the tradable quotes
of *tail* strikes in Kalshi's Fed-rate markets ("will the rate be above X% after meeting M?")
update more slowly than those of *central* strikes near the expected rate?

**Answer: no.** Tail quotes change far less often than central quotes, but that is true on
every day, news or not. After a release, news speeds up tail quotes by about the same
proportion as central quotes. We can rule out a 3-step tail getting less than about 70% of
the center's news boost.

**Full paper:** [paper.pdf](paper.pdf)

![Share of quotes changed by minute after 8:30, central vs tail, news vs quiet days](results/figures/update_curves.png)

![Gap in share of the move completed per Fed step, vs the equal-speed benchmark, by minute](results/figures/completion_gap.png)

## Results

323 news days (CPI, jobs, PCE, PPI, retail sales, GDP; 2022–2026), 236 quiet days with no
8:30 news, 10,664 strike-days, 1-minute quotes from 8:00 to 10:30 ET.

| Test | Estimate (95% CI) | One-sided p | Reading |
|---|---|---|---|
| **Primary: do tail quotes react to news later?** Cox model of time to first quote change, news vs quiet days, hazard ratio of distance × news | **1.03** per Fed step (0.88–1.21) | 0.66 | No lag. A 3-step tail gets 1.11× the center's news boost (0.69–1.79) |
| **Key secondary: do tails move less of the way at first?** Share of the eventual move done at minutes 1–5, per step, vs an equal-speed simulation | +0.033 (+0.003 to +0.064) | 0.99 | No evidence of underreaction, but imprecise: across specifications it cannot rule out a 3-step tail ~10 points behind. The positive sign is not robust (unweighted +0.004, stricter sample −0.003) |

None of the six robustness checks or four consistency checks (2022–23 vs 2024–26, CPI + jobs
days vs the other releases) shows a significant lag. Tables: [`results/main_test/`](results/main_test/).


## How the test was kept honest

- **Benchmarks, not zero.** Tail prices are messy (1¢ ticks, a floor near 0¢, thin quoting),
  and messy prices look slow even when nothing is slow. The primary test compares news days
  with quiet days, so everyday thinness cancels out. The secondary test is measured against a
  simulation in which every strike moves at the same speed through the real frictions.
- **Plan fixed before looking.** Tests, significance rule (one-sided p < 0.05), robustness
  and consistency checks were written down and frozen in commit `329ed02` before any
  tail-vs-central comparison was run on real data. One later fix (a Cox optimizer fallback
  for one subgroup; headline unchanged) was logged in the plan in commit `d2d3803`.
- **Power checked first.** Fake worlds with known lags, built from the real spreads and move
  sizes, showed CPI alone was too weak; the event set was widened to six releases. The
  primary test detects a late-quote lag of roughly 25–30% (3-step tail vs center) with 80%
  probability.
- **Code checked on known answers.** Every estimator and the whole pipeline were run on fake
  data with and without a built-in lag (`tests/`, 79 offline tests).

**Limits.** Quotes, not beliefs: the study says nothing about how fast traders' views
update. One-minute data cannot see sub-minute speed. Order-book depth isn't observed. The
power analysis rests on placeholder speeds.

Full methods and related work: [paper.pdf](paper.pdf). The original analysis plan is
`notes/research-spec.md` as of commit `329ed02` (`git show 329ed02:notes/research-spec.md`).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.release_calendar   # → data/processed/releases.csv (8:30 news days)
.venv/bin/python -m src.market_map         # → data/processed/markets.csv, events.csv
.venv/bin/python -m src.bulk_pull          # → pairs.csv, candles_1m.parquet (cached; ~1 h first run)
.venv/bin/python -m src.clean              # → panel.parquet
.venv/bin/python -m src.strike_labels      # → strikes.parquet, meetings.parquet
.venv/bin/python -m src.moves              # → moves.parquet
# quiet days: same pipeline with --placebo (→ placebo_*.parquet)
.venv/bin/python -m src.placebo            # → placebo_days.csv
.venv/bin/python -m src.bulk_pull --placebo && .venv/bin/python -m src.clean --placebo
.venv/bin/python -m src.strike_labels --placebo && .venv/bin/python -m src.moves --placebo
# the main test
.venv/bin/python -m src.simulation         # equal-speed benchmark, 3 versions x 500 runs (~2 h, 3 workers)
.venv/bin/python -m src.main_test          # → results/main_test/
.venv/bin/python -m src.figures            # → results/figures/
.venv/bin/python -m pytest -m "not network"
```

All data comes from public, keyless APIs: ALFRED (St. Louis Fed) for release dates and the
Kalshi trade API for markets and candles. Raw responses are cached in `data/raw/` (gitignored).

## Layout

```
src/release_calendar.py  8:30 news days (six major releases), ET → UTC
src/market_map.py        every KXFED/FED event → strike tickers and endpoints
src/pull_kalshi.py       1-minute candle fetcher (historical + live endpoints, cached)
src/bulk_pull.py         candles for every (day, strike): next 3 meetings, -30 to +120 min
src/clean.py             sparse candles → full minute grid of bid/ask/mid with quality flags
src/strike_labels.py     sample rules, implied rate distribution, distance from the expected rate
src/moves.py             starting level, moves by minute, eventual moves, spread rule
src/weights.py           precision of each price: spread noise + staleness
src/first_update.py      time to first quote change, with censoring
src/placebo.py           quiet days matched to news days by weekday and date
src/survival.py          Kaplan-Meier, stratified log-rank and Cox, Cox vs quiet days (primary test)
src/completion.py        completion regression and its variants (key secondary test)
src/simulation.py        equal-speed simulation through the real frictions
src/power.py             power analysis with fake lags
src/main_test.py         the main test: everything in the analysis plan, one run
src/figures.py           README / write-up figures
tests/                   one test file per module
paper.pdf                the write-up
```
