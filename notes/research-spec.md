# Research spec: do tail quotes lag in Kalshi Fed-rate markets?

**Working title:** *Do the tails lag? How fast macro news reaches each strike of Kalshi's Fed-rate markets*

Last updated 2026-12-25. Deadline about 2027-01-21.

---

# Part 1 — The plan on one page

**Question.** When major U.S. economic data comes out at 8:30 ET, do the tradable quotes of *tail* strikes in Kalshi's Fed-rate markets update more slowly than those of *central* strikes?

- **H:** after major 8:30 releases, tail-strike quotes update more slowly than central-strike quotes: they react to the news later. (Whether they also move less of the way at first is the key secondary question.)
- **H0:** quotes at all strikes update at the same speed.

**Quotes, not beliefs.** We only see the prices people will trade at, never what they believe. So the claim is about quotes. Stale quotes, the price floor and market makers stepping away are then part of *how* a lag happens, not alternative explanations. Whether beliefs also update slowly is left as an open question.

**Data and scope.** Kalshi KXFED threshold contracts ("will the upper bound be above s% after meeting M?"), next 3 meetings per news day, 1-minute bid/ask from 8:00 to 10:30 ET. Events: 8:30 mornings with any of CPI, jobs, PCE, PPI, retail sales, GDP (323 usable days); quiet days with no 8:30 news as the comparison (236 usable).

**Analysis plan — decided before the main test.** Fixed before any tail-vs-central comparison on real data; after the main test is run, nothing here changes (any change is logged at the end of this block with its reason).

- **Primary test — T1: do tail quotes react to news later? (Cox vs quiet days, §2.5).** Minutes to first bid/ask change (1..120, censored at 120); news and quiet days stacked; covariates steps, steps × news, pre-release spread, log(1+quote changes), log(1+volume), meeting rank; stratified by day; Efron ties; SEs clustered by day. **H: hazard ratio of steps × news < 1. Significant if one-sided p < 0.05** (z = log HR / SE). Benchmark built in: quiet days absorb everyday tail–center differences (the ratio was 1.00 in every equal-speed simulation).
- **Key secondary — T2: do tail quotes move less of the way at first? (combined completion, §2.4).** One γ over minutes 1, 2, 5; endpoint +50..+59; per day × horizon slopes; weighted; clustered by day; compared with the equal-speed simulation (a): z = (γ − mean γ_sim) / SE. Reported with its one-sided p and 95% CI (as a bound), not used for the verdict.
- **Power (`results/power_summary.csv`, placeholder speeds, ±5–10 points):** T1 catches a late-quote lag of 25% behind (3-step tail vs center) 77% of the time and 50% behind ~100%; 80% power at roughly 25–30% behind. T2 catches a 50% slow-value lag only ~37% of the time, which is why it is secondary.
- **Result:** *supported* if T1 is significant; *not supported* otherwise, reported with T1's 95% CI and the detectable lag as an upper bound; tails significantly *faster* (HR > 1, p < 0.05 the other way) reported as such. T2 describes whether tails also underreact.
- **Other secondary** (reported, not used to judge H): γ at each minute with Holm; distance bands; Kaplan–Meier + stratified log-rank by label; news-day Cox vs simulations (a), (q); version (b) for the staleness share; proportional-hazards split.
- **Consistency checks** (instead of replication): T1 (and T2) in 2021–23 vs 2024–26 and CPI + jobs vs the other four releases; same direction expected, significance not required. Follow-up: post-2026 releases.
- **Robustness** (fixed): endpoints +25..+34 and +110..+119; Sample B; unweighted and raw mids; leave one day out; moves toward vs away from the floor; T1 with clean-mid changes. Everything in Part 3 beyond these is exploratory.
- **Rules:** all measurement details as in Part 2 and the code at the **freeze commit** (the one that adds `src/main_test.py`); the main test runs once after it.
- **Seen before the test:** no tail-vs-central speed comparison on real or quiet-day data; only pooled descriptives (share moving ≥ 2¢: 5.1% news vs 1.1% quiet; quotes changing within 120 min: 26.6% vs 15.9%; earlier CPI+jobs versions 9.7% / 35%). The power analysis used real spreads, distances and move sizes, with placeholder speeds.
- **Changes before the test** (why): quotes not beliefs; Option A sample; half-life dropped; errors-in-variables correction dropped (over-corrects); six releases instead of CPI + jobs (CPI alone too weak); stratified Cox/log-rank; combined completion test; power scoring corrected to the real test's clustered SEs; co-primary T1 + T2 considered and dropped once corrected power showed T2 too weak (it would have cost T1 ~10 points of power).
- **Deviations after the freeze commit** (why):
  1. *2026-12-26, Cox optimizer fallback.* In the main run, T1 for the 2021–23 consistency subgroup returned NaN: statsmodels' default Newton optimizer diverged (distances up to 17 steps). The Cox fit now refits with BFGS when Newton gives non-finite estimates. On the full sample both optimizers give the same T1 (log HR 0.0338, SE 0.0815), so the verdict and every other table are unchanged; the main test was rerun once with the fix.

**Steps and status.**

| # | Step | Status |
|---|---|---|
| 1 | Release calendar: 8:30 news days with any of six major releases (CPI, jobs, PCE, PPI, retail sales, GDP), 373 days | Done (switched from CPI + jobs on 2026-12-24 after the power analysis) |
| 2 | Market map (every KXFED meeting and strike) | Done |
| 3 | Download 1-minute and hourly quotes | Done |
| 4 | Clean into one minute-by-minute panel | Done (narrow one-sided quotes usable; 1¢/99¢ = empty book) |
| 5 | Strike sample, implied distribution, central/tail labels | Done (Option A sample) |
| 6 | Compute moves: m₀, Δ(k), Δ^∞ (three endpoints), completion ratios, spread rule, age-adjusted variances, time to first update | Done (`src/moves.py`, `src/weights.py`, `src/first_update.py`) |
| 6b | Estimators: `src/completion.py` (incl. combined minutes 1–5 test; fitted via Frisch–Waugh–Lovell), `src/survival.py` (stratified by day: Cox, log-rank, Cox vs quiet days), verified on fake data. Errors-in-variables correction dropped (assumes independent quote errors; over-corrects) | Done |
| 6c | Equal-speed simulation (a), (b), (q): `src/simulation.py`, verified on fake data | Done (not yet run for results) |
| 6d | Power analysis (`src/power.py`, `results/power_summary.csv`). Corrected to the real test's clustered SEs: T1 77% at a 25% late-quote lag; T2 37% at a 50% slow-value lag. Chosen design: T1 primary at 5%, T2 key secondary; full-sample main test + consistency checks (option B) | Done |
| 7 | **Pre-registration commit**, then the main test on all news days + equal-speed simulation + quiet days | Not started — go/no-go point |
| 8 | Consistency checks (2021–23 vs 2024–26; CPI + jobs vs other releases); replication on post-2026 releases as a follow-up | Not started |
| 9 | Supporting tests (forecasting, liquidity, trading) | Not started |
| 10 | Robustness checks and write-up | Not started |

**Outcomes.** If H is supported, the supporting tests (Part 4, later) can ask whether the lag can be predicted, explained and traded. If not, strikes reprice together within what the design can detect, and the "noisy tails" are just noise — still a clean finding.

---

# Part 2 — Method details

## 2.1 Strikes, distributions, labels (built)
- p_s ≈ P(r > s). Bucket probabilities π = D q with q = [1, p₁, …, pₙ, 0] and D the difference matrix (rows sum to 0, so Σπ = 1 by telescoping).
- Implied mean E[r] = Σ πⱼvⱼ and SD from the **pre-release window only** (−30 to −5 min), after isotonic regression (weighted projection onto non-increasing prices). Corrected prices are never used to measure speed.
- Distance d = (s + 12.5 bp) − E[r], in 25 bp Fed steps. **Main test uses continuous |d|.** Chart labels: central < 1 step, middle 1–2, tail ≥ 2.
- **Strike sample (Option A, decided 2026-12-23):** the quote is *usable* for ≥ 50% of the pre-window, where usable = two-sided (not an empty 1¢/99¢ book) or narrow one-sided (bound within 5¢, e.g. bid 0 / ask 2¢); no price limit, so deep tails stay; meeting needs ≥ 3 such strikes. **Sample B (robustness):** the old rule, two-sided ≥ 50% and mid in [3¢, 97¢].
- Assumption: price ≈ probability, weakest in the tails (fees, spread, longshot premia). Constant biases cancel in price changes; spreads, staleness and the floor do not.

## 2.2 Quotes and the panel
- **Timing (checked):** a candle is stamped with the end of its minute; k = 1 is 8:30:00–8:30:59. Volume per in-sample strike: 0.04 at k = 0, 23 at k = 1.
- **Narrow one-sided quotes are kept as intervals (done).** Bid 0 / ask a → price in [0, a], mid a/2, Var a²/12; bid b / ask $1 likewise. 70% of tail strike-minutes are one-sided (~90% of them within 5¢ of 0 or $1), so dropping them removes most deep tails.
- **1¢ bid / 99¢ ask is an empty book (done).** Treated as no quote (0.5% of minutes). Found on CPI 2024-12-11: market makers pulled every bid in one meeting market at 8:27, leaving 1¢/99¢ placeholders and a fake 47¢ move in the mid.

## 2.3 Moves and weights
- m₀ = average mid, −30 to −5 min (the −5 cutoff avoids pre-release quote pulling: updates double at 8:28).
- Δ(k) = m(t₀ + k) − m₀, horizons k = 1, 2, 5, 10, 30.
- **Eventual move** Δ^∞ = average mid over +50 to +59 minus m₀ — ends before the 9:30 stock-market open; averaging reduces noise.
- **Repricing rule:** a mid counts only when the spread is ≤ max(1.5 × the strike's pre-release median, 2¢) (the 2¢ floor lets a 1¢-spread strike widen by one tick); wider minutes carry the last near-normal mid forward. (55% of early ≥ 2¢ mid moves have only one side of the book moving.)
- **Weights:** Var(mid) = spread²/12 + σ²(p)·age. The first term is the uniform-error variance of a mid inside [bid, ask]; the second grows with minutes since the quote last changed (random-walk drift while a quote sits still), with age = minutes since the last change, counted from 8:30 for quotes set before the release. σ²(p) = Σ(ΔM²)/Σ(gap) over post-release clean-mid changes, pooled over main-sample strikes (not by label) in five price bins by distance from 0¢/$1, **estimated separately per period** (before 2024 / from 2024), so one half's weights never use the other half's data (early-period SD per √minute: 0.2¢ near the floor, 0.2¢ at 2–5¢, 0.3¢ at 5–10¢, 0.7¢ at 10–25¢, 1.0¢ at 25–50¢). Spread noise is not subtracted: consecutive quotes' placement errors are strongly correlated, and subtracting two independent spread errors zeroed three of five bins. The pre-release isotonic step keeps spread-only weights: σ² comes from post-release data, so using it for labels would be look-ahead (and isotonic corrections are tiny: median 0¢). Described as a sensible weighting choice, not "best" (the Gauss–Markov conditions don't hold). Unweighted results reported too.

## 2.4 Measure 1: completion regression
For each horizon k, pooling in-sample strikes s and releases e:

  Δ_{s,e}(k) = β_e(k)·Δ_{s,e}^∞ + γ(k)·(|d_{s,e}|·Δ_{s,e}^∞) + meeting-rank interactions + ε

- β_e(k): how fast the whole market reacted to release e. γ(k): the within-release effect of distance. **H: γ(k) < 0.**
- Through-origin slope = average of per-strike completion ratios weighted by (Δ^∞)², so tiny moves don't explode a ratio.
- WLS (§2.3), SEs clustered by release (news day), Holm correction across the five horizons. Fitted via Frisch–Waugh–Lovell: the per-day slopes are partialled out within each day, giving identical estimates without a huge dummy matrix (whose SVD could fail).
- **Combined test (T2):** horizons 1, 2, 5 stacked, one slope per day × horizon and rank × horizon, one common γ.
- **Honest about what drives it:** report the share of regression weight by distance bin (rough check: tails carry ~5%, central ~85%) and also fit separate slopes per distance bin (0–1, 1–2, 2–3, 3+ steps) so the line isn't extrapolated from the center.
- **Attenuation favors H.** Noise in Δ^∞ shrinks a slope by about signal²/(signal² + noise²); tails have smaller moves, so they shrink more (rough signal share: central 0.86, tail 0.61). Fix: the equal-speed simulation (§2.6), which has the same noise. (A known-variance correction was dropped: it assumes quote errors are independent over time, but they persist and cancel in moves, so it over-corrected.) The placebo cannot correct this — placebo days have almost no signal.
- **Few releases dominate:** squared weights concentrate weight on big-news days (with CPI alone, 57 releases acted like ~18). Report the effective number of releases and re-run leaving out one release at a time.
- **Headline number:** share complete at fixed minutes by distance (β + γ|d| at k = 1, 5, …). No half-lives: an exponential curve assumes prices glide when they jump, can't resolve sub-minute speeds with 1-minute data, and adds nothing the test needs (dropped 2026-12-24).

## 2.5 Measure 2: time to first update (survival analysis)
- T = first minute k ≥ 1 when the strike's bid or ask differs from the minute before (a candle with an unchanged close is not an update); strikes with no change by +120 are **censored**, not dropped. Second version counts only clean-mid changes. In the main sample, 26.6% of strikes change a quote within 120 minutes (20.9% by clean mid); the rest are censored.
- Kaplan–Meier curves by group, log-rank test **stratified by day**; Cox regression of the update hazard on |d| with liquidity controls (spread, update count, volume) and meeting rank, **stratified by day** (each day its own baseline speed, so big-news days can't fake a gap), SEs clustered by day, Efron ties; days with no update dropped (no information; they made statsmodels' SEs NaN).
- **Cox vs placebo (T1):** news and quiet days stacked, stratified by day (the news main effect is absorbed by each day's baseline); **H: hazard ratio of steps × news < 1** (news speeds far strikes' first update less than central strikes'). This separates a reaction to news from tails simply updating rarely on every day.
- Proportional-hazards check: steps hazard ratio in minutes 1–10 vs 11–120.
- **Tradability:** for quotes left unchanged after the release, check `/historical/trades` for trades at the stale price and their size. Order-book depth isn't observable (limitation).

## 2.6 Equal-speed simulation (required)
1. **True value:** each strike keeps its real m₀ and Δ^∞ and moves along one **common path** c(k): the central strikes' (|d| < 1 step) weighted completion at k = 1, 2, 5, 10, 30, joined by straight lines from (0, 0) to (50, 1), then 1.
2. **Frictions:** each minute uses the strike's real spread (whole cents); the true value sits at a random spot inside the spread, fixed per strike (bid = v − U·spread, U ~ Uniform(0,1)); bid rounded to the cent; bid ≥ 0, ask ≤ $1 (floor → one-sided quotes near 0).
3. **Versions:** (a) frictions only — the quote follows the value every minute; (b) frictions + real update times — the quote may change only in minutes when the real quote changed; (q) simulated refresh times (placeholder rates matched to overall update shares), used for the late-quote lag in the power analysis. Version (a) is T2's benchmark; (b) shows how much of any lag is quotes not being touched. Quiet days are simulated the same way (value held at m₀).
4. **Same pipeline and estimators** on each simulated panel (spread rule, moves, weights, first update; γ(k), combined γ, Cox hazard ratio, Cox vs quiet days). 500 runs per version, seeds 0 (a) and 1 (b). Output: `results/simulation.parquet` and the path used.
5. **Power analysis** (`src/power.py`): slow-value (a) and late-quote (q) lags at 0/10/25/50% behind, 100 runs each, detection scored exactly as the real test (clustered SE, benchmark-centred).

## 2.7 Placebo
The same estimators at 8:30 ET on days with no release: shows the baseline update rate and pattern with no news.
- **Days (`src/placebo.py`):** for each release, the nearest same-weekday day before and after (within 3 weeks) with no 8:30 report of any tracked kind (CPI, jobs, retail sales, PPI, GDP, PCE, jobless claims, import prices, housing starts, trade, durable goods, employment cost index, productivity, Empire State, Philly Fed), not a federal holiday, never a Thursday (claims), outside the Oct 1 – Nov 14, 2025 shutdown. Result: 267 days (Tue/Wed/Fri, a few Mondays); a quiet day near two news days is kept once.
- Same pipeline with `--placebo`; drift variance estimated from the placebo days themselves (quiet-day drift).
- **Placebo sample:** 236 days with usable ladders (257 with any market data), 7,770 strike-days (1,397 central, 1,308 middle, 5,065 tail). Sanity check that news matters: on quiet days 1.1% of strikes move ≥ 2¢ by +50..+59 (news days: 5.1%), quotes update in 3.3% of minutes (4.5%), and 15.9% of strikes change a quote within 120 minutes (26.6%).

---

# Part 3 — Robustness checks (run after the main test; fixed in the pre-registration commit)

- **Endpoints:** +25..+34 and +110..+119 (the 120-min one with and without 10:00 ET release days: ISM, JOLTS, consumer sentiment).
- **Regression form:** pooled β instead of β_e; per-strike completion ratios with |Δ^∞| ≥ 2¢; log-odds prices; unweighted.
- **Quotes:** drop all one-sided quotes; old two-sided sample rule; same-direction repricing rule (bid and ask both moved); spread cutoffs 14.5¢ / 22¢ / none with a 5–50¢ sensitivity plot.
- **Sample:** price backstops [5¢, 95¢] and [10¢, 90¢]; ≥ 2 strikes per meeting; minimum-ticks filter (tail's predicted move ≥ 3 ticks); leave-one-release-out.
- **Labels:** z-score split (|d|/SD); most-traded strike as central; price-based (< 10¢ / > 90¢).
- **Distribution:** drop ladders with an end bucket > 10%; open end buckets placed 25 / 50 bp beyond the last strike.
- **Floor:** moves toward vs. away from 0¢/$1 reported separately.
- **Optional validity:** calibration (reliability plot, Brier score) of pre-release prices; trade-price version for central strikes.

---

# Part 4 — Supporting tests (only if the main test finds a lag)

1. **Forecasting:** Δm_tail(t+1) = α + Σ βⱼΔm_center(t−j) + Σ γⱼΔm_tail(t−j) + ε; F-test on the β block; out-of-sample R²/RMSE vs. no-change. Placebo: tail → center ≈ 0.
2. **Liquidity:** regress each strike's delay (share of move in the first 5 minutes, or time to first update) on spread, volume, open interest, controlling for distance.
3. **Trading:** one pre-committed rule trading lagging strikes in the direction of the central move; buy at ask, sell at bid, Kalshi fees, out-of-sample time split. H0: net return ≤ 0. Either result is reported (the spread may absorb it, as in Angelini & De Angelis).

**Resume line:** "Tested whether tail strikes in Kalshi Fed-rate markets underreact to macro news … [results]."

---

# Part 5 — Related work and what we can claim

| Paper | What it does | Gap we fill |
|---|---|---|
| Diercks, Katz & Wright (FEDS 2026-010 / NBER w34702) | Kalshi-implied Fed and macro distributions; PIT calibration; **daily** moment responses to CPI/NFP/FOMC | Enforces monotonicity outward from the mode *because tails are stale*; no intraday or strike-by-strike timing |
| Swanson, Wang & Wu (2025, UCI) | Kalshi macro expectations from daily last-trade prices; isotonic regression | **Drops the highest and lowest strikes** for "excess volatility"; no intraday |
| "The Shape of Macroeconomic Beliefs" (arXiv 2606.30040) | Kalshi CPI distributions, hourly snapshots; tail early-warning rule | No post-release dynamics |
| Angelini & De Angelis (arXiv 2606.07811) | Single Kalshi NBA contracts underreact (β ≈ 0.64), worse when illiquid; **the spread absorbs the drift** | No cross-contract analysis |
| Burz & Chiru (IEEE Access 2026) | Linked World Cup contracts lose coherence after goals, fading in ~2 min | Sports; no lead/lag or predictability |
| **Bales, Burghartz & Hitz (SSRN 4377463, 2023)** — closest analog, read in full | Intraday S&P/Nasdaq/Russell option-implied densities (2004–21), 30-min intervals, regressions of moment/percentile changes on 42 announcement types; FOMC, jobs reports and jobless claims reshape the density (it narrows), CPI weaker. Uses trades, arguing **midquotes are least accurate in the tails and around announcements** | 30-min resolution; 8:30 releases rounded to the 9:30 open; asks *whether* the shape changes, never *how fast* tails move vs. the center; model-based density |

To check (abstract level): Beckmeyer, Branger & Grünthaler (2021) "Fed Tails" (minute-level S&P option quotes; left-tail uncertainty resolves within ~60 min of FOMC); Vergote & Puigvert Gutiérrez (ECB WP 1391, 2011; intraday Euribor-option densities). Background: Fernandez-Perez, Frijns & Tourani-Rad (2017) — VIX falls gradually (~45 min) after FOMC.

**Do not claim:** first to study intraday changes in an implied distribution around macro news, or that news reshapes tails.
**Claim:** first to measure the *relative speed* of repricing across the strikes of one distribution (center vs. tails), at minute resolution including the release minute of 8:30 releases, in a market where probabilities trade directly (no pricing model or tail extrapolation).
**Positioning sentence:** "Bales, Burghartz and Hitz (2023) show that macro announcements reshape intraday option-implied densities at 30-minute resolution; we ask how quickly that reshaping happens across the distribution, using minute-level quotes of directly traded probability contracts."

---

# Part 6 — Data facts and findings so far

**API and data.** Base `https://api.elections.kalshi.com/trade-api/v2`. Candles via `/historical/markets/{ticker}/candlesticks` (settled before the 2026-11-02 cutoff) or `/series/{series}/markets/{ticker}/candlesticks`; 1- or 60-minute; ≤ 5,000 per request; emitted only in minutes when something changes (forward-filled). Trades via `/historical/trades`. Release dates from ALFRED (CPI rid 10, NFP 50; BLS blocks scripts).

**Sample (Option A).** 373 news days → 323 usable (57 CPI, 57 jobs, 58 PCE, 58 PPI, 48 retail sales, 45 GDP). **10,664 strike-days: 1,908 central, 1,798 middle, 6,958 tail**, spread evenly over meeting ranks 1–3. Sample B (old rule): 3,198. Only 5.1% of main-sample strikes move ≥ 2¢ by the endpoint (4.2% at 30 min, 6.4% at 120 min).

**Findings that shape the method:**
- Implied mean accuracy (next meeting): within 12.5 bp of the realized rate 89% of the time (mean error 5 bp) vs. "no change" exactly right 55% (18 bp). Only 42 distinct meetings (19 with a move). Not a calibration test.
- Monotonicity: 4.7% of ladders have mids crossing by > 2¢; 0% have a tradable violation (bid > next-lower ask) — crossings are quote noise.
- End buckets: 23% of in-sample ladders have an open end bucket > 5% (max 47%).
- One-sided quotes: 70% of tail strike-minutes (central 11%, middle ~35%), ~90% of them narrow.
- Far-tail prices (two-sided, ≥ 2 steps): median 3¢ (middle half 2–4.6¢); there is no 4–6¢ floor — the binding floor is one tick above zero.
- Spreads (in-range strikes): median 4¢, 90th percentile 13¢; wide-spread minutes double from 6% to 12% in the first 10 minutes after a release.
- Early mid moves ≥ 2¢: 55% one side only, 38% with the spread widening ≥ 2¢.
- Weight concentration (rough, CPI): tails ~5% of regression weight; effective number of releases ~18 of 57.
- Descriptive: tail strikes change in a median 5 of 150 minutes vs 19 for central; 19% of tails don't change at all.

**Limitations to state.** No order-book depth; no free fed funds futures benchmark; price ≈ probability is weakest in the tails; few independent meetings.
