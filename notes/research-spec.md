# Research spec: do tail quotes lag in Kalshi Fed-rate markets?

**Working title:** *Do the tails lag? How fast macro news reaches each strike of Kalshi's Fed-rate markets*

Last updated 2026-12-22. Deadline about 2027-01-21.

---

# Part 1 — The plan on one page

**Question.** When CPI or jobs-report data comes out at 8:30 ET, do the tradable quotes of *tail* strikes in Kalshi's Fed-rate markets update more slowly than those of *central* strikes? If so, can the delay be predicted, explained by liquidity, and traded?

- **H:** after CPI and jobs-report releases, tail-strike quotes update more slowly than central-strike quotes: they underreact at first and catch up over the following minutes.
- **H0:** quotes at all strikes update at the same speed.

**Quotes, not beliefs.** We only see the prices people will trade at, never what they believe. So the claim is about quotes. Stale quotes, the price floor and market makers stepping away are then part of *how* a lag happens, not alternative explanations. Whether beliefs also update slowly is left as an open question.

**Data and scope.** Kalshi KXFED threshold contracts ("will the upper bound be above s% after meeting M?"), next 3 meetings per release, 1-minute bid/ask from 8:00 to 10:30 ET. CPI is the *discovery* sample; jobs reports are the *replication* sample, run with the identical, unchanged test.

**Main test — two measures, both on raw quotes:**
1. **Completion regression.** How much of its eventual move each strike has made by minute k, and whether that share falls with distance from the expected rate (γ(k) < 0). §2.4.
2. **Time to first update.** Survival curves of how long each strike's quote sits unchanged after the release, central vs. tail (hazard ratio < 1 per step of distance). §2.5.

**The benchmark the result must beat: the equal-speed simulation.** Tail prices are messy (1¢ ticks, stale quotes, a floor near 0¢, noisy small moves), and messy prices can look slow when nothing is slow. We simulate a world where every strike reprices at exactly the same speed, pass it through the real ticks, spreads, quote-update times and move sizes, and run the same estimators. The real result counts only if it is clearly beyond what the simulation produces. §2.6.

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
| 6d | Power analysis (`src/power.py`, `results/power_summary.csv`): Cox vs quiet days catches a 25% late-quote lag 92% of the time; combined completion catches a 50% slow-value lag 81%. Chosen design: two co-primary tests with Holm; full-sample main test + pre-registered consistency checks (option B) | Done |
| 7 | **Pre-registration commit**, then the main test on all news days + equal-speed simulation + quiet days | Not started — go/no-go point |
| 8 | Consistency checks (2021–23 vs 2024–26; CPI + jobs vs other releases); replication on post-2026 releases as a follow-up | Not started |
| 9 | Supporting tests (forecasting, liquidity, trading) | Not started |
| 10 | Robustness checks and write-up | Not started |

**Outcomes.** If γ < 0 and the survival gap both beat the simulation and survive replication: tail quotes lag, and the supporting tests ask whether it can be predicted, explained and traded. If not: strikes reprice together and the "noisy tails" are just noise — still a clean finding.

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
- **Weights:** Var(mid) = spread²/12 + σ²(p)·age. The first term is the uniform-error variance of a mid inside [bid, ask]; the second grows with minutes since the quote last changed (random-walk drift while a quote sits still), with age = minutes since the last change, counted from 8:30 for quotes set before the release. σ²(p) = Σ(ΔM²)/Σ(gap) over post-release clean-mid changes, pooled over main-sample strikes (not by label) in five price bins by distance from 0¢/$1, **estimated separately per release type** so CPI weights never use jobs-report data (CPI SD per √minute: 0.2¢ near the floor, 0.9¢ at 2–5¢, 0.6¢ at 5–10¢, 1.4¢ at 10–25¢, 1.5¢ at 25–50¢). Spread noise is not subtracted: consecutive quotes' placement errors are strongly correlated, and subtracting two independent spread errors zeroed three of five bins. The pre-release isotonic step keeps spread-only weights: σ² comes from post-release data, so using it for labels would be look-ahead (and isotonic corrections are tiny: median 0¢). Described as a sensible weighting choice, not "best" (the Gauss–Markov conditions don't hold). Unweighted results reported too.

## 2.4 Measure 1: completion regression
For each horizon k, pooling in-sample strikes s and releases e:

  Δ_{s,e}(k) = β_e(k)·Δ_{s,e}^∞ + γ(k)·(|d_{s,e}|·Δ_{s,e}^∞) + meeting-rank interactions + ε

- β_e(k): how fast the whole market reacted to release e. γ(k): the within-release effect of distance. **H: γ(k) < 0.**
- Through-origin slope = average of per-strike completion ratios weighted by (Δ^∞)², so tiny moves don't explode a ratio.
- WLS (§2.3), SEs clustered by release, Holm correction across the five horizons.
- **Honest about what drives it:** report the share of regression weight by distance bin (rough check: tails carry ~5%, central ~85%) and also fit separate slopes per distance bin (0–1, 1–2, 2–3, 3+ steps) so the line isn't extrapolated from the center.
- **Attenuation favors H.** Noise in Δ^∞ shrinks a slope by about signal²/(signal² + noise²); tails have smaller moves, so they shrink more (rough signal share: central 0.86, tail 0.61). Fixes: the equal-speed simulation (§2.6) and a known-variance correction (we know each quote's noise variance, so the shrinkage can be estimated and undone). The placebo cannot correct this — placebo days have almost no signal.
- **Few releases dominate:** squared weights make CPI's 57 releases act like ~18 (top 5 carry 43%). Report the effective number of releases and re-run leaving out one release at a time.
- **Headline number:** share complete at fixed minutes by distance (β + γ|d| at k = 1, 5, …). No half-lives: an exponential curve assumes prices glide when they jump, can't resolve sub-minute speeds with 1-minute data, and adds nothing the test needs (dropped 2026-12-24).

## 2.5 Measure 2: time to first update (survival analysis)
- T = first minute k ≥ 1 when the strike's bid or ask differs from the minute before (a candle with an unchanged close is not an update); strikes with no change by +120 are **censored**, not dropped. Second version counts only clean-mid changes. In the main sample, 35% of strikes change a quote within 120 minutes (28% by clean mid); 65% are censored.
- Kaplan–Meier curves by group, log-rank test; Cox regression of the update hazard on |d| with liquidity controls (spread, update count, volume) and meeting rank, SEs clustered by release, Efron ties. **H: hazard ratio < 1 per step.**
- **Cox vs placebo (key comparison):** release and quiet days stacked with a news indicator; **H: hazard ratio of steps × news < 1** (news speeds far strikes' first update less than central strikes'). This separates a reaction to news from tails simply updating rarely on every day.
- Proportional-hazards check: steps hazard ratio in minutes 1–10 vs 11–120.
- **Tradability:** for quotes left unchanged after the release, check `/historical/trades` for trades at the stale price and their size. Order-book depth isn't observable (limitation).

## 2.6 Equal-speed simulation (required)
1. **True value:** each strike keeps its real m₀ and Δ^∞ and moves along one **common path** c(k): the central strikes' (|d| < 1 step) weighted completion at k = 1, 2, 5, 10, 30, joined by straight lines from (0, 0) to (50, 1), then 1.
2. **Frictions:** each minute uses the strike's real spread (whole cents); the true value sits at a random spot inside the spread, fixed per strike (bid = v − U·spread, U ~ Uniform(0,1)); bid rounded to the cent; bid ≥ 0, ask ≤ $1 (floor → one-sided quotes near 0).
3. **Two versions:** (a) frictions only — the quote follows the value every minute; (b) frictions + real update times — the quote may change only in minutes when the real quote changed. Version (a) is the benchmark for the claim; (b) shows how much of any lag is quotes not being touched.
4. **Same pipeline and estimators** on each simulated panel (spread rule, moves, weights, first update; γ(k), corrected γ at k = 1, 2, Cox hazard ratio, Cox vs placebo). 500 runs per version, seeds 0 (a) and 1 (b). Output: `results/simulation_<type>.parquet` and the path used.

## 2.7 Placebo
The same estimators at 8:30 ET on days with no release: shows the baseline update rate and pattern with no news.
- **Days (`src/placebo.py`):** for each release, the nearest same-weekday day before and after (within 3 weeks) with no 8:30 report of any tracked kind (CPI, jobs, retail sales, PPI, GDP, PCE, jobless claims, import prices, housing starts, trade, durable goods, employment cost index, productivity, Empire State, Philly Fed), not a federal holiday, never a Thursday (claims), outside the Oct 1 – Nov 14, 2025 shutdown. Result: 168 days matched to 108 releases (80 CPI-matched, 88 jobs-matched; Tue/Wed/Fri).
- Same pipeline with `--placebo`; drift variance estimated from the placebo days themselves (quiet-day drift).
- **Placebo sample:** 147 days with usable ladders (68 CPI-matched, 79 jobs-matched), 4,881 strike-days (873 central, 822 middle, 3,186 tail). Sanity check that news matters: on quiet days only 1.1% of strikes move ≥ 2¢ by +50..+59 (release days: 9.7%), quotes update in 3.2% of minutes (6.0%), and 15% of strikes change a quote within 120 minutes (35%).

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

**Sample (Option A).** 132 releases → 114 usable (57 CPI, 57 jobs), March 2022 onward; 42 CPI / 52 jobs excluding same-morning releases. **3,778 strike-releases: 669 central, 640 middle, 2,469 tail**, spread evenly over meeting ranks 1–3. Sample B (old rule): 1,154 (393 / 338 / 423). Only ~10% of main-sample strikes move ≥ 2¢ by the endpoint (8% at 30 min, 11% at 120 min).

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
