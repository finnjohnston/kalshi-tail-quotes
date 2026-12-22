# Research spec: information propagation inside Fed-rate partitions

**Working title:** *Do the tails lag? Information propagation across strikes in Kalshi Fed-rate markets after macroeconomic news*

Date: 2026-12-21. Chosen gap: #2 in 03-ranked-gaps.md.

---

## 1. Novelty check (targeted)

| Paper | What it does | What it does NOT do |
|---|---|---|
| Diercks, Katz & Wright (Fed/NBER 2026) | Implied Fed distributions; PIT calibration; **daily** moment responses to news | No intraday, no strike-by-strike timing; **enforces CDF monotonicity outward from the mode so stale tails don't contaminate** |
| Swanson, Wang & Wu (2025, UCI) | Kalshi-implied macro expectations, **daily** last-trade prices; effect of monetary policy | **Drops the highest and lowest strikes because they add "excess volatility"**; isotonic regression for monotonicity; no intraday timing |
| Shape of Macro Beliefs (arXiv 2606.30040) | CPI distributions, hourly snapshots | No post-news dynamics |
| Angelini & De Angelis (arXiv 2606.07811) | Single-contract underreaction (β ≈ 0.64), worse when illiquid; spread absorbs drift | No cross-contract analysis |
| Burz & Chiru (IEEE Access 2026) | Linked football contracts lose coherence after goals, ~2 min | No lead/lag, no predictability, sports only |
| Bales, Burghartz & Hitz (SSRN 4377463) | **Intraday** option-implied densities around macro announcements (CBOE) | Abstract doesn't say whether tails lag — **closest analog; read in full** |

**Verdict:** both main Kalshi macro papers treat the tail strikes as *noise to remove*. Nobody has studied *whether and how fast* tail strikes incorporate news relative to central strikes. The gap looks open. Remaining to-do: read Bales, Burghartz & Hitz in full.

## 2. Market structure (checked via Kalshi's public API, 2026-12-21)
- **KXFED** (formerly FED): threshold contracts "Will the upper bound be **above s%** after meeting X?", about 11 strikes per meeting (e.g., 2.75%–5.25%). 52 meeting events since Jul 2021 (about 40 settled).
  p_s = P(r > s), so 1 − p_s is the CDF. Bucket probabilities come from adjacent differences.
- **KXFEDDECISION** (formerly FEDDECISION): decision buckets — Cut >25, Cut 25, Hold, Hike 25, Hike >25. 39 events since mid-2023. Very high volume (e.g., Dec 2026 "Hold" about 34M contracts).
- Volume is concentrated in 2–4 central strikes; tail strikes trade far less.

## 3. Data (checked)
- Kalshi candlesticks: `period_interval` ∈ {1, 60, 1440} minutes; fields `yes_bid` / `yes_ask` OHLC (quotes!), `price` OHLC, `volume`, `open_interest`. At most 5,000 candles per request. Public; no API key needed for these GETs.
- Historical cutoff (`market_settled_ts`) = 2026-10-30: markets settled earlier come from `/historical/markets/{ticker}/candlesticks`, later ones from `/series/{series}/markets/{ticker}/candlesticks`.
- Trades: `/historical/trades` (fields `created_time`, `yes_price_dollars`, `count_fp`, `taker_outcome_side`, `taker_book_side`).
- **Candles appear only in minutes when something changed** → forward-fill quotes and record staleness.
- **Test pull (Sept 6, 2024 jobs report, 12:30 UTC, FED-24SEP):** the central strike T5.00 had 84 one-minute candles in 4 hours, with quotes pulled and widened around 12:24–12:36; the tail strike T5.25 had 6 candles (spread 1¢–13¢); T4.50 had 0. This is the phenomenon (and the measurement problem) in miniature.
- Release calendar: CPI and NFP 8:30 ET (BLS); PCE 8:30 ET (BEA); FOMC statement 14:00 ET; FOMC minutes 14:00 ET (Fed). About 250 releases from 2021 to 2026, each hitting the next 1–3 meeting markets.
- No paid consensus-forecast data needed: the shock is measured from the market's own central-strike move.

## 4. Hypothesis

**Main hypothesis (H):** *After macroeconomic news, information reaches the tail strikes of Kalshi Fed-rate markets more slowly than the central strikes. Tail strikes underreact at first and catch up over the following minutes.*

**H0:** all strikes complete their repricing at the same speed.

### Main test
Let t₀ = release time, m_s(t) = mid-quote of strike s, and Δ_s(k) = m_s(t₀ + k) − m_s(t₀ − 5).
Eventual move: Δ_s^∞ = Δ_s(60) (robustness: 30 min, 120 min, end of day).
Completion ratio: CR_s(k) = Δ_s(k) / Δ_s^∞.

The hypothesis predicts CR_tail(k) < CR_center(k) at short horizons (k = 1, 2, 5, 10 min). It is rejected if they are equal or if tails are faster.

**Main estimator (regression-based completion, no minimum-move cutoff).** Per-strike ratios need |Δ^∞| ≥ 2¢, which leaves only 26 moving tail strikes in the CPI sample. Instead, pool all in-sample strikes and estimate, separately for each horizon k:

  Δ_{s,e}(k) = β(k)·Δ_{s,e}^∞ + γ(k)·(|d_{s,e}|·Δ_{s,e}^∞) + meeting-rank interactions + ε

β(k) is the share of the eventual move completed by minute k for a strike at the center; γ(k) says how that share changes per 25-bp step of distance |d| from the implied mean (§9). **H predicts γ(k) < 0** at short horizons. Strikes that barely move carry almost no leverage, so nothing is thrown away and no cutoff is chosen. Fitted by WLS with the inverse-variance quote weights below; SEs clustered by release. The central/tail split is used for the chart (β(k) estimated per group).

**Robustness:** per-strike CR_{s,e}(k) = Δ(k)/Δ^∞ for strikes with |Δ^∞| ≥ 2¢, regressed on |d|. Supporting checks: the half-life of each strike from the exponential adjustment model; placebo windows with no release.

### Quote quality: weight by precision, not a hard spread cutoff
The mid is only as precise as the spread around it. If the true price lies anywhere in [bid, ask] with equal likelihood, the mid's error is uniform with variance (ask − bid)² / 12. So:
- **Main test:** weighted least squares with inverse-variance weights, w ∝ 12 / spread², propagated to each completion ratio (its variance combines the variances of m(t₀ + k), m(t₀ − 5) and Δ^∞). Tight quotes count a lot; blown-out quotes (e.g., 58¢/89¢ when market makers pull back) count almost nothing, with no arbitrary threshold. With known unequal error variances, inverse-variance WLS is the best linear unbiased estimator (Gauss–Markov).
- **Always dropped:** one-sided quotes (no bid or no ask). The true price isn't bounded on one side, so the variance formula doesn't apply.
- **Why not a cutoff:** principled cutoffs disagree wildly on this data. Tukey's fences give 14.5¢ (Q3 + 1.5·IQR) and 22¢ (Q3 + 3·IQR); an error budget of 1¢ SD gives 3.5¢. In-range spreads: median 4¢, 90th percentile 13¢, 95th percentile 29¢.
- **Robustness:** (a) unweighted with a hard cutoff at 14.5¢, (b) at 22¢, (c) unweighted with no spread filter; plus a **sensitivity plot** of the main estimate against the cutoff from 5¢ to 50¢. A flat line shows the result doesn't depend on the choice.
- **Caveat:** "the true price lies in [bid, ask]" can fail when quotes are old rather than wide (stale but tight). That case is handled by the stale-quote check (only strikes whose quotes changed around the release).

## 5. Supporting tests = the three contributions
These matter only if the main test finds a delay. Each answers one follow-up question.

1. **Forecasting — can the delay be predicted?**
   Δm_tail(t+1) = α + Σ_j β_j Δm_center(t−j) + Σ_j γ_j Δm_tail(t−j) + ε. Test all β_j = 0 (F-test), and evaluate out-of-sample R² / RMSE against a no-change benchmark.
   Placebo: the reverse direction (tail → center) should be about zero.
2. **Research — why does the delay exist?**
   Regress each strike's delay (half-life, or the share of the move made in the first 5 minutes) on its spread, volume and open interest, controlling for distance from the mode. Liquidity explaining the delay supports a microstructure mechanism; distance alone would suggest attention or behavior.
   This reframes the "noisy tails" that existing papers throw away as *slow-arriving information*.
3. **Trading — can the delay be exploited?**
   A pre-committed rule trades lagging strikes in the direction implied by the central move: buy at the ask, sell at the bid, pay Kalshi fees, with an out-of-sample time split. H0: net return ≤ 0. Prior: the spread may absorb it (Angelini & De Angelis). Either result is reported.

**How to state it on the resume:** "Tested whether tail strikes in Kalshi Fed-rate markets underreact to macro news. Found that (1) lagged central moves predict tail moves out of sample, (2) the delay is explained by strike-level liquidity, and (3) the delay [is / is not] exploitable after transaction costs."

## 6. Math
- **Linear algebra:**
  - The difference matrix D maps threshold prices to bucket probabilities, π = D·(1 − p) style, with bucket probabilities summing to 1.
  - Changes in bucket probabilities lie in the subspace orthogonal to the all-ones vector (Σ Δπ_j = 0).
  - OLS in matrix form, β̂ = (XᵀX)⁻¹Xᵀy.
  - Isotonic regression as a projection onto monotone price vectors (to fix monotonicity violations).
- **Probability:**
  - CDF and PDF from threshold contracts.
  - The implied mean E[r] = Σ π_j·(bucket midpoint).
  - The conditional expectation E[Δm_tail(t+1) | past moves] is exactly what the predictive regression estimates.
- **Statistics:**
  - Event-study averages with confidence bands.
  - F-tests on lag blocks.
  - Weighted least squares with inverse-variance weights (mid error variance = spread²/12, the variance of a uniform distribution).
  - Standard errors clustered by release.
  - Block bootstrap.
  - Multiple-testing control (Holm).
  - Out-of-sample evaluation.
- **Calculus:**
  - The exponential adjustment model m_s(t) = m_s^∞ − (m_s^∞ − m_s(0))e^(−k_s t), with half-life ln2 / k_s compared across strikes.
  - ∂E[r]/∂p_s (the gradient of the implied mean with respect to each strike price) to weight which strikes matter.

## 7. Risks and mitigations
| Risk | Mitigation |
|---|---|
| **Stale quotes:** candles exist only on change; thin strikes "lag" because nobody touches the book | Forward-fill and record staleness; separate "quote didn't update" from "quote updated partially"; use quote midpoints, not trades; placebo windows |
| Prices at the 1¢ / 99¢ boundary can't move | Restrict to strikes with mid in [3¢, 97¢]; define "tail" by distance from the mode, not by price; logit robustness |
| Quotes pulled or widened around 8:30 / 14:00 (seen in the test pull and the full data: wide-spread minutes double from 6% to 12% in the first 10 minutes) | Inverse-variance weights (spread²/12) so wide quotes carry little weight; drop one-sided quotes; spread-cutoff sensitivity plot; check robustness to start time |
| One release hits several meeting markets; releases cluster | Cluster SEs by release; bootstrap by release |
| Only about 250 releases; only 2–4 liquid strikes | Pool across meetings; focus on center vs. tail contrasts; report power |
| Eventual price (60 min) is itself noisy or wrong | Several horizons; robustness to end of day |
| Spread kills the trading result | Pre-commit the rule; report gross vs. net; a null is a finding |
| Overlap with the options literature | Read Bales, Burghartz & Hitz; position as a new market with explicit discrete strikes |
| Settled-market data near the cutoff appears in both endpoints | Deduplicate by ticker and timestamp |

## 8. Plan — 4-week version (constraint: one month)

### Scope cuts
| Item | Full spec | One-month spec |
|---|---|---|
| Series | KXFED + KXFEDDECISION | **KXFED only**; KXFEDDECISION is a stretch goal |
| Events | CPI, NFP, PCE, minutes, FOMC days | **CPI + NFP only** (about 130 releases, Jul 2021–Oct 2026). **Design: CPI = discovery sample for the main test; NFP = replication with an identical, unchanged test; forecasting and trading tests pool both and report by type.** PCE and minutes are a stretch |
| FOMC statement days | Separate sub-analysis | **Dropped** (one sentence in "future work") |
| Data | Candles + trades | **1-minute candles only** (quotes) |
| Windows | Many horizons | Fixed: pre-window −30 to −5 min; eventual move at +60; horizons k = 1, 2, 5, 10, 30 |
| Robustness | Full battery | Only these: placebo windows, reverse direction, a 30-min / 120-min eventual-move check, price backstop [3¢, 97¢] / [5¢, 95¢] / [10¢, 90¢], ≥ 2 strikes per meeting, per-strike completion ratios (|Δ^∞| ≥ 2¢), alternative tail definitions (z-score, most-traded central), log-odds prices, spread cutoffs (14.5¢ / 22¢ / none) with a sensitivity plot, stale-quote check |
| Trading | Full backtest | One pre-committed rule, asks and bids, fees, time split |

**Not cut** (credibility depends on them): stale-quote handling, placebo windows, standard errors clustered by release, honest reporting of the trading result.

### Week by week
- **Week 1 — Data (the biggest risk).** CPI and NFP release calendar (BLS schedule); pull 1-min candles for all KXFED strikes of the next 3 meetings in [t₀ − 30, t₀ + 120]; forward-fill; staleness flags; mid-price filter; implied CDF/PDF.
  **Checkpoint (end of week 1):** count releases with at least 1 central and at least 1 usable tail strike. If fewer than about 60, add PCE and minutes, or switch to KXFEDDECISION.
- **Week 2 — Main test.** Completion-ratio event-study plots (center vs. tail); half-life fits; placebo windows. **By the end of week 2 you know whether the hypothesis holds.**
- **Week 3 — Supporting tests.** Forecasting regression + out-of-sample evaluation; liquidity cross-section; trading rule.
- **Week 4 — Robustness + write-up.** The robustness checks above; a 6–10 page paper-style report; clean repo with a README; a one-page summary for the resume / interviews.

### Minimum viable result
Even if the effect is null, by the end of week 2 you have a publishable-style finding ("strikes reprice at the same speed; the 'noisy tails' are just noise"). Weeks 3–4 add depth, not viability.

## 9. Open decisions (recommendations; see the chat discussion of 2026-12-21)
- **Main series:** KXFED (about 5 years, about 11 strikes, includes the 2022–23 hiking-cycle surprises, many tail strikes) as the main dataset; KXFEDDECISION (since mid-2023, 5 buckets, higher volume) as robustness.
- **Which strikes:** a strike enters the sample if it is **two-sided (both a bid and an ask) for at least half of the pre-window** (−30 to −5 min). This targets the real problem (pinned strikes with no bid or no ask) instead of a price threshold. Backstop: pre-window mid in [3¢, 97¢]; robustness at [5¢, 95¢] and [10¢, 90¢]. Data behind this: at 3¢, 34% of strikes are one-sided before the release and only 4% move ≥ 2¢ after it; by 5–7.5¢ those are 9% and 23%.
- **Which meetings:** at least 3 in-sample strikes, so tails are compared with centrals inside the same meeting (in practice usually the 2nd and 3rd upcoming meetings: the next meeting is often nearly decided). **Robustness: at least 2**, which brings back active next-meeting strikes (e.g., FED-24SEP-T5.00 on 2024-09-06).
- **Minimum move:** the main (regression-based) estimator needs none. The per-strike ratio robustness check needs |Δ^∞| ≥ 2¢, which selects on the outcome; the forecasting test (no such filter) is a cross-check.
- **Longshot floor:** deep-tail strikes often sit at about 4–6¢ even when worth close to 0 (favorite-longshot bias), so some tail prices are sticky for reasons unrelated to news. Discuss in the paper; the stale-quote check guards against reading this as a lag.
- **Central vs. tail (no standard exists; the closest papers just drop extreme strikes):**
  - Location of threshold strike s: the boundary between rate outcomes s and s + 25 bp, i.e. s + 12.5 bp. Distance d = (s + 12.5 bp) − E[r], with E[r] the implied mean from the pre-window (isotonic-corrected) strike ladder.
  - **Main test: continuous** |d| (in 25-bp Fed steps) — no line to draw.
  - **Chart split:** central if |d| < 25 bp (within one Fed step of the expected rate), tail if |d| ≥ 50 bp, middle otherwise.
  - **Robustness:** z-score split |d| / SD[r] (< 1 central, ≥ 2 tail); "central = most-traded strike in the pre-window".
  - Labels use pre-release information only (no look-ahead).
- **Event set (one-month scope):** CPI + NFP only. PCE and FOMC minutes are stretch goals. FOMC statement days are dropped (future work: later meetings only, window 14:00–14:29 ET, SEP meetings flagged).
- **Contamination:** flag same-morning releases (e.g., Thursday jobless claims, retail sales at 8:30) and drop or control for them.
