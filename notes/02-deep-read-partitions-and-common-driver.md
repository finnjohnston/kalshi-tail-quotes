# Stage 2: Deep read — link types B (partitions) and C (common driver)

Date: 2026-12-21. Papers read in full unless marked otherwise.

---

## Papers read

### B1. Diercks, Katz & Wright — "Kalshi and the Rise of Macro Markets" (Fed FEDS 2026-010 / NBER w34702, Apr 2026) — full text
- Builds implied distributions for Fed funds, CPI, core CPI, unemployment, GDP and payrolls from Kalshi bucket contracts using intraday trade data.
- **Enforces monotonicity of the CDF outward from the mode** because tail buckets are "stale or illiquid" and noisy. In other words, the tails are treated as a nuisance, not studied.
- Accuracy: the Kalshi mode matched the realized fed funds rate on the day before every FOMC since 2022; headline CPI beats the Bloomberg consensus; core CPI and unemployment are about equal.
- **Full-distribution calibration is DONE** via the PIT with Kolmogorov / Cramér–von Mises-type tests (Fig. 15): "fairly well calibrated"; low inflation and unemployment occur slightly too often.
- **News responses of moments are DONE at daily frequency**: mean, mode, variance and skew of the fed funds distribution on CPI, NFP, FOMC and other days; event-study regressions; positive CPI surprises move the mean about 4x more than negative ones; variance falls most after zero-surprise prints.
- Intraday: anecdotes only (e.g., July 2025 Waller/Bowman). There is **no systematic intraday or bucket-by-bucket analysis**.
- NOT done: intraday adjustment speed; which buckets update first; tail-vs-center lag; sum-to-1 deviations around news; liquidity per bucket; trading.

### B2. "The Shape of Macroeconomic Beliefs" (arXiv 2606.30040, Jun 2026) — full text
- Kalshi CPI and core CPI threshold contracts → distributions at 7 horizons (30d → 1h), aggregated hourly; about 46 CPI and 39 core CPI events.
- Negative bin masses are truncated and the distribution renormalized; raw mass is recorded only as a diagnostic.
- Findings: the implied mean beats time-series benchmarks for headline CPI; a lagged Reuters surprise raises **uncertainty and fixed upper-tail probabilities** but not the mean relative to consensus. A one-hour-ahead tail rule catches high prints that point forecasts miss.
- Calibration is tercile / Brier / AUC on tail events, not full-distribution calibration.
- Future work (theirs): compare with survey and options densities; build "distributional news" measures.
- NOT done: intraday or release-day dynamics; speed of moment adjustment; tail-vs-center bucket lag; liquidity across buckets.

### B3. Qiu & Qiu — "Time-Varying Favorite-Longshot Bias in Polymarket Weather Markets" (arXiv 2610.13593; 5-page teen-track paper) — full text
- Polymarket daily max-temperature buckets, 10 cities, Dec 2025–Jul 2026, 21,697 bucket contracts.
- Longshot overpricing at 30–48h fades near the peak; **favorites (0.75–0.95) are overpriced by about 10 pp in the final 1–12h**.
- Recalibration gains are about zero; buy-NO paper PnL rests on only 184 trades and ignores spreads and depth.
- NOT done: probability flow after forecast updates, lead-lag between buckets, raw sum-to-1, liquidity per bucket, PIT/CRPS, executable PnL.
- Related (abstract only): Shete, SSRN 7758258 — Kalshi temperature markets: calibration slope 1.21 (favorite-longshot bias), the market beats the public forecast model, and the bias can't be traded.

### X1. Burz & Chiru — "A Payoff-Compiled Audit of Dynamic Coherence in Linked Prediction-Market Order Books" (IEEE Access, Oct 2026) — abstract, intro, related work and data read
- Polymarket World Cup 2026, 104 matches, about 46 linked contracts per match (1X2, totals, exact score…), order books polled every 10s.
- An LP "coherence radius" measures how far quotes must move before one common score distribution can price them all.
- After goals, the radius rises by +0.425¢ (sub-tick); the incoherent share rises from 12.8% to 59.2%; **it fades within about 2 minutes**; it is mostly driven by the exact-score family.
- Explicitly NOT: executable arbitrage, trading signal, which contract leads or lags, liquidity as an explanation, non-sports domains.
- **Closest methodological threat to any "dynamics of a partition after news" project — cite and differentiate.**

### X2. Angelini & De Angelis — "When Do Markets Fully Process Public Information?" (arXiv 2606.07811) — full text
- Kalshi NBA winner contracts, minute data, 1,438 games. Δp = β·Δq with **β ≈ 0.64** (underreaction to a benchmark model); the gap predicts drift; illiquidity worsens underreaction.
- **Midpoint drift is positive but executable returns are negative — the spread absorbs it.** (A warning for any trading contribution.)
- NOT done: any spillover across linked contracts; buckets; factors.

### C1. Chernov, Elenev & Song — "The Comovement of Voter Preferences: Insights from U.S. Presidential Election Prediction Markets Beyond Polls" (NBER w33339 / CEPR DP19836; appears to be in the Journal of Econometrics 2026) — intro, data and conclusion read
- **Already did PCA / factor structure on prediction-market data**: a state-space model of latent voter preferences in 10 battleground states, using polls + fundamentals + **daily end-of-day Polymarket state prices**, Mar–Oct 2024.
- **Two principal components explain 94.2%** (a national trend toward the Democrat, plus a news-driven "down-up-down" factor around the candidate switch); Rust Belt and Sun Belt clusters; ignoring correlation biases win probability by up to about 20 pp; Pennsylvania is the most pivotal state.
- The factors are factors of *latent voter preferences* (model output), not of market *prices* or *price changes*.
- Caveats (theirs): time-varying investor biases or manipulation would break identification; fundamentals were weak.
- NOT done: intraday data; lead-lag or propagation speed across states; whether thin states lag the factor; liquidity; non-battleground states; Senate or House; trading.

### C2. Tan & Xiao — "Reconciling District Prediction Markets and Seat-Count Buckets in U.S. Midterm Elections" (arXiv 2611.13427, Nov 2026) — full text
- Kalshi: all 435 House district markets + 12 Democratic seat-count buckets, daily, Jan–Aug 2026 (Predexon order-book archive).
- **A one-factor latent-Gaussian model** (a single national factor, equicorrelation σ²_nat ≈ 0.04–0.06) fitted by minimizing the KL divergence between model and market buckets. Inconsistency spiked in a spring window (anecdotally the Iran ceasefire).
- "Future research could apply and extend the framework to other hierarchically structured … markets."
- NOT done: lead-lag (district vs bucket); speed of adjustment; liquidity; Senate; trading; a full covariance matrix or PCA (only equicorrelation).

### C3. Capponi, Gliozzo & Zhu — "Agentic AI for Clustering and Relationship Discovery in Prediction Markets" (arXiv 2512.02436, v4 Oct 2026) — full text
- Kalshi, Feb–Sep 2026; an LLM proposes signed relations between contracts; linked pairs show a slightly higher return correlation than matched controls (+0.02 to +0.07; exploratory; does not survive Holm adjustment).
- Pairwise correlation only — **no PCA, no covariance matrix, no lead-lag** ("temporal price leadership require[s] separate estimation"), no liquidity, no trading.

---

## Gaps

### Already done — don't claim
- Calibration of a full partition distribution (PIT) — Diercks et al.
- Daily moment responses (mean, variance, skew) of Fed distributions to news — Diercks et al.
- CPI distributions vs. consensus and tail early warning — Shape of Macro Beliefs.
- Bucket-level favorite-longshot bias by horizon in weather markets — Qiu & Qiu; Shete.
- Coherence of linked contracts breaking after news (sports) — Burz & Chiru.
- PCA / two-factor structure of state election markets (daily, presidential) — Chernov, Elenev & Song.
- A one-factor model reconciling House districts with seat buckets (daily) — Tan & Xiao.
- Single-contract underreaction to news, worse when illiquid — Angelini & De Angelis.

### Open gaps — B (partitions)
1. **Intraday probability flow between buckets.** After a scheduled shock (CPI print, FOMC, NWS forecast update), which buckets reprice first, and do tail and low-liquidity buckets lag the central ones? Diercks et al. *suppress* tail staleness rather than measuring it.
2. **Speed of adjustment for each moment.** Does the mean adjust within minutes while variance and skew (the shape) adjust slowly? All existing work is daily, monthly or snapshot-based.
3. **Partition coherence outside sports.** Does sum-to-1 / monotonicity break after macro or weather news, and for how long? Burz & Chiru did football only and don't ask which bucket causes it.
4. **Weather probability flow after scheduled forecast releases** (model runs). Both weather papers list comparison with public forecasts as future work; intraday flow is unstudied.

### Open gaps — C (common driver)
5. **Propagation of the common factor at intraday frequency.** Chernov et al. and Tan & Xiao estimate factor *structure* from daily data. Nobody asks how fast a factor shock reaches each contract, or whether thin or less-salient contracts load on the factor *with a lag*.
6. **Lagged factor loadings as a predictor.** If bellwether contracts move first, does the lagged factor predict catch-up moves in follower contracts — a cross-sectional lead-lag (as in equity "lead-lag via liquidity" research), not yet applied to prediction markets?
7. **Factor structure of prices beyond presidential battlegrounds** — the 2026 Senate, House and governor races, all at once on Kalshi; Tan & Xiao used only equicorrelation, and Capponi et al. only pairwise correlation.

### The gap that unifies B and C
**Cross-contract underreaction in linked systems:** when information shows up in one member of a linked set (a central bucket, a bellwether race), do the *less liquid* members underreact and catch up with a predictable lag? This extends Angelini & De Angelis (single-contract underreaction) to a *system* of contracts, and Burz & Chiru (coherence) to *direction and predictability*.

### Feasibility warnings
- **Execution:** Angelini & De Angelis found that the spread absorbs drift. The trading contribution may come back negative; that is still a valid result if it is reported honestly.
- **Data resolution:** the gaps above need intraday data. Kalshi has free trade-level and candlestick history; Polymarket price history is windowed, but trades are available.
- **Overlap risk to check next:** the Polymarket political-shocks paper by Tsang & Yang (cited by Burz & Chiru); Cheng et al. (NBA order books on Polymarket); Saguillo et al. (arbitrage).
