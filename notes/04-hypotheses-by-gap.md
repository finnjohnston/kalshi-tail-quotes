# Hypotheses, contributions, math and risks for each gap

Date: 2026-12-21. Builds on 03-ranked-gaps.md. Strengths out of 5.
Notation: p_j(t) = price (probability) of bucket j at time t; Δ = change; H0 = null; H1 = hypothesis.

---

## 1. Bucket elimination in weather partitions — 4.5

**Setup.** Kalshi daily-high buckets. When the observed running high passes a bucket's upper edge, that bucket (and all buckets below it) becomes worth $0.

**H1.** Probability freed by an elimination is not spread by Bayes' rule. It is over-allocated to the bucket just above the eliminated one, and the far buckets are under-updated; the gap closes gradually.
**H0.** Surviving buckets rescale proportionally: p_j(after) = p_j(before) / S, with S = Σ_surviving p_j(before) (Bayes, conditioning only on "high ≥ x"). Stronger version: they match the empirical conditional distribution of the daily high given the running high, the current temperature and the hour, estimated from years of station data.

**Contributions.**
- Forecasting: does the deviation from the benchmark predict the final outcome and the next price moves? Does a Bayes-corrected distribution beat the market on log score or Brier?
- Research: characterize the redistribution heuristic — size of the adjacent-bucket overweighting, its half-life, and how it depends on liquidity, spread and time of day.
- Trading: after an elimination, sell the overpriced adjacent bucket and buy the underpriced far buckets; evaluate after spreads and Kalshi fees.

**Math.**
- Probability: conditional probability, Bayes' rule, renormalization; empirical conditional distributions (histograms of the remaining rise given the hour and the current temperature).
- Linear algebra: the price vector lives on the probability simplex; proportional rescaling is a scaling of the surviving sub-vector; OLS via the normal equations β = (XᵀX)⁻¹Xᵀy.
- Statistics: test β = 1 in Δp_j = α + β·Δp_j^Bayes + γ·Adjacent_j + ε; bootstrap clustered by city-day; Brier and log score.
- Calculus: deviation decay d(t) = d₀e^(−kt), half-life ln2 / k (fit by log-linear regression).

**Risks and cautions.**
- **Is the elimination really certain?** The official high comes from the climate report (based on 1-minute data and °C→°F rounding) and can differ from hourly METAR readings. The market may rationally refuse to go to 0 → require a safety margin (e.g., the reading exceeds the bucket edge by ≥ 1°F) or use 5-minute ASOS data.
- **The news is partly expected:** a rising temperature signals the elimination before it happens; use pre-event windows and measure the anticipation.
- The settlement source changed in Aug 2026 (NWS → The Weather Company): split or restrict the sample.
- The 1¢ tick floor and wide spreads in thin buckets.
- The observation reveals more than "high ≥ x" → the simple Bayes benchmark is approximate; the empirical conditional benchmark fixes this.
- **Novelty not yet checked directly.** Multiple testing across cities and horizons.

---

## 2. Delayed cross-bucket reaction after macro news (Fed-rate buckets) — 4.0

**Setup.** Kalshi buckets for the next FOMC, around CPI, NFP, PCE and FOMC-communication releases.

**H1.** Central (liquid) buckets reprice first; tail (illiquid) buckets underreact at first and catch up. Lagged central-bucket moves predict later tail-bucket moves.
**H0.** All buckets adjust fully in the first interval; lagged moves of other buckets have no predictive power.

**Contributions.**
- Forecasting: lagged central moves improve short-horizon forecasts of tail prices (and of the FOMC outcome distribution).
- Research: information propagates within a partition from liquid to illiquid buckets; the lag scales with bucket spread and volume. This extends single-contract underreaction to a system.
- Trading: trade the lagging buckets in the minutes after a release; evaluate after the spread.

**Math.**
- Linear algebra: the constraint Σ_j Δp_j = 0 means the change vector lies in the subspace orthogonal to the all-ones vector 1 — mass that leaves one bucket must show up elsewhere.
- Statistics: event study (average cumulative response by minute), lagged OLS Δp_tail(t+k) = α + β·Δp_center(t) + ε, the ratio of immediate to eventual response, t-tests, bootstrap clustered by release.

**Risks and cautions.**
- Only 2–4 buckets usually carry real probability; tails sit at the 1¢ floor, so small moves are invisible.
- About 200–300 release events over 2022–2026; releases that cluster close together make events dependent.
- Use bid/ask quotes, not last trades (stale trades create fake lags).
- Diercks et al. cover daily moment responses → the contribution must be intraday and at the bucket level.
- Spreads may wipe out the trading result.

---

## 3. Adjustment speed by moment (mean vs. variance/skew) — 3.5

**Setup.** Build the implied distribution minute by minute (Fed buckets after releases, or weather buckets after eliminations).

**H1.** The implied mean reaches its new level quickly; variance and skew (the shape) adjust more slowly — longer half-lives.
**H0.** All moments have the same half-life.

**Contributions.**
- Forecasting: does the gap between current and eventual variance predict subsequent price volatility or later changes in variance?
- Research: document "shape underreaction" — markets update the center of beliefs faster than the uncertainty around it.
- Trading: tail-vs-center bucket combinations (butterfly-like) that bet on the variance catching up.

**Math.**
- Probability and calculus: moments as discrete expectations — μ = Σ m_j p_j, σ² = Σ (m_j − μ)² p_j, skew = Σ (m_j − μ)³ p_j / σ³; the gradient of μ with respect to p is the vector of midpoints m (sensitivity analysis).
- Calculus and statistics: exponential adjustment of each moment toward its post-event level; half-lives from log-linear regression; bootstrap CIs for the difference in half-lives.

**Risks and cautions.**
- Open-ended tail buckets need an arbitrary midpoint (the Shape of Macro Beliefs paper flags this) → results are sensitive to that choice.
- Higher moments are driven by the tails, which are the least liquid part, so "slow variance" may be mechanical illiquidity rather than slow beliefs → control for bucket liquidity.
- Noisy with few buckets. Best as an extension of #1 or #2, not a standalone project.

---

## 4. Intraday factor propagation across 2026 midterm races — 3.5

**Setup.** Kalshi Senate, House and governor contracts, 2026 cycle, intraday mid-quotes.

**H1.** The first principal component of price changes (a national factor) reaches thin, low-salience races with a delay: the lagged factor predicts their returns but not those of liquid races.
**H0.** All races load on the factor contemporaneously; the lagged factor has no predictive power.

**Contributions.**
- Forecasting: the lagged factor improves short-horizon forecasts of thin-race prices.
- Research: map propagation speed across races against liquidity and media salience; extends the static factor structure of Chernov et al. to dynamics.
- Trading: trade thin races after factor moves, with factors estimated out of sample, after costs.

**Math.**
- Linear algebra: the covariance matrix Σ of price changes; eigendecomposition Σ = VΛVᵀ; PCA; loadings; projecting each return onto the factor (also on logit-transformed prices).
- Statistics: r_i,t = a + b₀f_t + b₁f_(t−1) + e; a delay measure b₁ / (b₀ + b₁) (price-delay style); cross-sectional regression of delay on liquidity; bootstrap.

**Risks and cautions.**
- **Nonsynchronous trading:** thin contracts update stale quotes rarely and so *mechanically* look like they lag (Lo & MacKinlay 1990). This is the central threat → use quotes, coarser intervals and placebo tests.
- Only one election cycle; thin races have very little data.
- Look-ahead bias: PCA estimated on the full sample can't be used for trading → rolling estimation.
- Chernov, Elenev & Song are close on structure; election night is a different regime from the campaign.

---

## 5. Partition coherence after macro or weather news — 2.5

**H1.** After news, bucket mid-prices deviate from summing to 1 (or violate monotonicity of threshold contracts) more than at baseline, decaying over minutes; the deviation is larger in thin partitions.
**H0.** Coherence doesn't change around news.

**Contributions.** Forecasting (weak): does incoherence predict subsequent volatility? Research: extend Burz & Chiru from football to macro and weather. Trading: violations measured with asks are arbitrage.

**Math.** Sums and deviation statistics; event study; half-life of decay; t-tests.

**Risks and cautions.** Burz & Chiru are very close; **this overlaps your arbitrage project**; mid-price sums differ from 1 mechanically because of spreads; executable opportunities are usually tiny.

---

## 6. Static PCA of 2026 midterm prices — 2.0

**H1.** A few factors (national + regional) explain most of the variance in race price changes; loadings cluster by region and competitiveness.
**H0.** No low-dimensional structure (compared against a permutation / shuffled baseline).

**Contributions.** Forecasting: factor-implied conditional probabilities, P(win A | win B). Research: compare factor structure across House, Senate and governor races. Trading: factor-hedged relative-value positions (weak).

**Math.** Covariance, eigendecomposition, explained-variance ratios, clustering on loadings, permutation tests.

**Risks and cautions.** Chernov et al. already did this for 2024 (two factors, 94%), and Tan & Xiao did a one-factor version for the 2026 House → mostly descriptive with a weak research contribution. Prices near 0/1 distort correlations (use the logit).

---

## 7. Weather market reaction to NWS forecast releases — 1.5

**H1.** The market underreacts to NBM forecast revisions and drifts afterward.
**H0.** The market has already priced the revision; no drift.

**Contributions.** Forecasting: revisions predict market moves. Research: information flow between public models and the market. Trading: trade after revisions.

**Math.** Regression of market changes on forecast revisions; event study.

**Risks and cautions.** Crosier (2026) already finds that the market *leads* the NBM and doesn't jump at publication → a null result is likely; archives of forecast-release times are patchy.
