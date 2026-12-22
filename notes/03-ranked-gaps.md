# Ranked research gaps that fit the math toolkit

Date: 2026-12-21. Toolkit: linear algebra, probability and statistics, calculus (intro, one semester each). Builds on notes 01 and 02.

## Late additions to the literature check
- **Crosier, arXiv 2609.23969** (Kalshi temperature, 7 cities, 2022–Aug 2026): the market-implied mean beats NBM by about 10% RMSE; the NBM moves about 4x more toward the market than the market moves toward the NBM; **prices do not jump when the NWS publishes**. Analysis of the mean only — no buckets, no variance, no sum-to-1, no trading.
  → Scheduled forecast releases are a WEAK news shock for weather markets. Use *observations* instead.
- **Xi, Moallemi, Pai & Wang, arXiv 2607.08199** (Kalshi hourly volatility model): one contract at a time; no cross-contract dynamics.
- **Tsang & Yang, arXiv 2603.03152** (Polymarket 2024, three political shocks, 5-min event time): a single contract (the presidential winner); not linked systems.

## Methods outside the toolkit — avoid as core methods
LP coherence radius (Burz & Chiru), Kalman filter / state-space models (Chernov et al.), GARCH (Xi et al.), copula / KL reconciliation (Tan & Xiao).

## Important data fact
CPI, payroll and other macro-print buckets **resolve at the release itself**, so there is no post-release flow inside them. Partitions with post-news dynamics: **Fed-funds buckets** (next FOMC) reacting to CPI, NFP and PCE releases and FOMC communication; and **weather buckets** reacting to intraday temperature observations.

## Ranking (strength out of 5)

| # | Gap | Novelty | Math fit | Data / power | 3 contributions | Main risk | Strength |
|---|---|---|---|---|---|---|---|
| 1 | Bucket elimination in weather partitions: Bayes-proportional vs. adjacent-heavy redistribution | 4 | 5 | 5 | 4 | Observation carries more info than "max ≥ x" | **4.5** |
| 2 | Cross-bucket underreaction after macro news (Fed buckets): do tail and low-liquidity buckets lag the central ones? | 4 | 4 | 3 | 4 | Tail prices near the 1¢ floor; few buckets with mass | **4.0** |
| 3 | Speed of adjustment by moment (mean vs. variance/skew), intraday | 4 | 5 | 3 | 3 | Noisy higher moments from discrete buckets | **3.5** |
| 4 | Intraday factor propagation across 2026 midterm races (thin races lag the factor?) | 3 | 5 | 2 | 4 | Nonsynchronous trading creates spurious lags; one election; Chernov et al. close | **3.5** |
| 5 | Partition coherence (sum-to-1) after macro or weather news | 2 | 3 | 4 | 2 | Burz & Chiru close; little trading content | **2.5** |
| 6 | Static PCA of 2026 midterm prices | 1 | 5 | 3 | 2 | Chernov et al. already; descriptive | **2.0** |
| 7 | Weather market reaction to NWS forecast releases | 1 | 3 | 4 | 2 | Crosier: no jump at release; the market leads | **1.5** |

### 1. Bucket elimination (weather) — 4.5
- Setup: Kalshi daily-high buckets. During the day, once the observed running max passes a bucket's upper edge, that bucket (and all below it) has probability 0. The event is mechanical, timestamped, and repeats thousands of times (cities × days).
- Benchmark (Bayes' rule): conditional on max ≥ x alone, the surviving buckets should be rescaled *proportionally*, P(B_j | max ≥ x) = P(B_j) / P(max ≥ x). Alternative hypothesis: the freed mass piles onto the adjacent bucket (a local/anchoring heuristic) and the far buckets update late.
- Math: conditional probability and Bayes; probability vectors on the simplex; OLS with lags; bootstrap CIs; the implied mean and variance as expectations.
- Forecasting: does the deviation from the Bayes benchmark predict the next price changes or the outcome? Trading: trade the buckets left mispriced after elimination, net of the spread.
- Risk: the observation also reveals the current temperature and time of day, so pure proportional rescaling is only approximate. Mitigate by conditioning on time of day and the current temperature trend, or by comparing to a simple climatology/diurnal model.
- Novelty: none of the weather papers (Qiu & Qiu, Shete, Crosier) study bucket-level dynamics. **This specific test was not searched for directly — check before claiming it.**
- Data: Kalshi trades and candlesticks (free); station observations from the ASOS/METAR archive (free).

### 2. Cross-bucket underreaction after macro news — 4.0
- Setup: Fed-funds buckets for the next FOMC around CPI, NFP and FOMC releases. Does the central bucket reprice first, with tail buckets catching up? Does the lagged central move predict the tail move (cross-bucket β < 1, as in Angelini & De Angelis but *across* contracts)?
- Math: the sum-to-1 constraint as a benchmark (mass leaving one bucket must appear elsewhere); lagged regression; hypothesis tests.
- Risk: only 2–4 buckets carry most of the mass; tail prices sit at the tick floor; about 200–300 release events in total.

### 3. Moment adjustment speed — 3.5
- Setup: compute the implied mean, variance and skew minute by minute from the buckets; fit exponential adjustment (half-life) to each moment after a release. Hypothesis: the mean adjusts quickly and the shape adjusts slowly.
- Math: discrete expectations and moments; exponential decay and half-life (calculus); regression.
- Risk: higher moments are noisy and sensitive to how the tails are handled. Best as an extension of #1 or #2.

### 4. Intraday factor propagation (midterms) — 3.5
- Setup: PCA on intraday mid-quote changes across Senate, House and governor contracts; regress each contract's return on the lagged factor; test whether thin races lag.
- Math: covariance matrix, eigendecomposition, projection, OLS. The best showcase for linear algebra.
- Risk: illiquid contracts update stale quotes less often, so they *mechanically* look like they lag (the classic nonsynchronous-trading problem, Lo & MacKinlay 1990). There is only one election, and Chernov et al. are close on structure.

## Recommendation
Core: **#1** (cleanest probability test, the most data, a model-free benchmark). Extension: **#3** on the same dataset (the moments of the weather distribution after elimination) or **#2** for external validity on macro. Keep #4 as a possible second chapter if the linear-algebra showcase matters more than robustness.
