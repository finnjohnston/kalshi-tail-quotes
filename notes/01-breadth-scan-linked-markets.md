# Breadth scan: information spillover across linked prediction-market contracts

Date: 2026-12-21. Stage 1 (abstracts, snippets and introductions only — nothing here has been read in full yet).

## Already crowded — avoid
- **The same event across platforms (Polymarket vs. Kalshi lead-lag):** Ng, Peng, Tao & Zhou (SSRN 5331995); Boğaziçi price-discovery paper; "Large Orders, Liquidity, and Price Adjustment".
- **Static logical inconsistency / combinatorial arbitrage:** Shi & Zhai, arXiv 2610.23517 (1.9M relations, 255k contracts, executable replay); "Unravelling the Probabilistic Forest", arXiv 2508.03474; Rothschild & Pennock (NBER 2012). Also too close to the user's existing arbitrage project.
- **Speed of adjustment after news inside a single market:** arXiv 2606.07811 (Kalshi NBA: adjustment is incomplete and depends on liquidity and salience).

## Closest threat to any "dynamic spillover" question
- "A Payoff-Compiled Audit of Dynamic Coherence in Linked Prediction-Market Order Books" (IEEE 11749538): 104 World Cup matches on Polymarket; quotes on linked contracts become less coherent right after goals. **Read in full before claiming anything.**

## Link type A — Nested / hierarchical (state → national, district → seat count)
- Coverage: Chen (Management Science 2008, Intrade 2004: coherent); Rothschild & Pennock (misalignment that grows toward Election Day); arXiv 2611.13427 (reconciling district markets with seat-count buckets, 2026 midterms).
- Gap: almost all work is on *levels* (are prices consistent?), not *propagation* (when a state contract moves, how fast and how fully does the national contract follow?).
- Data: only election cycles (2024 presidential, 2026 midterms). Few independent "events".
- Math: law of total probability, partial derivatives (sensitivity), lagged regression.

## Link type B — Partitions / bucketed outcomes (Fed, CPI, weather ranges)
- Coverage: Diercks, Katz & Wright, "Kalshi and the Rise of Macro Markets" (Fed Board/NBER): implied distributions are well behaved and match fed funds futures; "The Shape of Macroeconomic Beliefs", arXiv 2606.30040 (CPI distributions; the implied mean is informative); Krause SSRN case study (one FOMC).
- Gap: no full-distribution calibration across many releases was found; no study of *how probability mass flows between buckets* (lag, overshoot, which buckets update first). Sum-to-1 violations are part of the crowded arbitrage literature.
- Data: abundant and repeated (8 FOMC meetings a year, monthly CPI, daily weather highs) → good statistical power.
- Math: probability distributions and moments, conditional expectation, simplex geometry (linear algebra), hypothesis tests.

## Link type C — Common driver (many races or contracts sharing one factor)
- Coverage: no PCA or factor-model study of prediction-market contracts was found. Closest: the LLM clustering / co-movement paper arXiv 2512.02436; a hobbyist GitHub project comparing polls with markets (2026 Senate) that found a shared polling miss across all 15 races.
- Gap: the most open of the three. Is co-movement driven by one "national" factor? Do thin contracts load on that factor with a lag? Does the lag predict returns?
- Data: the 2026 midterms just resolved (dozens of Senate, House and governor races at once); non-political analogues exist (crypto price thresholds, sports).
- Math: covariance matrix, PCA / eigendecomposition, factor loadings, lagged regression. Uses the most linear algebra.

## Data access (vendor and third-party docs — verify against the official docs)
- Kalshi: free public historical endpoints — markets, candlesticks (bid/ask/price/volume/OI), per-fill trades.
- Polymarket: free Data API trades (1,000 per page) and CLOB price history (windowed: ≤15-day explicit ranges; full-life at 3h/12h buckets). Dune has decoded Polygon trades since Nov 2022 (full coverage needs the Enterprise tier).

## Scorecard (1–5, 5 = best)
| | Open gap | Data / statistical power | Math fit | Notes |
|---|---|---|---|---|
| A Nested | 3 | 2 | 4 | Elegant, but small samples |
| B Partitions | 3 | 5 | 4 | Levels are studied; dynamics are open |
| C Common driver | 4 | 3 | 5 | Most open; fresh 2026 midterm data |

## Sources
- https://www.ssrn.com/abstract=5331995
- https://web.bogazici.edu.tr/torul/pridis.pdf
- https://www.researchgate.net/publication/414989876_Large_Orders_Liquidity_and_Price_Adjustment_in_Prediction_Markets
- https://arxiv.org/abs/2610.23517
- https://www.alphaxiv.org/abs/2508.03474
- https://conference.nber.org/confer/2012/MDf12/Rothschild_Pennock.pdf
- https://arxiv.org/html/2606.07811
- https://ieeexplore.ieee.org/document/11749538/
- https://www-apache.anderson.ucla.edu/faculty_pages/keith.chen/papers/Final_ManSci08.pdf
- https://arxiv.org/pdf/2611.13427
- https://www.jareddeankatz.com/files/Prediction_Markets_2026_04.pdf
- https://arxiv.org/html/2606.30040
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7435839
- https://arxiv.org/html/2512.02436
- https://github.com/steevesolomon-eng/senate-polls-vs-markets
- https://docs.kalshi.com/getting_started/historical_data
- https://www.predictionhunt.com/blog/polymarket-kalshi-historical-data
