"""Equal-speed simulation: how much "tail lag" do market frictions create on their own?

A fake world where H is false by construction: every strike's true value moves along the SAME
completion path c(k) (c(0) = 0, c(k) = share of the move done by minute k), from its real
starting level m0 to m0 + its real eventual move. Then the real frictions are applied:

  spread  each minute uses the strike's real spread in that minute (rounded to whole cents)
  placement the true value sits at a random spot inside the spread, fixed per strike (the
          uniform assumption behind spread^2 / 12): bid = v - U * spread, U ~ Uniform(0, 1)
  ticks   bid rounded to the cent; ask = bid + spread
  floor   bid >= 0 and ask <= $1, so near 0 the quote becomes one-sided (bid 0)

Two versions:
  (a) frictions only: the quote follows the true value every minute
  (b) frictions + real update times: the quote may change only in minutes when the real quote
      changed; otherwise it keeps its last value (real staleness copied in)

The simulated panel goes through the same pipeline as the real data (spread rule, moves,
weights, first update) and the same estimators. Repeating with fresh random placements gives
the range of gamma(k) and hazard ratios that equal speed plus frictions produce. The real
estimates must lie clearly beyond version (a)'s range to count as a lag; comparing with (b)
shows how much of the lag is quotes simply not being touched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.completion import COMB_VARIANTS, comb_variants, fit_completion
from src.first_update import first_update
from src.moves import ENDPOINTS, HORIZONS, clean_mids, measure
from src.survival import cox_vs_placebo, fit_cox
from src.weights import add_variances, change_events, estimate_sigma2

KEYS = ["release_id", "ticker"]
PAIR_COLS = ["release_id", "type", "event_ticker", "meeting_rank", "ticker", "strike"]
STRIKE_COLS = ["in_sample", "in_sample_b", "label", "steps", "dist_bp", "contaminated",
               "pre_spread", "pre_updates", "pre_volume"]


def real_changes(panel: pd.DataFrame) -> pd.Series:
    """True in minutes where the real bid or ask differs from the minute before."""
    p = panel.sort_values(KEYS + ["k"])
    g = p.groupby(KEYS, sort=False)
    changed = (g["bid"].diff().abs() > 1e-9) | (g["ask"].diff().abs() > 1e-9)
    return changed.reindex(panel.index)


# Version (q) update speed, per minute after the release: a background rate plus a burst
# from the news that fades (time constant TAU minutes). Placeholders matched to the overall
# shares of quotes that change within 120 minutes (~35% on news days, ~15% on quiet days);
# they use no tail-vs-central information.
Q_BASE = -np.log(1 - 0.15) / 120
Q_TAU = 10.0
Q_NEWS = (-np.log(1 - 0.35) - Q_BASE * 120) / (Q_TAU * (1 - np.exp(-120 / Q_TAU)))


def update_minutes(p: pd.DataFrame, rng: np.random.Generator, news: bool, quote_lag: float) -> np.ndarray:
    """Version (q): True in minutes when the quote is refreshed. Hazard per minute k >= 1:
    Q_BASE + news * Q_NEWS * exp(-k / Q_TAU) * quote_lag ** steps (quote_lag < 1: far strikes
    react to news less often; 1 = equal speed)."""
    k = p.k.to_numpy()
    h = np.full(len(p), Q_BASE)
    if news:
        h = h + Q_NEWS * np.exp(-np.maximum(k, 0) / Q_TAU) * quote_lag ** p.steps.to_numpy()
    return (k >= 1) & (rng.uniform(size=len(p)) < 1 - np.exp(-h))


def simulate_panel(panel: pd.DataFrame, moves: pd.DataFrame, path: np.ndarray, version: str,
                   rng: np.random.Generator, lag_g: float = 0.0, news: bool = True,
                   quote_lag: float = 1.0) -> pd.DataFrame:
    """One simulated panel with the columns clean_mids/measure need.

    panel: real minute panel for the strikes in `moves`; moves: their m0, dinf_60 and steps.
    path: completion share for k = 0..max k (index = minute), equal for every strike.
    lag_g: 0 for the equal-speed world. For checks and power analysis, > 0 builds in a tail lag:
    a strike's share complete is path(k) ** (1 + lag_g * steps), so farther strikes trail the
    center and everyone has caught up once the path reaches 1 (a "slow value" lag).
    news: False simulates a quiet day (the value stays at m0).
    version "q": the value follows the path, but the quote is refreshed only at random update
    minutes (update_minutes), with a fresh placement inside the spread each time; quote_lag < 1
    makes far strikes refresh less often after news (a "late quote" lag).
    """
    p = panel.sort_values(KEYS + ["k"]).reset_index(drop=True)
    p = p.merge(moves[KEYS + ["m0", "dinf_60", "steps"]], on=KEYS, how="left")
    if not news:
        p["dinf_60"] = 0.0
    u = pd.Series(rng.uniform(0, 1, len(moves)), index=pd.MultiIndex.from_frame(moves[KEYS]))
    p["u"] = u.reindex(pd.MultiIndex.from_frame(p[KEYS])).to_numpy()

    share = np.where(p.k > 0, path[np.clip(p.k, 0, len(path) - 1)], 0.0)
    if lag_g:
        share = share ** (1 + lag_g * p.steps.to_numpy())
    value = (p.m0 + share * p.dinf_60).clip(0.0, 1.0)
    spread = np.maximum(np.round(p.spread.to_numpy() * 100), 1) / 100
    bid = np.clip(np.round((value - p.u * spread) * 100) / 100, 0.0, 0.99)
    ask = np.clip(bid + spread, 0.01, 1.0)

    if version == "q":                       # fresh placement at every refresh
        bid = np.clip(np.round((value - rng.uniform(size=len(p)) * spread) * 100) / 100, 0.0, 0.99)
        ask = np.clip(bid + spread, 0.01, 1.0)

    sim = p[PAIR_COLS + ["k"]].copy()
    sim["bid"], sim["ask"] = bid, ask
    if version == "q":
        allowed = update_minutes(p, rng, news, quote_lag) | (p.k == p.k.min()).to_numpy()
        sim.loc[~allowed, ["bid", "ask"]] = np.nan
        g = sim.groupby(KEYS, sort=False)
        sim["bid"], sim["ask"] = g["bid"].ffill(), g["ask"].ffill()
    elif version == "b":
        # Hold the simulated quote except in minutes when the real quote changed (and at the start).
        allowed = real_changes(p).fillna(False).to_numpy() | (p.k == p.k.min()).to_numpy()
        sim.loc[~allowed, ["bid", "ask"]] = np.nan
        g = sim.groupby(KEYS, sort=False)
        sim["bid"], sim["ask"] = g["bid"].ffill(), g["ask"].ffill()
    elif version != "a":
        raise ValueError("version must be 'a', 'b' or 'q'")

    g = sim.groupby(KEYS, sort=False)
    sim["updated"] = ((g["bid"].diff().abs() > 1e-9) | (g["ask"].diff().abs() > 1e-9)).to_numpy()
    sim["mid"] = (sim.bid + sim.ask) / 2
    sim["spread"] = sim.ask - sim.bid
    one_sided = (sim.bid <= 0) | (sim.ask >= 1)
    empty = (sim.bid <= 0.01) & (sim.ask >= 0.99)
    sim["usable"] = (~one_sided & ~empty) | (one_sided & (sim.spread <= 0.05))
    return sim


def measure_simulated(sim: pd.DataFrame, strikes: pd.DataFrame) -> pd.DataFrame:
    """The real pipeline's measurements on a simulated panel."""
    p = clean_mids(sim)
    mv = measure(sim, p).merge(first_update(p), on=KEYS).merge(strikes[KEYS + STRIKE_COLS], on=KEYS)
    sigma2 = estimate_sigma2(change_events(p))
    return add_variances(mv, p, sigma2, HORIZONS, ENDPOINTS)


def estimates(mv: pd.DataFrame, placebo: pd.DataFrame | None = None,
              horizons: list[int] = (1, 2, 5, 10, 30), all_variants: bool = False) -> dict:
    """The candidate headline estimates on one (real or simulated) set of measurements."""
    out = {}
    for k in horizons:
        out[f"gamma_{k}"] = fit_completion(mv, k)["gamma"]
    variants = comb_variants(mv, list(COMB_VARIANTS) if all_variants else ["main", "unweighted"])
    out["gamma_comb"], out["se_gamma_comb"] = variants["main"]["gamma"], variants["main"]["se"]
    out["gamma_comb_unweighted"] = variants["unweighted"]["gamma"]
    out["se_gamma_comb_unweighted"] = variants["unweighted"]["se"]
    for name, r in variants.items():
        out[f"comb__{name}"] = r["gamma"]
    cox = fit_cox(mv).loc["steps"]
    out["hr_steps"], out["se_log_hr_steps"] = float(cox.hazard_ratio), float(cox.se)
    if placebo is not None:
        cp = cox_vs_placebo(mv, placebo).loc["steps_x_news"]
        out["hr_steps_x_news"], out["se_log_hr_steps_x_news"] = float(cp.hazard_ratio), float(cp.se)
    return out


def central_path(moves: pd.DataFrame, max_k: int = 120, endpoint_start: int = 50) -> np.ndarray:
    """The common path for the simulation: central strikes' measured completion.

    For each horizon k, the weighted through-origin slope of d_k on dinf_60 over central strikes
    (|d| < 1 step) = their average completion at minute k. Points (0, 0), (k, beta_k) and
    (endpoint_start, 1) are joined by straight lines; the path is 1 from the endpoint on.
    """
    c = moves[(moves.steps < 1) & moves.dinf_60.ne(0)].dropna(subset=["dinf_60"])
    ks, vals = [0], [0.0]
    for k in HORIZONS:
        if k >= endpoint_start:
            continue
        d = c.dropna(subset=[f"d_{k}", f"var_d_{k}"])
        w = 1.0 / d[f"var_d_{k}"]
        vals.append(float((w * d[f"d_{k}"] * d.dinf_60).sum() / (w * d.dinf_60**2).sum()))
        ks.append(k)
    ks.append(endpoint_start)
    vals.append(1.0)
    return np.interp(np.arange(max_k + 1), ks, vals)


def run(panel: pd.DataFrame, moves: pd.DataFrame, strikes: pd.DataFrame, path: np.ndarray,
        version: str, n_runs: int, seed: int = 0, placebo: dict | None = None,
        lag_g: float = 0.0, quote_lag: float = 1.0, all_variants: bool = False) -> pd.DataFrame:
    """placebo: {"panel", "moves", "strikes"} of the quiet days; each run simulates them too, in
    the same version, so the Cox-vs-placebo comparison is simulated against simulated."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_runs):
        sim = simulate_panel(panel, moves, path, version, rng, lag_g, quote_lag=quote_lag)
        quiet = None
        if placebo is not None:
            qsim = simulate_panel(placebo["panel"], placebo["moves"], path, version, rng, news=False)
            quiet = measure_simulated(qsim, placebo["strikes"])
            quiet = quiet[quiet.in_sample]
        mv = measure_simulated(sim, strikes)
        rows.append({"run": i, "version": version,
                     **estimates(mv[mv.in_sample], quiet, all_variants=all_variants)})
    return pd.DataFrame(rows)


def load(types: list[str] | None = None) -> tuple[dict, dict]:
    """Main-sample inputs for news days (optionally only some types) and quiet days:
    each a dict with panel, moves, strikes."""
    from src.config import processed
    out = []
    for placebo in (False, True):
        m = pd.read_parquet(processed("moves.parquet", placebo))
        m = m[m.in_sample]
        if types and not placebo:
            m = m[m.type.isin(types)]
        panel = pd.read_parquet(processed("panel.parquet", placebo)).merge(m[KEYS], on=KEYS)
        out.append({"panel": panel, "moves": m, "strikes": pd.read_parquet(processed("strikes.parquet", placebo))})
    return out[0], out[1]


SEEDS = {"a": 0, "b": 1, "q": 2}


def _chunk(args) -> None:
    version, n_runs, seed, out = args
    import warnings
    warnings.filterwarnings("ignore")
    news, quiet = load()
    path = central_path(news["moves"])
    r = run(news["panel"], news["moves"], news["strikes"], path, version, n_runs, seed=seed,
            placebo=quiet, all_variants=True)
    r.assign(seed=seed).to_parquet(out, index=False)


def main(n_runs: int = 500, workers: int = 3, chunk: int = 25) -> None:
    """Equal-speed benchmark on all news days, versions (a), (b), (q): `n_runs` each, in saved
    chunks of `chunk` runs (a rerun skips finished chunks). Writes results/simulation.parquet
    and the common path used. Part of the main test: run only after the freeze commit.

    Each worker holds the full panels (~0.8 GB): keep `workers` low on an 8 GB machine."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from src.config import RESULTS
    parts = RESULTS / "simulation_parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(v, chunk, 1000 * base + c, parts / f"{v}_{c}.parquet")
            for v, base in SEEDS.items() for c in range(n_runs // chunk)]
    jobs = [j for j in jobs if not j[3].exists()]
    print(f"{len(jobs)} chunks to run", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(_chunk, j) for j in jobs]), 1):
            f.result()
            print(f"  chunk {n}/{len(jobs)} done", flush=True)
    out = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
    out.to_parquet(RESULTS / "simulation.parquet", index=False)
    news, _ = load()
    path = central_path(news["moves"])
    pd.DataFrame({"k": np.arange(len(path)), "share": path}).to_csv(RESULTS / "simulation_path.csv", index=False)
    print(out.groupby("version").size().to_dict(), "runs per version")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=25)
    a = ap.parse_args()
    main(a.runs, a.workers, a.chunk)
