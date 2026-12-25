"""Power analysis: how big a tail lag can the design detect, for each candidate test?

Uses only real frictions (each strike's real spreads, move sizes, distances; ticks; floor),
the real quiet days, and placeholder speeds, never the real tail-vs-central comparison, so it
can run before the pre-registration.

Two kinds of fake lag, each at four sizes ("behind" = how much less a 3-step tail has done
than a central strike, 0 = equal speed):
  value  the true value of far strikes moves later (version a: quotes follow it each minute).
         Share complete = path(k) ** (1 + g * steps), g set so a 3-step tail has finished
         `behind` less of its move at minute 1.
  quote  the value moves at the same speed everywhere, but far strikes' quotes are refreshed
         less often after news (version q): the news part of the refresh rate is multiplied
         by L ** steps with L ** 3 = 1 - behind.
Each run also simulates the quiet days (same version, no news), for the Cox-vs-placebo test.

Candidate tests (estimates in src/simulation.estimates):
  gamma_1, gamma_2           completion regression at one minute
  gamma_comb                 one completion gamma over minutes 1, 2, 5 (weighted)
  gamma_comb_unweighted      the same, unweighted
  hr_steps                   stratified Cox hazard ratio per step
  hr_steps_x_news            stratified Cox, news days vs quiet days, steps x news
Detection = beyond the equal-speed world's 95% range (below its 5th percentile), within the
same kind of world. Power = share of runs detected; the 0-behind row shows the 5% false-alarm
rate by construction.

Output: results/power.parquet (every run) and results/power_summary.csv
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.simulation import load, run

BASE_RATE = 0.5      # placeholder base path: 1 - exp(-0.5 k): 39% done at minute 1, 92% at 5
BEHIND = [0.0, 0.10, 0.25, 0.50]
WORLDS = ["value", "quote"]
STATS = ["gamma_1", "gamma_2", "gamma_comb", "gamma_comb_unweighted", "hr_steps", "hr_steps_x_news"]


def base_path(rate: float = BASE_RATE, max_k: int = 120, endpoint_start: int = 50) -> np.ndarray:
    k = np.arange(max_k + 1)
    path = 1 - np.exp(-rate * k)
    path[k >= endpoint_start] = 1.0
    return path


def lag_g_for(behind: float, path: np.ndarray, k: int = 1, steps: float = 3.0) -> float:
    """g such that path(k) ** (1 + g * steps) = path(k) * (1 - behind)."""
    if behind == 0:
        return 0.0
    c = path[k]
    return float(np.log(1 - behind) / (steps * np.log(c)))


def quote_lag_for(behind: float, steps: float = 3.0) -> float:
    """L such that a 3-step tail's news-driven refresh rate is (1 - behind) of the center's."""
    return float((1 - behind) ** (1 / steps))


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    worlds = runs.world.unique() if "world" in runs else [None]
    for w in worlds:
        r_w = runs if w is None else runs[runs.world == w]
        null = r_w[r_w.behind == 0]
        cut = {s: null[s].quantile(0.05) for s in STATS if s in r_w}
        for b, r in r_w.groupby("behind"):
            row = {"world": w, "behind_at_minute_1": b, "n_runs": len(r)}
            for s, c in cut.items():
                row[f"power_{s}"] = float((r[s] < c).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _chunk(args) -> pd.DataFrame:
    world, behind, n_runs, seed, out = args
    import warnings
    warnings.filterwarnings("ignore")
    news, quiet = load()
    path = base_path()
    if world == "value":
        r = run(news["panel"], news["moves"], news["strikes"], path, "a", n_runs, seed=seed,
                placebo=quiet, lag_g=lag_g_for(behind, path))
    else:
        r = run(news["panel"], news["moves"], news["strikes"], path, "q", n_runs, seed=seed,
                placebo=quiet, quote_lag=quote_lag_for(behind))
    r = r.assign(world=world, behind=behind, seed=seed)
    r.to_parquet(out, index=False)
    return r


def main(n_runs: int = 100, workers: int = 3, chunk: int = 25) -> None:
    """Each worker holds the full panels (~0.8 GB), so keep workers low on an 8 GB machine.
    Work is split into chunks of `chunk` runs, each saved when done; a rerun skips finished
    chunks, so a crash loses little."""
    from concurrent.futures import as_completed
    from src.config import RESULTS
    parts_dir = RESULTS / "power_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, w in enumerate(WORLDS):
        for j, b in enumerate(BEHIND):
            for c in range(n_runs // chunk):
                seed = 1000 * (i + 1) + 100 * j + c
                out = parts_dir / f"{w}_{b:.2f}_{c}.parquet"
                if not out.exists():
                    jobs.append((w, b, chunk, seed, out))
    print(f"{len(jobs)} chunks to run", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_chunk, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            f.result()
            print(f"  chunk {n}/{len(jobs)} done", flush=True)
    runs = pd.concat([pd.read_parquet(f) for f in sorted(parts_dir.glob("*.parquet"))], ignore_index=True)
    runs.to_parquet(RESULTS / "power.parquet", index=False)
    summary = summarize(runs)
    summary.to_csv(RESULTS / "power_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    main(a.runs, a.workers)
