"""The main test: everything in the analysis plan (notes/research-spec.md Part 1), run once.

Needs results/simulation.parquet from `python -m src.simulation` (the equal-speed benchmark).
Writes results/main_test/ :

  primary.csv        T1 (the verdict) and T2 (key secondary)
  minutes.csv        completion gamma at each minute vs the simulation, Holm-adjusted
  bands.csv          share complete by distance band (k = 1, 2, 5) with weight shares
  km.csv, logrank.csv   waiting-time curves by label, stratified log-rank
  cox_vs_sim.csv     news-day Cox hazard ratio vs simulations (a) and (q)
  staleness.csv      T2 in the real data vs simulations (a) and (b)
  ph_split.csv       T1 in minutes 1-10 vs 11-120
  consistency.csv    T1 and T2 by period and by release group
  robustness.csv     the six fixed robustness checks
  loo.csv            T1 and T2 with each news day left out
  summary.txt        the verdict in words

T1: Cox vs quiet days, stratified by day. H: hazard ratio of steps x news < 1; significant if
one-sided p < 0.05. T2: combined completion gamma (minutes 1, 2, 5), centred on the equal-speed
simulation (a): z = (gamma - mean gamma_sim) / SE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.completion import comb_variants, fit_bands, fit_completion, holm
from src.config import period_of
from src.survival import cox_vs_placebo, fit_cox, km_table, logrank

ALPHA = 0.05


# ---------- T1 ----------

def t1(news: pd.DataFrame, quiet: pd.DataFrame, clean: bool = False) -> dict:
    r = cox_vs_placebo(news, quiet, clean=clean).loc["steps_x_news"]
    z = r.coef / r.se
    lo, hi = r.coef - 1.96 * r.se, r.coef + 1.96 * r.se
    return {"test": "T1", "hazard_ratio": float(np.exp(r.coef)), "ci_low": float(np.exp(lo)),
            "ci_high": float(np.exp(hi)), "z": float(z), "p_one_sided": float(stats.norm.cdf(z)),
            "p_opposite": float(stats.norm.sf(z)),
            "hr_3_steps": float(np.exp(3 * r.coef)), "hr_3_steps_ci_low": float(np.exp(3 * lo)),
            "hr_3_steps_ci_high": float(np.exp(3 * hi)),
            "n_news": len(news), "n_quiet": len(quiet),
            "days_news": news.release_id.nunique(), "days_quiet": quiet.release_id.nunique()}


def verdict(r: dict) -> str:
    if r["p_one_sided"] < ALPHA:
        return "supported"
    if r["p_opposite"] < ALPHA:
        return "opposite: tails react faster"
    return "not supported"


# ---------- T2 ----------

def t2(news: pd.DataFrame, sim_a: pd.DataFrame, variant: str = "main") -> dict:
    """Variant of the combined completion gamma, centred on the same variant in simulation (a)."""
    r = comb_variants(news, [variant])[variant]
    bench = sim_a[f"comb__{variant}"]
    g = r["gamma"] - bench.mean()
    z = g / r["se"]
    return {"test": "T2", "variant": variant, "gamma": r["gamma"], "benchmark": float(bench.mean()),
            "gamma_vs_benchmark": float(g), "se": r["se"], "z": float(z),
            "p_one_sided": float(stats.norm.cdf(z)),
            "ci_low": float(g - 1.96 * r["se"]), "ci_high": float(g + 1.96 * r["se"]),
            "gap_3_steps": float(3 * g), "gap_3_steps_ci_low": float(3 * (g - 1.96 * r["se"])),
            "gap_3_steps_ci_high": float(3 * (g + 1.96 * r["se"])),
            "n": r["n"], "days": r["n_releases"]}


# ---------- secondary ----------

def minutes_table(news: pd.DataFrame, sim_a: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in (1, 2, 5, 10, 30):
        r = fit_completion(news, k)
        g = r["gamma"] - sim_a[f"gamma_{k}"].mean()
        z = g / r["se"]
        rows.append({"k": k, "gamma": r["gamma"], "benchmark": float(sim_a[f"gamma_{k}"].mean()),
                     "gamma_vs_benchmark": g, "se": r["se"], "p_one_sided": float(stats.norm.cdf(z)),
                     "beta_center": r["beta_center"], "eff_days": r["eff_releases"]})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_one_sided.tolist())
    return t


def bands_table(news: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([fit_bands(news, k).assign(k=k) for k in (1, 2, 5)], ignore_index=True)


def cox_vs_sim(news: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    r = fit_cox(news).loc["steps"]
    rows = []
    for v in ("a", "q"):
        s = np.log(sim.loc[sim.version == v, "hr_steps"])
        g = r.coef - s.mean()
        rows.append({"version": v, "real_hr": float(np.exp(r.coef)), "sim_hr_mean": float(np.exp(s.mean())),
                     "sim_hr_p2.5": float(np.exp(s.quantile(0.025))), "sim_hr_p97.5": float(np.exp(s.quantile(0.975))),
                     "z_vs_sim": float(g / r.se), "p_one_sided": float(stats.norm.cdf(g / r.se))})
    return pd.DataFrame(rows)


def staleness_table(news: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    real = comb_variants(news, ["main"])["main"]["gamma"]
    a = sim.loc[sim.version == "a", "comb__main"].mean()
    b = sim.loc[sim.version == "b", "comb__main"].mean()
    share = (b - a) / (real - a) if real < a else np.nan
    return pd.DataFrame([{"real_gamma": real, "sim_a_mean": a, "sim_b_mean": b,
                          "share_explained_by_untouched_quotes": share}])


def _split(df: pd.DataFrame, split: int, early: bool) -> pd.DataFrame:
    if early:
        return df.assign(t_first=df.t_first.clip(upper=split), event=np.where(df.t_first <= split, df.event, 0))
    return df[df.t_first > split].assign(t_first=lambda x: x.t_first - split)


def ph_split_t1(news: pd.DataFrame, quiet: pd.DataFrame, split: int = 10) -> pd.DataFrame:
    rows = []
    for name, early in [(f"1-{split}", True), (f"{split + 1}-120", False)]:
        r = t1(_split(news, split, early), _split(quiet, split, early))
        rows.append({"window": name, **{k: r[k] for k in ("hazard_ratio", "ci_low", "ci_high", "p_one_sided")}})
    return pd.DataFrame(rows)


# ---------- consistency and robustness ----------

def _period(df: pd.DataFrame, p: str) -> pd.DataFrame:
    return df[df.release_id.map(period_of) == p]


def consistency(news: pd.DataFrame, quiet: pd.DataFrame, sim_a: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "early (before 2024)": (lambda d: _period(d, "early"), "early"),
        "late (2024 on)": (lambda d: _period(d, "late"), "late"),
        "CPI + jobs days": (lambda d: d[d.type.isin(["CPI", "NFP"])], "cpi_nfp"),
        "other four releases": (lambda d: d[~d.type.isin(["CPI", "NFP"])], "other"),
    }
    rows = []
    for name, (pick, variant) in groups.items():
        a, b = t1(pick(news), pick(quiet)), t2(news, sim_a, variant)
        rows.append({"group": name, "t1_hr": a["hazard_ratio"], "t1_ci_low": a["ci_low"], "t1_ci_high": a["ci_high"],
                     "t1_p": a["p_one_sided"], "t2_gamma_vs_benchmark": b["gamma_vs_benchmark"],
                     "t2_ci_low": b["ci_low"], "t2_ci_high": b["ci_high"], "t2_p": b["p_one_sided"],
                     "days": a["days_news"]})
    return pd.DataFrame(rows)


def robustness(news_all: pd.DataFrame, quiet_all: pd.DataFrame, sim_a: pd.DataFrame) -> pd.DataFrame:
    """news_all / quiet_all: every measured strike (main sample and Sample B)."""
    news = news_all[news_all.in_sample]
    quiet = quiet_all[quiet_all.in_sample]
    t1_rows = {
        "main": t1(news, quiet),
        "Sample B": t1(news_all[news_all.in_sample_b], quiet_all[quiet_all.in_sample_b]),
        "clean-mid changes": t1(news, quiet, clean=True),
    }
    t2_rows = {"main": "main", "endpoint +25..+34": "end30", "endpoint +110..+119": "end120",
               "Sample B": "sample_b", "unweighted": "unweighted", "raw mids (no spread rule)": "raw",
               "moves toward the floor": "toward_floor", "moves away from the floor": "away_floor"}
    rows = [{"check": name, "test": "T1", "estimate": r["hazard_ratio"], "ci_low": r["ci_low"],
             "ci_high": r["ci_high"], "p_one_sided": r["p_one_sided"]} for name, r in t1_rows.items()]
    for name, v in t2_rows.items():
        r = t2(news, sim_a, v)
        rows.append({"check": name, "test": "T2", "estimate": r["gamma_vs_benchmark"], "ci_low": r["ci_low"],
                     "ci_high": r["ci_high"], "p_one_sided": r["p_one_sided"]})
    return pd.DataFrame(rows)


def leave_one_day_out(news: pd.DataFrame, quiet: pd.DataFrame, sim_a: pd.DataFrame,
                      days: list[str] | None = None) -> pd.DataFrame:
    """T1 and T2 with each news day left out (its matched quiet days stay; they are not paired)."""
    bench = sim_a["comb__main"].mean()
    rows = []
    for e in days if days is not None else sorted(news.release_id.unique()):
        n = news[news.release_id != e]
        a = t1(n, quiet)
        g = comb_variants(n, ["main"])["main"]
        rows.append({"left_out": e, "t1_hr": a["hazard_ratio"], "t1_p": a["p_one_sided"],
                     "t2_gamma_vs_benchmark": g["gamma"] - bench})
    return pd.DataFrame(rows)


# ---------- run ----------

def run_all(news_all: pd.DataFrame, quiet_all: pd.DataFrame, sim: pd.DataFrame, out_dir,
            loo_days: list[str] | None = None) -> dict:
    """news_all / quiet_all: moves with in_sample and in_sample_b; sim: simulation.parquet.
    loo_days: limit leave-one-out to these days (None = all; [] = skip)."""
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    news, quiet = news_all[news_all.in_sample], quiet_all[quiet_all.in_sample]
    sim_a = sim[sim.version == "a"]

    r1, r2 = t1(news, quiet), t2(news, sim_a)
    v = verdict(r1)
    primary = pd.DataFrame([{**r1, "verdict": v}, r2])
    tables = {
        "primary": primary,
        "minutes": minutes_table(news, sim_a),
        "bands": bands_table(news),
        "km": km_table(news, "label").reset_index(),
        "logrank": pd.DataFrame([logrank(news, "label")]),
        "cox_vs_sim": cox_vs_sim(news, sim),
        "staleness": staleness_table(news, sim),
        "ph_split": ph_split_t1(news, quiet),
        "consistency": consistency(news, quiet, sim_a),
        "robustness": robustness(news_all, quiet_all, sim_a),
    }
    if loo_days != []:
        tables["loo"] = leave_one_day_out(news, quiet, sim_a, loo_days)
    for name, t in tables.items():
        t.to_csv(out_dir / f"{name}.csv", index=False)

    lines = [
        f"T1 (primary): hazard ratio of steps x news = {r1['hazard_ratio']:.3f} "
        f"(95% CI {r1['ci_low']:.3f}-{r1['ci_high']:.3f}), one-sided p = {r1['p_one_sided']:.4f}",
        f"  a 3-step tail gets {r1['hr_3_steps']:.2f}x the center's news boost in update speed "
        f"(95% CI {r1['hr_3_steps_ci_low']:.2f}-{r1['hr_3_steps_ci_high']:.2f})",
        f"VERDICT: H {v.upper()}",
        f"T2 (key secondary): completion gamma vs equal-speed benchmark = {r2['gamma_vs_benchmark']:+.4f} per step "
        f"(95% CI {r2['ci_low']:+.4f} to {r2['ci_high']:+.4f}), one-sided p = {r2['p_one_sided']:.4f}",
        f"  a 3-step tail has done {abs(r2['gap_3_steps']) * 100:.1f} points "
        f"{'less' if r2['gap_3_steps'] < 0 else 'more'} of its move at minutes 1-5 than the center "
        f"(95% CI {r2['gap_3_steps_ci_low'] * 100:+.1f} to {r2['gap_3_steps_ci_high'] * 100:+.1f})",
        f"Days: {r1['days_news']} news, {r1['days_quiet']} quiet. Simulation runs: "
        f"{sim.groupby('version').size().to_dict()}",
    ]
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    return {"tables": tables, "summary": lines, "verdict": v}


def main(loo: bool = True) -> None:
    import warnings
    warnings.filterwarnings("ignore")
    from src.config import RESULTS, processed
    sim_path = RESULTS / "simulation.parquet"
    if not sim_path.exists():
        raise SystemExit("results/simulation.parquet missing: run `python -m src.simulation` first")
    news_all = pd.read_parquet(processed("moves.parquet"))
    quiet_all = pd.read_parquet(processed("moves.parquet", placebo=True))
    out = run_all(news_all, quiet_all, pd.read_parquet(sim_path), RESULTS / "main_test",
                  None if loo else [])
    print("\n".join(out["summary"]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-loo", action="store_true", help="skip leave-one-day-out (slow)")
    main(not ap.parse_args().no_loo)
