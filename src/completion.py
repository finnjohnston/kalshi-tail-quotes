"""Measure 1: regression-based completion. Do farther strikes finish less of their move by minute k?

For one horizon k and one endpoint, over strikes s and releases e:

    d_k = beta_e * dinf + rank shifts * dinf + gamma * (|d| * dinf) + error

  dinf      eventual move (endpoint average minus m0); d_k the move by minute k
  beta_e    completion at the center for release e (each release gets its own, so gamma
            compares strikes reacting to the same number)
  rank      dinf * 1[meeting rank 2], dinf * 1[rank 3]: later meetings may react differently
  |d|       distance from the expected rate in 25 bp Fed steps
  gamma     change in completion per step of distance. H: gamma < 0.

No intercept: with no eventual move there is nothing to complete. The through-origin slope is
a weighted average of per-strike completion ratios with weights dinf^2, so tiny moves cannot
explode a ratio. Rows with dinf == 0 carry no information and are dropped.

Weights 1 / Var(d_k) (spread noise + staleness, src/weights.py); unweighted on request.
Standard errors clustered by release; p-values one-sided (H: gamma < 0), Holm-adjusted across
horizons by `run_horizons`.

Also here: distance-band slopes (no straight-line assumption), weight shares by band, the
effective number of releases, leave-one-release-out, and `fit_combined`: one gamma for
minutes 1, 2 and 5 together.

Noise in the eventual move shrinks small movers' measured completion and so pushes gamma
negative even under equal speed. That is handled by comparing with the equal-speed
simulation (src/simulation.py), which contains the same noise. (An errors-in-variables
correction was tried and dropped: it assumes quote errors are independent over time, but
they persist and largely cancel in moves, so it over-corrects.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.config import period_of
from src.moves import HORIZONS

BANDS = [0, 1, 2, 3, np.inf]
BAND_LABELS = ["0-1", "1-2", "2-3", "3+"]


def _columns(k: int, endpoint: str, raw: bool) -> tuple[str, str]:
    return (f"d_raw_{k}", f"dinf_raw_{endpoint}") if raw else (f"d_{k}", f"dinf_{endpoint}")


def prepare(df: pd.DataFrame, k: int, endpoint: str = "60", raw: bool = False) -> pd.DataFrame:
    """Rows usable at horizon k: finite move, eventual move and variance; nonzero eventual move."""
    y, x = _columns(k, endpoint, raw)
    need = [y, x, "steps", "meeting_rank", "release_id", f"var_d_{k}", f"var_dinf_{endpoint}", "var_m0"]
    d = df.dropna(subset=need).copy()
    d = d[d[x] != 0]
    d["y"], d["x"] = d[y], d[x]
    d["w"] = 1.0 / d[f"var_d_{k}"]
    d["var_x"], d["var_y"] = d[f"var_dinf_{endpoint}"], d[f"var_d_{k}"]
    return d


def design(d: pd.DataFrame, distance: str = "linear", per_release: bool = True) -> pd.DataFrame:
    """Regressors, all proportional to the eventual move x."""
    cols = {}
    if per_release:
        for e in sorted(d.release_id.unique()):
            cols[f"beta[{e}]"] = d.x * (d.release_id == e)
    else:
        cols["beta"] = d.x
    for r in (2, 3):
        if (d.meeting_rank == r).any() and (d.meeting_rank != r).any():
            cols[f"rank{r}"] = d.x * (d.meeting_rank == r)
    if distance == "linear":
        cols["gamma"] = d.x * d.steps
    else:
        band = pd.cut(d.steps, BANDS, labels=BAND_LABELS, right=False)
        for b in BAND_LABELS[1:]:
            if (band == b).any():
                cols[f"band[{b}]"] = d.x * (band == b)
    return pd.DataFrame(cols, index=d.index)


class _Fit:
    """params (all columns), bse and tvalues (non-beta columns; betas NaN)."""
    def __init__(self, params: pd.Series, bse: pd.Series):
        self.params, self.bse, self.tvalues = params, bse, params / bse


def _fit(d: pd.DataFrame, X: pd.DataFrame, weighted: bool) -> _Fit:
    """WLS with SEs clustered by release, via Frisch-Waugh-Lovell.

    The beta columns are x times a cell indicator (one slope per release, or per release and
    horizon). Instead of putting hundreds of them in one big regression (whose SVD can fail to
    converge), each other column and y is replaced by its residual from a weighted
    through-origin regression on x within its cell. The small regression on those residuals
    gives exactly the same coefficients and residuals (FWL theorem). Cells sit inside release
    clusters, so the cluster small-sample correction counts only the small regression's
    columns (Cameron & Miller 2015). The betas are recovered afterwards.
    """
    w = np.asarray(d.w if weighted else np.ones(len(d)), float)
    beta_cols = [c for c in X.columns if c.startswith("beta")]
    other = [c for c in X.columns if c not in beta_cols]
    cell = (X[beta_cols].to_numpy() != 0).argmax(axis=1)
    x = d.x.to_numpy(float)
    sxx = np.bincount(cell, w * x * x)

    def resid(v: np.ndarray) -> np.ndarray:
        slope = np.bincount(cell, w * x * v, minlength=len(sxx)) / sxx
        return v - x * slope[cell]

    y_t = resid(d.y.to_numpy(float))
    Z = X[other].to_numpy(float)
    Z_t = np.column_stack([resid(Z[:, j]) for j in range(Z.shape[1])])
    groups = pd.factorize(d.release_id)[0]
    res = sm.WLS(y_t, Z_t, weights=w).fit(cov_type="cluster", cov_kwds={"groups": groups})
    theta = pd.Series(res.params, index=other)
    beta = np.bincount(cell, w * x * (d.y.to_numpy(float) - Z @ theta.to_numpy()), minlength=len(sxx)) / sxx
    params = pd.concat([pd.Series(beta[: len(beta_cols)], index=beta_cols), theta])
    bse = pd.concat([pd.Series(np.nan, index=beta_cols), pd.Series(res.bse, index=other)])
    return _Fit(params, bse)


def release_shares(d: pd.DataFrame, weighted: bool = True) -> pd.Series:
    """Each release's share of the total leverage sum w * x^2."""
    lev = (d.w if weighted else 1.0) * d.x**2
    return lev.groupby(d.release_id).sum() / lev.sum()


def effective_releases(d: pd.DataFrame, weighted: bool = True) -> float:
    s = release_shares(d, weighted)
    return float(1.0 / (s**2).sum())


def weight_shares(d: pd.DataFrame, weighted: bool = True) -> pd.Series:
    """Share of leverage (w * x^2) carried by each distance band."""
    lev = (d.w if weighted else 1.0) * d.x**2
    band = pd.cut(d.steps, BANDS, labels=BAND_LABELS, right=False)
    return (lev.groupby(band, observed=False).sum() / lev.sum()).reindex(BAND_LABELS).fillna(0.0)


def fit_completion(df: pd.DataFrame, k: int, endpoint: str = "60", weighted: bool = True,
                   per_release: bool = True, raw: bool = False) -> dict:
    """Main specification at one horizon. Returns gamma, its clustered SE, one-sided p, and context."""
    d = prepare(df, k, endpoint, raw)
    res = _fit(d, design(d, "linear", per_release), weighted)
    lev = (d.w if weighted else 1.0) * d.x**2
    betas = res.params.filter(like="beta")
    if per_release:
        share = lev.groupby(d.release_id).sum()
        share.index = [f"beta[{e}]" for e in share.index]
        beta_center = float((betas * share.reindex(betas.index)).sum() / share.sum())
    else:
        beta_center = float(betas.iloc[0])
    return {"k": k, "endpoint": endpoint, "gamma": float(res.params["gamma"]),
            "se": float(res.bse["gamma"]), "t": float(res.tvalues["gamma"]),
            "p_one_sided": float(stats.t.cdf(res.tvalues["gamma"], d.release_id.nunique() - 1)),
            "beta_center": beta_center, "n": len(d), "n_releases": d.release_id.nunique(),
            "eff_releases": effective_releases(d, weighted)}


def fit_bands(df: pd.DataFrame, k: int, endpoint: str = "60", weighted: bool = True) -> pd.DataFrame:
    """Completion of each distance band relative to the 0-1 band, with leverage shares."""
    d = prepare(df, k, endpoint)
    res = _fit(d, design(d, "bands"), weighted)
    shares = weight_shares(d, weighted)
    rows = [{"band": "0-1", "diff_vs_center": 0.0, "se": 0.0, "weight_share": shares["0-1"]}]
    for b in BAND_LABELS[1:]:
        name = f"band[{b}]"
        if name in res.params:
            rows.append({"band": b, "diff_vs_center": float(res.params[name]),
                         "se": float(res.bse[name]), "weight_share": shares[b]})
    return pd.DataFrame(rows)


def leave_one_out(df: pd.DataFrame, k: int, endpoint: str = "60", weighted: bool = True) -> pd.DataFrame:
    """gamma re-estimated with each release left out in turn."""
    out = []
    for e in df.release_id.unique():
        r = fit_completion(df[df.release_id != e], k, endpoint, weighted)
        out.append({"left_out": e, "gamma": r["gamma"], "p_one_sided": r["p_one_sided"]})
    return pd.DataFrame(out)


def fit_combined(df: pd.DataFrame, horizons: tuple[int, ...] = (1, 2, 5), endpoint: str = "60",
                 weighted: bool = True, raw: bool = False) -> dict:
    """One gamma for the early minutes together: the rows of horizons 1, 2 and 5 are stacked,
    each (release, horizon) and (rank, horizon) gets its own slope, and one common gamma
    measures how much less of the move a strike has finished per step of distance, averaged
    over those minutes. One test instead of several, so no multiple-testing penalty and less
    noise. Clustering by release covers the same strike appearing at several horizons."""
    parts = []
    for k in horizons:
        d = prepare(df, k, endpoint, raw)
        d["release_id"] = d.release_id.astype(str)
        d["cell"] = d.release_id + f"@{k}"
        d["rank_k"] = d.meeting_rank.astype(str) + f"@{k}"
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    cols = {f"beta[{c}]": d.x * (d.cell == c) for c in sorted(d.cell.unique())}
    for rk in sorted(d.rank_k.unique()):
        if not rk.startswith("1@"):
            cols[f"rank[{rk}]"] = d.x * (d.rank_k == rk)
    cols["gamma"] = d.x * d.steps
    X = pd.DataFrame(cols, index=d.index)
    res = _fit(d, X, weighted)
    n_rel = d.release_id.nunique()
    return {"horizons": horizons, "gamma": float(res.params["gamma"]), "se": float(res.bse["gamma"]),
            "t": float(res.tvalues["gamma"]),
            "p_one_sided": float(stats.t.cdf(res.tvalues["gamma"], n_rel - 1)),
            "n": len(d), "n_releases": n_rel}


def _toward_floor(m: pd.DataFrame) -> pd.Series:
    """Eventual move heads toward the nearer bound (0 or $1)."""
    return ((m.m0 < 0.5) & (m.dinf_60 < 0)) | ((m.m0 >= 0.5) & (m.dinf_60 > 0))


# T2 (combined completion) in every form the analysis plan reports: (row filter, fit options).
# Computed identically on the real data and in each simulation run, so every form has its own
# equal-speed benchmark.
COMB_VARIANTS = {
    "main": (None, {}),
    "unweighted": (None, {"weighted": False}),
    "raw": (None, {"raw": True}),
    "end30": (None, {"endpoint": "30"}),
    "end120": (None, {"endpoint": "120"}),
    "sample_b": (lambda m: m.in_sample_b, {}),
    "early": (lambda m: m.release_id.map(period_of) == "early", {}),
    "late": (lambda m: m.release_id.map(period_of) == "late", {}),
    "cpi_nfp": (lambda m: m.type.isin(["CPI", "NFP"]), {}),
    "other": (lambda m: ~m.type.isin(["CPI", "NFP"]), {}),
    "toward_floor": (_toward_floor, {}),
    "away_floor": (lambda m: ~_toward_floor(m) & m.dinf_60.ne(0), {}),
}


def comb_variants(mv: pd.DataFrame, names: list[str] | None = None) -> dict:
    """{name: fit_combined result} for each T2 variant."""
    out = {}
    for name in names or COMB_VARIANTS:
        rows, opts = COMB_VARIANTS[name]
        d = mv if rows is None else mv[rows(mv).to_numpy()]
        out[name] = fit_combined(d, **opts)
    return out


def holm(pvalues: list[float]) -> np.ndarray:
    return multipletests(pvalues, method="holm")[1]


def run_horizons(df: pd.DataFrame, endpoint: str = "60", weighted: bool = True,
                 per_release: bool = True, raw: bool = False,
                 horizons: list[int] | None = None) -> pd.DataFrame:
    """Main table: gamma at each horizon (below the endpoint), with Holm-adjusted one-sided p."""
    end_start = {"30": 25, "60": 50, "120": 110}[endpoint]
    ks = [k for k in (horizons or HORIZONS) if k < end_start]
    tab = pd.DataFrame([fit_completion(df, k, endpoint, weighted, per_release, raw) for k in ks])
    tab["p_holm"] = holm(tab.p_one_sided.tolist())
    return tab
