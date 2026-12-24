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
effective number of releases, leave-one-release-out, and an errors-in-variables correction
that uses the known measurement variances (noise in dinf shrinks small movers' completion
and so pushes gamma negative; the correction removes that, with release-bootstrap SEs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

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


def _fit(d: pd.DataFrame, X: pd.DataFrame, weighted: bool):
    w = d.w if weighted else np.ones(len(d))
    groups = pd.factorize(d.release_id)[0]
    return sm.WLS(d.y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": groups})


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


def corrected_gamma(df: pd.DataFrame, k: int, endpoint: str = "60", n_boot: int = 200,
                    seed: int = 0) -> dict:
    """Errors-in-variables correction of gamma using the known measurement variances.

    Each regressor row is x_i * z_i with x_i the observed eventual move. If x_i = x*_i + u_i with
    Var(u_i) = var_x, then E[X'WX] = X*'WX* + sum w_i var_x z_i z_i'. The move d_k shares the m0
    error with x (and, when the quote did not change between k and the endpoint, the whole
    error), so E[X'Wy] = X*'Wy* + sum w_i c_i z_i with c_i the error covariance. Subtracting
    both sums gives a consistent estimate. SEs from a bootstrap over releases.
    """
    d = prepare(df, k, endpoint)
    same = (d.y - d.x).abs() < 1e-12
    d["c"] = d.var_m0 + np.where(same, d.var_y - d.var_m0, 0.0)

    def estimate(dd: pd.DataFrame) -> float:
        X = design(dd, "linear")
        Z = X.div(dd.x, axis=0).to_numpy()
        Xn, w = X.to_numpy(), dd.w.to_numpy()
        A = Xn.T @ (w[:, None] * Xn) - Z.T @ ((w * dd.var_x.to_numpy())[:, None] * Z)
        b = Xn.T @ (w * dd.y.to_numpy()) - Z.T @ (w * dd.c.to_numpy())
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        return float(coef[list(X.columns).index("gamma")])

    point = estimate(d)
    rng = np.random.default_rng(seed)
    rels = d.release_id.unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(rels, size=len(rels), replace=True)
        parts = [d[d.release_id == e].assign(release_id=f"{e}#{i}") for i, e in enumerate(pick)]
        boots.append(estimate(pd.concat(parts)))
    se = float(np.std(boots, ddof=1))
    return {"k": k, "gamma_corrected": point, "se_boot": se,
            "p_one_sided": float(stats.norm.cdf(point / se)) if se > 0 else np.nan}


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
