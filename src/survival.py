"""Measure 2: time to first update, analysed with survival methods.

Each strike-release has t_first (first minute after the release its quote changed) and event
(1 = changed by minute 120, 0 = censored at 120). Never-updated strikes stay in as censored.

  km_table        Kaplan-Meier: share of strikes not yet updated at chosen minutes, per group
                  (with everyone observed the full 120 minutes this equals the plain share)
  logrank         are two groups' curves different beyond chance? (descriptive; stratified by
                  release like the Cox)
  fit_cox         Cox proportional hazards: hazard of first update on distance (steps) with
                  pre-release liquidity controls and meeting rank; stratified by release (each
                  news day its own baseline speed); SEs clustered by release.
                  H: hazard ratio for steps < 1 (farther strikes update more slowly).
  cox_vs_placebo  release days stacked with quiet days: does news raise the update hazard
                  less for far strikes? H: hazard ratio of steps x news < 1. This separates a
                  reaction to news from tails simply updating rarely on any day.
  ph_split        proportional-hazards check: the steps hazard ratio in minutes 1-10 and 11-120.

Ties (many strikes update in the same minute) are handled with Efron's method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from src.bulk_pull import POST_MIN

KM_TIMES = [1, 2, 5, 10, 30, 60, 120]


def km_table(df: pd.DataFrame, group: str, times: list[int] = KM_TIMES, clean: bool = False) -> pd.DataFrame:
    t, e = ("t_first_clean", "event_clean") if clean else ("t_first", "event")
    out = {}
    for g, d in df.groupby(group, observed=True):
        sf = SurvfuncRight(d[t].to_numpy(float), d[e].to_numpy(float))
        surv = pd.Series(sf.surv_prob, index=sf.surv_times)
        # S(t) is a step function: value at the last event time <= t (1 before any event).
        out[g] = [float(surv[surv.index <= x].iloc[-1]) if (surv.index <= x).any() else 1.0 for x in times]
    return pd.DataFrame(out, index=pd.Index(times, name="minute"))


def logrank(df: pd.DataFrame, group: str, clean: bool = False, stratified: bool = True) -> dict:
    """Do the groups' waiting-time curves differ? stratified: compared within each release
    (news day) and summed, like the stratified Cox, so days of different news size cannot
    create a difference. Days with only one group contribute nothing."""
    t, e = ("t_first_clean", "event_clean") if clean else ("t_first", "event")
    d = df
    if stratified:
        n_groups = df.groupby("release_id")[group].transform("nunique")
        d = df[n_groups > 1]
    chisq, p = survdiff(d[t].to_numpy(float), d[e].to_numpy(float), d[group].to_numpy(),
                        strata=d.release_id.to_numpy() if stratified else None)
    return {"chisq": float(chisq), "p": float(p)}


def controls(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-release liquidity (spread, quote changes, volume) and meeting rank."""
    spread = df.pre_spread.fillna(df.pre_spread.median())
    c = pd.DataFrame({"pre_spread": spread, "log_pre_updates": np.log1p(df.pre_updates),
                      "log_pre_volume": np.log1p(df.pre_volume)}, index=df.index)
    for r in (2, 3):
        if (df.meeting_rank == r).any():
            c[f"rank{r}"] = (df.meeting_rank == r).astype(float)
    return c


def _cox(time, event, X: pd.DataFrame, groups, strata=None) -> pd.DataFrame:
    if strata is not None:
        # A day with no updates adds nothing to a stratified partial likelihood, but makes
        # statsmodels' clustered SEs NaN (0/0); drop such days. Estimates are unchanged.
        event = np.asarray(event, float)
        keep = pd.Series(event).groupby(np.asarray(strata)).transform("sum").to_numpy() > 0
        time, event, X = np.asarray(time, float)[keep], event[keep], X[keep]
        groups, strata = np.asarray(groups)[keep], np.asarray(strata)[keep]
    model = PHReg(np.asarray(time, float), X.to_numpy(float), status=np.asarray(event, float),
                  ties="efron", strata=None if strata is None else np.asarray(strata))
    res = model.fit(groups=np.asarray(groups))
    if not np.isfinite(res.params).all():
        # Newton (the default) can diverge when distances are extreme (seen in the 2021-23
        # subgroup); BFGS maximises the same likelihood. Where both converge they agree to 4 dp.
        res = model.fit(method="bfgs", maxiter=500, groups=np.asarray(groups))
    out = pd.DataFrame({"coef": res.params, "se": res.bse}, index=X.columns)
    out["hazard_ratio"] = np.exp(out.coef)
    out["z"] = out.coef / out.se
    out["p_one_sided_below_1"] = stats.norm.cdf(out.z)
    return out


def fit_cox(df: pd.DataFrame, with_controls: bool = True, clean: bool = False,
            stratified: bool = True) -> pd.DataFrame:
    """stratified: each release (news day) has its own baseline update speed, so a big news
    morning that speeds every quote up is compared only with itself."""
    t, e = ("t_first_clean", "event_clean") if clean else ("t_first", "event")
    X = pd.DataFrame({"steps": df.steps.astype(float)}, index=df.index)
    if with_controls:
        X = X.join(controls(df))
    g = pd.factorize(df.release_id)[0]
    return _cox(df[t], df[e], X, g, g if stratified else None)


def cox_vs_placebo(news: pd.DataFrame, placebo: pd.DataFrame, with_controls: bool = True,
                   clean: bool = False, stratified: bool = True) -> pd.DataFrame:
    """Stratified by day: the news main effect is absorbed by each day's baseline (it is
    constant within a day), while steps x news is still identified."""
    t, e = ("t_first_clean", "event_clean") if clean else ("t_first", "event")
    d = pd.concat([news.assign(news=1.0), placebo.assign(news=0.0)], ignore_index=True)
    X = pd.DataFrame({"steps": d.steps.astype(float), "steps_x_news": d.steps.astype(float) * d.news})
    if not stratified:
        X.insert(1, "news", d.news)
    if with_controls:
        X = X.join(controls(d))
    g = pd.factorize(d.release_id)[0]
    return _cox(d[t], d[e], X, g, g if stratified else None)


def ph_split(df: pd.DataFrame, split: int = 10, with_controls: bool = True) -> pd.DataFrame:
    """Steps hazard ratio early (minutes 1..split, later events censored at split) and late
    (strikes still waiting after split, time counted from split)."""
    early = df.assign(t_first=df.t_first.clip(upper=split), event=np.where(df.t_first <= split, df.event, 0))
    late = df[df.t_first > split].assign(t_first=lambda x: x.t_first - split)
    rows = []
    for name, d in [(f"1-{split}", early), (f"{split + 1}-{POST_MIN}", late)]:
        r = fit_cox(d, with_controls).loc["steps"]  # stratified by release
        rows.append({"window": name, "hazard_ratio": r.hazard_ratio, "se": r.se, "n": len(d)})
    return pd.DataFrame(rows)
