"""Figures for the README and write-up (descriptive; run after the main test).

update_curves.png: share of quotes that have changed by each minute after 8:30 (one minus the
Kaplan-Meier curve), central vs tail strikes, news days vs quiet days.
completion_gap.png: the key secondary test. Per step of distance, how much less (below 0) or
more of its eventual move a strike has done at each minute, relative to the equal-speed
simulation, with 95% CIs; plus the combined minutes 1-5 estimate (T2).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import RESULTS, processed
from src.survival import km_table

BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2 (light surface)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
MINUTES = list(range(1, 121))


def updated_share(moves: pd.DataFrame) -> pd.DataFrame:
    m = moves[moves.in_sample & moves.label.isin(["central", "tail"])]
    return 1 - km_table(m, "label", MINUTES)


def update_curves(out=None) -> None:
    news = updated_share(pd.read_parquet(processed("moves.parquet")))
    quiet = updated_share(pd.read_parquet(processed("moves.parquet", placebo=True)))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    lines = [(news, "central", BLUE, "-", "Central, news day"), (quiet, "central", BLUE, "--", "Central, quiet day"),
             (news, "tail", ORANGE, "-", "Tail, news day"), (quiet, "tail", ORANGE, "--", "Tail, quiet day")]
    for df, g, color, ls, label in lines:
        ax.plot(df.index, df[g] * 100, color=color, ls=ls, lw=2, label=label)
        ax.annotate(f"{label}  {df[g].iloc[-1]:.0%}", (df.index[-1], df[g].iloc[-1] * 100),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Minutes after 8:30 a.m. ET", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Quotes changed (%)", color=TEXT_2, fontsize=9)
    ax.set_title("Tail quotes change less often every day, and news lifts tails and center alike",
                 loc="left", fontsize=10.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.text(0.01, 0.01, "Share of strikes whose bid or ask has changed (1 - Kaplan-Meier). "
             "323 news days, 257 quiet days; central < 1 Fed step from the expected rate, tail >= 2.",
             fontsize=7, color=TEXT_2)
    fig.subplots_adjust(left=0.08, right=0.77, top=0.9, bottom=0.16)
    out = out or RESULTS / "figures" / "update_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


def completion_gap(out=None) -> None:
    mt = RESULTS / "main_test"
    minutes = pd.read_csv(mt / "minutes.csv")
    t2 = pd.read_csv(mt / "primary.csv").query("test == 'T2'").iloc[0]
    labels = ["Minutes 1-5\ncombined (T2)"] + [f"Minute {k}" for k in minutes.k]
    est = np.r_[t2.gamma_vs_benchmark, minutes.gamma_vs_benchmark] * 100
    se = np.r_[t2.se, minutes.se] * 100
    x = np.r_[0, np.arange(2, 2 + len(minutes))]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    ax.axhspan(-12, 0, color="#f4f4f4", zorder=0)
    ax.text(6.4, -10.8, "below 0: tails have done less of their move (a lag)", ha="right",
            fontsize=8, color=TEXT_2)
    ax.axhline(0, color=TEXT_2, lw=1)
    ax.axvline(1, color=GRID, lw=1)
    for xi, e, s_, big in zip(x, est, se, [True] + [False] * len(minutes)):
        ax.plot([xi, xi], [e - 1.96 * s_, e + 1.96 * s_], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(xi, e, "o", color=BLUE, ms=9 if big else 7, mec="white", mew=2)
        ax.annotate(f"{e:+.1f}", (xi, e + 1.96 * s_), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color=TEXT_2)
    ax.set_xlim(-0.8, x[-1] + 0.8)
    ax.set_ylim(-12, 14)
    ax.set_ylabel("Gap per Fed step vs equal-speed benchmark\n(points of the eventual move)", color=TEXT_2, fontsize=9)
    ax.set_title("Tails do not move less of the way at first: every estimate is at or above zero",
                 loc="left", fontsize=10.5, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=8.5)
    fig.text(0.01, 0.035, "Completion regression, one slope per news day, weighted, SEs clustered by day; "
             "benchmark = mean of 500 equal-speed simulation runs. Bars: 95% CI.", fontsize=7, color=TEXT_2)
    fig.text(0.01, 0.008, "The positive sign is not robust: about 0 unweighted (+0.4) and in the stricter "
             "sample (-0.3). Tail strikes carry under 1% of the regression weight.", fontsize=7, color=TEXT_2)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.2)
    out = out or RESULTS / "figures" / "completion_gap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    update_curves()
    completion_gap()
