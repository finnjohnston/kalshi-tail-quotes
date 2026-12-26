"""Figures for the paper and README (descriptive; run after the main test).

Paper style: no titles or footnotes on the figure itself (the caption carries them),
LaTeX-like serif font, sized for a 6.5-inch text width, saved as 300-dpi PNG.

update_curves: share of quotes that have changed by each minute after 8:30 (one minus the
Kaplan-Meier curve), central vs tail strikes, news days vs quiet days.
completion_gap: the key secondary test. Per step of distance, the gap in the share of the
eventual move completed at each minute, relative to the equal-speed simulation, with 95%
CIs; plus the combined minutes 1-5 estimate (T2).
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
TEXT, TEXT_2, GRID = "#191919", "#555555", "#e6e6e6"
MINUTES = list(range(1, 121))
WIDTH = 6.5                                    # inches: LaTeX text width with 1-inch margins

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],                   # Computer Modern, ships with matplotlib
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def _save(fig, name: str, out_dir=None) -> None:
    out_dir = out_dir or RESULTS / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png",):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_dir / name}.png")


def updated_share(moves: pd.DataFrame) -> pd.DataFrame:
    m = moves[moves.in_sample & moves.label.isin(["central", "tail"])]
    return 1 - km_table(m, "label", MINUTES)


def update_curves(out_dir=None) -> None:
    news = updated_share(pd.read_parquet(processed("moves.parquet")))
    quiet = updated_share(pd.read_parquet(processed("moves.parquet", placebo=True)))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    lines = [(news, "central", BLUE, "-", "Central, news"), (quiet, "central", BLUE, "--", "Central, quiet"),
             (news, "tail", ORANGE, "-", "Tail, news"), (quiet, "tail", ORANGE, "--", "Tail, quiet")]
    for df, g, color, ls, label in lines:
        ax.plot(df.index, df[g] * 100, color=color, ls=ls, lw=1.6)
        ax.annotate(label, (df.index[-1], df[g].iloc[-1] * 100), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 10, 30, 60, 90, 120])
    ax.set_ylim(0, 70)
    ax.set_xlabel("Minutes after 8:30 a.m. ET")
    ax.set_ylabel("Quotes revised (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    _save(fig, "update_curves", out_dir)


def completion_gap(out_dir=None) -> None:
    mt = RESULTS / "main_test"
    minutes = pd.read_csv(mt / "minutes.csv")
    t2 = pd.read_csv(mt / "primary.csv").query("test == 'T2'").iloc[0]
    est = np.r_[t2.gamma_vs_benchmark, minutes.gamma_vs_benchmark] * 100
    se = np.r_[t2.se, minutes.se] * 100
    x = np.r_[0, np.arange(1.6, 1.6 + len(minutes))]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    ax.axhline(0, color=TEXT_2, lw=0.8)
    for i, (xi, e, s_) in enumerate(zip(x, est, se)):
        color = ORANGE if i == 0 else BLUE
        ax.plot([xi, xi], [e - 1.96 * s_, e + 1.96 * s_], color=color, lw=1.6, solid_capstyle="butt")
        ax.plot(xi, e, "s" if i == 0 else "o", color=color, ms=6, mec="white", mew=1.2)
    ax.axvline(0.8, color=GRID, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["1-5\n(combined)"] + [str(k) for k in minutes.k])
    ax.set_xlim(-0.6, x[-1] + 0.6)
    ax.set_ylim(-6, 10)
    ax.set_xlabel("Minutes after 8:30 a.m. ET")
    ax.set_ylabel("Gap per Fed step (pp)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    _save(fig, "completion_gap", out_dir)


if __name__ == "__main__":
    update_curves()
    completion_gap()
