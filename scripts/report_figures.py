#!/usr/bin/env python3
"""Single-column redraw of the TC1 assessment forest plot for the two-column final report.

Reads only the accepted table report/tc1/results_final.csv (written by scripts/tc1_final_analysis.py) and draws the
same differences and 95% CIs as report/tc1/figures/fig_final_vs_schedule.pdf, laid out 2 x 2 with one shared row
order so that the panels can be compared at column width.

python scripts/report_figures.py  ->  report/figures/fig_tc1_assessment.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures" / "fig_tc1_assessment.pdf"

PANELS = [("IL-2 test", "IL-2 test"), ("IFN-γ test", "IFN-γ test"),
          ("tau screen (reserved)", "tau (reserved)"), ("SARS-CoV-2 screen (reserved)", "SARS-CoV-2 (reserved)")]
ROWS = [("dqn_full", "DQN full state"), ("dqn_myopic", "DQN myopic"), ("dqn_round", "DQN round-only"),
        ("best", "best rule (val.)"), ("rule-3", "UCB β=1"), ("bandit_proxy", "Thompson bandit")]


def main():
    df = pd.read_csv(ROOT / "report/tc1/results_final.csv")
    df["key"] = np.where(df.method.str.startswith("best rule"), "best", df.variant)
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.3), sharey=True)
    y = np.arange(len(ROWS))[::-1]
    for ax, (ev, title) in zip(axes.ravel(), PANELS):
        t = df[df.evaluation == ev].set_index("key")
        for yi, (k, _) in zip(y, ROWS):
            if k not in t.index:
                continue
            r = t.loc[k]
            c = "#1f5fbf" if k.startswith("dqn") else "#555555"
            ax.errorbar(r.diff_vs_schedule, yi, xerr=[[r.diff_vs_schedule - r.ci_lo_vs_schedule],
                                                     [r.ci_hi_vs_schedule - r.diff_vs_schedule]],
                        fmt="o", ms=3, color=c, ecolor=c, elinewidth=1, capsize=0)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(title)
        ax.set_yticks(y, [lab for _, lab in ROWS])
        ax.grid(axis="x", lw=0.3, alpha=0.5)
        ax.tick_params(length=2)
    fig.supxlabel("hits per campaign vs schedule (95% CI)", fontsize=7, y=0.01)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    fig.savefig(OUT, metadata={"CreationDate": None})
    print(OUT)


if __name__ == "__main__":
    main()
