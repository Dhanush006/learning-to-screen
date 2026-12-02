#!/usr/bin/env python3
"""Report and deck figures drawn from the accepted result tables (no training, no new runs).

1. fig_tc1_assessment.pdf: single-column redraw of the TC1 assessment forest plot.
2. fig_method_landscape.pdf (+ deck PNGs): every variant tested, on one axis, and final hits against earlier discovery.
3. fig_learning_curves.pdf (+ deck PNG): training return per algorithm family, mean and min-max band over seeds, read from
   the saved train_log.csv files under results/ (local; not in the repository).

Single-column redraw of the TC1 assessment forest plot for the two-column final report.

Reads only the accepted table report/tc1/results_final.csv (written by scripts/tc1_final_analysis.py) and draws the
same differences and 95% CIs as report/tc1/figures/fig_final_vs_schedule.pdf, laid out 2 x 2 with one shared row
order so that the panels can be compared at column width.

python scripts/report_figures.py  ->  report/figures/fig_tc1_assessment.pdf, report/figures/fig_method_landscape.pdf,
                                     presentation/assets/landscape_forest.png, presentation/assets/landscape_scatter.png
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


# ---------------------------------------------------------------------------------------------------------------
# Method landscape: every variant against the schedule
# ---------------------------------------------------------------------------------------------------------------
FAM = {  # family -> colour (Okabe-Ito, colour-blind safe)
    "Bandit rules (TC1)": "#6E6E6E",
    "Value-based (TC1)": "#0072B2",
    "Actor-critic + cloning (TC2)": "#E69F00",
    "Memory / gene input (TC3)": "#CC79A7",
    "Multi-step / trust region (TC4)": "#009E73",
    "Derivative-free (TC4)": "#D55E00",
}


def landscape_rows():
    """(family, label, diff, lo, hi, d_auc or None, primary) for every variant, from the accepted tables."""
    rows = []
    t1 = pd.read_csv(ROOT / "report/tc1/results_final.csv")
    t1 = t1[t1.evaluation == "IL-2 test"].set_index("variant")
    for v, lab, fam in (("rule-2", "best single rule (UCB β=0.5)", "Bandit rules (TC1)"),
                        ("rule-3", "UCB β=1 every round", "Bandit rules (TC1)"),
                        ("bandit_proxy", "Thompson rule bandit", "Bandit rules (TC1)"),
                        ("dqn_full", "Double DQN, full state", "Value-based (TC1)"),
                        ("dqn_myopic", "Double DQN, γ = 0", "Value-based (TC1)"),
                        ("dqn_round", "Double DQN, clock only", "Value-based (TC1)")):
        r = t1.loc[v]
        rows.append((fam, lab, r.diff_vs_schedule, r.ci_lo_vs_schedule, r.ci_hi_vs_schedule, None, False))
    c2 = pd.read_csv(ROOT / "report/tc2/tables/il2_contrasts.csv").set_index("contrast")
    m2 = pd.read_csv(ROOT / "report/tc2/tables/il2_methods.csv").set_index("method")
    for k, lab, prim in (("warm_full", "A2C, clone start, full state", True),
                         ("scratch_full", "A2C, scratch start", False),
                         ("warm_clock", "A2C, clone start, clock only", False),
                         ("warm_myopic", "A2C, clone start, γ = 0", False)):
        r = c2.loc[f"{k} - schedule"]
        d_auc = m2.loc[k, "auc_recall"] - m2.loc["schedule", "auc_recall"]
        rows.append(("Actor-critic + cloning (TC2)", lab, r.estimate, r.ci_lo, r.ci_hi, d_auc, prim))
    for path, fam, spec in (
            ("report/tc3/tables/il2_contrasts.csv", "Memory / gene input (TC3)",
             (("C1 (ff_summary) - original schedule", "A2C, summary MLP (C1)"),
              ("C2 (gru_summary) - original schedule", "A2C, GRU history (C2)"),
              ("C3 (gru_rich) - original schedule", "A2C, GRU + set encoder (C3)"))),
            ("report/tc4/tables/il2_contrasts.csv", "Multi-step / trust region (TC4)",
             (("A0 - schedule", "A2C one-step, new seeds (A0)"),
              ("A1 - schedule", "A2C + GAE(λ = 0.8) (A1)"),
              ("A2 - schedule", "PPO, ε = 0.1 (A2)"))),
            ("report/tc4/tables/il2_contrasts.csv", "Derivative-free (TC4)",
             (("A10 - schedule", "CMA-ES schedule search (A10)"),))):
        c = pd.read_csv(ROOT / path)
        for key, lab in spec:
            h = c[(c.contrast == key) & (c.metric == "incremental_hits")].iloc[0]
            a = c[(c.contrast == key) & (c.metric == "auc")].iloc[0]
            rows.append((fam, lab, h.estimate, h.ci_lo, h.ci_hi, a.estimate, False))
    return rows


def draw_forest(ax, rows, fs, dark_text="#1A2030"):
    y = 0
    ticks, labs, ycols = [], [], []
    last = None
    for fam, lab, d, lo, hi, _, prim in rows:
        if fam != last:
            y += 0.6 if last is not None else 0
            last = fam
        col = FAM[fam]
        ax.plot([lo, hi], [-y, -y], color=col, lw=2.6 if prim else 1.6, solid_capstyle="round")
        ax.plot(d, -y, "o", color=col, ms=fs * (0.62 if prim else 0.45), mec="white" if prim else col, mew=0.6)
        ticks.append(-y); labs.append(lab + ("  (primary)" if prim else "")); ycols.append(col)
        y += 1
    ax.axvspan(-2, 2, color="#C8A870", alpha=0.10, lw=0)
    for v in (-2, 2):
        ax.axvline(v, color="#C8A870", lw=0.8, ls=(0, (4, 3)))
    ax.axvline(0, color=dark_text, lw=0.9)
    ax.set_yticks(ticks, labs)
    for tl, c in zip(ax.get_yticklabels(), ycols):
        tl.set_color(c)
    ax.set_xlim(-4.0, 2.6)
    ax.set_ylim(-y - 0.6, 0.6)
    ax.set_xlabel("final hits per campaign vs the schedule (95% CI)")
    ax.text(-3.95, -y - 0.45, "Random selection: −19.9 (TC1), −20.6 (TC2); off scale", fontsize=fs * 0.85,
            color="#6E6E6E", va="bottom")
    ax.text(2.0, 0.45, "±2-hit margin", fontsize=fs * 0.85, color="#9A7A3E", ha="right", va="top")
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.tick_params(length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_scatter(ax, rows, fs, short=True, dark_text="#1A2030"):
    pts = [(fam, lab, d, a, prim) for fam, lab, d, lo, hi, a, prim in rows if a is not None]
    ax.axhline(0, color=dark_text, lw=0.8)
    ax.axvline(0, color=dark_text, lw=0.8)
    ax.plot(0, 0, marker="*", ms=fs * 1.1, color=dark_text)
    ax.annotate("schedule", (0, 0), xytext=(-5, -15), textcoords="offset points", fontsize=fs * 0.9, color=dark_text,
                ha="right")
    shortlab = {"A2C, clone start, full state": "A2C clone, full", "A2C, scratch start": "A2C scratch",
                "A2C, clone start, clock only": "clock only", "A2C, clone start, γ = 0": "γ = 0",
                "A2C, summary MLP (C1)": "C1 MLP", "A2C, GRU history (C2)": "C2 GRU",
                "A2C, GRU + set encoder (C3)": "C3 set enc.", "A2C one-step, new seeds (A0)": "A0 one-step",
                "A2C + GAE(λ = 0.8) (A1)": "A1 GAE", "PPO, ε = 0.1 (A2)": "A2 PPO",
                "CMA-ES schedule search (A10)": "CMA-ES"}
    offs = {"clock only": (6, 7), "γ = 0": (6, -11), "C3 set enc.": (-58, 10), "A0 one-step": (6, 6),
            "A2C clone, full": (6, -12), "C1 MLP": (-48, 4), "A2C scratch": (6, -4), "C2 GRU": (6, -4),
            "A1 GAE": (6, -4), "A2 PPO": (6, 5), "CMA-ES": (6, -4)}
    greedy = {"clock only", "γ = 0", "C3 set enc."}
    for fam, lab, d, a, prim in pts:
        col = FAM[fam]
        ax.plot(a * 1000, d, "o", color=col, ms=fs * (0.75 if prim else 0.55), mec="white", mew=0.6)
        s = shortlab[lab]
        if s in greedy:
            continue
        ax.annotate(s, (a * 1000, d), xytext=offs.get(s, (6, -4)), textcoords="offset points",
                    fontsize=fs * 0.85, color=col)
    g = [(a * 1000, d) for fam, lab, d, a, prim in pts if shortlab[lab] in greedy]
    gx, gy = sum(x for x, _ in g) / len(g), sum(v for _, v in g) / len(g)
    ax.annotate("clock only, γ = 0 and C3:\nall converge to UCB in every round", (gx, gy), xytext=(gx + 0.8, gy + 0.42),
                fontsize=fs * 0.85, color="#555555", arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6))
    ax.set_xlabel("discovery-curve AUC vs schedule (×10⁻³)")
    ax.set_ylabel("final hits vs schedule")
    ax.set_xlim(-1.5, 11.5)
    ax.set_ylim(-1.35, 0.85)
    ax.text(11.3, 0.8, "earlier and more", ha="right", va="top", fontsize=fs * 0.85, color="#6E6E6E", style="italic")
    ax.text(11.3, -1.3, "earlier, fewer", ha="right", va="bottom", fontsize=fs * 0.85, color="#6E6E6E", style="italic")
    ax.grid(lw=0.3, alpha=0.5)
    ax.tick_params(length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def landscape():
    rows = landscape_rows()
    # report version: two panels, full text width
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.8, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.08)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    draw_forest(a1, rows, 6.5)
    draw_scatter(a2, rows, 6.5)
    a1.set_title("(a) Every variant: final hits against the schedule", fontsize=7, loc="left")
    a2.set_title("(b) Final hits against earlier discovery (500 paired campaigns)", fontsize=7, loc="left")
    fig.savefig(ROOT / "report/figures/fig_method_landscape.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    # deck versions: one panel each, large type, cream background
    cream = "#F0ECE3"
    plt.rcParams.update({"font.size": 17, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 16,
                         "font.family": "DejaVu Sans"})
    for name, fn, size in (("landscape_forest", lambda ax: draw_forest(ax, rows, 17), (16, 9.2)),
                           ("landscape_scatter", lambda ax: draw_scatter(ax, rows, 17), (11.5, 8.6))):
        fig, ax = plt.subplots(figsize=size, facecolor=cream)
        ax.set_facecolor(cream)
        fn(ax)
        fig.savefig(ROOT / f"presentation/assets/{name}.png", dpi=130, bbox_inches="tight", facecolor=cream)
        plt.close(fig)
    for fam, lab, d, lo, hi, a, prim in rows:
        print(f"{fam:32s} {lab:34s} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("" if a is None else f"  dAUC {a:+.4f}"))


# ---------------------------------------------------------------------------------------------------------------
# Learning curves (training campaigns, training genes)
# ---------------------------------------------------------------------------------------------------------------
RES = ROOT / "results"
LW = 1.4    # curve width; the deck render uses thicker lines
H = 150.0   # hits per pool: return (recall of the chosen batches) x 150 = hits per campaign


def _band(ax, dfs, x, y, col, lab, smooth, lw=None, ls="-"):
    lw = LW if lw is None else lw
    xs = dfs[0][x].to_numpy()
    ys = np.vstack([d[y].rolling(smooth, min_periods=max(1, smooth // 2), center=True).mean().to_numpy()[: len(xs)]
                    for d in dfs])
    ax.fill_between(xs, ys.min(0), ys.max(0), color=col, alpha=0.18, lw=0)
    ax.plot(xs, ys.mean(0), color=col, lw=lw, ls=ls, label=lab)


def _logs(pattern):
    fs = sorted(RES.glob(pattern))
    assert fs, pattern
    return [pd.read_csv(f) for f in fs]


def learning_curves_draw(fig, axes, fs):
    a = axes.ravel()
    # (a) DQN
    for k, lab, col in (("dqn_full", "full state", "#0072B2"), ("dqn_myopic", "γ = 0", "#56B4E9"),
                        ("dqn_round", "clock only", "#7F7F7F")):
        ds = _logs(f"tc1_gpu/confirm/{k}/il2/seed*/train_log.csv")
        for d in ds:
            d["hits"] = d["return"] * H
            d["ep"] = d["episode"] + 1
        _band(a[0], ds, "ep", "hits", col, lab, 200)
    a[0].set_title("(a) Double DQN (TC1)")
    a[0].set_xlabel("training episodes (campaigns)")
    a[0].axvline(2000, color="#999999", lw=0.6, ls=":")
    a[0].text(2050, 0.02, "ε reaches 0.05", transform=a[0].get_xaxis_transform(), fontsize=fs * 0.8, color="#777777")
    # (b) TC2 A2C
    for k, lab, col in (("warm_full", "clone start, full (primary)", "#E69F00"), ("scratch_full", "scratch start", "#8C564B"),
                        ("warm_clock", "clone, clock only", "#7F7F7F"), ("warm_myopic", "clone, γ = 0", "#BCBD22")):
        ds = _logs(f"tc2_gpu/main/{k}/il2/seed*/train_log.csv")
        for d in ds:
            d["hits"] = d["return_mean"] * H
        _band(a[1], ds, "episodes", "hits", col, lab, 25)
    a[1].set_title("(b) A2C: start, state and return (TC2)")
    # (c) TC3
    for k, lab, col in (("ff_summary", "C1 summary MLP", "#CC79A7"), ("gru_summary", "C2 GRU history", "#9467BD"),
                        ("gru_rich", "C3 GRU + set encoder", "#7F7F7F")):
        ds = _logs(f"tc3/train/{k}/seed*/train_log.csv")
        for d in ds:
            d["hits"] = d["return_mean"] * H
        _band(a[2], ds, "episodes", "hits", col, lab, 25)
    a[2].set_title("(c) Memory and gene input (TC3)")
    # (d) TC4 learners
    tc4 = (("a2c_onestep", "A0 one-step A2C", "#009E73"), ("a2c_gae", "A1 A2C + GAE(0.8)", "#56B4E9"),
           ("ppo", "A2 PPO (ε = 0.1)", "#D55E00"))
    for k, lab, col in tc4:
        ds = _logs(f"tc4/final/{k}/seed*/train_log.csv")
        for d in ds:
            d["hits"] = d["return_mean"] * H
        _band(a[3], ds, "episodes", "hits", col, lab, 25)
    a[3].set_title("(d) One-step, λ-returns, trust region (TC4)")
    for ax in a[1:4]:
        ax.set_xlabel("training campaigns")
    # (e) CMA-ES
    ds = _logs("tc4/final/cma_schedule/seed*/train_log.csv")
    for d in ds:
        d["cum"] = d["campaigns"].cumsum() / 1000
        d["mean_h"] = d["fitness_mean"] * H
        d["best_h"] = d["fitness_best"] * H
    _band(a[4], ds, "cum", "best_h", "#D55E00", "best candidate", 1)
    _band(a[4], ds, "cum", "mean_h", "#E69F00", "population mean", 1, ls="--")
    a[4].set_title("(e) CMA-ES schedule search (TC4)")
    a[4].set_xlabel("fitness campaigns (thousands)")
    # (f) entropy
    for k, lab, col in tc4:
        ds = _logs(f"tc4/final/{k}/seed*/train_log.csv")
        _band(a[5], ds, "episodes", "entropy", col, lab, 25)
    a[5].set_title("(f) Policy entropy during training (TC4)")
    a[5].set_xlabel("training campaigns")
    a[5].set_ylabel("entropy (nats)")
    for ax in a[:5]:
        ax.set_ylabel("hits per campaign")
    for ax in a[:4]:
        ax.set_ylim(32.5, 38.5)
    for ax in a:
        ax.grid(lw=0.3, alpha=0.5)
        ax.tick_params(length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=fs * 0.78, frameon=False, loc="lower right" if ax is not a[5] else "upper left")


def learning_curves():
    plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.1))
    learning_curves_draw(fig, axes, 6.5)
    fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=1.0)
    fig.savefig(ROOT / "report/figures/fig_learning_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    cream = "#F0ECE3"
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "axes.titlesize": 16, "xtick.labelsize": 13,
                         "ytick.labelsize": 13})
    global LW
    LW = 2.8
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.6), facecolor=cream)
    for ax in axes.ravel():
        ax.set_facecolor(cream)
    learning_curves_draw(fig, axes, 15)
    fig.tight_layout(pad=0.6, w_pad=1.6, h_pad=1.6)
    fig.savefig(ROOT / "presentation/assets/learning_curves.png", dpi=110, facecolor=cream)
    plt.close(fig)
    LW = 1.4
    print("learning curves written")


if __name__ == "__main__":
    main()
    landscape()
    learning_curves()
