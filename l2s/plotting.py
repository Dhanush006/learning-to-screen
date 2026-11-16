"""Figures and CSV tables. Everything is regenerated from results/ alone."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from l2s import aggregate as ag

ACCENT, GREY = "#1f5fbf", "#8a8a8a"
LABELS = {"rule-0": "random", "rule-1": "greedy (β=0)", "rule-2": "UCB β=0.5", "rule-3": "UCB β=1",
          "rule-4": "UCB β=2", "rule-5": "UCB β=4", "most_uncertain": "most uncertain", "kmeans": "k-means diversity",
          "bandit": "Thompson bandit", "tabq": "tabular Q", "sarsa": "SARSA", "tabq-rich": "tabular Q (rich)",
          "dqn": "DQN", "ppo": "PPO", "a2c": "A2C", "sac": "SAC"}
EXPS_DEFAULT = ("core_both",)  # main results: STRING + GenePT features


def _label(v: str) -> str:
    return LABELS.get(v, v)


def _load(results_root, exps):
    df = ag.collect(results_root)
    return df[df.exp.isin(exps)] if len(df) else df


def fig_core_bars(results_root="results", out_dir="report/figures", exps=EXPS_DEFAULT) -> Path:
    df = _load(results_root, exps)
    tab = ag.table_core(df)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tab.assign(label=tab.variant.map(_label)).to_csv(out / "core_table.csv", index=False)
    readouts = sorted(tab.readout.unique())
    fig, axes = plt.subplots(1, len(readouts), figsize=(5.2 * len(readouts), 4.2), sharex=False)
    for ax, r in zip(np.atleast_1d(axes), readouts):
        t = tab[tab.readout == r].sort_values("return")
        colors = [ACCENT if v in ag.LEARNED or v.split("-")[0] in ag.LEARNED else GREY for v in t.variant]
        ax.barh([_label(v) for v in t.variant], t["return"], xerr=t.se, color=colors, capsize=3)
        base = t.loc[t.variant == "rule-0", "return"]
        if len(base):
            ax.axvline(float(base.iloc[0]), color="k", ls=":", lw=1)
        ax.set_title(f"{'IFN-γ' if r == 'ifng' else 'IL-2'} (held-out genes)")
        ax.set_xlabel("fraction of all hits found by the chosen batches")
    fig.text(0.5, -0.02, "blue = learned (mean ± SE over seeds); grey = fixed rule (mean ± SE over 100 test pools); dotted = random",
             ha="center", fontsize=8)
    fig.tight_layout()
    p = out / "fig_core_bars.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _curves(paths) -> np.ndarray:
    """Per-run mean curve over pools, shape (runs, T+1)."""
    cs = []
    for p in paths:
        e = pd.read_csv(Path(p) / "eval_episodes.csv")
        e = e[e.split == "test"]
        col = [c for c in e.columns if c.startswith("cum_found_")][0]
        cs.append(e.groupby("t")[col].mean().values)
    return np.array(cs)


def fig_curves(results_root="results", out_dir="report/figures", exps=EXPS_DEFAULT, variants=None) -> Path:
    df = _load(results_root, exps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    variants = variants or ["rule-0", "rule-1", "rule-4", "kmeans", "bandit", "tabq", "dqn"]
    readouts = sorted(df.readout.unique())
    fig, axes = plt.subplots(1, len(readouts), figsize=(5.2 * len(readouts), 4.0))
    rows = []
    for ax, r in zip(np.atleast_1d(axes), readouts):
        for v in variants:
            g = df[(df.variant == v) & (df.readout == r)]
            if g.empty:
                continue
            C = _curves(g.path)
            m = C.mean(0)
            se = C.std(0, ddof=1) / np.sqrt(len(C)) if len(C) > 1 else np.zeros_like(m)
            x = 32 * (np.arange(len(m)) + 1)
            ax.plot(x, m, label=_label(v), color=ACCENT if v in ag.LEARNED else None, lw=2 if v in ag.LEARNED else 1.2)
            ax.fill_between(x, m - se, m + se, alpha=0.15)
            rows += [{"readout": r, "variant": v, "genes_tested": int(xi), "found": mi, "se": si} for xi, mi, si in zip(x, m, se)]
        ax.set_title("IFN-γ" if r == "ifng" else "IL-2")
        ax.set_xlabel("genes tested")
        ax.set_ylabel("fraction of all hits found")
        ax.legend(fontsize=7)
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)
    p = out / "fig_curves.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_tradeoff(results_root="results", out_dir="report/figures", exps=("core_v2",), variants=None) -> Path:
    """IFN-γ hits found vs IL-2 hits found as the task weight w changes (each point: one w, mean ± SE)."""
    import json

    df = _load(results_root, exps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    rows = []
    for v, g in df.groupby("variant"):
        if variants and v not in variants:
            continue
        tabs = [json.loads((Path(p) / "summary.json").read_text())["tradeoff"] for p in g.path]
        ws = sorted(tabs[0])
        xi = np.array([[t[w]["il2"] for w in ws] for t in tabs])
        yi = np.array([[t[w]["ifng"] for w in ws] for t in tabs])
        if len(tabs) > 1:
            xs, ys = xi.std(0, ddof=1) / np.sqrt(len(tabs)), yi.std(0, ddof=1) / np.sqrt(len(tabs))
        else:
            xs = np.array([tabs[0][w]["il2_se"] for w in ws]); ys = np.array([tabs[0][w]["ifng_se"] for w in ws])
        learned = g.method.iloc[0] in ag.LEARNED
        ax.errorbar(xi.mean(0), yi.mean(0), xerr=xs, yerr=ys, marker="o", ms=4, capsize=2, lw=2 if learned else 1,
                    color=ACCENT if learned else None, label=_label(v))
        rows += [{"variant": v, "w_task": float(w), "il2": a, "ifng": b, "il2_se": c, "ifng_se": d}
                 for w, a, b, c, d in zip(ws, xi.mean(0), yi.mean(0), xs, ys)]
    ax.set_xlabel("IL-2 hits found (fraction)")
    ax.set_ylabel("IFN-γ hits found (fraction)")
    ax.set_title("Two-readout trade-off (w = weight on IFN-γ)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(out / "tradeoff.csv", index=False)
    p = out / "fig_tradeoff.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
