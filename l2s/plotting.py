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
          "dqn": "DQN", "ppo": "PPO", "a2c": "A2C", "sac": "SAC",
          "ppo_v2": "PPO", "sac_v2": "SAC", "a2c_v2": "A2C", "random_v2": "random",
          "rule_v2-b2-d1-w0.5": "fixed: β=2, div=1, 50/50 mix (val-chosen)",
          "rule_v2-b1-d0-wtask": "fixed: β=1, mix = task weight",
          "dqn+km": "DQN (+k-means action)", "tabq+km": "tabular Q (+k-means)", "bandit+km": "bandit (+k-means)"}
EXPS_DEFAULT = ("core_both", "core_k")  # main results: STRING + GenePT features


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
        colors = [ACCENT if v.split("+")[0].split("-")[0] in ag.LEARNED else GREY for v in t.variant]
        ax.barh([_label(v) for v in t.variant], t["return"], xerr=t.se, color=colors, capsize=3)
        base = t.loc[t.variant == "rule-0", "return"]
        if len(base):
            ax.axvline(float(base.iloc[0]), color="k", ls=":", lw=1)
        ax.set_title(f"{'IFN-γ' if r == 'ifng' else 'IL-2'} (held-out genes)")
        ax.set_xlabel("fraction of all hits found by the chosen batches")
    fig.text(0.5, -0.02, "blue = learned (mean ± SE over seeds); grey = fixed rule (mean ± SE over the test pools); dotted = random",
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
    variants = variants or ["rule-0", "rule-1", "kmeans", "bandit+km", "dqn", "dqn+km"]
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
            lrn = v.split("+")[0] in ag.LEARNED
            ax.plot(x, m, label=_label(v), color=(ACCENT if v == "dqn+km" else "#7aa6e0") if lrn else None,
                    lw=2.2 if lrn else 1.2, ls="-" if lrn else "--")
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
    """IFN-γ hits vs IL-2 hits found as the task weight w changes (each point: one w; mean ± SE).

    Learned methods: SE over 10 seeds. Fixed rules: SE over test pools. Random is far off-scale and is reported in the
    caption instead of plotted."""
    import json

    palette = {"ppo_v2": "#1f5fbf", "sac_v2": "#d9822b", "a2c_v2": "#7a4fbf",
               "rule_v2-b2-d1-w0.5": "#2e8b57", "rule_v2-b1-d0-wtask": "#8a8a8a"}
    df = _load(results_root, exps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    rows = []
    for v in variants or sorted(df.variant.unique()):
        g = df[df.variant == v]
        if g.empty:
            continue
        tabs = [json.loads((Path(p) / "summary.json").read_text())["tradeoff"] for p in g.path]
        ws = sorted(tabs[0])
        xi = np.array([[t[w]["il2"] for w in ws] for t in tabs])
        yi = np.array([[t[w]["ifng"] for w in ws] for t in tabs])
        if len(tabs) > 1:
            xs, ys = xi.std(0, ddof=1) / np.sqrt(len(tabs)), yi.std(0, ddof=1) / np.sqrt(len(tabs))
        else:
            xs = np.array([tabs[0][w]["il2_se"] for w in ws]); ys = np.array([tabs[0][w]["ifng_se"] for w in ws])
        rows += [{"variant": v, "w_task": float(w), "il2": a, "ifng": b, "il2_se": c, "ifng_se": d}
                 for w, a, b, c, d in zip(ws, xi.mean(0), yi.mean(0), xs, ys)]
        if v == "random_v2":
            continue
        learned = g.method.iloc[0] in ag.LEARNED
        ax.errorbar(xi.mean(0), yi.mean(0), xerr=xs, yerr=ys, marker="o", ms=4, capsize=2,
                    lw=2 if learned else 1.2, ls="-" if learned else "--", color=palette.get(v), label=_label(v))
        if v == "rule_v2-b1-d0-wtask":
            for w, a, b in zip(ws, xi.mean(0), yi.mean(0)):
                if w in ("0.00", "1.00"):
                    ax.annotate(f"w={float(w):g}", (a, b), textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax.set_xlabel("IL-2 hits found (fraction)")
    ax.set_ylabel("IFN-γ hits found (fraction)")
    ax.set_title("Two-readout task: one point per task weight w")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(out / "tradeoff.csv", index=False)
    p = out / "fig_tradeoff.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p

def fig_transfer(results_root="results", out_dir="report/figures", src_exp="core_both", methods=("dqn", "tabq")) -> Path:
    """Grouped bars: policy trained on the same readout vs. transferred from the other readout (mean ± SE, 10 seeds)."""
    import json

    root = Path(results_root)
    rows = []
    for m in methods:
        for dst, src in (("ifng", "il2"), ("il2", "ifng")):
            for kind, pattern in (("trained on same readout", f"{src_exp}/{m}/{dst}/seed*"),
                                  ("transferred", f"transfer/{m}/{src}_to_{dst}/seed*")):
                v = [json.loads((p / "summary.json").read_text())["return_mean"] for p in root.glob(pattern)]
                if v:
                    rows.append({"method": m, "readout": dst, "kind": kind, "mean": np.mean(v),
                                 "se": np.std(v, ddof=1) / np.sqrt(len(v)), "n": len(v)})
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "transfer.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, r in zip(axes, ("ifng", "il2")):
        d = df[df.readout == r]
        x = np.arange(len(methods))
        for k, (kind, col) in enumerate((("trained on same readout", ACCENT), ("transferred", GREY))):
            dk = d[d.kind == kind].set_index("method").reindex(list(methods))
            ax.bar(x + (k - 0.5) * 0.38, dk["mean"], 0.38, yerr=dk["se"], color=col, capsize=3, label=kind)
        ax.set_xticks(x, [_label(m) for m in methods])
        ax.set_title(f"tested on {'IFN-γ' if r == 'ifng' else 'IL-2'}")
        ax.set_ylabel("fraction of hits found")
        lo = d["mean"].min()
        ax.set_ylim(lo - 0.02, d["mean"].max() + 0.01)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    p = out / "fig_transfer.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_imitation(results_root="results", out_dir="report/figures", baselines="configs/baselines.json") -> Path:
    import json

    base = json.loads(Path(baselines).read_text())
    df = ag.collect(results_root)
    rows = []
    order = ["oracle", "oracle_norand", "bc_ppo", "ppo", "dqn", "bc", "best rule (val)", "random"]
    for r in ("ifng", "il2"):
        for v in order:
            if v == "best rule (val)":
                g = df[(df.exp == "core_both") & (df.variant == base["best_rule"][r]) & (df.readout == r)]
            elif v == "random":
                g = df[(df.exp == "core_both") & (df.variant == "rule-0") & (df.readout == r)]
            elif v == "dqn":
                g = df[(df.exp == "core_both") & (df.variant == "dqn") & (df.readout == r)]
            else:
                g = df[(df.exp == "imitation") & (df.variant == v) & (df.readout == r)]
            if g.empty:
                continue
            se = g.return_mean.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else g.return_se_pools.iloc[0]
            rows.append({"readout": r, "variant": v, "mean": g.return_mean.mean(), "se": se, "n": len(g)})
    d = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "imitation.csv", index=False)
    names = {"oracle": "hindsight oracle (ceiling)", "oracle_norand": "oracle, no random rule", "bc_ppo": "BC + PPO",
             "ppo": "PPO (scratch)", "dqn": "DQN", "bc": "behaviour cloning"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, r in zip(axes, ("ifng", "il2")):
        t = d[d.readout == r].iloc[::-1]
        cols = ["#bbbbbb" if v.startswith("oracle") else ACCENT if v in ag.LEARNED else GREY for v in t.variant]
        ax.barh([names.get(v, v) for v in t.variant], t["mean"], xerr=t.se, color=cols, capsize=3)
        ax.set_title("IFN-γ" if r == "ifng" else "IL-2")
        ax.set_xlabel("fraction of hits found")
    fig.tight_layout()
    p = out / "fig_imitation.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
