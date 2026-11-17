"""Pure, vectorised batch-selection functions. `mask` is True for UNTESTED genes."""
from __future__ import annotations

import numpy as np

# Discrete action set of environment v1: ("random", None) or ("ucb", beta).
RULES_V1 = [("random", None), ("ucb", 0.0), ("ucb", 0.5), ("ucb", 1.0), ("ucb", 2.0), ("ucb", 4.0)]
RULE_NAMES = ["random", "greedy b=0", "ucb b=0.5", "ucb b=1", "ucb b=2", "ucb b=4"]
# v1k adds k-means diversity (UCB beta=1 score, k-means over the top 10*B genes) as a 7th action.
RULES_V1K = RULES_V1 + [("kmeans", 1.0)]
RULE_NAMES_V1K = RULE_NAMES + ["kmeans b=1"]
# v3 (schema-3 cycle) adds two proposals: the ensemble hit-ranking estimate and local-neighbourhood expansion
# (top-B by a k=16 similarity-weighted neighbour mean of measured |y|). Action identities are fixed; duplicate
# proposals are kept rather than renumbered.
RULES_V3 = RULES_V1K + [("hitrank", None), ("local", 16)]
RULE_NAMES_V3 = RULE_NAMES_V1K + ["hit-rank", "local k=16"]
RULE_SETS = {"v1": (RULES_V1, RULE_NAMES), "v1k": (RULES_V1K, RULE_NAMES_V1K), "v3": (RULES_V3, RULE_NAMES_V3)}


def _topk(score: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    s = np.where(mask, score, -np.inf)
    top = np.argpartition(-s, B - 1)[:B]
    return top[np.argsort(-s[top], kind="stable")]


def select_top(score: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    """Generic: the B untested genes with the largest score, in descending order. No absolute value is applied.
    Exact ties are broken by the lower gene index (deterministic)."""
    s = np.where(mask, score, -np.inf)
    order = np.lexsort((np.arange(len(s)), -s))
    return order[:B]


def hitrank_scores(members: np.ndarray, lab: np.ndarray, y_lab_abs: np.ndarray, hit_frac: float) -> np.ndarray:
    """Ensemble hit-ranking estimate for one readout.

    members: (M, P) member predictions of the signed effect. For each member, measured genes take their measured
    |y|, untested genes their predicted |effect|; a gene 'is a hit in that draw' if it is in the top hit_frac of the
    pool by |effect|. Returns the fraction of members in which each gene is a hit. With few bootstrap members this is
    a coarse ranking estimate, not a calibrated probability."""
    M, P = members.shape
    k = int(np.ceil(hit_frac * P))
    out = np.zeros(P)
    for m in range(M):
        v = np.abs(members[m]).copy()
        v[lab] = y_lab_abs
        thr = np.partition(v, P - k)[P - k]
        out += v >= thr
    return out / M


def select_hitrank(members: np.ndarray, mu: np.ndarray, lab: np.ndarray, y_lab_abs: np.ndarray, mask: np.ndarray,
                   B: int, hit_frac: float) -> np.ndarray:
    """Top-B by ensemble hit-ranking estimate; ties broken by |mean prediction| (then gene index)."""
    h = hitrank_scores(members, lab, y_lab_abs, hit_frac)
    s1 = np.where(mask, h, -np.inf)
    order = np.lexsort((np.arange(len(h)), -np.abs(mu), -s1))
    return order[:B]


def select_random(mask: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.flatnonzero(mask), B, replace=False)


def select_ucb(mu: np.ndarray, sigma: np.ndarray, mask: np.ndarray, B: int, beta: float) -> np.ndarray:
    return _topk(np.abs(mu) + beta * sigma, mask, B)


def select_most_uncertain(sigma: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    return _topk(sigma, mask, B)


def select_diverse_penalty(score: np.ndarray, Xn: np.ndarray, mask: np.ndarray, B: int, div: float) -> np.ndarray:
    """Greedy: repeatedly take argmax of score - div * (max cosine similarity to genes already in this batch)."""
    avail = mask.copy()
    maxsim = np.zeros(len(score))
    picks = []
    for _ in range(B):
        s = np.where(avail, score - div * maxsim, -np.inf)
        j = int(np.argmax(s))
        picks.append(j)
        avail[j] = False
        maxsim = np.maximum(maxsim, Xn @ Xn[j])
    return np.array(picks)


def select_kmeans(score: np.ndarray, X: np.ndarray, mask: np.ndarray, B: int, rng: np.random.Generator,
                  top_k: int | None = None) -> np.ndarray:
    """GeneDisco-style diversity: cluster the top_k scored genes into B clusters, take each cluster's best."""
    from sklearn.cluster import KMeans

    top_k = top_k or 10 * B
    cand = _topk(score, mask, min(top_k, int(mask.sum())))
    km = KMeans(n_clusters=B, n_init=1, random_state=int(rng.integers(2**31))).fit(X[cand])
    picks = []
    for c in range(B):
        members = cand[km.labels_ == c]
        if len(members):
            picks.append(members[np.argmax(score[members])])
    picks = list(dict.fromkeys(picks))
    for j in cand:  # top up if a cluster was empty
        if len(picks) >= B:
            break
        if j not in picks:
            picks.append(j)
    return np.array(picks[:B])


def combine_readouts(mu: np.ndarray, sigma: np.ndarray, w: float, scale: np.ndarray):
    """Merge two readouts into one non-negative effect score and one uncertainty, on a common scale."""
    mu_c = w * np.abs(mu[:, 0]) / scale[0] + (1 - w) * np.abs(mu[:, 1]) / scale[1]
    sd_c = w * sigma[:, 0] / scale[0] + (1 - w) * sigma[:, 1] / scale[1]
    return mu_c, sd_c
