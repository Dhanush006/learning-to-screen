"""Pure, vectorised batch-selection functions. `mask` is True for UNTESTED genes."""
from __future__ import annotations

import numpy as np

# Discrete action set of environment v1: ("random", None) or ("ucb", beta).
RULES_V1 = [("random", None), ("ucb", 0.0), ("ucb", 0.5), ("ucb", 1.0), ("ucb", 2.0), ("ucb", 4.0)]
RULE_NAMES = ["random", "greedy b=0", "ucb b=0.5", "ucb b=1", "ucb b=2", "ucb b=4"]
# v1k adds k-means diversity (UCB beta=1 score, k-means over the top 10*B genes) as a 7th action.
RULES_V1K = RULES_V1 + [("kmeans", 1.0)]
RULE_NAMES_V1K = RULE_NAMES + ["kmeans b=1"]
RULE_SETS = {"v1": (RULES_V1, RULE_NAMES), "v1k": (RULES_V1K, RULE_NAMES_V1K)}


def _topk(score: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    s = np.where(mask, score, -np.inf)
    top = np.argpartition(-s, B - 1)[:B]
    return top[np.argsort(-s[top], kind="stable")]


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
