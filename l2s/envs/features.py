"""Scale-free state features and observation normalisation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from l2s.envs.core import ScreenCore


def _topb(x: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    s = np.where(mask, x, -np.inf)
    return np.argpartition(-s, B - 1)[:B]


def featurize_v1(c: ScreenCore, r: int = 0) -> np.ndarray:
    """SCHEMA 1 (historical, PRIVILEGED): 12 features for readout r. Entries 2-4 use the pool-relative true hits,
    which depend on unmeasured outcomes. Kept only to reproduce earlier results; never used in schema 3."""
    m = c.untested
    mu, sd = np.abs(c.mu[:, r]), c.sigma[:, r]
    ylab = c.Yp[c.lab, r]
    sy, ay = ylab.std() + 1e-9, np.abs(ylab).mean() + 1e-9
    mu_u, sd_u = mu[m], sd[m]
    top_mu, top_sd = _topb(mu, m, c.B), _topb(sd, m, c.B)
    r2 = float(np.clip(c.sur.insample_r2()[r], 0.0, 1.0))
    f = [
        c.t / c.T,
        (c.T - c.t) / c.T,
        min(c.last_hits[r] / 0.25, 1.0),
        min(c.hits[c.lab, r].mean() / 0.25, 1.0),
        c.found[r] / c.n_hits[r],
        mu_u.mean() / ay,
        mu_u.std() / sy,
        sd_u.mean() / sy,
        mu[top_mu].mean() / (mu_u.mean() + 1e-9),
        sd[top_sd].mean() / (sd_u.mean() + 1e-9),
        len(np.intersect1d(top_mu, top_sd)) / c.B,
        r2,
    ]
    return np.array(f, dtype=np.float32)


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return 0.0
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def featurize_v3(c: ScreenCore, r: int = 0, proposals=None) -> np.ndarray:
    """SCHEMA 3 (legal) features for readout r. Uses only measured outcomes, predictions from the measured set, the
    training-fixed threshold tau, and the batch proposals. Layout:
      0 t/T, 1 budget left, 2 last-batch proxy-hit rate/0.25, 3 measured proxy-hit rate/0.25,
      4 proxy hits / (hit_frac * pool), 5-11 model statistics (as schema 1 entries 5-11),
      12 premeasurement mean |y - mu_pre| / sd(y_lab) for the last batch (0 before any model),
      13 premeasurement rank correlation of |mu_pre| and |y| for the last batch,
      14 neighbour support: mean over the top-B candidates of their max cosine to a measured gene,
      [15 hybrid predictor only: mean |local correction| over the top-B candidates / sd(y_lab)],
      then for each proposal: mean |mu| of its batch / mean |mu| of untested genes, and its mean pairwise cosine."""
    m = c.untested
    mu, sd = np.abs(c.mu[:, r]), c.sigma[:, r]
    ylab = c.Yp[c.lab, r]
    sy, ay = ylab.std() + 1e-9, np.abs(ylab).mean() + 1e-9
    mu_u, sd_u = mu[m], sd[m]
    top_mu, top_sd = _topb(mu, m, c.B), _topb(sd, m, c.B)
    r2 = float(np.clip(c.sur.insample_r2()[r], 0.0, 1.0))
    tau = c.tau[r]
    last_y = c.Yp[c.last_pick, r]
    if c.pre_mu is None:
        mae, rc = 0.0, 0.0
    else:
        mae = float(np.abs(last_y - c.pre_mu[:, r]).mean() / sy)
        rc = _rank_corr(np.abs(c.pre_mu[:, r]), np.abs(last_y))
    support = float(c.sur.cosine()[top_mu].max(axis=1).mean())
    f = [
        c.t / c.T,
        (c.T - c.t) / c.T,
        min(float((np.abs(last_y) >= tau).mean()) / 0.25, 1.0),
        min(float((np.abs(ylab) >= tau).mean()) / 0.25, 1.0),
        float((np.abs(ylab) >= tau).sum()) / (c.hit_frac * c.pool),
        mu_u.mean() / ay,
        mu_u.std() / sy,
        sd_u.mean() / sy,
        mu[top_mu].mean() / (mu_u.mean() + 1e-9),
        sd[top_sd].mean() / (sd_u.mean() + 1e-9),
        len(np.intersect1d(top_mu, top_sd)) / c.B,
        r2,
        mae,
        rc,
        support,
    ]
    if c.sur.predictor == "hybrid":
        f.append(float(np.abs(c.sur.last_correction[top_mu, r]).mean() / sy))
    for b in proposals or []:
        Z = c.Xn[b]
        G = Z @ Z.T
        f.append(float(mu[b].mean() / (mu_u.mean() + 1e-9)))
        f.append(float((G.sum() - np.trace(G)) / (len(b) * (len(b) - 1))))
    return np.array(f, dtype=np.float32)


def featurize_round(c: ScreenCore) -> np.ndarray:
    """Round-only control: the controller sees the clock and the budget, nothing about the campaign."""
    return np.array([c.t / c.T, (c.T - c.t) / c.T], dtype=np.float32)


def featurize_v2_legal(c: ScreenCore, w_task: float) -> np.ndarray:
    """Schema-3 two-readout features: legal base features for both readouts (symmetric subset), w_task, and the
    correlation of the two readouts' predictions on untested genes."""
    a = featurize_v3(c, 0)
    b = featurize_v3(c, 1)
    keep = [2, 3, 4, 5, 6, 7, 11, 12, 13]
    m = c.untested
    x, y = c.mu[m, 0], c.mu[m, 1]
    corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
    return np.concatenate([a[:15], b[keep], np.array([w_task, corr], np.float32)]).astype(np.float32)


class ObsStats:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / (self.std + 1e-6)).astype(np.float32)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std)

    @staticmethod
    def load(path: Path) -> "ObsStats":
        z = np.load(path)
        return ObsStats(z["mean"], z["std"])


def calibrate_obs(env_factory, n_episodes: int = 50, seed: int = 777, path: Path | None = None) -> ObsStats:
    """Mean/std of raw observations under a uniformly random policy. env_factory() must build an env WITHOUT stats."""
    env = env_factory()
    rng = np.random.default_rng(seed)
    obs = []
    for i in range(n_episodes):
        env.reset(seed=seed + i)
        obs.append(env.raw_obs)
        done = False
        while not done:
            _, _, done, _, info = env.step(env.action_space.sample() if False else _sample(env, rng))
            obs.append(info["raw_obs"])
    O = np.stack(obs)
    stats = ObsStats(O.mean(0), O.std(0))
    if path is not None:
        stats.save(path)
    return stats


def _sample(env, rng):
    sp = env.action_space
    if hasattr(sp, "n"):
        return int(rng.integers(sp.n))
    return rng.uniform(sp.low, sp.high).astype(np.float32)


def featurize_v2(c: ScreenCore, w_task: float) -> np.ndarray:
    """17 features: the 12 v1 features of readout 0 (IFN-γ), then w_task, corr(μ_ifng, μ_il2) on untested genes,
    found fraction per readout, and the last-batch hit rate of readout 1 (IL-2)."""
    base = featurize_v1(c, 0)
    m = c.untested
    a, b = c.mu[m, 0], c.mu[m, 1]
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    extra = [w_task, corr, c.found[0] / c.n_hits[0], c.found[1] / c.n_hits[1], min(c.last_hits[1] / 0.25, 1.0)]
    return np.concatenate([base, np.array(extra, dtype=np.float32)]).astype(np.float32)
