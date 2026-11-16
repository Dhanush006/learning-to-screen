"""Scale-free state features and observation normalisation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from l2s.envs.core import ScreenCore


def _topb(x: np.ndarray, mask: np.ndarray, B: int) -> np.ndarray:
    s = np.where(mask, x, -np.inf)
    return np.argpartition(-s, B - 1)[:B]


def featurize_v1(c: ScreenCore, r: int = 0) -> np.ndarray:
    """12 features for readout column r."""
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
