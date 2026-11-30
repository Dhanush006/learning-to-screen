"""TC4 learners on the batched simulator: A2C with GAE(lambda) advantages, and PPO with a clipped surrogate.

Written for this project. Both extend the TC2 PGAgent (l2s/torchsim/pg.py) without changing it: same separate actor
and critic (2 x 64), observation mask, entropy bonus, gradient-norm clip, reward scale, rollout of n_envs complete
campaigns per update, and the same checkpoint format plus the TC4 hyperparameters.

GAE(lambda) on complete campaigns (Schulman et al. 2016; the forward view of TD(lambda), Sutton & Barto ch. 12):
    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
    target  = A_t + V(s_t)            (the lambda-return; the critic regresses on it)
lambda = 0 gives the TC2 one-step A2C target exactly; lambda = 1 gives the Monte Carlo return (REINFORCE target).

PPO (Schulman et al. 2017): the rollout's log-probabilities are frozen as pi_old; then `epochs` full-batch passes of
    L = -mean(min(rho * A, clip(rho, 1 - eps, 1 + eps) * A)) - ent_coef * H,   rho = pi(a|s) / pi_old(a|s)
with GAE advantages computed once per rollout, and the critic regressed on the lambda-return in each pass.

Information boundary: unchanged from TC2. Actor and critic read only the legal observation; evaluator rewards are
training signals on TRAINING genes only; evaluation uses frozen greedy actions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from l2s.torchsim.pg import PGAgent, standardise


def gae(Rs: torch.Tensor, V: torch.Tensor, V2: torch.Tensor, D: torch.Tensor, gamma: float, lam: float):
    """Rs, V, V2, D: (T, n). Returns (advantages, lambda-return targets), both detached."""
    Rs, V, V2, D = Rs.detach(), V.detach(), V2.detach(), D.detach()
    delta = Rs + gamma * V2 * (1.0 - D) - V
    adv = torch.zeros_like(delta)
    run = torch.zeros_like(delta[0])
    for t in range(delta.shape[0] - 1, -1, -1):
        run = delta[t] + gamma * lam * (1.0 - D[t]) * run
        adv[t] = run
    return adv, adv + V


class ExtAgent(PGAgent):
    """algo 'a2c_gae' (one actor step per rollout) or 'ppo' (`epochs` clipped-surrogate passes per rollout)."""

    def __init__(self, obs_dim, n_actions, algo, lr, gamma, mask="full", ent_coef=0.01, clip=1.0,
                 reward_scale=100.0, n_envs=16, seed=0, device="cpu", lam=0.0, clip_eps=0.2, epochs=4):
        if algo not in ("a2c_gae", "ppo"):
            raise ValueError("algo must be 'a2c_gae' or 'ppo'")
        super().__init__(obs_dim, n_actions, "a2c", lr, gamma, mask, ent_coef, clip, reward_scale, n_envs, seed,
                         device)
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lam must be in [0, 1]")
        self.algo, self.lam, self.clip_eps, self.epochs = algo, float(lam), float(clip_eps), int(epochs)

    def _advantages(self, O, R, O2, D):
        T, n = R.shape
        with torch.no_grad():
            V = self.value(O.reshape(T * n, -1)).reshape(T, n)
            V2 = self.value(O2.reshape(T * n, -1)).reshape(T, n)
        return gae(R * self.reward_scale, V, V2, D, self.gamma, self.lam)

    def _step(self, opt, params, loss):
        opt.zero_grad()
        loss.backward()
        gn = float(nn.utils.clip_grad_norm_(params, self.clip))
        opt.step()
        return gn

    def update(self, O, A, R, O2, D) -> dict:
        T, n = A.shape
        flatO, flatA = O.reshape(T * n, -1), A.reshape(-1)
        adv_raw, target = self._advantages(O, R, O2, D)
        adv = standardise(adv_raw).reshape(-1)
        self.last_adv_requires_grad = adv.requires_grad
        with torch.no_grad():
            logp_old = F.log_softmax(self.logits(flatO), -1).gather(1, flatA[:, None]).squeeze(1)
        passes = self.epochs if self.algo == "ppo" else 1
        kl = clipfrac = 0.0
        for _ in range(passes):
            logp_all = F.log_softmax(self.logits(flatO), -1)
            logp = logp_all.gather(1, flatA[:, None]).squeeze(1)
            entropy = -(logp_all.exp() * logp_all).sum(-1)
            if self.algo == "ppo":
                ratio = torch.exp(logp - logp_old)
                surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv)
                loss_a = -surr.mean() - self.ent_coef * entropy.mean()
                with torch.no_grad():
                    kl = float((logp_old - logp).mean())                    # approx. KL(pi_old || pi), sampled
                    clipfrac = float(((ratio - 1).abs() > self.clip_eps).float().mean())
            else:
                loss_a = -(logp * adv).mean() - self.ent_coef * entropy.mean()
            gn_a = self._step(self.opt_a, self.actor.parameters(), loss_a)
            V = self.value(flatO).reshape(T, n)
            loss_c = F.mse_loss(V, target)
            gn_c = self._step(self.opt_c, self.critic.parameters(), loss_c)
        if self.algo == "ppo":
            with torch.no_grad():
                logp_new = F.log_softmax(self.logits(flatO), -1).gather(1, flatA[:, None]).squeeze(1)
                kl = float((logp_old - logp_new).mean())
        self.updates += 1
        freq = [np.bincount(A[t].cpu().numpy(), minlength=self.A) / n for t in range(T)]
        return {"loss_actor": float(loss_a), "loss_critic": float(loss_c), "entropy": float(entropy.mean()),
                "grad_norm_actor": gn_a, "grad_norm_critic": gn_c, "approx_kl": kl, "clip_frac": clipfrac,
                "action_freq": np.array(freq)}

    def state(self) -> dict:
        d = super().state()
        d["config"].update(algo=self.algo, lam=self.lam, clip_eps=self.clip_eps, epochs=self.epochs)
        return d
