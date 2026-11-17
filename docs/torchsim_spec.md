# torchsim: batched PyTorch simulator (spec)

Goal: run N screening campaigns in lockstep as batched tensors on a GPU (or CPU), with the SAME semantics as the
NumPy reference (`l2s/envs/core.py`, `l2s/surrogate.py`, `l2s/envs/selection.py`, `l2s/envs/features.py`,
`l2s/envs/screen_env.py`), schema 3 (legal observations), env v1 (one readout), rule set "v3" (9 actions).
Keep the code short and plain. No new features. All code device-agnostic (`device` argument, default "cpu").

Package: `l2s/torchsim/` with `__init__.py`, `core.py`, `select.py`, `features.py`, `vec.py`; runner `l2s/run_torch.py`.

## Notation and shapes

- `Ng` genes in the dataset, `d` feature dims, `N` campaigns in the batch, `P` = pool size (3000), `B` = 32,
  `T` = 10, `M` = members (5), `n` = number of measured genes (= B*(t+1), identical for all campaigns at a given t),
  `A` = number of actions (9).
- Pool positions are integers in [0, P). Global gene ids are integers in [0, Ng).
- All campaigns advance in lockstep: one scalar `t` for the whole batch.
- float32 everywhere except the ridge linear solves, which use float64 (cast, solve, cast back).

## Shared data (built once, on device)

```
Xg    : (Ng, d)  float32  standardized features (data.standardized_dataset(ds, train_idx).X)
G     : (Ng, Ng) float32  Gram matrix Xg @ Xg.T  (compute in row chunks of 2048 to bound memory)
gnorm : (Ng,)    float32  sqrt(diag(G)) + 1e-12
y     : (Ng,)    float32  one readout (ds.y[readout])
```

## core.py — `class BatchCore`

```python
BatchCore(Xg, G, gnorm, y, tau: float, pool=3000, T=10, B=32, members=5, lam=3000.0, hit_frac=0.05,
          predictor="hybrid", k=16, shrink=2.0, n_folds=5, device="cpu")
```
Attributes after `reset` (all tensors on device unless noted):
```
N, P, B, T, M, t (python int), pool_seeds (python list of int)
idx      (N,P)   long   global gene id of each pool position
Yp       (N,P)   float  y[idx]
hits     (N,P)   bool   EVALUATOR ONLY: |Yp| >= per-campaign quantile(|Yp|, 1-hit_frac) (torch.quantile, linear)
n_hits   (N,)    float  hits.sum(1)
found    (N,)    float  EVALUATOR ONLY: hits among measured genes
lab      (N,P)   bool   measured mask
order    (N,B*(T+1)) long  pool positions in measurement order; first n columns valid
n        python int
mu, sigma (N,P)  float  member mean / std (std with unbiased=False)
members  (N,M,P) float
pre_mu   (N,B) float or None   mu at the picked positions just BEFORE they were measured (None after reset)
last_pick (N,B) long
corr     (N,P) float or None   hybrid local correction from the last refit
S        (N,P,n) float  cosine similarity pool gene x measured gene (from the last refit)
```
Methods:
- `reset(pool_seeds: list[int], gene_idx: np.ndarray)`: for campaign i with seed s:
  `idx_i = np.random.default_rng([s,0,0]).choice(gene_idx, P, replace=False)`;
  first batch `np.random.default_rng([s,0,2]).choice(P, B, replace=False)`. Compute evaluator truth, label the
  first batch, `found` = hits in it, `last_pick` = it, `pre_mu = None`, `t = 0`, then `refit()`.
- `refit()`: n measured genes, `L = order[:, :n]` (N,n), `gl = idx.gather(1, L)` (N,n) global ids.
  - `Kpl = G[idx[:, :, None], gl[:, None, :]]` (N,P,n); `Kll = Kpl.gather(1, L[:, :, None].expand(-1,-1,n))` (N,n,n);
    `Ylab = Yp.gather(1, L)` (N,n).
  - `S = Kpl / (gnorm[idx][:, :, None] * gnorm[gl][:, None, :])`.
  - Bootstrap indices from NumPy so pairing matches the reference: for campaign i,
    `rng = np.random.default_rng([pool_seeds[i], t, 1])`, then `M` calls `rng.integers(0, n, n)` -> boot (N,M,n).
  - ridge member m (i = boot[:, m]): `Ki = Kll` rows/cols i (N,n,n); `Yi = Ylab` at i; `ybar = Yi.mean(1)`;
    `alpha = solve(Ki + lam*I, Yi - ybar)` (float64); `pred = Kpl[:, :, i] @ alpha + ybar` (N,P).
  - knn member: `Si = S[:, :, i]` (N,P,n); top-k (k = min(k, n)) along the last dim; `w = clamp(values, min=0)`;
    `pred = sum(w * Yi[nb]) / sum(w)`; where `sum(w) <= 1e-12` use `Yi.mean`.
  - hybrid: honest residuals by cross-fitting: `fold = arange(n) % n_folds`; for each fold f, ridge-fit on columns
    with fold != f and predict the measured genes with fold == f (batched solve); residual r = Ylab - prediction
    (N,n). Then over ALL measured genes: top-k of S (N,P,k), `w = clamp(values, min=0)`,
    `corr = sum(w * r[nb]) / (sum(w) + shrink)` (N,P). Member prediction = ridge member + corr.
  - Store `members`, `mu = members.mean(1)`, `sigma = members.std(1, unbiased=False)`, `corr` (or None).
- `apply_batch(pick: LongTensor (N,B)) -> new (N,)`: `pre_mu = mu.gather(1, pick)`; `new = hits.gather(1, pick).sum(1)`;
  mark measured, append to `order`; `found += new`; `last_pick = pick`; `t += 1`; `refit()`; return new (float).
- `proxy_hits(pick) -> (N,)`: `(|Yp.gather(1,pick)| >= tau).sum(1)` (observable).
- `untested() -> (N,P) bool` = ~lab.
- `select_rng(i) -> np.random.Generator` = `np.random.default_rng([pool_seeds[i], t + 1, 2])`.
- `insample_r2() -> (N,)`: ridge on all measured genes (no bootstrap): predictions at the measured genes vs Ylab,
  `1 - SSres/SStot` (SStot + 1e-12).
- `done` property: `t >= T`.

## select.py — batched proposals, each `f(c) -> LongTensor (N,B)` of pool positions

- `ucb(c, beta)`: score `|mu| + beta*sigma`, measured positions set to -inf, `topk(B)`.
- `random(c)`: per campaign `c.select_rng(i).choice(np.flatnonzero(untested_i), B, replace=False)` (exact reference).
- `most_uncertain(c)`: top-B sigma among untested.
- `kmeans(c, beta=1.0)`: score `|mu| + beta*sigma`; candidates = top `10*B` untested by score (N,10B);
  features `Xg[c.idx.gather(1, cand)]` (N,10B,d). Batched Lloyd k-means, B clusters, 10 iterations,
  initial centroids = B distinct candidates drawn with `c.select_rng(i).choice(10*B, B, replace=False)`;
  squared distances via `|x|^2 - 2 x.c + |c|^2`; empty cluster keeps its centroid. For each cluster take its
  highest-score member; drop duplicates; fill missing slots with the highest-score unused candidates.
  (Not identical to sklearn KMeans; same intent.)
- `hitrank(c)`: `v = |members|` (N,M,P); at measured positions use `|Yp|`; `kk = ceil(hit_frac*P)`;
  per (campaign, member) threshold = kk-th largest of v; `h = (v >= thr).float().mean(1)` (N,P);
  composite = `h + 0.1 * |mu| / (max|mu| per campaign + 1e-12)`; measured -> -inf; topk B.
- `local(c, k=16)`: neighbour mean over ALL measured genes (no bootstrap) using `c.S`, same weighting as knn;
  top-B of |prediction| among untested.
- `proposals(c) -> LongTensor (N,A,B)` in this exact action order:
  `[random, ucb 0, ucb 0.5, ucb 1, ucb 2, ucb 4, kmeans(1.0), hitrank, local(16)]`.

## features.py — batched schema-3 observations

`featurize_v3(c, props) -> (N, 15 + (predictor=="hybrid") + 2*A)` float32, the same 15 entries, order and formulas
as `l2s/envs/features.py: featurize_v3` for readout 0 (std with unbiased=False; `_rank_corr` = Pearson of ranks,
0 when fewer than 3 values or zero variance; `support` = mean over the top-B |mu| candidates of the max of `c.S`
over measured genes; `sd(y_lab)` and `mean|y_lab|` over measured genes; tau = `c.tau`). Entry 15 (hybrid only) =
mean over top-B |mu| candidates of |corr| / sd(y_lab). Then for each action a: mean |mu| of its batch / mean |mu| of
untested, and mean pairwise cosine within the batch using `G` and `gnorm` (exclude the diagonal).
`featurize_round(c) -> (N,2)`: `[t/T, (T-t)/T]`.

## vec.py — environment, policies, evaluation, DQN

- `BatchScreenEnv(core, obs_mode="full", obs_mean=None, obs_std=None)`: `reset(pool_seeds, gene_idx) -> obs (N,D)`;
  `step(actions LongTensor (N,)) -> (obs, reward (N,), done: bool, info)`; picks = `props[arange(N), actions]`;
  reward = `new / n_hits`; info = {"observed": {"proxy_hits": core.proxy_hits(picks)}, "eval": {"new_hits": new}}.
  Proposals and raw features are recomputed after every reset/step; normalisation `(raw - mean) / (std + 1e-6)`.
- `evaluate(policy, env, pool_seeds, gene_idx, split, readout, batch=64) -> pandas.DataFrame` with the same columns as
  `l2s/evaluation.evaluate`: split, pool_seed, w_task (nan), n_hits_<readout>, t (0..T), action (-1 at t=0), reward,
  batch_hr (hit fraction of the last batch, evaluator), time_s, cum_found_<readout> (found / n_hits). Process the
  seeds in chunks of `batch`. `policy(obs, env) -> LongTensor (N,)`; if the policy has `observe(actions, info)`,
  call it after each step.
- Fixed policies: `rule(a)`, `schedule(early, switch, late)`, `ThompsonBandit(A, seed, proxy feedback)` (Beta(1,1)
  per campaign and action, update alpha += proxy_hits, beta += B - proxy_hits; sampling with a NumPy generator).
- `calibrate(env, gene_idx, n=50, seed=777) -> (mean, std)`: uniformly random actions, raw observations of
  every step of n campaigns (pool seeds seed..seed+n-1), on TRAINING genes.
- `VecDQN`: same algorithm and hyperparameters as `l2s/agents/dqn.py` (QNet 64-64 ReLU, Double DQN, Huber loss,
  AdamW, grad-norm clip 10, reward scale 100, replay 50k, batch 64, learning_starts 500 transitions, target update
  every `target_every` transitions, epsilon linear decay per EPISODE index from eps_start to eps_end over
  `eps_decay_frac * episodes`). One gradient step per stored transition. Training campaigns run N at a time with
  pool seeds `10**6 + seed*10**5 + episode_index`. `gamma` from config (1.0 full, 0.0 myopic). `train(episodes)`
  returns a list of per-episode dicts {episode, return, epsilon}; `act(obs)` greedy; `save(path)` / `load(path)`.

## run_torch.py — CLI mirroring `l2s/run.py`

`python -m l2s.run_torch --config configs/tc1/<x>.yaml --seed S --readout il2 --out DIR [--set k=v] [--device cuda]`
Reuse `run.load_config`, `run.variant_name`, `run.env_fingerprint`, `data.split3`, `data.proxy_threshold`,
`evaluation.summarize`, `logging_utils.write_run`. Methods: rule, schedule, bandit, most_uncertain (as a fixed
selector outside the action set), dqn. Observation statistics cached at
`data/cache/obs_stats_torch_<fingerprint>.npz`. Evaluation modes as in `run.py` (val / test / both) with val pools
from validation genes (seeds 20000+i) and test pools from test genes (seeds 5000+i). Write the same four output files.
