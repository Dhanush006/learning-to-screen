# TC2 plan: policy learning follow-up (frozen before any pilot outcome)

Branch `policy-learning-followup`, started from `targeted-cycle` at `13e1854` (clean tree; 46/46 tests pass).
Local: Python 3.11.14, PyTorch 2.15.0, NumPy 2.4.6. Grace GPU env: `/scratch/user/dshekar/.conda/envs/l2s_gpu`
(PyTorch 2.15.0, CUDA 13), A100 nodes via `slurm/gpu.slurm`. This cycle has its own compute budget; it is not part
of TC1's cap. No AGENTS.md exists in this repository or in `csce642-deepRL`.

## Question

**Primary.** On IL-2 campaigns, can an on-policy learner initialised from the successful fixed schedule improve
final hit discovery over that schedule, with the predictor, information, actions and assay budget held fixed?

Scope: partially observed sequential experimental design. The "full" observation is TC1's legal summary vector, not
the complete history or a proven sufficient belief state. The agent selects one of eight acquisition rules per round,
not arbitrary genes; the hypothesis concerns this restricted controller only.

## TC1 facts verified from files

| Claim | File | Verified value |
|---|---|---|
| IL-2 schedule vs random, **incremental** hits, test (200 pools) | `report/tc1/results_final.csv` | 36.18 vs 16.275 (totals 37.66 vs 17.755) |
| Full − round-only DQN, +0.79 [−1.43, 2.79]; full − myopic, −0.28 [−2.38, 1.73] | `report/tc1/decision_log.md`, runs `results/tc1_gpu/confirm/*` (`eval.mode: val`) | **validation** comparisons, 3 seeds, 4,000 episodes |
| Clock-only DQN never used the schedule's opening random rounds | `results/tc1_gpu/{confirm,final/test}/dqn_round/il2/seed*/eval_episodes.csv` | confirmed: per-round greedy actions were fixed UCB variants (seed 0: ucb2, ucb4…; seed 1: ucb0.5 then ucb2; seed 2: ucb0 then ucb0.5); never random |
| Earlier two-readout PPO/A2C/SAC results | `report/final_report.md` §6 | withdrawn; not evidence about these algorithms on the repaired environment |
| Test genes and the tau / SARS-CoV-2 screens | TC1 decision log #16, #20 | previously inspected; no longer untouched |

## Frozen environment (from `configs/tc1/common.yaml`, `configs/tc1/dqn.yaml`)

| Item | Value |
|---|---|
| Features, split | STRING + GenePT (`common_both`, 15,333 genes); split version 2: train 6,900 / val 3,833 / test 4,600 genes |
| Predictor | hybrid ridge + kNN residual correction: λ = 3000, 5 bootstrap members, k = 16, shrink = 2 |
| Campaign | pool 3,000; one random initial batch of 32 (seed stream [pool, 0, 2]); 10 decision rounds of 32; 352 assays (320 chosen) |
| Hit | top 5% of the pool by \|effect\| (ties included); evaluator only |
| Actions (policy index → proposal id) | 0→0 random, 1→1 UCB β=0, 2→2 UCB 0.5, 3→3 UCB 1, 4→4 UCB 2, 5→5 UCB 4, 6→6 k-means, 7→8 local16 |
| Observation | legal schema-3 summary, 32 dims (15 base + 1 hybrid + 2 × 8 proposal summaries); z-scored with the training-gene statistics in `data/cache/obs_stats_torch_245ed29ded9e_il2.npz` (the file the TC1 full-state and myopic DQN runs used; computed on training genes) |
| Clock mask | keep dims 0 (t/T) and 1 ((T−t)/T); all other dims set to 0 after normalisation |
| Reward | new hits / pool hits, ×100 reward scale for learning; γ = 1 (γ = 0 for the myopic ablation) |
| IL-2 schedule | `vec.schedule(early=0, switch=2, late=3)`: decision rounds 1-2 (core.t = 0, 1) random, rounds 3-10 UCB β=1. The initial batch is not a decision round. |

## Learning methods (constants fixed before the pilot)

| Item | REINFORCE with baseline | A2C |
|---|---|---|
| Rollout | 16 parallel training campaigns × 10 rounds = 160 transitions per update | same |
| Advantage | G_t − V(s_t), G_t = Σ γ^k r (complete-campaign Monte Carlo) | r_t + γ V(s_{t+1})(1 − done) − V(s_t), one-step TD |
| Treatment | detached; standardised within each update batch | same |
| Critic target | G_t (MSE) | r_t + γ V(s_{t+1})(1 − done), detached (MSE) |
| Networks | actor 32→64→64→8 (ReLU, categorical); separate critic 32→64→64→1 | same |
| Optimiser | Adam, swept lr for actor and critic; one actor step and one critic step per update; grad-norm clip 1.0 each; entropy coefficient 0.01 | same |
| Training pools | seed s, episode e: pool seed 10^6 + s·10^5 + e (shared by all conditions with the same seed) | same |
| Action sampling | torch generator seeded with the training seed | same |
| Updates | pilot 1,000 nominal episodes = 63 updates (1,008 campaigns); main 4,000 = 250 updates | same |

**Schedule clone.** Corpus: 200 training campaigns (pool seeds 2·10^6 + i) run with the programmed schedule. Actor
input = full 32 dims with the non-clock dims masked; first-layer weights of non-clock inputs start at zero and stay
zero during cloning. Soft target = 0.9 × teacher action + 0.1 × uniform over the 8 actions (cross-entropy, Adam
1e-3, full batch, 400 epochs). Targets depend only on the round. Value baselines are fitted on the same corpus with
the teacher's returns: full γ=1, clock γ=1 (masked input), full γ=0 (myopic target = immediate reward), MSE, Adam
1e-3, 400 epochs. Recovery check: greedy agreement in all 10 rounds on 50 validation campaigns (pool seeds 20000+i),
plus identical chosen genes and returns versus the schedule under matched streams. Target 100%.

## Matrix and selection

| Stage | Runs | Training episodes |
|---|---|---|
| Correctness / throughput runs | small, counted | ≤ 1,000 |
| BC corpus | 200 campaigns | 200 |
| Pilot | {REINFORCE, A2C} × lr {3e-4, 1e-3} × {scratch, clone} × seeds {0, 1}; 1,000 nominal episodes; final checkpoint; 100 validation campaigns (seeds 20000-20099) | 16 × 1,008 = 16,128 |
| Main | selected algorithm + lr; conditions scratch-full, warm-full (PRIMARY), warm-clock, warm-myopic; seeds 10-14; 4,000 episodes; final checkpoint | 80,000 |

Pilot selection: the algorithm/lr pair with the highest mean validation incremental hits averaged equally over
both initialisations and both seeds. Exact ties: REINFORCE, then the lower lr. All 16 cells are reported.
If the remaining time cannot fit, one common shorter horizon is declared for every main condition (5 seeds kept).

**Cap for the whole cycle:** 100,000 training campaign-equivalents (completed or partial, including failures and
the BC corpus) or 6 summed GPU run-hours (including evaluation, diagnostics and BC fitting), whichever comes first.

## Frozen evaluation

- Greedy actions (argmax), policy parameters frozen; the within-campaign predictor updates normally. No sampled-policy evaluation.
- **Primary benchmark:** 500 IL-2 test campaigns, pool seeds 5000-5499 from the test genes; initial batch and
  per-round random streams from `np.random.default_rng([pool_seed, t, stream])` exactly as in TC1. Previously
  exposed development data; more pools reduce conditional Monte Carlo error only.
- **Primary contrast:** warm-full minus the programmed IL-2 schedule, incremental final hits per campaign.
- **Secondary (exploratory, no multiplicity adjustment; not confirmatory):** warm-full − frozen clone; warm-full −
  scratch-full; warm-full − warm-clock; warm-full − warm-myopic; every method − random.
- **Statistics:** crossed bootstrap (4,000 replicates): pools resampled jointly for both arms; training seeds
  resampled; for learned-vs-learned contrasts the seed index is resampled jointly (seeds 10-14 are paired by shared
  training pool streams). The deterministic schedule, clone and random are single runs, not five baselines.
  Historical DQN (3 seeds) is reported separately.
- **Practical margin: 2 hits per campaign.** Primary 95% CI: lower > 0 → positive difference in this setting;
  lower ≥ 2 → at least the useful gain; upper < 2 → excludes a gain of 2 or more; inside [−2, 2] → practical
  equivalence within the margin; otherwise state the remaining uncertainty.
- **Metrics:** incremental hits (primary), total hits (incl. the initial 32), recall = total / pool hits, precision
  = total / 352 assays, runtime. Secondary: discovery-versus-assays curve on the grid 32, 64, …, 352 and its
  trapezoidal area divided by 320 (mean total recall over the budget). No assays-to-target metric.
- **Transfer robustness:** the 5 warm-full IL-2 policies, unchanged, on IFN-γ test (200 pools, seeds 5000-5199),
  tau and SARS-CoV-2 (200 pools each, seeds 5000-5199 from each screen's pool genes; τ from the existing 10%
  calibration genes, which use those screens' labels). Primary comparator: the same transferred IL-2 schedule and
  predictor. The native IFN-γ schedule (random×2 then UCB β=2) is shown as a stronger task-specific reference.
  Known screens: follow-up transfer, not untouched tests or zero-label transfer.

## Diagnostics (training genes only; implementation checks, not evidence)

1. Proposal overlap: 20 training campaigns under the schedule; mean pairwise Jaccard overlap of the 8 batches per round.
2. Counterfactual branches: 12 training campaigns; at decision rounds 1, 3 and 6 (core.t = 0, 2, 5) take each of the
   8 actions, then follow the schedule. Report immediate and terminal outcomes. The best branch is a **privileged
   finite-policy reference**, not an optimal bound or a deployable policy, and never an imitation target.
3. Toy delayed-reward problem for reward timing and γ handling.
