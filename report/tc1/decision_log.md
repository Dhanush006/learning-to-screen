# TC1 decision log

Every decision of the targeted cycle, in order, with the evidence it rests on. All selection evidence comes from
validation pools (pool seeds 20000+i, validation genes). Effects are in hits per campaign (about 150 hits per pool).

| # | Decision | Evidence |
|---|---|---|
| 1 | Confirm the audit findings and fix them before any experiment | `report/targeted_cycle_plan.md`, table "Audit findings confirmed in code" |
| 2 | Legal observations (schema 3): measured outcomes, a training-fixed proxy threshold τ, premeasurement errors, neighbour support, proposal summaries | Noninterference tests pass for the observation, all 9 proposals, the DQN action and the bandit's online update; the schema-1 negative control shows the old leak (`tests/test_tc1.py`) |
| 3 | Thompson bandit uses observable proxy hits (\|y\| ≥ τ) | Same test; the privileged variant is kept only as `feedback: privileged` |
| 4 | v2 zero-diversity branch ranks by the score itself | `[0,10,11,12]` regression: old path selects 0, new path 12; continuity with div = 1e-9 |
| 5 | New 3-way gene split: 6,900 train / 3,833 val / 4,600 test (test unchanged, already inspected) | `data/manifests/common_split2.json` |
| 6 | Reserve two untouched GeneDisco screens (Sanchez 2021 tau, Zhu 2021 SARS-CoV-2) for one final evaluation; τ from a 10% calibration subset of each | Only gene counts were printed when the caches were built |
| 7 | Predictor: **hybrid ridge + kNN residual correction, k = 16, shrink = 2** | Stage 1 (below): the only variant that improves both IL-2 top-32 precision on fixed prefixes and IL-2 campaign yield under two acquisitions |

## Stage 1: predictors (validation)

Fixed prefixes (30 campaigns per readout; 64/160/288 measured genes): mean top-32 precision of untested genes.

| Predictor | IL-2 | IFN-γ | fit time |
|---|---|---|---|
| ridge | 0.101 | 0.068 | 0.02 s |
| kNN k=16 | 0.089 | 0.068 | 0.07 s |
| kNN k=64 | 0.099 | 0.067 | 0.09 s |
| hybrid k=16 | **0.118** | 0.073 | 0.04 s |
| hybrid k=64 | 0.113 | **0.077** | 0.04 s |

Full campaigns (100 validation pools), extra incremental hits versus ridge under the same acquisition
(crossed bootstrap 95% CI):

| Predictor | IL-2 UCB β=1 | IL-2 greedy | IFN-γ UCB β=1 | IFN-γ greedy |
|---|---|---|---|---|
| kNN k=16 | +4.15 [1.88, 6.47] | +3.86 [1.24, 6.70] | +1.25 [−0.20, 2.67] | +2.34 [0.92, 3.69] |
| kNN k=64 | +4.13 [1.44, 6.78] | +3.75 [1.11, 6.38] | +1.47 [−0.05, 3.06] | +1.45 [0.06, 2.72] |
| **hybrid k=16** | **+4.13 [1.75, 6.68]** | **+4.28 [1.60, 6.97]** | +1.35 [−0.07, 2.71] | +1.88 [0.37, 3.33] |
| hybrid k=64 | +2.47 [−0.16, 5.11] | +4.76 [2.28, 7.31] | +0.68 [−0.74, 2.09] | +1.14 [−0.37, 2.54] |

Ridge baselines: IL-2 33.3 (UCB β=1) and 32.4 (greedy) incremental hits; IFN-γ 22.0 and 21.3.
Calibration is poor for every predictor (2σ coverage 0.19–0.38), so ensemble spreads are heuristics, not
probabilities. Neighbour hit enrichment (hit rate of untested genes whose most similar measured gene is a hit,
over the base rate) is 1.4–1.5 for IL-2 and 1.1–1.3 for IFN-γ: local evidence is real but modest.

## Backend switch (after stage 1)

| # | Decision | Evidence |
|---|---|---|
| 8 | Move all later stages to a batched PyTorch simulator (`l2s/torchsim/`, `l2s/run_torch.py`) on Grace A100s | The laptop scaled poorly (0.75 s/episode alone, 3.5 s with 8 parallel jobs). On one A100, 640 DQN training episodes took 47 s and a 100-pool evaluation about 3 s. |
| 9 | Never pair NumPy-backend and PyTorch-backend runs in one comparison | Same 100 validation pools, UCB β=1: means agree (37.46 vs 37.49 incremental hits) but only 8% of pools have identical trajectories (float32 tie flips cascade). Stage 1 (predictor choice) used NumPy; every stage after it uses PyTorch. |
| 10 | The PyTorch path keeps the information boundary | Changing unmeasured outcomes changes evaluator truth but leaves all proposals and features identical (check run on 3 campaigns after 2 batches). |

## Stage 2-3: fixed portfolio and schedules (validation, PyTorch backend, hybrid k=16)

Incremental hits per campaign over 100 validation pools (pool-level SE about 0.9 for IL-2, 0.6 for IFN-γ).

| Method | IL-2 | IFN-γ |
|---|---|---|
| **schedule: random for 2 rounds, then UCB** | **38.55** (UCB β=1) | **24.57** (UCB β=2) |
| best single rule | 37.81 (UCB β=0.5) | 23.99 (UCB β=4) |
| UCB β=1 | 37.49 | 23.40 |
| local k=16 | 37.06 | 22.32 |
| Thompson bandit, proxy feedback | 36.87 | 22.35 |
| greedy | 36.64 | 23.15 |
| hit-rank estimate | 35.50 | 22.88 |
| k-means diversity | 31.41 | 22.73 |
| most uncertain | 27.59 | 22.96 |
| random | 16.68 | 16.21 |

| # | Decision | Evidence |
|---|---|---|
| 11 | Deployable baseline per readout = the validation-best schedule: IL-2 `sched-e0-s2-l3`, IFN-γ `sched-e0-s2-l4` | Table above (18 schedules: early random or k-means × switch after 2/4/6 rounds × late greedy/UCB 1/UCB 2; plus 11 single selectors) |
| 12 | Drop the hit-rank estimate from the action set | Below plain UCB β=1 on both readouts as a standalone selector |
| 13 | Keep local k=16 as the one added proposal; frozen 8-action set [random, UCB 0/0.5/1/2/4, k-means, local16] | Within one SE of the best single IL-2 rule and a different mechanism (neighbourhood expansion) |

## Stage 4: RL controllers (IL-2 validation, PyTorch, frozen 8 actions, hybrid k=16)

Pilot, 1,000 episodes, 3 seeds each; difference vs the validation-chosen schedule (38.55), crossed bootstrap 95% CI:

| Controller | Hits | vs schedule | per-seed difference |
|---|---|---|---|
| full state, γ=1 | 37.48 | −1.07 [−2.89, +0.72] | −0.80, −1.84, −0.57 |
| myopic, γ=0 | 37.58 | −0.97 [−2.80, +0.83] | −0.96, −0.73, −1.21 |
| round-only, γ=1 | 37.06 | −1.49 [−3.80, +0.70] | −0.86, −2.02, −1.60 |

Full − round-only: +0.42 [−1.25, +2.29]. Full − myopic: −0.10 [−1.54, +1.40].
Training returns (ε-greedy, training genes) were still rising slightly at 1,000 episodes (full state: 34.3, 34.9,
35.1, 35.4, 36.1 hits per 200-episode block).

| # | Decision | Evidence |
|---|---|---|
| 14 | Pilot fails the +1-hit criterion | Table above |
| 15 | Run ONE matched robustness check at a predeclared horizon of 4,000 episodes (3 controllers × 3 seeds on IL-2, plus full-state DQN × 3 seeds on IFN-γ). Same decision rule; reported whatever the outcome; no other changes to features, rewards, actions or optimiser. Declared before any of these runs. | The pilot curves had not clearly plateaued, so "undertrained" is the obvious objection; GPU cost is small (about 5 min per run) and the episode total stays under the 80,000 cap |
| 16 | Disclosure: while testing the reserved-screen code path, smoke runs printed returns on 4 pools of the tau screen (a 16-episode toy DQN) and of the SARS-CoV-2 screen (the IL-2 schedule). No decision uses these numbers; the final reserved-screen evaluation uses 200 fresh pools. | `/tmp` smoke outputs only |
| 17 | The first 4,000-episode submission (job 20566152) was cancelled after under a minute because that code did not save trained weights; resubmitted unchanged otherwise. Counted in the compute ledger. | sacct: 5 tasks cancelled, 0 results |

Matched 4,000-episode check (validation; 3 seeds; training curves plateaued at about 36 training hits for full state):

| Controller | Hits | vs schedule | per-seed |
|---|---|---|---|
| IL-2 full state, γ=1 | 37.86 | −0.69 [−2.66, +1.21] | 38.30, 38.79, 36.48 |
| IL-2 myopic, γ=0 | 38.13 | −0.42 [−2.25, +1.39] | 37.39, 38.48, 38.53 |
| IL-2 round-only | 37.07 | −1.48 [−3.72, +0.68] | 37.17, 37.48, 36.56 |
| IFN-γ full state, γ=1 | 22.95 | −1.62 [−3.07, −0.23] | 23.10, 23.46, 22.28 |

Full − round-only (IL-2): +0.79 [−1.43, +2.79]. Full − myopic: −0.28 [−2.38, +1.73].

| # | Decision | Evidence |
|---|---|---|
| 18 | **Stop rule applies: no further RL escalation.** No controller clears +1 hit over the tuned schedule; neither feedback value (full vs round-only) nor long-horizon value (full vs myopic) is demonstrated. | Tables above |
| 19 | Strongest supported method = hybrid predictor + validation-tuned schedule (random for 2 rounds, then UCB). The 4,000-episode DQN variants are carried to the final assessment as frozen comparisons, not as the selected method. | Stages 1-4 |
| 20 | Final assessment, frozen: 200 test pools per readout; reserved tau and SARS-CoV-2 screens with the IL-2 choices transferred unchanged | `configs/jobs/tc1/gpu_final.txt` |
| 21 | Add a frozen predictor ablation at final assessment: the same schedule and UCB β=1 with plain ridge instead of the hybrid, on the test pools and both reserved screens (8 evaluation-only runs). Declared after the controller results, before any ridge-on-test result. | Stage-1 predictor evidence was validation-only and NumPy-backend; the final claims need the predictor effect on the same pools as the other final numbers |

## Consistency rerun on the PyTorch backend (requested)

| # | Decision | Evidence |
|---|---|---|
| 22 | Rerun the stage-1 predictor campaigns on the PyTorch/GPU backend (job 20567235, 20 runs) so every campaign-level result in the final report comes from one backend | IL-2, UCB β=1: hybrid k=16 +4.13 [1.74, 6.61] (NumPy: +4.13 [1.75, 6.68]); greedy +4.26 [1.59, 6.90] (NumPy +4.28). IFN-γ within 0.1 hit of the NumPy values. The predictor choice is unchanged. The fixed-prefix diagnostics stay on NumPy: they measure predictor accuracy on identical labels, not campaign trajectories. |
| 23 | Cancel the CPU two-readout job (20566291; 18 of 31 tasks had finished) and port the two-readout task to PyTorch | Consistency with the rest of the cycle; the CPU runs are kept but superseded |
| 24 | Two-readout secondary analysis on the PyTorch backend (job 20567291; 30 fixed rules + random; parity with NumPy exact on 6 pools for 3 rules) | Validation-chosen rule β=0, diversity 1, 50/50 mix: 30.84 task-weighted hit-equivalents on test (random 16.25; best in hindsight 31.40). 50/50 mix beats "mix = task weight" in 15/15 β×diversity settings (13 significant), so readout hedging is real. PPO/A2C/SAC two-readout results withdrawn, not rerun. Tables: `report/tc1/v2_fixed_rules.csv`, `report/tc1/v2_mixing_test.csv`. |
| 25 | Close the cycle. Final report `report/final_report.md` / `.pdf`; objective **partially met** (corrected environment and matched answer; RL not better than a tuned schedule; predictor gain established, including on the untouched tau screen) | Sections 5-7 of the report |
