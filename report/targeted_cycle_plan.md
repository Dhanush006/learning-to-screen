# Targeted cycle plan (TC1)

Working record for the closure cycle requested in `../reports/gene_screening_execution_prompt.md`. Branch
`targeted-cycle`, starting revision `06defc1` (clean tree, 36/36 tests pass). Results namespace `results/tc1/`.
Environment/observation schema: **3** (schema 1 = the historical, privileged observations).

## Starting state

| Item | State |
|---|---|
| Data fingerprints (md5) | `common_both.npz` 3d5c3db5…, `schmidt_string.npz` f96b5b3d… |
| Fresh-clone check (old cycle) | Passed (Grace job 20563797): random 0.1082, UCB β=1 0.1571 reproduced exactly |
| DQN re-sweep (old cycle, job 20563428) | 11/32 done when TC1 started. Uses schema-1 privileged state: **historical only**, not used |
| Historical results | Kept unchanged under `results/{core_both,core_k,core_v2,transfer,imitation,...}` |

## Audit findings confirmed in code

| Finding | Location | Status |
|---|---|---|
| Observations use pool-relative true hits (last-batch hit rate, labelled hit rate, recovered fraction) | `envs/core.py:30`, `envs/features.py:28-30,92` | Confirmed; fix in TC1 |
| Thompson bandit updates from true hit counts | `policies/bandit.py:28` | Confirmed; switch to an observable proxy |
| v2 zero-diversity branch ranks by \|z-score\| (reverses low scores) | `envs/multi_env.py:60-62`, `envs/selection.py:26` | Confirmed; fix |
| `hit_frac`, `init_batch` not forwarded from config | `run.py` env kwargs | Confirmed; forward / validate |
| Test pools evaluated in every run, including tuning | `run.py:191` | Confirmed; add validation-only mode |
| Validation pools reuse policy-training genes | `evaluation.make_pool_seeds` + `data.split` | Confirmed; new 3-way gene split |
| Caches keyed without consequential settings | `run.py` obs stats, `agents/bc.py` oracle cache | Confirmed; fingerprint keys |

## Frozen scope

- Task unchanged: 3,000-gene pool, top 5% by \|effect\| (ties included, as in the evaluator), one common random
  initial batch of 32 plus 10 chosen batches of 32 = **352 assays, 320 policy-selected**.
- Features: STRING + GenePT (common gene universe, 15,333 genes), λ = 3000 unless the predictor pilot changes it.
- **Primary endpoint IL-2** (development triage); IFN-γ secondary. v2 (two readouts) = corrected secondary analysis.
- Legal observations: measured outcomes, model predictions, a training-fixed proxy threshold τ (95th percentile of
  \|y\| over training genes), premeasurement errors, neighbour support, proposal summaries, budget.

## Splits (gene manifests in `data/manifests/`)

| Partition | Genes | Use |
|---|---|---|
| train (45%) | 6,900 | policy training, observation calibration, τ |
| val (25%) | 3,833 | all selection: predictor, rules, schedules, checkpoints |
| test (30%, unchanged) | 4,600 | final assessment; **already inspected in earlier cycles = development evidence** |
| Sanchez 2021 tau, Zhu 2021 SARS-CoV-2 screens | own gene sets | **reserved, untouched**; evaluated once at the end with frozen choices |

## Experiment matrix

| Stage | Comparison | Pools | Decision rule |
|---|---|---|---|
| 0 | Correctness tests (noninterference, v2 ranking, config, budget) | — | all pass |
| 1 | Predictors: ridge, kNN k=16/64, hybrid k=16/64; fixed prefixes then full campaigns under UCB β=1 | 30 diag, 100 val | keep a new predictor only if IL-2 top-32 precision and campaign yield improve |
| 2 | Hit-ranking estimate as a standalone selector | 100 val | add as an action only if competitive |
| 3 | Fixed portfolio + schedule grid (early k-means/random, switch round 2/4/6, late rule) | 100 val | best per readout = deployable baseline |
| 4 | DQN controllers: round-only, myopic (γ=0), full (γ=1); same actions, predictor, budget | pilot 3 seeds × 1,000 ep, 100 val | confirm only if full-state shows ≥ 1 extra hit vs best baseline |
| 5 | Final: 200 test pools + reserved screens; 3 training seeds | 200 | report paired effects with crossed seed × pool bootstrap |

Practical thresholds (fixed before pilots): **+1 hit per 150-hit pool** (+0.0067 recall) = useful triage signal;
**+2 hits** = stronger target.

## Compute ledger (cap: 80,000 training episodes or 20 summed run-hours)

GPU run-hours are summed Slurm elapsed times (one A100 per task). Laptop figures are approximate (wall time ×
parallel processes). "Episodes" counts learned-policy training episodes only; evaluation campaigns are listed
separately.

| Item | Where | Training episodes | Evaluation campaigns | Run-hours | Status |
|---|---|---|---|---|---|
| Stage 1 predictor campaigns + prefix diagnostics (NumPy) | laptop, 8 processes | 0 | 2,000 + 60 | ≈ 6 (approx.) | done |
| Portfolio on laptop (NumPy), stopped after 8 of 58 runs | laptop | 0 | 800 | ≈ 3 (approx.) | superseded by the GPU rerun; results kept, not used |
| GPU benchmark (job 20565414) | 1 A100 | 640 | 200 | 0.04 | done |
| Portfolio + schedules (job 20565514) | 4 A100 | 0 | 5,800 | 0.22 | done |
| DQN pilot, 1,000 episodes (job 20565872) | 9 A100 | 9,000 | 900 | 0.20 | done |
| First 4,000-episode submission (job 20566152) | 5 tasks | partial, no outputs | 0 | 0.06 | cancelled (code did not save weights) |
| 4,000-episode matched check (job 20566246) | 12 A100 | 48,000 | 1,200 | 0.55 | done |
| Final assessment (job 20566581) | 8 A100 | 0 | 9,600 | 0.15 | done |
| Predictor ablation (job 20566993) | 2 A100 | 0 | 1,600 | 0.10 | done |
| Two-readout fixed rules on CPU (job 20566291) | 31 CPU tasks | 0 | partial | 15.02 (CPU) | cancelled after 18 of 31; superseded by the GPU rerun |
| Stage-1 predictor rerun on GPU (job 20567235) | 4 A100 | 0 | 2,000 | 0.06 | done |
| Two-readout fixed rules on GPU (job 20567291) | 4 A100 | 0 | 46,500 (incl. 5 task weights) | 0.20 | done |
| **Total learned-policy training** | | **57,640 completed** (+ cancelled partial) | | **GPU 1.58** | under the 80,000-episode / 20 run-hour cap |

Not counted in this cycle: the old-cycle DQN re-sweep (job 20563428, schema 1, historical).
