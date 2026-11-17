# Learning to Screen

Reinforcement learning policies for budgeted genetic screening campaigns.
CSCE 642 (Deep Reinforcement Learning), Texas A&M University, Fall 2026.
Authors: Dhanush Dhana Shekar and Shruthi Venkataraman.

- Report: `report/report.pdf` (added at submission)
- Video: *to be added*

## What this project does

A CRISPR screen switches off one gene at a time and measures a readout, for example how much interferon-gamma
(IFN-γ) T cells make. A **hit** is a gene whose switch-off changes the readout strongly (here: the top 5% by
absolute effect). When the readout is expensive, a lab tests genes in rounds and must choose each next batch from
what it has learned so far.

We simulate such campaigns from real screen data (Schmidt et al., 2022, as packaged by GeneDisco) and train RL
agents that choose how to select each batch. One episode is one campaign: a pool of 3,000 genes, 10 rounds of 32
genes. The reward is the fraction of the pool's hits found by the chosen batches.

| Part | Content |
|---|---|
| Environment v1 | Choose one selection rule per round: random, UCB with β ∈ {0, 0.5, 1, 2, 4}, optionally k-means diversity |
| Environment v2 | Two readouts (IFN-γ and IL-2); continuous action (exploration β, diversity weight, readout mixing weight); the task weight w is drawn per episode |
| Surrogate model | Bootstrap ensemble of kernel ridge regressors on gene features (STRING Mashup network embeddings + GenePT text embeddings) |
| Agents | Tabular Q-learning, SARSA, DQN (own PyTorch code); PPO, A2C, SAC (Stable-Baselines3); behaviour cloning from a hindsight oracle, then PPO |
| Baselines | Random, six fixed rules, k-means diversity, most-uncertain, Thompson-sampling bandit over rules, hindsight oracle (upper bound) |

Results, figures and tables are in `report/` (see `report/notes.md` for every number with its confidence interval).

## Install

Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e .
```

## Data

```bash
./scripts/download_data.sh                 # about 2 GB into data/raw (GenePT is most of it)
.venv/bin/python -m l2s.data build         # STRING-only cache (15,483 genes)
.venv/bin/python -m l2s.data build-common  # string / genept / both caches on one gene set (15,333 genes)
```

The script downloads:
- the Schmidt et al. screens, unzipped from the GeneDisco 1.0.5 wheel on PyPI (Apache-2.0). The `genedisco`
  package itself is never installed or imported: its loaders misalign gene names and data rows in 1.0.5;
- the STRING Mashup gene vectors (Cho, Berger and Peng, 2016) from the Mashup project page;
- the GenePT text embeddings (Chen and Zou, 2024; Zenodo record 10833191, CC BY 4.0), checked by md5.

`build` and `build-common` print biological sanity checks: the nearest neighbours of CD3E in feature space must
include CD3G, CD247 and CD3D, and the strongest IFN-γ hits must include known T-cell receptor genes (ZAP70, VAV1,
CD3G, CD3D, LCP2).

## Test

```bash
.venv/bin/pytest -q          # unit tests, < 1 minute; on slow machines set L2S_SPEED_FACTOR=6
./scripts/smoke.sh           # every fixed method on a few pools; EXTRA_SMOKE="dqn tabq" adds agents
```

## Run one experiment

```bash
.venv/bin/python -m l2s.run --config configs/dqn.yaml --seed 0 --readout ifng --out results/try/dqn \
    --set env.rule_set=v1k
```

Every run writes four files to `--out`: `config.json`, `train_log.csv`, `eval_episodes.csv`, `summary.json`.
`--set key=value` overrides any config key. `--policy_from <run dir>` evaluates a trained policy without training
(used for transfer between readouts).

Default settings are in `configs/base.yaml`: STRING + GenePT features, λ = 3000, 200 test pools.

## Reproduce the results

Every experiment is a job list in `configs/jobs/`: one line = one run = one call to `l2s.run`. The lines were run
as Slurm job arrays on the TAMU HPRC Grace cluster. The same lines run unchanged on a laptop (change the output
root).

| Job list | Experiment |
|---|---|
| `core_both.txt` | rules, bandit, tabular Q, SARSA, DQN; 10 seeds; both readouts |
| `core_k.txt` | the same with k-means diversity as a 7th action |
| `core_v2_rules.txt`, `v2.txt` | two-readout task: 30 fixed rules, PPO / A2C / SAC |
| `transfer.txt` | policies trained on one readout, tested on the other |
| `imitation.txt`, `imitation_rest.txt` | hindsight oracle, behaviour cloning, BC + PPO, PPO from scratch |
| `gate_lam.txt`, `gate_rules.txt` | feature-set and λ choice on validation pools |
| `hparam_*.txt` | hyperparameter sweeps on validation pools |

On a Slurm cluster:

```bash
./slurm/sync_up.sh                                   # code + data/cache to the cluster
bash slurm/setup_env.sh                              # once, on a login node
sbatch --export=ALL,JOBLIST=configs/jobs/core_both.txt \
       --array=1-$(wc -l < configs/jobs/core_both.txt) slurm/array.slurm
./slurm/sync_down.sh                                 # results back
```

Then regenerate every figure and table from `results/`:

```bash
.venv/bin/python scripts/make_figures.py
.venv/bin/python -m l2s.aggregate results
```

## Targeted cycle 1 (final results)

The final results come from a corrected cycle (`report/final_report.md`, `report/tc1/`). Earlier results under
`results/{core_both,core_k,core_v2,...}` used observations that depended on unmeasured outcomes (schema 1). They
are kept as history and are never mixed with the corrected runs.

| Item | Where |
|---|---|
| Final report | `report/final_report.md` (PDF: `report/final_report.pdf`) |
| Consolidated results | `report/tc1/results_final.csv`, `report/tc1/predictor_final.csv` |
| Decision log (every choice with its evidence) | `report/tc1/decision_log.md` |
| Plan, splits, compute ledger | `report/targeted_cycle_plan.md` |
| Gene manifests (train / val / test) | `data/manifests/common_split2*` |
| Batched PyTorch simulator | `l2s/torchsim/`, CLI `l2s/run_torch.py`, spec `docs/torchsim_spec.md` |

Key settings: `configs/tc1/common.yaml` (schema 3 = legal observations; split version 2; hybrid predictor k=16;
validation-only evaluation unless `eval.mode=test`). Reserved screens are built with
`python -m l2s.data build-independent`.

Reproduce TC1 on a Slurm cluster with A100 GPUs (one GPU per array task, `PER` job lines per task):

```bash
bash slurm/setup_gpu_env.sh                      # once: CUDA PyTorch env on scratch
./slurm/sync_up.sh
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_portfolio.txt,PER=15 --array=0-3  slurm/gpu.slurm   # fixed rules + schedules
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_pilot.txt,PER=1      --array=0-8  slurm/gpu.slurm   # DQN pilot
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_confirm.txt,PER=1    --array=0-11 slurm/gpu.slurm   # 4,000-episode check
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_final.txt,PER=6      --array=0-7  slurm/gpu.slurm   # final assessment
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_final_ridge.txt,PER=4 --array=0-1 slurm/gpu.slurm   # predictor ablation
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_pred.txt,PER=5        --array=0-3  slurm/gpu.slurm   # stage-1 predictors
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_v2.txt,PER=8          --array=0-3  slurm/gpu.slurm   # two-readout rules
./slurm/sync_down.sh
.venv/bin/python scripts/tc1_final_analysis.py
```

All campaign-level results use the PyTorch backend. The NumPy simulator (`python -m l2s.run`) remains the
reference implementation; `scripts/tc1_predictor_diag.py` (fixed-prefix predictor diagnostics) uses it. A single run on CPU works the same way, for example
`python -m l2s.run_torch --config configs/tc1/dqn.yaml --readout il2 --out results/try --device cpu`.

## Policy-learning follow-up (TC2)

Branch `policy-learning-followup` (from `targeted-cycle` at `13e1854`). Question, matrix and statistics were frozen
in `report/tc2/plan.md` before any pilot result; every choice is in `report/tc2/decision_log.md`, compute in
`report/tc2/compute_ledger.csv`, tables in `report/tc2/tables/`, figures in `report/tc2/figures/`.
Code: `l2s/torchsim/pg.py` (REINFORCE with baseline, A2C, schedule cloning), `l2s/run_pg.py`,
`scripts/tc2_diagnostics.py`, `scripts/tc2_eval.py`, `scripts/tc2_analysis.py`; tests `tests/test_tc2.py`.

```bash
./slurm/sync_up.sh
sbatch --export=ALL,JOBLIST=configs/jobs/tc2/setup.txt,PER=1 --array=0-2  slurm/gpu_cmd.slurm   # clone + diagnostics + throughput
sbatch --export=ALL,JOBLIST=configs/jobs/tc2/pilot.txt,PER=1 --array=0-15 slurm/gpu_cmd.slurm   # 16-run pilot
sbatch --export=ALL,JOBLIST=configs/jobs/tc2/main.txt,PER=1  --array=0-19 slurm/gpu_cmd.slurm   # 20-run main matrix
sbatch --export=ALL,JOBLIST=configs/jobs/tc2/final.txt,PER=1 --array=0-3  slurm/gpu_cmd.slurm   # frozen evaluation
./slurm/sync_down.sh   # or: rsync -a grace:/scratch/user/dshekar/l2s/results/tc2_gpu/ results/tc2_gpu/
.venv/bin/python scripts/tc2_analysis.py
```
The pilot selects the algorithm and learning rate by the rule in the plan (here A2C, lr 3e-4); `main.txt` encodes
that choice. `scripts/tc2_analysis.py` uses saved runs only (no training) and writes the primary/secondary contrast
tables, per-seed tables, the secondary discovery-curve AUC contrast (`il2_auc_contrast.csv`), the discovery-versus-assays
table and figure, and the transfer table.

## How choices were made

All hyperparameters, the feature set and the "best fixed rule" baseline were chosen on validation pools drawn from
the training genes. Test pools come from the 30% held-out genes and were used only for the final numbers. Every
value tried is listed in `report/hparams.md`.

## Repository layout

```
l2s/data.py           data rebuild, train/test split, sanity and signal checks
l2s/surrogate.py      bootstrap kernel ridge ensemble with incremental Gram columns
l2s/envs/             campaign state machine, selection rules, state features, Gymnasium envs v1 and v2
l2s/policies/         fixed rules, Thompson bandit, hindsight oracle
l2s/agents/           tabular Q / SARSA, DQN, Stable-Baselines3 wrapper, behaviour cloning
l2s/evaluation.py     paired evaluation, bootstrap confidence intervals, trade-off tables
l2s/run.py            single entry point
l2s/aggregate.py      tables; l2s/plotting.py figures
configs/              configs and job lists
slurm/                cluster scripts
tests/                unit tests
report/               figures, tables, notes, hyperparameters
```

## Attribution

- All code in this repository was generated by Claude (Anthropic) under the direction and review of the authors.
- Data: Schmidt et al., *Science* 2022, via GeneDisco (Mehrjou et al., ICLR 2022, Apache-2.0); STRING Mashup
  vectors (Cho, Berger and Peng, *Cell Systems* 2016); GenePT embeddings (Chen and Zou, 2024, CC BY 4.0).
- Libraries: Gymnasium, PyTorch, Stable-Baselines3 (Raffin et al., *JMLR* 2021), scikit-learn, NumPy, pandas,
  Matplotlib.
- The fixed selection rules follow the GeneDisco acquisition functions; they are re-implemented here, not imported.
