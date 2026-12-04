# Learning to Screen

Reinforcement learning for budgeted genetic perturbation screens.
CSCE 642 (Deep Reinforcement Learning), Texas A&M University, Fall 2026.
Authors: Dhanush Dhana Shekar and Shruthi Venkataraman.

| Deliverable | Where |
|---|---|
| Final report | [`report/final_report.pdf`](report/final_report.pdf) (LaTeX source `report/final_report.tex`) |
| Individual contribution statements | [`report/contributions/`](report/contributions/) |
| Presentation (HTML, speaker notes) | [`presentation/Learning_to_Screen.html`](presentation/Learning_to_Screen.html) |
| Video | *URL to be added* |

## What this project does

A CRISPR screen switches off one gene at a time and measures a readout, for example how much IL-2 a T cell makes.
A **hit** is a gene whose knockout changes the readout strongly: here, the top 5% of a pool by absolute effect.
When each assay is expensive, a lab tests genes in rounds and chooses each batch from the results so far.

We replay two published screens (Schmidt et al., *Science* 2022, IL-2 and IFN-γ, via GeneDisco) as an offline
simulator and frame one campaign as a finite-horizon POMDP:

| Element | Definition |
|---|---|
| Episode | a pool of 3,000 genes; one random batch of 32, then 10 batches of 32 chosen by the policy (352 assays) |
| Observation | 32 numbers computed from measured genes only (a non-interference test enforces the boundary) |
| Action | one of 8 batch rules: random; UCB \|μ\| + βσ with β ∈ {0, 0.5, 1, 2, 4}; k-means diversity; local16 |
| Reward | new hits ÷ hits in the pool; γ = 1, so the return is recall |
| Predictor | bootstrap kernel-ridge ensemble on STRING Mashup + GenePT embeddings, plus a cross-fitted kNN residual correction |

## Main results (500 paired IL-2 test campaigns, 95% CI from a crossed bootstrap)

| Finding | Result |
|---|---|
| Bandit schedule (2 random rounds, then UCB β = 1) vs random | 38.3 vs 17.7 hits; +20.6 [19.8, 21.4]; 2.16× the yield |
| Hybrid predictor vs ridge, same rule | +2.21 [1.15, 3.24] hits; +0.77 [0.20, 1.35] on a held-out tau screen |
| A2C fine-tuned from a clone of the schedule vs the schedule (primary) | +0.37 [−0.40, 1.11] hits, inside the ±2-hit equivalence margin |
| DQN, GRU / set-encoder A2C, GAE(λ), PPO, CMA-ES vs the schedule | every interval inside ±2 hits; no gain in final hits |
| Earlier discovery (secondary) | discovery-curve AUC +0.0090 [0.0060, 0.0120]; 8.1 vs 4.8 hits after 96 assays |

Learned controllers match the strong bandit baseline and find hits earlier, but do not add final hits with this
action set and observation. See the report for the full analysis.

## Run the whole pipeline: `./pipeline.sh`

One executable runs every step, from data preparation through agent training to the report.

```bash
./pipeline.sh local        # setup + data + test + demo: the full pipeline on a laptop CPU
```

| Command | What it does | Where it runs |
|---|---|---|
| `./pipeline.sh setup` | creates `.venv` (Python 3.11) and installs the `l2s` package | laptop |
| `./pipeline.sh data` | downloads the screens and embeddings (about 2 GB), builds the gene caches and gene splits, runs the sanity checks | laptop |
| `./pipeline.sh test` | 118 unit tests | laptop, under a minute |
| `./pipeline.sh demo` | every stage end to end with small budgets: fixed rules and the bandit schedule, Double DQN (TC1); behaviour clone and A2C (TC2); GRU and set-encoder actors (TC3); GAE, PPO and CMA-ES (TC4); then a paired evaluation on held-out test campaigns. Prints one summary table | laptop CPU, about 5 minutes |
| `./pipeline.sh cluster tc1` … `tc4` | submits the full-scale Slurm jobs behind every number in the report, with the stage's steps chained by `afterok` dependencies | Slurm cluster with A100 GPUs (we used TAMU Grace; set `REPO` and `L2S_ENV`) |
| `./pipeline.sh analyze` | rebuilds every result table from `results/` | laptop |
| `./pipeline.sh figures` / `report` / `slides` | rebuilds the figures, the report and contribution PDFs, and the HTML deck | laptop (`tectonic` for PDFs) |

The full-scale training takes about 6.2 A100 GPU-hours in total (1.6 h TC1, 1.17 h TC2, 2.23 h TC3, 1.19 h TC4), so
it runs on the cluster. `demo` runs the same code paths and configurations with small budgets; its numbers check that
the pipeline works and are not the report's results.

## Install

Python 3.11 (or `./pipeline.sh setup`).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e .
```

## Data

```bash
./scripts/download_data.sh                    # about 2 GB into data/raw (GenePT is most of it)
.venv/bin/python -m l2s.data build-common     # string / genept / both caches on one gene set
.venv/bin/python -m l2s.data build-independent   # the reserved tau and SARS-CoV-2 screens
```

The script downloads the Schmidt et al. screens (unzipped from the GeneDisco 1.0.5 wheel on PyPI, Apache-2.0; the
`genedisco` package itself is never imported), the STRING Mashup gene vectors, and the GenePT text embeddings
(Zenodo 10833191, CC BY 4.0, checked by md5). The builds print biological sanity checks, for example that the
nearest neighbours of CD3E include CD3G, CD247 and CD3D. Gene splits are in `data/manifests/`.

## Test

```bash
.venv/bin/pytest -q          # 118 tests, under a minute; on slow machines set L2S_SPEED_FACTOR=6
```

The suite covers the data checks, the predictor (dual ridge equals scikit-learn ridge), the information boundary
(non-interference and a negative control), the learners (GAE with λ = 0 equals one-step A2C; PPO with one epoch
equals GAE) and the statistics.

## Reproduce the results

All final results use the batched PyTorch simulator (`l2s/torchsim/`, spec `docs/torchsim_spec.md`) on A100 GPUs,
run as Slurm job arrays on the TAMU HPRC Grace cluster. Each stage froze its question, arms and selection rule in a
plan before any run. The cluster paths in `slurm/` and `configs/jobs/` point to the original scratch space; change
them to your own.

| Stage | Question | Plan and records | Rebuild tables and figures |
|---|---|---|---|
| TC1 | predictor, baselines, DQN; two readouts and two reserved screens | `report/targeted_cycle_plan.md`, `report/tc1/decision_log.md` | `scripts/tc1_final_analysis.py` |
| TC2 | REINFORCE / A2C from a cloned schedule | `report/tc2/plan.md`, `report/tc2/decision_log.md` | `scripts/tc2_analysis.py`, `scripts/tc2_impact.py` |
| TC3 | campaign history (GRU) and gene-level input (set encoder) | `report/tc3/plan.md` | `scripts/tc3_analysis.py` |
| TC4 | GAE(λ), PPO, CMA-ES on the final setup | `report/tc4/plan.md` | `scripts/tc4_analysis.py` |
| Practical | cost per hit, break-even cost, earlier discovery | Report Appendix D | `scripts/practical_gain.py` |

Example (TC1 on Slurm, one GPU per array task, `PER` job lines per task):

```bash
bash slurm/setup_gpu_env.sh          # once: CUDA PyTorch environment
./slurm/sync_up.sh
sbatch --export=ALL,JOBLIST=configs/jobs/tc1/gpu_final.txt,PER=6 --array=0-7 slurm/gpu.slurm
./slurm/sync_down.sh
.venv/bin/python scripts/tc1_final_analysis.py
```

TC2 uses `configs/jobs/tc2/*.txt` with `slurm/gpu_cmd.slurm`; TC3 runs only through `slurm/tc3_stageB.slurm`
(a launcher that enforces the compute caps in `l2s/tc3_ledger.py`); TC4 runs through `slurm/tc4_p1.slurm`. A single
run on CPU works the same way, for example
`python -m l2s.run_torch --config configs/tc1/dqn.yaml --readout il2 --out results/try --device cpu`.

Every hyperparameter was chosen on validation campaigns drawn from validation genes; every value tried is listed
in `report/hparams.md`.

The report, the contribution statements and the presentation are built from source:

```bash
cd report && tectonic final_report.tex                      # report PDF
python scripts/make_contributions.py                        # contribution statements (then tectonic each)
python presentation/build_deck.py                           # HTML deck, speaker notes, video script
```

## Repository layout

```
l2s/data.py            data rebuild, gene splits, sanity checks
l2s/surrogate.py       bootstrap kernel-ridge ensemble, hybrid kNN residual correction
l2s/envs/              campaign core, batch rules, observation (NumPy reference simulator)
l2s/torchsim/          batched GPU simulator; DQN, A2C/REINFORCE, GRU and set-encoder actors, GAE, PPO, CMA-ES
l2s/tc1_stats.py       crossed bootstrap
l2s/run_torch.py, run_pg.py, run_tc3.py, run_tc4.py    entry points per stage
configs/, slurm/       frozen configs, job lists, cluster scripts
scripts/               analysis, figures, report helpers
tests/                 unit tests
report/                report, per-stage plans, decision logs, ledgers, tables, figures
presentation/          HTML deck and video script
```

Earlier development cycles (environment v2 with continuous actions, Stable-Baselines3 PPO/A2C/SAC, tabular Q-learning)
remain in the history and in `l2s/agents/`; their results used an observation that depended on unmeasured outcomes
and are not part of the final report.

## Attribution

- Developed with AI coding assistance (Claude Code) under the direction and review of the authors.
- Data: Schmidt et al., *Science* 2022, via GeneDisco (Mehrjou et al., ICLR 2022, Apache-2.0); Sanchez et al.,
  *Communications Biology* 2021; Zhu et al., *Nature Communications* 2021; STRING Mashup vectors (Cho, Berger and
  Peng, *Cell Systems* 2016); GenePT embeddings (Chen and Zou, 2024, CC BY 4.0).
- Libraries: PyTorch, NumPy, pandas, SciPy, scikit-learn, Gymnasium, Stable-Baselines3, pycma, Matplotlib.
- The fixed selection rules follow the GeneDisco acquisition functions; they are re-implemented here.
