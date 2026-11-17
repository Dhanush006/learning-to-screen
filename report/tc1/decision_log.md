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
