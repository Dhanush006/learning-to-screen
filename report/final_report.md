---
title: "Learning to Screen: Reinforcement Learning for Budgeted Genetic Screens"
subtitle: "CSCE 642 Deep Reinforcement Learning, final report"
author:
  - "Dhanush Dhana Shekar (UIN 937005904)"
  - "Shruthi Venkataraman (UIN 137007875)"
date: "December 2026"
geometry: margin=1in
fontsize: 10pt
colorlinks: true
---

**Code:** GitHub link to be added before submission. **Video:** URL to be added before submission.

## Abstract

A genetic screen with a limited budget tests genes in rounds. After each round, the lab chooses the next batch from
what it has measured. We ask whether a reinforcement learning (RL) policy that sees the experimental feedback and
the remaining budget finds more hits than strong fixed acquisition rules. We simulate campaigns from the Schmidt et
al. (2022) IFN-γ and IL-2 CRISPR screens: a pool of 3,000 genes, 352 assays (an initial random batch of 32 and ten
chosen batches of 32), and a hit defined as the top 5% of the pool by absolute effect. After we repaired an
information leak in the earlier observations, no DQN controller beat a validation-tuned schedule (two random
batches, then an upper-confidence-bound rule). A follow-up cycle tested whether this reflected a limitation of
DQN: A2C (selected over REINFORCE in a short pilot; only A2C received the five-seed comparison) was initialised from
an exact clone of the schedule and fine-tuned with
the full observation. On 500 IL-2 test campaigns it found +0.37 hits per campaign more than the schedule (95% CI
−0.40 to +1.11): a gain of two or more hits is excluded, and the interval lies within our ±2-hit margin of practical
equivalence. Its clock-only and γ = 0 ablations converged almost entirely to a greedy rule and found about 0.9 fewer
hits than the schedule. On a prespecified secondary metric, the area under the discovery-versus-assays curve, A2C
exceeded the schedule (+0.0090, 95% CI 0.0060 to 0.0120); this unadjusted development result means earlier
discovery on average, not fewer assays.
A change of predictor did help: a ridge model with a nearest-neighbour residual correction found 2.2–3.2 more IL-2
hits per campaign than ridge alone, and 0.8–1.3 more on a screen that no choice had used.

## 1. Introduction

A **CRISPR screen** switches off one gene at a time and measures a **readout**, for example how much IFN-γ a T cell
makes. A **hit** is a gene whose loss changes the readout strongly. When the readout is expensive, a lab tests
genes in rounds and chooses each batch from the results so far. This sequential choice under a fixed budget is a
natural RL problem.

A fixed acquisition rule is already adaptive in one sense: it refits its prediction model after each batch. The
open question is whether *changing the rule* in response to the campaign adds value. GeneDisco [1] found that no
single rule wins on every screen and named long-horizon acquisition as an open problem. Our earlier project cycle
reported modest gains of DQN over fixed rules. A review of that work found that the policy observations used
information derived from unmeasured outcomes. This report describes the corrected cycle: we repaired the
information boundary, added two non-RL improvements as fair competitors, and tested three matched RL controllers
that separate the value of feedback from the value of planning.

## 2. Related work

GeneDisco [1] provides the screens and the acquisition baselines that we re-implement. The Schmidt et al. screens
[2] measure cytokine production after CRISPR knockouts in primary human T cells. BioDiscoveryAgent [3] uses a
language-model agent on the same screens without training; DiscoBAX [4] selects strong and diverse interventions
with a hand-designed objective. Probability-of-hit acquisition [5] ranks genes by the chance of passing a hit
threshold; our ensemble hit-ranking estimate is a coarse version for a pool-relative threshold. Efficient
non-myopic search [6] optimises discoveries under a remaining budget and is the main rationale for an RL controller.
MetaBO [7] and deep adaptive design [8] learn acquisition policies from histories. Learning active learning with RL
[9, 10] is the closest family of methods. Gene features come from STRING network embeddings [11] and GenePT text
embeddings [12]. The controller is DQN [13] with the double Q-learning target [14]; earlier cycles also used PPO
through Stable-Baselines3 [15].

## 3. Problem and simulator

| Element | Definition |
|---|---|
| Episode | One campaign: a pool of 3,000 genes; one common random batch of 32; then 10 chosen batches of 32. Total cost 352 assays, of which 320 are chosen by the policy. Results of a batch become available only after the whole batch is selected. |
| Hit (evaluator only) | \|effect\| $\geq$ the pool's 95th percentile of \|effect\| (ties included, so about 150 hits per pool) |
| Model | Bootstrap ensemble (5 members) of ridge regression on gene features, refit after each batch, using measured genes only |
| Actions | One of 8 batch proposals: random; UCB \|μ\| + βσ with β $\in$ {0, 0.5, 1, 2, 4}; k-means diversity; local k=16 neighbourhood expansion |
| Observation | Legal summaries only: round and budget; proxy-hit rates (measured \|y\| above a threshold fixed on training genes); model statistics; prediction error before measurement; neighbour support; score and redundancy of each proposal |
| Reward | New hits in the batch ÷ hits in the pool. Return = fraction of hits found by the 320 chosen assays. γ = 1. |

**Information boundary.** The pool-relative hit cutoff depends on every outcome in the pool, including unmeasured
ones. The earlier observations exposed true hit rates and the recovered-hit fraction, which a real lab cannot know.
Now these quantities feed only rewards and metrics. A test changes only unmeasured outcomes and checks that the
observation, every proposal, the DQN action and the online update of the bandit stay identical. The same test
detects the leak in the old observation.

## 4. Methods and protocol

**Predictors.** We compared ridge, a similarity-weighted k-nearest-neighbour (kNN) mean of measured genes, and a
**hybrid**: the ridge prediction plus a shrunken, similarity-weighted mean of the neighbours' honest (cross-fitted)
residuals, Σwr / (Σw + 2). The correction fades when neighbours are few or far.

**Fixed portfolio.** Six rules, k-means diversity, most-uncertain, a hit-ranking estimate, local expansion, a
Thompson bandit that learns from observable proxy hits, and 18 schedules (random or k-means for 2/4/6 rounds, then
greedy, UCB β=1 or UCB β=2).

**Controllers.** Double DQN (two layers of 64 units, Huber loss, AdamW, learning rate 10⁻³, target update every
1,000 transitions, replay 50,000, ε from 1 to 0.05 over half of training, reward scale ×100). Three matched
variants use the same actions, model, optimiser, episodes and seeds: **full state** with γ = 1; **round-only**,
which sees only the clock and the budget; and **myopic**, with the full state and γ = 0.

**Splits and selection.** Genes are split into training (6,900), validation (3,833) and test (4,600) sets. Policies
train on training genes. Every choice (predictor, action set, baseline rule and schedule, training horizon) used
100 validation campaigns. The test genes were inspected in earlier cycles, so the test pools are *development
evidence*. Two GeneDisco screens never used in this project, Sanchez et al. (tau, neurons) and Zhu et al.
(SARS-CoV-2 host factors), were reserved and evaluated once with frozen choices. Their proxy threshold comes from a
separate 10% calibration subset.

**Statistics.** All methods run on the same pools. Effects are mean differences in hits per campaign, with a
crossed bootstrap that resamples pools (paired) and training seeds. Before the pilots we fixed +1 hit per campaign
(+0.0067 recall) as a useful signal and +2 hits as a stronger target.

**Simulator.** The final stages run on a batched PyTorch simulator on A100 GPUs: a precomputed gene×gene Gram matrix
turns each model refit into a gather. It matches the NumPy reference on average (37.49 against 37.46 hits on 100
pools), but float32 tie-breaks change individual trajectories, so the two backends are never paired.

## 5. Results

### 5.1 The hybrid predictor improves every acquisition rule

On 100 validation campaigns, the hybrid with k=16 found 4.1–4.3 more IL-2 hits than ridge under the same rule, and
it was the only variant that also improved IL-2 top-32 precision on fixed prefixes (0.118 against 0.101).
Figure 1 shows the validation comparison. At the frozen assessment, with the same schedule and rule:

| Hybrid − ridge (extra hits, 95% CI) | Schedule | UCB β=1 |
|---|---|---|
| IL-2 test | **+2.21 [1.15, 3.24]** | **+3.18 [1.99, 4.39]** |
| IFN-γ test | +0.40 [−0.29, 1.11] | +0.83 [−0.15, 1.81] |
| tau screen (reserved) | **+0.77 [0.20, 1.35]** | **+1.28 [0.66, 1.93]** |
| SARS-CoV-2 screen (reserved) | +0.42 [−0.17, 1.02] | +0.63 [−0.05, 1.35] |

All eight differences are positive; four are significant, including both on the reserved tau screen.

![Extra hits of kNN and hybrid predictors over ridge under the same acquisition (validation, 95% CI).](tc1/figures/fig_predictors.pdf){width=85%}

### 5.2 A simple schedule is the strongest fixed baseline

On validation, "random for two rounds, then UCB" beat every single rule: 38.55 IL-2 hits (best single rule 37.81)
and 24.57 IFN-γ hits (best single rule 23.99). The hit-ranking estimate (35.50 IL-2 hits) was below plain UCB, so
it was not added to the action set. The ensemble's 2σ intervals covered only 19–38% of outcomes, so the ensemble
spread is a heuristic, not a calibrated probability.

### 5.3 RL controllers do not beat the schedule

| Validation, 3 seeds | 1,000 episodes: vs schedule | 4,000 episodes: hits | 4,000 episodes: vs schedule |
|---|---|---|---|
| IL-2 full state, γ=1 | −1.07 [−2.89, +0.72] | 37.86 | −0.69 [−2.66, +1.21] |
| IL-2 myopic, γ=0 | −0.97 [−2.80, +0.83] | 38.13 | −0.42 [−2.25, +1.39] |
| IL-2 round-only | −1.49 [−3.80, +0.70] | 37.07 | −1.48 [−3.72, +0.68] |
| IFN-γ full state | — | 22.95 | −1.62 [−3.07, −0.23] |

The 1,000-episode pilot failed the +1-hit rule. Because its learning curves still rose slightly, we declared one
matched 4,000-episode check before running it; the curves then plateaued and the conclusion did not change. Full
state against round-only: +0.79 [−1.43, +2.79]. Full state against myopic: −0.28 [−2.38, +1.73].

### 5.4 Final assessment

| Hits vs schedule (95% CI) | IL-2 test | IFN-γ test | tau (reserved) | SARS-CoV-2 (reserved) |
|---|---|---|---|---|
| Schedule (hits per campaign) | 36.18 | 24.43 | 19.91 | 17.91 |
| DQN full state, 3 seeds | +0.39 [−1.08, 1.80] | −0.04 [−0.89, 0.87] | −1.22 [−3.60, 0.54] | −0.81 [−1.95, 0.33] |
| DQN myopic, 3 seeds | −0.28 [−1.71, 1.21] | — | +0.31 [−0.44, 1.06] | −0.06 [−0.71, 0.59] |
| DQN round-only, 3 seeds | −1.59 [−3.19, −0.02] | — | +0.49 [−0.31, 1.23] | +0.16 [−0.55, 0.86] |
| Best rule chosen on validation | −0.93 [−2.64, 0.72] | −0.40 [−1.47, 0.65] | +0.43 [−0.37, 1.20] | +0.11 [−0.64, 0.80] |
| UCB β=1 | −1.15 [−2.78, 0.46] | +0.03 [−1.09, 1.12] | +0.85 [0.09, 1.60] | +0.26 [−0.49, 0.98] |
| Thompson bandit, proxy feedback | −2.09 [−3.66, −0.56] | −0.20 [−1.15, 0.75] | — | — |
| Random | −19.91 | −8.20 | −4.09 | −2.34 |

Total cost is 352 assays per campaign. With the schedule, the 352 assays recover 25.1% of IL-2 hits (precision
0.107) and 17.3% of IFN-γ hits; random selection recovers 11.8% and 11.9%. Figure 2 shows the differences and
Figure 3 the IL-2 acquisition curves.

![Final assessment: hits per campaign relative to the schedule (95% CI). Blue: DQN variants. Random is omitted (see table).](tc1/figures/fig_final_vs_schedule.pdf){width=100%}

![IL-2 test pools: fraction of all hits found against assays used.](tc1/figures/fig_curves_il2_test.pdf){width=55%}

### 5.5 Two-readout task (secondary, corrected)

Each campaign has a task weight w; the reward is w × (IFN-γ recall) + (1 − w) × (IL-2 recall), evaluated at
w $\in$ {0, 0.25, 0.5, 0.75, 1}. The action sets an exploration weight β, a diversity weight, and the mix of the two
readouts in the selection score. We fixed the ranking defect at zero diversity and re-ran all 30 fixed rules and
random selection on the batched simulator (values below are task-weighted returns × 150, about hits per campaign).

- The rule chosen on validation (β = 0, diversity 1, readouts mixed 50/50 for every w) scores 30.84 on test
  pools, against 16.25 for random; the best rule in hindsight scores 31.40.
- Holding β and diversity fixed, a 50/50 mix beat "mix = task weight" in 15 of 15 settings (13 significant;
  +0.3 to +1.4 per campaign). IL-2 predictions help to find IFN-γ hits, so hedging between the readouts is
  better than specialising, and the expected trade-off between them largely disappears.
- We did not retrain PPO, A2C or SAC on the corrected task; their earlier numbers are withdrawn (Section 6).

### 5.6 Compute

All final stages ran on A100 GPUs: about 1.6 GPU run-hours in total, including 57,640 DQN training episodes
(cap: 80,000 episodes or 20 run-hours). The batched simulator made this possible: the 31 two-readout runs took
0.20 GPU run-hours, whereas the same work on CPU had used 15.0 CPU run-hours with only 18 of 31 runs finished.
Ledger: `report/targeted_cycle_plan.md`.

## 6. Follow-up: can policy-gradient learners improve on the schedule? (TC2)

**Question (frozen before any pilot, `report/tc2/plan.md`).** On IL-2 campaigns, can an on-policy learner
initialised from the successful schedule improve final hit discovery over it, with predictor, information, actions
and the 352-assay budget fixed? The controller chooses one of the same 8 rules per round from the legal summary
observation; this is partially observed sequential design, and the summary is not a proven sufficient belief state.

**Why these algorithms.** The action space is small and discrete, so REINFORCE (Monte Carlo policy gradient with a
learned baseline) and A2C (one-step TD actor-critic) are the natural alternatives to DQN. Value or policy
iteration would need a tractable transition model, and DDPG targets continuous actions.

**Methods.** Categorical actor and separate critic (2 × 64); 16 parallel training campaigns per update (160
transitions); detached advantages standardised per update; entropy 0.01; gradient clip 1.0; reward × 100; γ = 1
(γ = 0 for the myopic ablation). A clone of the schedule was fitted to 200 training campaigns with clock-only
inputs and an ε-soft target (0.9 teacher + 0.1 uniform); its greedy actions reproduced the schedule in all 10
rounds on 50 validation campaigns, with identical genes and returns. Tests check the information boundary for both
actors, the action mapping, terminal masks, detached advantages and a two-step toy delayed-reward problem. In the
toy, a one-step TD critic could not credit the delayed reward while the observation omitted the first action, and
could once that action was observed. This statement concerns the toy's observation representation only.

**Pilot (validation, 16 runs, 1,000 episodes).** Mean incremental hits over initialisations and seeds: A2C lr 3e-4
37.80, REINFORCE lr 1e-3 37.78, A2C lr 1e-3 37.60, REINFORCE lr 3e-4 37.48. By the frozen rule A2C lr 3e-4 was
selected; the 0.02-hit margin means this is not evidence that A2C is better. Clone initialisation beat scratch in
every cell.

**Main comparison (A2C, 5 seeds × 4,000 episodes, 250 updates per run; IL-2 test, 500 paired campaigns).**

| Method | Incremental hits | Total hits (of 150) | Recall | Hits per assay (÷ 352) | AUC of recall vs assays |
|---|---|---|---|---|---|
| Schedule (= greedy clone) | 36.77 | 38.32 | 0.255 | 0.109 | 0.126 |
| Warm full, γ = 1 (primary) | 37.14 | 38.69 | 0.258 | 0.110 | 0.135 |
| Scratch full | 35.69 | 37.23 | 0.248 | 0.106 | 0.130 |
| Warm clock-only | 35.89 | 37.44 | 0.250 | 0.106 | 0.130 |
| Warm myopic, γ = 0 | 35.90 | 37.45 | 0.250 | 0.106 | 0.130 |
| Random | 16.19 | 17.74 | 0.118 | 0.050 | 0.064 |

| Contrast (incremental hits, 95% CI) | Estimate | Reading |
|---|---|---|
| **Warm full − schedule (primary)** | **+0.37 [−0.40, 1.11]** | excludes a gain of $\geq$ 2 hits; inside the ±2 equivalence margin |
| Warm full − frozen clone (RL fine-tuning) | +0.37 [−0.40, 1.11] | identical to the primary, because the greedy clone equals the schedule |
| Warm full − scratch full (initialisation) | +1.45 [0.63, 2.24] | positive (exploratory) |
| Warm full − warm clock (access to feedback) | +1.24 [0.53, 1.97] | positive (exploratory) |
| Warm full − warm myopic (delayed returns) | +1.24 [0.52, 1.97] | positive (exploratory) |
| Warm full − random | +20.95 [20.14, 21.72] | end-to-end benefit, not an RL contribution |

Per-seed primary differences were all small and positive (+0.29 to +0.45). Secondary contrasts are exploratory and
unadjusted. The clock-only ablation chose UCB β = 1 in all 25,000 evaluation decisions (5 seeds × 500 campaigns ×
10 rounds). The myopic ablation did the same except for one random choice (seed 13, pool 5154, decision round 2), so
the two ablations are nearly equivalent policies (35.89 and 35.90 hits), not two independent confirmations. Both
are about 0.9 hits below the schedule, while warm full kept early random exploration (58% of round-1 and 19% of
round-2 campaigns) and otherwise used UCB β = 1. Within this setup, removing the full observation or the delayed
return during fine-tuning led A2C away from the schedule's early exploration. This does not show that feedback or
long-horizon planning generally improve screening, and it does not isolate what information a deployed actor
needs: the clock mask applies to both the actor and the critic. For a given round the masked next input is the
same whatever action was taken, so the one-step bootstrap target cannot reflect the different delayed consequences
of exploring and exploiting. This is a limitation of the tested representation and TD estimator, not a claim that
a critic must observe earlier actions; histories can also be distinguished through their consequences or other
sufficient information.

**Secondary: earlier discovery.** On the prespecified discovery-curve metric (per-campaign trapezoidal area under
total-hit recall over assays 32, 64, …, 352, divided by 320; crossed bootstrap, 4,000 replicates), schedule-initialised
A2C was higher than the schedule: 0.1350 against 0.1260, difference +0.0090 [0.0060, 0.0120] (per seed +0.0085 to
+0.0094). The area is 7.1% larger; this is not 7.1% fewer assays. Averaged over the assay range it equals about 1.35
more discovered hits (each pool holds 150 hits). As a descriptive illustration, after 96 assays the schedule had found
4.76 hits (it has used only random batches by then) and warm full 8.12 (Figure 6). The result is secondary,
unadjusted and on development data, and the schedule was tuned for final yield, so it does not show superiority over
schedules optimised for early discovery. In short: schedule-initialised A2C improved the prespecified secondary
discovery-curve metric relative to the final-yield-tuned schedule, with practically equivalent final yield.

**Transfer (known screens, 200 campaigns, policies unchanged, vs the same IL-2 schedule).** IFN-γ +0.48
[−0.44, 1.39] (also +0.18 [−0.73, 1.11] vs the stronger native IFN-γ schedule); tau +0.87 [0.21, 1.55]; SARS-CoV-2
−0.17 [−0.86, 0.51]. These screens were evaluated in TC1 and tau's threshold uses its calibration labels, so these
are follow-up results, not untouched tests.

**Compute.** 96,732 training campaign-equivalents and 1.17 GPU run-hours (cap 100,000 and 6), all runs complete
(`report/tc2/compute_ledger.csv`).

![TC2 contrasts on IL-2 test pools (95% CI); dashed lines mark the ±2-hit margin.](tc2/figures/fig_tc2_contrasts.pdf){width=70%}

![Learning diagnostics: training return, entropy, and the greedy warm-full action share by round.](tc2/figures/fig_learning_diagnostics.pdf){width=100%}

![Mean total hits discovered against assays on 500 IL-2 test campaigns (descriptive; learned methods averaged over five seeds).](tc2/figures/fig_discovery_curve.pdf){width=60%}

## 7. Corrections to earlier claims

- The earlier DQN gains (for example +0.010 recall over the validation-chosen rule) used observations that depend on
  unmeasured outcomes. We do not combine them with the corrected results; they remain historical in the repository.
- The "oracle" that picks the best rule each round with hidden hits is a **privileged myopic reference**, not an
  upper bound on finite-horizon return. Failure to imitate its choices does not prove that its gap is unlearnable.
- The earlier STRING-only versus STRING+GenePT DQN comparison used different gene sets and pool counts; it is not a
  clean feature effect. The narrower evidence is the common-gene validation comparison of fixed rules.
- Similar scores after transfer between two related cytokine readouts are not evidence of generalisation to
  arbitrary screens. The reserved-screen results above are the relevant test, and there the learned policies were
  not better than simple rules.
- The TC1 DQN contrasts full-state − clock-only (+0.79) and full-state − myopic (−0.28) are **validation**
  comparisons (100 validation campaigns, 3 seeds); TC1 did not compute them on test pools.
- An earlier TC2 draft and TC2 decision-log entry 16 called the clock-only and myopic campaigns identical; they differ
  in one decision out of 25,000 (Section 6).
- The earlier two-readout results used a selection branch that reversed rankings at zero diversity; the corrected
  analysis is in Section 5.5. Earlier PPO, A2C and SAC two-readout numbers are withdrawn.

## 8. Discussion

| Finding | Evidence | Status |
|---|---|---|
| 1. Predictor improvement (hybrid vs ridge, same rule) | +2.2 to +3.2 IL-2 test hits; +0.8 to +1.3 on tau | supported |
| 2. End-to-end benefit over random | schedule +20.6 [19.8, 21.4] IL-2 test hits | supported (not an RL result) |
| 3. Reproducing a good strategy by imitation | clone = schedule in all rounds; identical genes | supported (imitation, not RL discovery) |
| 4. RL improvement over the schedule (primary) | A2C warm full +0.37 [−0.40, 1.11]; DQN (TC1) +0.39 [−1.08, 1.80] | not shown; a $\geq$ 2-hit gain is excluded for A2C |
| 4a. Feedback / delayed returns (ablations) | clock-only and myopic A2C nearly identical, about 0.9 below the schedule | within this setup they kept early exploration during fine-tuning; not general evidence, no gain beyond the schedule |
| 5. Earlier discovery (secondary) | AUC +0.0090 [0.0060, 0.0120]; about 1.35 hits averaged over the assay range | secondary, unadjusted, development data; not fewer assays |

**What works.** Local evidence in the predictor, a short random warm-up before UCB, and imitation of that schedule.

**What did not improve.** Neither DQN (TC1, three seeds) nor A2C (TC2, five seeds) learned a controller clearly
better than the schedule in final yield; REINFORCE was only pilot-tested (1,000 episodes, two seeds per cell).
These results concern this action set, observation and training budget; they do not show that RL cannot help. With this 8-rule action set and this summary observation, the schedule is close to what these learners
can reach; there is no guarantee that a learnable advantage exists in this action space. Privileged single-step
deviations in hindsight beat the schedule's action by 5–12 hits on training campaigns, but that spread reflects
outcomes the policy cannot observe.

**Remaining uncertainty.** Five training seeds per condition; one study's IL-2 screen for training; test genes and
both extra screens were inspected before; pools overlap within one gene universe, so they are conditional
simulator replications, not independent screens; offline screen replay is not prospective validation.

**Objective status: partially met.** We built a corrected, reproducible environment, compared three RL learning
mechanisms fairly against strong rules, and established a predictor contribution. RL superiority was not shown.

## 9. Individual roles

To be completed by the authors.

## 10. Reproduction

TC2: `report/tc2/plan.md`, `decision_log.md`, `compute_ledger.csv`, `tables/`, `configs/tc2/`, `configs/jobs/tc2/`.
All runs, configs, seeds and gene manifests are in the repository (`README.md`, `configs/tc1/`,
`configs/jobs/tc1/`, `data/manifests/`). The decision log `report/tc1/decision_log.md` lists every choice with
its evidence. `scripts/tc1_final_analysis.py` rebuilds the results table and figures from saved runs.

## References

[1] A. Mehrjou et al. GeneDisco: A benchmark for experimental design in drug discovery. ICLR, 2022.
[2] R. Schmidt et al. CRISPR activation and interference screens decode stimulation responses in primary human
T cells. Science, 2022.
[3] Y. Roohani et al. BioDiscoveryAgent: An AI agent for designing genetic perturbation experiments. ICLR, 2025.
[4] C. Lyle et al. DiscoBAX: Discovery of optimal intervention sets in genomic experiment design. ICML, 2023.
[5] Rubbi et al. Probability-of-hit acquisition (title as listed in the proceedings). ICML, PMLR volume 306, 2026.
https://proceedings.mlr.press/v306/rubbi26a.html
[6] S. Jiang et al. Efficient nonmyopic active search. ICML, 2017.
[7] M. Volpp et al. Meta-learning acquisition functions for transfer learning in Bayesian optimization. ICLR, 2020.
[8] A. Foster et al. Deep adaptive design: Amortizing sequential Bayesian experimental design. ICML, 2021.
[9] K. Konyushkova, R. Sznitman, P. Fua. Learning active learning from data. NeurIPS, 2017.
[10] M. Fang, Y. Li, T. Cohn. Learning how to active learn: A deep reinforcement learning approach. EMNLP, 2017.
[11] H. Cho, B. Berger, J. Peng. Compact integration of multi-network topology for functional analysis of genes.
Cell Systems, 2016.
[12] Y. Chen, J. Zou. GenePT: A simple but effective foundation model for genes and cells built from ChatGPT.
bioRxiv, 2023.
[13] V. Mnih et al. Human-level control through deep reinforcement learning. Nature, 2015.
[14] H. van Hasselt, A. Guez, D. Silver. Deep reinforcement learning with double Q-learning. AAAI, 2016.
[15] A. Raffin et al. Stable-Baselines3: Reliable reinforcement learning implementations. JMLR, 2021.
