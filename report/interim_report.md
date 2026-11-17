# Learning to Screen: interim report

*16 November 2026. Status of the CSCE 642 project before the final report. Two checks are still running (section 8).*

## 1. Summary

We train reinforcement learning (RL) policies that choose which genes to test next in a budgeted genetic screen.
We compare them with the fixed selection rules that labs use today.

The main results so far:

- **A DQN agent with k-means diversity as one of its actions beats the rule a lab would choose in advance.** On
  200 held-out test pools, it finds 0.162 of all IFN-γ hits and 0.228 of all IL-2 hits. The rule chosen on
  validation pools finds 0.152 and 0.216. Both gains are significant (95% confidence intervals above zero).
- **The agent learns an interpretable schedule.** It explores and diversifies in early rounds (random and k-means
  batches), then exploits in late rounds (UCB rules). No fixed rule can do this.
- **Against the best rule in hindsight, the agent ties on IFN-γ and is ahead on IL-2 (+0.007), but not
  significantly.** That baseline is chosen on the test pools themselves, so it favours the baseline.
- **Better gene features help more than better policies.** Adding GenePT text embeddings raised the DQN score by
  0.015 (IFN-γ) and 0.040 (IL-2). Changes of policy add 0.005 to 0.012.
- **We can explain why RL gains are small.** A hindsight oracle shows which rule would have been best in each
  round. That choice cannot be predicted from the agent's state: classifiers reach exactly chance level. So most of
  the oracle's advantage is luck, not learnable signal.
- **Policies transfer between readouts.** A policy trained on one readout loses at most 0.005 on the other.
- **On the two-readout task, PPO edges past the strongest fixed rule (+0.003, significant).** The strongest fixed
  rule mixes both readouts equally, whatever the task weight. The expected trade-off between the readouts mostly
  disappears, because IL-2 predictions also help to find IFN-γ hits.

## 2. Problem and simulator

A **CRISPR screen** switches off one gene at a time and measures a **readout**, for example the quantity of
interferon-gamma (IFN-γ) that T cells make. A **hit** is a gene in the top 5% by absolute effect.

The simulator uses the Schmidt et al. (2022) IFN-γ and IL-2 screens in primary human T cells, as packaged by
GeneDisco. When the agent selects genes, the simulator reveals the effects that the real screen measured.

| Element | Definition |
|---|---|
| Episode | One campaign: a pool of 3,000 genes, one random starting batch of 32, then 10 rounds of 32 genes |
| Genes | 15,333 genes with all features and both readouts. 70% are training genes, 30% are held out for testing |
| State | 12 scale-free numbers: round, budget left, recent hit rates, statistics of the model's predictions and uncertainty |
| Action (v1) | One rule per round: random, or UCB with β ∈ {0, 0.5, 1, 2, 4}. Optionally a 7th action: k-means diversity |
| Action (v2) | Two readouts. Continuous: exploration weight β, diversity weight, and the mix of the two readouts in the score |
| Model | Ensemble of 5 bootstrap ridge regressors on gene features, refit after every round |
| Reward | New hits in the batch ÷ all hits in the pool. The return is the fraction of hits found by the 10 chosen batches |

**How to read the scores.** The 10 chosen batches test 320 of 3,000 genes, about 10.7% of the pool. Random
selection therefore finds about 0.108 of the hits. A score of 0.16 means about 1.5 times as many hits as random.

**Evaluation.** All methods see the same 200 test pools from held-out genes, so comparisons are paired. Learned
methods use 10 training seeds. Every choice (features, hyperparameters, the "best fixed rule") was made on 50
validation pools from training genes. Differences are reported with bootstrap 95% confidence intervals over pools.

## 3. Gene features

The ridge model uses gene features to predict untested genes. The proposal used STRING network embeddings (799
dimensions). We added GenePT text embeddings (1,536 dimensions), which summarise each gene's literature with a
language model.

We chose the feature set on validation pools, using the best fixed rule as the yardstick.

| Features | Best rule, IFN-γ | Best rule, IL-2 | Mean |
|---|---|---|---|
| STRING only | 0.158 | 0.180 | 0.169 |
| GenePT only | 0.144 | 0.205 | 0.174 |
| **STRING + GenePT** | 0.157 | **0.223** | **0.190** |

The combined features help IL-2 by 0.043 and leave IFN-γ unchanged. All later results use the combined features.

For comparison, the DQN agent on STRING-only features scored 0.144 (IFN-γ) and 0.182 (IL-2). With the combined
features, it scores 0.159 and 0.222.

## 4. Single-readout results

### 4.1 Six rule actions

Test pools, 200 per readout. Learned methods: mean over 10 seeds. "Difference" is against the rule chosen on
validation pools (IFN-γ: greedy β=0; IL-2: UCB β=2).

| Method | IFN-γ | Difference [95% CI] | IL-2 | Difference [95% CI] |
|---|---|---|---|---|
| DQN | 0.159 | **+0.007 [0.002, 0.012]** | 0.222 | +0.006 [−0.002, 0.014] |
| Tabular Q-learning | 0.157 | **+0.005 [0.001, 0.010]** | 0.217 | +0.001 [−0.006, 0.008] |
| SARSA | 0.156 | +0.004 [−0.001, 0.009] | 0.214 | −0.003 |
| Thompson bandit over rules | 0.154 | +0.002 | 0.215 | −0.001 |
| Best rule in hindsight | 0.163 (k-means) | | 0.222 (greedy) | |
| Rule chosen on validation | 0.152 | 0 | 0.216 | 0 |
| Random | 0.108 | | 0.109 | |

The validation-chosen rule did poorly on test. With 50 validation pools, the gaps between rules (about 0.005) are
within noise. A learned policy avoids that brittle choice.

### 4.2 k-means diversity as a 7th action

k-means diversity was the best IFN-γ rule but was not in the agent's action set. We added it.

| | IFN-γ | IL-2 |
|---|---|---|
| DQN + k-means action | **0.162** | **0.228** |
| vs rule chosen on validation | **+0.010 [0.005, 0.016]** | **+0.012 [0.004, 0.020]** |
| vs best rule in hindsight | −0.001 [−0.005, 0.003] | +0.007 [−0.001, 0.015] |
| vs DQN with six actions | +0.004 [0.002, 0.006] | +0.007 [0.003, 0.011] |
| Tabular Q + k-means action | 0.159 | 0.218 |
| Bandit + k-means action | 0.157 | 0.214 |

The bandit gains nothing from the extra action. The gain therefore needs a policy that depends on the state.

**The learned schedule.** Share of each action by round, DQN + k-means, over all test pools and seeds:

| Readout | Round 1 | Round 10 |
|---|---|---|
| IFN-γ | k-means 35%, random 12% | k-means 4%, random 0%, UCB β=2 29% |
| IL-2 | k-means 39%, random 26% | k-means 1%, random 1%, UCB β=1 28% |

The agent explores and diversifies early, then exploits late. On IL-2, k-means alone is a poor rule (0.200), yet
using it in early rounds helps.

Figures: `report/figures/fig_core_bars.pdf`, `report/figures/fig_curves.pdf`.

### 4.3 Transfer between readouts

We trained a policy on one readout and tested it on the other, with no retraining.

| Tested on | Policy | Trained on the other readout | Trained on the same readout |
|---|---|---|---|
| IFN-γ | DQN | 0.159 | 0.159 |
| IFN-γ | Tabular Q | 0.156 | 0.157 |
| IL-2 | DQN | 0.219 | 0.222 |
| IL-2 | Tabular Q | 0.212 | 0.217 |

The loss is at most 0.005. The state features have no units, so the policy does not depend on the readout.
A fixed rule, by contrast, must be chosen again for each new screen.

Figure: `report/figures/fig_transfer.pdf`.

### 4.4 Hindsight oracle and imitation learning

The **hindsight oracle** looks at the true hits and picks the best rule in every round. No real method can do this,
so it gives a ceiling.

| | IFN-γ | IL-2 |
|---|---|---|
| Hindsight oracle (ceiling) | 0.216 | 0.281 |
| Oracle without the random rule | 0.195 | 0.261 |
| Behaviour cloning, then PPO | 0.160 | 0.213 |
| PPO from scratch | 0.159 | 0.224 |
| DQN | 0.159 | 0.222 |
| Behaviour cloning | 0.156 | 0.214 |
| Rule chosen on validation | 0.152 | 0.216 |

The full oracle often picks "random", because it sees which random draw was lucky. We therefore trained behaviour
cloning on an oracle restricted to the five model-based rules.

**Why the gap to the oracle cannot be closed.** We trained two classifiers to predict the oracle's choice from the
agent's state. Their accuracy equals the majority-class rate (0.460 and 0.473), and their balanced accuracy is
0.200, which is chance for five classes. The best rule for a round is not predictable from what the agent can see.
This is the main reason why every learned rule selector gains only a little over the fixed rules.

This finding means that one planned check failed: behaviour cloning does not beat the majority-class accuracy.

Figure: `report/figures/fig_imitation.pdf`.

## 5. Two-readout results

The agent must find hits for both readouts. Each episode has a task weight w: the reward is
w × (IFN-γ hits) + (1 − w) × (IL-2 hits). We evaluate every method at w ∈ {0, 0.25, 0.5, 0.75, 1}.

We first searched 30 fixed rules on validation pools. The best one uses β=2, diversity 1, and mixes the two
readouts 50/50 for every w. The "obvious" rule, which mixes the readouts according to w, is much worse.

| Method | Return (mean over w) | vs fixed rule chosen on validation [95% CI] |
|---|---|---|
| PPO | 0.199 | **+0.003 [0.001, 0.005]** |
| SAC | 0.198 | +0.002 [−0.001, 0.004] |
| A2C (not tuned) | 0.195 | −0.002 [−0.004, 0.001] |
| Fixed: β=2, diversity 1, 50/50 mix (chosen on validation) | 0.196 | 0 |
| Fixed: β=1, mix = task weight | 0.187 | −0.009 [−0.013, −0.006] |
| Random | 0.108 | |

PPO gains most when IL-2 carries the weight (w=0: 0.215 against 0.208). At w=1 the two tie (0.183 against 0.184).

**The trade-off largely disappears.** In the trade-off figure, the learned policies and the 50/50 rule form a tight
cluster for every w. Only the "mix = task weight" rule traces a curve, and the cluster is better at every point.
The two screens share many hits, so IL-2 predictions also help to find IFN-γ hits. Hedging between the readouts
beats specialising.

Figure: `report/figures/fig_tradeoff.pdf`.

## 6. What the results support

| Claim | Evidence |
|---|---|
| RL beats the rule a lab would pick in advance | DQN + k-means: +0.010 (IFN-γ) and +0.012 (IL-2), both significant |
| RL is more robust than any single fixed rule | The best rule changes with readout and features; DQN stays at or near the top in every setting |
| RL learns a sensible schedule | Explore and diversify early, exploit late (section 4.2) |
| Policies transfer between readouts | Loss ≤ 0.005 |
| Features limit all methods more than policies do | GenePT: +0.015 to +0.040; policies: +0.005 to +0.012 |
| The oracle gap is not learnable from this state | Oracle choice predicted at chance level |

What the results do **not** support: a significant win over the best rule chosen in hindsight, or a large gain on
the two-readout task.

## 7. Limitations

- The ridge model explains only 1–5% of the variance in effect size. Every method is capped by this.
- The simulator can reveal only genes that the original screen measured. Results cover two readouts from one study.
- 50 validation pools cannot reliably rank rules whose gaps are about 0.005.
- A2C and the tabular agents were not tuned. The DQN settings came from a sweep on STRING-only features; a sweep
  on the final features is running (section 8).
- The "best rule in hindsight" is chosen on the test pools, so it is an optimistic baseline.
- Grace runs about six times slower per step than a laptop, which limited the training budget of PPO, A2C and SAC.

## 8. Status and next steps

| Item | Status |
|---|---|
| Data, simulator, all agents, all planned experiments | Done |
| DQN re-sweep on the final features (plan rule: validation gap > 0.01 on IL-2) | Running on Grace |
| Fresh-clone reproducibility check | Running on Grace |
| README, hyperparameter record (`report/hparams.md`) | Done |
| Tag v1.0, freeze results | After the two checks |
| Final report, 5-minute video, public GitHub repository | Next |
| Shruthi's role | To be decided |

Detailed numbers, with every confidence interval, are in `report/notes.md`.

## Glossary

- **Campaign** – one full sequence of test rounds. One campaign is one RL episode.
- **CRISPR screen** – an experiment that switches off genes one at a time and measures a readout for each gene.
- **Enrichment** – a method's score divided by the random score.
- **GenePT** – gene embeddings made from text summaries of each gene with a language model.
- **Hindsight oracle** – a policy that sees the true hits and picks the best rule each round. It gives a ceiling,
  not a usable method.
- **Hit** – a gene in the top 5% of the pool by absolute effect on the readout.
- **k-means diversity** – a rule that clusters the top-scored genes and takes the best gene from each cluster, so
  the batch covers different kinds of genes.
- **Paired comparison** – two methods evaluated on the same test pools, so that differences between pools cancel.
- **Readout** – the quantity that a screen measures, here IFN-γ or IL-2 production.
- **STRING embedding** – a vector per gene, made from the network of known protein interactions.
- **UCB (upper confidence bound)** – a rule that ranks genes by predicted effect plus β times its uncertainty.
  Large β explores; β=0 is greedy.
- **Validation pools** – pools from training genes, used only to make choices. Test pools come from held-out genes.
