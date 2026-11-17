# Working notes

## Step 7: DQN validation (IFN-g, validation pools 20000+i from training genes, 50 pools)
- Chosen: lr=1e-3, target_every=1000, double=true (mean val 0.1677 over 2 seeds).
- Best fixed rule on the same pools: UCB beta=1 at 0.1673 +- 0.0071. Random: 0.1019 +- 0.0037.
- DQN ties the best rule. Gap between the best and worst of the 8 settings is 0.006, about one pool-level SE, so the choice is weakly determined.
- Chosen setting kept for IL-2 without a separate sweep (stated in the report).

## Step 7b-8 results (features = STRING + GenePT, λ=3000, 200 paired test pools)
- Core table with paired CIs: report/paired_core_both.csv. Baseline = validation-chosen rule (IFN-γ greedy β=0, IL-2 UCB β=2).
- IFN-γ: DQN 0.159 (+0.007 [0.002, 0.012] vs validation-chosen rule), tabQ +0.005 [0.001, 0.010]. Best rule in hindsight on test is k-means 0.163 (not in the RL action set).
- IL-2: DQN 0.222 (+0.006 [-0.002, 0.014]); greedy 0.222 is best in hindsight.
- Lesson: 50 validation pools cannot rank rules whose gaps are ~0.005; a learned rule-selector is more robust than validation picking.
- GenePT gain vs STRING-only (DQN): IFN-γ 0.144 -> 0.159, IL-2 0.182 -> 0.222.
- v2 fixed rules: best on validation is β=2, div=1, w_sel=0.5 (test 0.196). All top rules mix readouts 50/50 regardless of w_task; IL-2 predictions help find IFN-γ hits (at w=1: 0.184 vs ~0.16 for IFN-γ-only scoring).

## Step 10: transfer (no retraining), 10 source seeds, 200 test pools
- Tested on IFN-γ: DQN transferred from IL-2 0.1586 vs trained on IFN-γ 0.1587; tabQ 0.1562 vs 0.1574.
- Tested on IL-2: DQN transferred from IFN-γ 0.2190 vs 0.2217; tabQ 0.2118 vs 0.2172.
- Loss ≤ 0.005. Scale-free state features make the rule-selection policy readout-agnostic.

## Step 11 note: demonstration oracle
- Full hindsight oracle chose "random" in 35% (IFN-γ) / 24% (IL-2) of rounds: a lucky random draw no policy can foresee.
- BC demonstrations therefore come from the oracle restricted to the five model-based rules (train return 0.201 / 0.265).
- The unrestricted oracle is still reported as the ceiling.

## Step 11: imitation (200 test pools; learned = mean ± SE over 10 seeds)
| | IFN-γ | IL-2 |
|---|---|---|
| full hindsight oracle (ceiling) | 0.216 | 0.281 |
| oracle without random | 0.195 | 0.261 |
| BC + PPO fine-tune | 0.160 ± 0.001 | 0.213 ± 0.001 |
| PPO from scratch (v1) | 0.159 ± 0.001 | 0.224 ± 0.001 |
| DQN | 0.159 ± 0.001 | 0.222 ± 0.001 |
| BC | 0.156 ± 0.001 | 0.214 ± 0.001 |
| validation-chosen rule | 0.152 | 0.216 |

- Plan Done-when "BC accuracy > majority class" FAILS: BC val accuracy 0.24 (class-weighted) vs majority 0.45.
- Diagnosis: the oracle's choice is not predictable from the state. Logistic regression and boosted trees, split by
  campaign, reach exactly the majority accuracy (0.460 / 0.473) and balanced accuracy 0.200 = chance (5 classes).
- Interpretation: which rule's batch holds more true hits in a round is mostly luck given these features. The oracle
  gap (0.195 vs 0.159) is not learnable from the observed state. This explains why every learned rule-selector ties
  the rules, and why imitation adds little.

## k-means as a 7th action (core_k; 10 seeds; 200 paired test pools)
| | IFN-γ | IL-2 |
|---|---|---|
| DQN + k-means action | 0.1624 ± 0.0010 | 0.2282 ± 0.0015 |
| vs validation-chosen rule | +0.010 [0.005, 0.016] | +0.012 [0.004, 0.020] |
| vs best rule in hindsight | -0.001 [-0.005, 0.003] (k-means) | +0.007 [-0.001, 0.015] (greedy) |
| vs 6-action DQN | +0.004 [0.002, 0.006] | +0.007 [0.003, 0.011] |
| bandit with the same 7 actions | 0.157 | 0.214 |
| tabular Q with the same 7 actions | 0.159 | 0.218 |
- Learned schedule (action share by round): early rounds use random + k-means (IFN-γ: k-means 35% at round 1 -> 4% at round 10; IL-2: random 26% -> 1%, k-means 39% -> 1%); late rounds use UCB β=1-4. Explore/diversify early, exploit late.
- k-means alone is poor on IL-2 (0.200), yet DQN gains by using it early only. The win comes from within-campaign switching, which no fixed rule and no context-free bandit can do.
- "Best in hindsight" is the max over 8 rules chosen on the test pools themselves, so it is optimistically biased.

## Step 9: two-readout task (core_v2; 10 seeds; 200 test pools x 5 task weights)
| | return | vs val-chosen rule | vs best rule in hindsight |
|---|---|---|---|
| PPO | 0.1991 ± 0.0007 | +0.003 [0.001, 0.005] | +0.001 [-0.002, 0.003] |
| SAC | 0.1977 ± 0.0005 | +0.002 [-0.001, 0.004] | -0.001 [-0.003, 0.002] |
| A2C (not tuned) | 0.1946 ± 0.0008 | -0.002 [-0.004, 0.001] | -0.004 [-0.006, -0.001] |
| fixed β=2, div=1, 50/50 (val-chosen) | 0.1961 | 0 | -0.002 |
| fixed β=1, mix = task weight | 0.1867 | -0.009 [-0.013, -0.006] | |
| random | 0.1084 | | |
- Best v2 rule in hindsight: β=0.5, div=1, 50/50 (0.1983).
- PPO's gain is where IL-2 carries the weight: w=0 0.215 vs 0.208 for the val-chosen rule; at w=1 they tie (0.183 vs 0.184).
- Trade-off figure: learned policies and the 50/50 rule form a tight cluster for every w; only "mix = task weight"
  traces a curve, and the cluster dominates it at every w. The readouts share enough signal that hedging beats
  specialising, so the expected trade-off largely disappears.

## Step 12: fresh-clone reproducibility check (Grace job 20563797)
- Fresh `git clone`, new conda env, data downloaded by `scripts/download_data.sh` only (2.0 GB), caches rebuilt.
- Same gene counts and sanity-check genes; 36/36 tests pass (L2S_SPEED_FACTOR=6); smoke run passes.
- Reference numbers reproduced exactly on 200 test pools (IFN-γ): random 0.1082, UCB β=1 0.1571.
