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
