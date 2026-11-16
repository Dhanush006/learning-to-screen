# Working notes

## Step 7: DQN validation (IFN-g, validation pools 20000+i from training genes, 50 pools)
- Chosen: lr=1e-3, target_every=1000, double=true (mean val 0.1677 over 2 seeds).
- Best fixed rule on the same pools: UCB beta=1 at 0.1673 +- 0.0071. Random: 0.1019 +- 0.0037.
- DQN ties the best rule. Gap between the best and worst of the 8 settings is 0.006, about one pool-level SE, so the choice is weakly determined.
- Chosen setting kept for IL-2 without a separate sweep (stated in the report).
