# Hyperparameters

## Targeted cycle 1 (final results)

All choices were made on validation campaigns drawn from the validation genes; see `report/tc1/decision_log.md`.

| Setting | Values tried | Chosen | Rule |
|---|---|---|---|
| predictor | ridge; kNN k=16, 64; hybrid k=16, 64 (shrink 2, one setting) | hybrid k=16 | only variant that improved both IL-2 top-32 precision and IL-2 campaign yield |
| surrogate λ | 3000 (from cycle 1, not re-tuned) | 3000 | fixed |
| added proposals | hit-ranking estimate, local k=16 | local k=16 | hit-ranking below UCB β=1 on both readouts |
| deployable baseline | 9 rules, most-uncertain, proxy bandit, 18 schedules | IL-2: random×2 then UCB β=1; IFN-γ: random×2 then UCB β=2 | best validation yield per readout |
| DQN training configuration | one preselected configuration from cycle 1 (lr 1e-3, target every 1,000, double, 64-64, reward ×100, replay 50k, batch 64) | same for all controllers | not re-tuned (prompt rule: one configuration) |
| DQN horizon | 1,000 (pilot); 4,000 (declared matched check) | 4,000 for the final assessment | curves plateaued by 4,000 |
| controller variants | full state γ=1; round-only γ=1; full state γ=0 | none selected (no variant beat the schedule) | +1-hit rule |

## Earlier cycles (historical, schema 1)


Rule for every choice: highest mean return on **validation pools** (pool seeds 20000+i, drawn from the 70% training
genes). Test pools (5000+i, held-out genes) were never used to choose anything. Pool-level SE on 50 validation pools
is about 0.007, so differences below about 0.005 are within noise; the report says so where it matters.

## Fixed by design (not tuned)

| setting | value | reason |
|---|---|---|
| pool size, rounds, batch | 3000 genes, T=10, B=32 | proposal; matches the prototype |
| hit definition | top 5% by \|effect\| within the pool | GeneDisco convention |
| surrogate ensemble | 5 bootstrap members | prototype |
| discount γ | 1.0 | finite horizon; return = fraction of hits found |
| test / validation pools | 200 / 50 | revision 2026-11-16 |
| tabular Q / SARSA | 3000 episodes, ε 1→0.05 over half of training, α = max(0.05, 1/N(s,a)), state = (round, last-batch hit-rate bucket) | prototype; not swept |
| network size (all deep agents) | 2 hidden layers of 64 | small state (12-17 dims); not swept |
| A2C | lr 7e-4, n_steps 10 (one episode per update), no entropy bonus | SB3 defaults; **not swept** (time) |
| BC | 2000 oracle episodes, 50 epochs, lr 1e-3, class-weighted cross-entropy | not swept |
| BC + PPO fine-tune | lr 1e-4, 50k steps | lower lr to keep the BC initialisation |
| reward scale for deep agents | ×100 (rewards are about 0.01 per step) | keeps the Huber loss / SAC entropy balance well conditioned; does not change the optimal policy |

## Feature-set gate (Step 7b)

Gene set: 15,333 genes with STRING, GenePT and both screens. Decision on validation pools only (50 pools, 20000+i, training genes). Pool-level SE about 0.007.

### Surrogate λ per feature set (UCB β=1, validation return)

| features | λ=300 | 1000 | 3000 | 10000 | chosen |
|---|---|---|---|---|---|
| string (IFN-γ / IL-2) | 0.158 / 0.169 | 0.157 / 0.180 | 0.150 / 0.179 | 0.148 / 0.179 | 1000 |
| genept | 0.130 / 0.147 | 0.131 / 0.165 | 0.130 / 0.184 | 0.138 / 0.191 | 10000 (30000 also tried: worse) |
| both | 0.154 / 0.203 | 0.149 / 0.208 | 0.153 / 0.205 | 0.145 / 0.206 | 3000 (flat 300-3000; kept default) |

### Best of six rules per feature set (validation)

| features, λ | IFN-γ | IL-2 | mean |
|---|---|---|---|
| both, 3000 | 0.157 (greedy β=0) | 0.223 (UCB β=2) | **0.190** <- chosen |
| genept, 10000 | 0.144 | 0.205 | 0.174 |
| genept, 30000 | 0.145 | 0.197 | 0.171 |
| string, 1000 | 0.158 | 0.180 | 0.169 |

Decision: features = both (STRING + GenePT, each block weighted to half the kernel), λ = 3000.
Validation-chosen best fixed rule: IFN-γ greedy β=0 (rule-1); IL-2 UCB β=2 (rule-4).
Caveat: the max over six rules on the same 50 pools is slightly optimistic, equally for every feature set.

## hparam_dqn

Rule: highest mean validation return (validation pools 20000+i drawn from training genes; 2 seeds per setting). 8 settings tried.

|     lr |   target_every | double   |   mean |     se |   count | selected   |
|-------:|---------------:|:---------|-------:|-------:|--------:|:-----------|
| 0.001  |           1000 | True     | 0.1677 | 0.0002 |       2 | <-- chosen |
| 0.001  |            250 | True     | 0.1675 | 0.0016 |       2 |            |
| 0.001  |            250 | False    | 0.1661 | 0.0046 |       2 |            |
| 0.0003 |            250 | True     | 0.1657 | 0.0027 |       2 |            |
| 0.0003 |            250 | False    | 0.1649 | 0.0035 |       2 |            |
| 0.0003 |           1000 | False    | 0.1634 | 0.0009 |       2 |            |
| 0.0003 |           1000 | True     | 0.162  | 0.0004 |       2 |            |
| 0.001  |           1000 | False    | 0.1617 | 0.0047 |       2 |            |

## hparam_ppo

Rule: highest mean validation return (validation pools 20000+i drawn from training genes; 1 seeds per setting). 7 settings tried.

|   learning_rate |   ent_coef |   n_steps |   mean |       se |   count | selected   |
|----------------:|-----------:|----------:|-------:|---------:|--------:|:-----------|
|          0.0003 |       0.01 |      2048 | 0.1982 | nan      |       1 | <-- chosen |
|          0.0003 |       0    |      2048 | 0.197  |   0.0022 |       2 |            |
|          0.0003 |       0    |      1024 | 0.1968 |   0.0001 |       2 |            |
|          0.0001 |       0    |      1024 | 0.1957 | nan      |       1 |            |
|          0.0001 |       0.01 |      1024 | 0.1956 |   0.0014 |       2 |            |
|          0.0003 |       0.01 |      1024 | 0.1945 |   0.0013 |       2 |            |
|          0.0001 |       0.01 |      2048 | 0.1927 |   0.0017 |       2 |            |

Chosen: learning_rate=3e-4, ent_coef=0, n_steps=2048. Four runs hit the 3 h limit; the selection was restricted to
settings with both seeds complete, so a single-seed setting cannot win by luck. All complete settings lie within
0.004 of each other (about one pool-level SE). Best two-readout fixed rule on the same validation pools: 0.1995.

## hparam_sac

Rule: highest mean validation return (validation pools 20000+i drawn from training genes; 2 seeds per setting). 4 settings tried.

|   learning_rate |   tau |   mean |     se |   count | selected   |
|----------------:|------:|-------:|-------:|--------:|:-----------|
|          0.001  | 0.02  | 0.1981 | 0.0008 |       2 | <-- chosen |
|          0.0003 | 0.005 | 0.1964 | 0.0004 |       2 |            |
|          0.0003 | 0.02  | 0.1953 | 0.0025 |       2 |            |
|          0.001  | 0.005 | 0.1943 | 0.0037 |       2 |            |

Chosen: learning_rate=1e-3, tau=0.02. A2C was not swept (SB3 defaults, n_steps=10 = one episode per update); this
is stated in the report.

