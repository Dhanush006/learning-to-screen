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
