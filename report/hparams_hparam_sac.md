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
