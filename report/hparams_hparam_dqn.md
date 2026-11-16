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
