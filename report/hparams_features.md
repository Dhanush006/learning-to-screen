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
