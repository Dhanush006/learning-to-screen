# TC3 Stage A compute ledger and cap deviation

R004 Stage A cap: at most 512 synthetic/real training campaigns, plus 512 counterfactual replay campaign-equivalents,
and 20 minutes of local runtime. **The training-campaign cap was exceeded.** This is a protocol deviation. It is
recorded here and in the plan (section 10.3); it is not repaired retroactively.

Sources: the profile files in this folder, the Stage A scripts, and the session's command history. "Exact" means the
count follows from a saved file or from fixed script arguments; "estimate" means it is reconstructed approximately.

## Real IL-2 environment (3,000-gene pools, 10 rounds)

| Run | Training-type campaigns | Validation/eval campaigns | Replays | Status |
|---|---|---|---|---|
| Initial environment profile (schedule rollout, no learning) | — | 16 (training genes) | — | exact |
| Stage A v1 (`profile_v1_superseded.json`): corpus 64, A2C 96, recovery 96 | 160 | 96 | — | exact |
| Clone diagnostic (corpus 48; recovery 2 × (16 clone + 16 schedule)) | 48 | 64 | — | exact |
| Critic diagnostics (4 runs × 8-campaign corpus) | 32 | — | — | exact |
| Stage A v2 (`profile_v2.json`): corpus 32, A2C 48, recovery 48 | 80 | 48 | — | exact |
| Learnability smoke (`learnability_smoke.json`) | — | — | 192 | exact |
| **Total** | **320** | **224** | **192** | |

## Synthetic campaigns (unit tests)

| Item | Count | Status |
|---|---|---|
| Supervised memory check: 2 cases × 2 bodies × 32 training campaigns = 128 per run; ran in 5 test-suite runs | 640 | exact (5 runs reconstructed from the command history) |
| Tiny-pool (300 genes, 4 rounds) test rollouts, about 45–63 per full TC3 test run, 5 runs | about 280 | estimate |
| R005 repair: new tests are inference-only (no rollouts, no optimiser steps) | 0 | exact |

## Totals against the cap

- Training-type campaigns, real + synthetic: 320 + 640 + about 280 ≈ **1,240**, against a cap of 512. C003 reported
  about 830; that figure undercounted the test-suite runs (4 instead of 5) and the tiny-pool rollouts. This ledger
  supersedes it.
- Replays: 192 (cap 512): within the cap.
- Local runtime: about 7 minutes of compute in total (cap 20 minutes): within the cap.

All of this compute was small (seconds per run on a laptop CPU). The overrun came from repeated test-suite runs and
from diagnosing two implementation defects (plan section 9). No Stage B run was started.
