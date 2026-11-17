# TC2 decision log

| # | Decision | Evidence |
|---|---|---|
| 1 | Branch `policy-learning-followup` from `targeted-cycle` at `13e1854`; TC1 history untouched | `git log` |
| 2 | TC1 facts verified from files (see plan, "TC1 facts verified"); the +0.79 / −0.28 contrasts are validation comparisons | `results/tc1_gpu/confirm/*/config.json` (`eval.mode: val`) |
| 3 | Clock-only DQN never used the schedule's opening random rounds | per-round greedy actions from `eval_episodes.csv` of all 3 seeds, validation and test |
| 4 | Observation statistics: the TC1 full-state DQN file `obs_stats_torch_245ed29ded9e_il2.npz` (32 dims). The plan first cited `c8052d52e502` (the 2-dim clock-only file); corrected before any run | file shapes |
| 5 | Implementation checks: noninterference for both actors (full and clock), fixed-RNG sampled actions, teacher labels and value inputs; action mapping 7→proposal 8; decision rounds core.t=0,1 random; terminal mask; detached advantages; valid probabilities; finite gradients; γ=1 return × pool hits = incremental hits | `tests/test_tc2.py`, 11 tests; full suite 57 passed |
| 6 | Toy delayed-reward check: Monte Carlo REINFORCE learns delayed credit with γ=1 and not with γ=0. A one-step TD critic (A2C) could not credit the delayed reward until the toy's state recorded the first action (non-Markov state). The fix changed the toy, not the learners. | `tests/test_tc2.py::test_toy_delayed_reward`. Relevance: the screening observation is also a compressed summary, so bootstrapped critics may be limited by state aliasing. |
