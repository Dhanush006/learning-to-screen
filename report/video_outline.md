# Five-minute video outline

| Time | Segment | Content | Visual |
|---|---|---|---|
| 0:00-0:40 | Problem | A screen tests genes in rounds under a budget; a hit is a top-5% effect; 352 assays per campaign | one-campaign diagram (Figure 1 of the proposal) |
| 0:40-1:20 | Question | Does an RL policy that sees feedback and budget beat strong fixed rules? A fixed rule already refits its model each round. | MDP table |
| 1:20-2:00 | What we fixed | The old state leaked unmeasured outcomes; legal state, noninterference test, untouched screens reserved | before/after observation list |
| 2:00-2:50 | Predictor result | Hybrid ridge + kNN residuals: +2.2 to +3.2 IL-2 hits, +0.8 to +1.3 on the untouched tau screen | `fig_predictors.pdf`, predictor table |
| 2:50-3:50 | RL result | Schedule "random×2 then UCB" is the strongest baseline; full-state, myopic and clock-only DQN tie it; no feedback or planning value shown | `fig_final_vs_schedule.pdf` |
| 3:50-4:15 | Follow-up (TC2) | A2C cloned from the schedule, then fine-tuned: final yield +0.37 [−0.40, 1.11] hits, a 2-hit gain excluded. Secondary (unadjusted): earlier discovery, curve area +0.0090 [0.0060, 0.0120], not fewer assays. Clock-only and myopic ablations became near-greedy (UCB β=1) and lost early exploration; REINFORCE only pilot-tested | `report/tc2/figures/fig_tc2_contrasts.pdf`, `fig_discovery_curve.pdf` |
| 4:15-4:30 | Why | Campaign state carries little predictable information about which proposal pays off; local evidence matters more than control | acquisition curves |
| 4:30-5:00 | Takeaway and future work | Negative for RL, positive for the predictor; next: candidate-level policy on the GPU simulator, training across screens | summary slide |
