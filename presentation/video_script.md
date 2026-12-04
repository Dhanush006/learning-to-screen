# Learning to Screen: video script

Slides 1-15 form the video; timings allow 145 words per minute with one second per slide change and each [Pause]. Other bracketed cues are silent and overlap speech; the appendix scripts are for questions.

Spoken words on slides 1-15: 1139.

## 0:00–0:16 · Shruthi · Slide 1 / 15 · Cover  ·  38 words

[SHRUTHI] Hi, I’m Shruthi, and together with Dhanush, we call our project Learning to Screen. Our question is simple: with only 352 tests, can reinforcement learning, or RL, beat a fixed schedule by learning from each batch?

## 0:17–0:43 · Shruthi · Slide 2 / 15 · The setting  ·  64 words

[SHRUTHI] We replayed two published screens in T cells, a type of immune cell. Researchers used CRISPR, a gene-editing tool, to switch off genes and measure changes in two immune signals, interleukin-2 and interferon gamma. As the diagram shows, of 3,000 genes, the 5% with the biggest effects are hits. We start with 32 random tests, then choose 10 more batches of 32.

## 0:44–1:07 · Shruthi · Slide 3 / 15 · Formulation  ·  56 words

[SHRUTHI] We only see results for genes we’ve tested. That’s what partially observed means. In terms of observation, action and reward: we see 32 numbers summarizing the campaign so far. We pick 1 of 8 rules for the next batch. Our reward tracks recall, the fraction of the 150 hits we find through those choices.

## 1:08–1:48 · Shruthi · Slide 4 / 15 · Predictor  ·  95 words

[SHRUTHI] How does the predictor learn from the genes we’ve tested? The first part is a bootstrap ridge ensemble. STRING tells us how proteins interact. GenePT turns written gene descriptions into numbers. We combine both in 5 kernel ridge models. Lambda, set to 3,000, controls how strongly we limit overfitting. We average the predictions and use their spread to estimate uncertainty.

The second part is a hybrid correction. Correcting errors using the 16 most similar tested genes added 2.2 hits on the interleukin-2 screen, labeled IL-2, and 0.8 on a separate screen.

## 1:49–2:32 · Shruthi · Slide 5 / 15 · Protocol  ·  102 words

[SHRUTHI] To test that fairly, we split the genes once. Across the three gene groups, we used 6,900 for training, 3,833 for validation, and 4,600 for testing.

We tuned on 100 validation campaigns. Then, for paired evaluation: for the main comparison, we drew 500 pools of 3,000 genes each from those 4,600. Each method faced the same pools and starting batches. We resampled pools and training runs 4,000 times to estimate uncertainty. [Pause] With that setup, Dhanush will walk you through the methods and what we found.

## 2:33–2:58 · Dhanush · Slide 6 / 15 · Baseline  ·  61 words

[DHANUSH] Thanks, Shruthi. So, which fixed schedule came out on top? Two random rounds, then the upper confidence bound rule, or UCB. It favors large predicted effects and gives uncertain candidates a bonus. Looking at the totals, we went from 17.7 hits with random testing to 38.3 with the schedule, cutting testing cost per hit by 54%.

## 2:59–4:22 · Dhanush · Slide 7 / 15 · Adapting RL  ·  201 words

[DHANUSH] How did we adapt 6 families of methods? Starting with the first two, Double DQN uses a deep Q-network to estimate each rule’s future reward. Our 16-run pilot favored Advantage Actor-Critic, or A2C. The actor picks a rule, and the critic helps judge that choice. We trained DQN three ways, with the full state, with only the clock, and with gamma set to 0, so we could tell where any gain came from.

Next, behaviour cloning. Instead of starting A2C from random weights, we first copy the schedule, and then let RL fine-tune it, so imitation is a warm start, not the goal. Then, a GRU and a set encoder. The GRU gives the agent a memory of the whole campaign, and the set encoder lets it read individual genes and the current proposals, which asks whether our 32-number summary is throwing information away. After that, GAE and PPO. GAE blends rewards over several rounds using lambda-returns, and PPO clips each update to keep the policy close to where it was, with 4 epochs per batch. And finally, CMA-ES skips gradients entirely. It searches directly over 80 scores, one rule for each of the 10 rounds, to optimize the schedule itself.

## 4:23–4:42 · Dhanush · Slide 8 / 15 · Warm start  ·  46 words

[DHANUSH] We taught A2C to copy the schedule. As the pipeline diagram shows, it reproduced all 10 rounds using the clock alone. Then we unlocked the other 30 inputs. That gave us 1.45 more hits than training from scratch. When did that advantage appear?

## 4:43–5:28 · Dhanush · Slide 9 / 15 · Learning curves  ·  109 words

[DHANUSH] The learning curves show it immediately. In panel b, A2C: start, state and return, the clone-start curve begins about 1 hit above the scratch start. The bands show variation across runs. In panel a, Double DQN improves, then levels off around 2,000 episodes.

In panels c and d, memory and gene input, and the TC4 learners, the training curves overlap. In panel e, CMA-ES schedule search shows no clear upward trend. And in panel f, policy entropy during training: entropy measures how random the choices are. For PPO, a method that limits policy changes, entropy rises to 1.3. A2C becomes more decisive, dropping toward 0.4.

## 5:29–5:57 · Dhanush · Slide 10 / 15 · Main result  ·  63 words

[DHANUSH] Did that translate into more hits? This forest plot shows every variant's final hits against the schedule. Across these 17 variants, 0 means matching the schedule. The first gold line, A2C, finished 0.37 hits ahead. Its 95% confidence interval runs from −0.40 to +1.11, entirely inside our 2-hit margin. [Pause] That’s a practical tie.

## 5:58–6:19 · Dhanush · Slide 11 / 15 · Earlier discovery  ·  51 words

[DHANUSH] The discovery curves show where A2C helped. After 96 tests, A2C had found 8.1 hits versus 4.8. It switched to UCB sooner. By round 2, only 19% of campaigns still chose random testing. But by the right-hand end of the curves, that early lead nearly disappears.

## 6:20–6:40 · Dhanush · Slide 12 / 15 · History and gene input  ·  50 words

[DHANUSH] Could more information preserve that lead? Going from C1, the summary network, to C2 and C3: adding memory cost 0.70 hits. Adding individual gene inputs cost another 0.69 on average, though that interval crosses 0. All 3 runs ended up choosing whichever genes looked best immediately.

## 6:41–7:32 · Dhanush · Slide 13 / 15 · What worked  ·  120 words

[DHANUSH] So, looking across all the methods, what actually made a learner work? This plot shows final hits against earlier discovery. Further right means earlier discovery, and higher means more final hits. The upper right is where the A2C clones cluster.

In the comparisons on the right, copying the schedule helped by 1.45 hits. In separate comparisons, seeing the full state and valuing future rewards each helped by 1.24. GAE combines feedback across several rounds. Compared with one-step updates, GAE and PPO reduced the area under the discovery curve by 0.006 and 0.009. Both found hits later. [Pause] Shruthi will take us through why RL tied, and what it means.

## 7:33–7:57 · Shruthi · Slide 14 / 15 · Why RL ties  ·  56 words

[SHRUTHI] Thanks, Dhanush. So, why was the schedule so hard to beat? Compare the observable and the privileged numbers. Across 3,360 replays, the agent could predict only half a hit of difference between rules. Seeing hidden outcomes could have yielded 6.37 hits. [Pause] Most of that information was out of reach.

## 7:58–8:09 · Shruthi · Slide 15 / 15 · Close  ·  27 words

[SHRUTHI] The fixed schedule more than doubled the yield of random testing. A2C matched that yield and found hits earlier. Could labs start follow-up work sooner? Thank you.

## [Backup]  Appendix  ·  15 words

This is the end of the presentation. The following slides are backup material for questions.

## [Backup]  Hyperparameters  ·  130 words

Every value in this table was chosen on the 100 validation campaigns, never on test.

For the predictor, we compared 3 feature sets and 4 ridge penalties; both embeddings with lambda 3,000 gave the best return of the best rule. Among 5 predictors, only the hybrid with 16 neighbours improved both top-32 precision and yield.

The baseline schedule was chosen from 9 rules, a rule bandit and 18 schedules. For DQN we swept the learning rate, the target update and the double target, then ran one pre-declared longer check. For the policy-gradient learners, a 16-run pilot selected A2C with learning rate 3e-4 and a clone start. For GAE and PPO we tried 2 values each and kept lambda 0.8 and epsilon 0.1. CMA-ES was not tuned.

## [Backup]  TC4 detail  ·  99 words

These are the TC4 contrasts, with 3 seeds per arm.

GAE with lambda 0.8 was 0.39 hits below one-step A2C, and PPO was 0.60 below. One-step A2C with new seeds replicated the TC2 result: +0.53 hits against the schedule, and a higher area under the discovery curve.

The learners differ mainly in when they switch to UCB. In round 2, one-step A2C uses UCB in 80% of campaigns, GAE in 37%, PPO in 14%, and the schedule in none. The policies that switch earlier also find hits earlier.

## [Backup]  Course map  ·  82 words

This table maps the course to the project.

Bandits give the UCB rules and the schedule. The MDP lectures give the formulation; dynamic programming does not apply, because there is no transition model of a screen. Monte Carlo and temporal-difference learning appear inside REINFORCE, DQN and A2C. Eligibility traces appear in their forward view, as GAE. Trust regions appear as PPO. Imitation learning appears as behaviour cloning, and derivative-free optimisation as CMA-ES. TRPO and DAgger were not run on the final setup.

## [Backup]  Cost scenario  ·  119 words

This slide turns the results into money, with a hypothetical price of $50 per assay. A campaign then costs $17,600 for every method.

Random testing costs about $992 per expected hit. The schedule costs about $459, which is 54% less. A2C costs about $455, but its gain interval includes zero.

At the observed gain, the RL controller could cost at most about $169 per campaign before it becomes more expensive per hit than the schedule; at the lower confidence limit, it is already more expensive. And because both methods run 11 batches, earlier discovery saves calendar time only if follow-up work can start before the screen ends.

## Terminology for questions (not spoken)

**Slide 1** — RL = reinforcement learning. A learner improves its choices using feedback.

**Slide 2** — CRISPR = clustered regularly interspaced short palindromic repeats. Here it refers to the gene-editing tool. IL-2 = interleukin-2. IFN-γ = interferon gamma. Both are signals immune cells use to communicate.

**Slide 3** — MDP = Markov decision process, a model of sequential choices. UCB = upper confidence bound. μ is the predicted effect, σ is uncertainty and β weights the uncertainty bonus. γ controls the weight of future rewards.

**Slide 4** — STRING is a database of protein associations. GenePT represents gene descriptions as numbers. An embedding is a numerical description. CI = confidence interval, a range of plausible values for an estimate.

**Slide 5** — TC1–TC4 label four experimental stages. A bootstrap estimates uncertainty by repeatedly resampling the data.

**Slide 6** — UCB = upper confidence bound. An assay here is one gene test.

**Slide 7** — DQN = deep Q-network. A2C = Advantage Actor-Critic. TD = temporal difference, learning from successive predictions. GRU = gated recurrent unit, a network with memory. GAE = generalized advantage estimation. PPO = proximal policy optimization. CMA-ES = covariance matrix adaptation evolution strategy, a way to search directly for schedules. REINFORCE learns from the rewards following a choice.

**Slide 9** — PPO = proximal policy optimization. Entropy measures randomness in the choices. A seed sets the randomness for one training run.

**Slide 12** — MLP = multilayer perceptron, a feedforward network. GRU = gated recurrent unit, which keeps a memory of earlier batches.

**Slide 13** — AUC = area under the discovery curve. Earlier hits increase this area. GAE = generalized advantage estimation. PPO = proximal policy optimization.

**Slide 17** — kNN = k-nearest neighbors. lr = learning rate, the size of a training update. β weights uncertainty in UCB.

**Slide 18** — AUC = area under the discovery curve. CI = confidence interval. TC4 is the fourth experiment stage.

**Slide 19** — DP = dynamic programming. TD = temporal difference. TRPO = trust region policy optimization. DAgger = dataset aggregation, an imitation learning method.
