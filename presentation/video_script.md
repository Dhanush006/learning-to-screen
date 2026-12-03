# Learning to Screen: video script

Read verbatim. Timings assume 165 words per minute. Slides 1-15 form the video; the appendix scripts are for questions.

Total spoken length of slides 1-15: 5:36 (924 words).

## [0:00 - 0:21]  Slide 1 / 15 · Cover  ·  58 words

Hi everyone! We're Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen.

So, picture a lab that can only test a few hundred genes out of thousands, and has to decide, round after round, what to test next.

Our question: can reinforcement learning make that call better than the best fixed rule we could build?

## [0:21 - 0:43]  Slide 2 / 15 · The setting  ·  61 words

Okay, the setting. A CRISPR screen switches off one gene at a time and measures a readout. We replay two published T-cell screens, for IL-2 and interferon-gamma.

Each campaign gets three thousand genes and three hundred fifty-two assays: one random batch of thirty-two, then ten batches we choose. About one hundred fifty genes are hits, the top five percent by effect.

## [0:43 - 1:19]  Slide 3 / 15 · Formulation  ·  97 words

Now, how does this become an RL problem? Each campaign is a partially observed MDP. The hidden state is every outcome. The policy sees only thirty-two numbers from measured genes: the clock, proxy hit rates, model fit, and what each rule would propose.

Picking genes directly is combinatorial, so the agent picks one of eight batch rules: random, UCB at five exploration levels, k-means, or a neighbourhood rule.

The reward is new hits over one hundred fifty, with gamma one, so the return is recall. And a non-interference test makes sure nothing hidden leaks into the observation.

## [1:19 - 1:50]  Slide 4 / 15 · Predictor  ·  86 words

Every rule needs a prediction. Five bootstrapped kernel ridge models on STRING and GenePT embeddings give a mean and a spread for every untested gene.

Ridge alone is pretty weak, so we add a local correction: the cross-fitted error of the sixteen most similar measured genes, shrunk when neighbours are few.

And it helps: two point two one more IL-2 hits per campaign, with an interval from one point one five to three point two four, plus zero point seven seven on a held-out tau screen.

## [1:50 - 2:08]  Slide 5 / 15 · Protocol  ·  50 words

To keep things fair, every choice is tuned on a hundred validation campaigns, never on test. All methods share the same five hundred paired test pools, intervals come from a crossed bootstrap over pools and seeds, and we fixed plus or minus two hits as practical equivalence before any pilot.

## [2:08 - 2:31]  Slide 6 / 15 · Baseline  ·  64 words

So, what does RL have to beat? Out of eighteen schedules, the winner was surprisingly simple: two random rounds, then UCB with beta one. Basically explore-then-exploit, straight from the bandit lectures.

And it's strong: thirty-eight point three hits versus seventeen point seven for random. That's plus twenty point six hits, two point one six times the yield, and fifty-four percent lower cost per hit.

## [2:31 - 2:55]  Slide 7 / 15 · Adapting RL  ·  64 words

Next, we brought in six method families from the course. Double DQN learns a Q-value per rule. A2C, which a sixteen-run pilot picked over REINFORCE, learns a policy and a critic, starting from a clone of the schedule. A GRU and a set encoder add memory and gene-level input, GAE and PPO add lambda-returns and a trust region, and CMA-ES searches the schedule directly.

## [2:55 - 3:21]  Slide 8 / 15 · Warm start  ·  74 words

The key trick is that warm start. The clone's first layer only reads the clock, so it reproduces the schedule exactly. Then A2C fine-tunes it.

Starting from the clone is worth one point four five hits over scratch. And here's the interesting part: the full state and the delayed return are each worth one point two four. Without them, A2C goes greedy and loses about zero point nine hits. Exploration only pays off later.

## [3:21 - 3:37]  Slide 9 / 15 · Learning curves  ·  44 words

So how did training go? DQN improves as exploration decays, then levels off. The clone-start A2C begins a full hit above scratch, and scratch never catches up. And in the last panel, one-step A2C gets more decisive while GAE and PPO get more random.

## [3:37 - 4:04]  Slide 10 / 15 · Main result  ·  74 words

Alright, the main result: all seventeen variants, minus the schedule, with ninety-five percent intervals.

Our primary test, in gold, is A2C from the clone: plus zero point three seven hits, from minus zero point four to plus one point one. Every learned controller, DQN, PPO, CMA-ES, lands inside the plus or minus two hit band, while the single fixed rules fall below the schedule.

So RL matched the baseline, but it didn't beat it.

## [4:04 - 4:24]  Slide 11 / 15 · Earlier discovery  ·  55 words

That said, RL did help with timing. A2C switches to UCB earlier, so after ninety-six assays it has eight point one hits versus four point eight, a lead of three point three six. That lifts the discovery-curve area by zero point zero zero nine. The curves meet by the end: earlier candidates, not fewer assays.

## [4:24 - 4:37]  Slide 12 / 15 · History and gene input  ·  36 words

What about more information? Growing the actor from seven thousand to sixty-one thousand parameters didn't help. A GRU over the history cost zero point seven hits, and all three set-encoder seeds collapsed to the greedy rule.

## [4:37 - 5:00]  Slide 13 / 15 · What worked  ·  62 words

So what made a learner work? The best ones, top right, share four things: a warm start, worth one point four five hits; the full state and the delayed return, about one point two each; and small, low-variance, one-step updates. Remove the return or the state and the policy goes greedy. Add variance or capacity and it drifts back to the schedule.

## [5:00 - 5:20]  Slide 14 / 15 · Why RL ties  ·  54 words

Now, why only a tie? A probe shows observable features predict only about half a hit between rules, while peeking at the hidden outcomes would gain six point four. So most of the value depends on information the lab just doesn't have. That's a limit of this action set, not of RL in general.

## [5:20 - 5:36]  Slide 15 / 15 · Close  ·  45 words

So, to wrap up. Bandit exploration does the heavy lifting, and the predictor's local evidence adds two to three more. Deep RL matched that baseline and found hits earlier. Next up: gene-level actions, a richer state, and ideally a real lab campaign. Thanks for watching!

## [Backup]  Appendix  ·  15 words

This is the end of the presentation. The following slides are backup material for questions.

## [Backup]  Hyperparameters  ·  138 words

Every value in this table was chosen on the one hundred validation campaigns, never on test.

For the predictor, we compared three feature sets and four ridge penalties; both embeddings with lambda three thousand gave the best return of the best rule. Among five predictors, only the hybrid with sixteen neighbours improved both top-thirty-two precision and yield.

The baseline schedule was chosen from nine rules, a rule bandit and eighteen schedules. For DQN we swept the learning rate, the target update and the double target, then ran one pre-declared longer check. For the policy-gradient learners, a sixteen-run pilot selected A2C with learning rate three times ten to the minus four and a clone start. For GAE and PPO we tried two values each and kept lambda zero point eight and epsilon zero point one. CMA-ES was not tuned.

## [Backup]  TC4 detail  ·  103 words

These are the TC4 contrasts, with three seeds per arm.

GAE with lambda zero point eight was zero point three nine hits below one-step A2C, and PPO was zero point six zero below. One-step A2C with new seeds replicated the TC2 result: plus zero point five three hits against the schedule, and a higher area under the discovery curve.

The learners differ mainly in when they switch to UCB. In round two, one-step A2C uses UCB in eighty percent of campaigns, GAE in thirty-seven percent, PPO in fourteen percent, and the schedule in none. The policies that switch earlier also find hits earlier.

## [Backup]  Course map  ·  82 words

This table maps the course to the project.

Bandits give the UCB rules and the schedule. The MDP lectures give the formulation; dynamic programming does not apply, because there is no transition model of a screen. Monte Carlo and temporal-difference learning appear inside REINFORCE, DQN and A2C. Eligibility traces appear in their forward view, as GAE. Trust regions appear as PPO. Imitation learning appears as behaviour cloning, and derivative-free optimisation as CMA-ES. TRPO and DAgger were not run on the final setup.

## [Backup]  Cost scenario  ·  125 words

This slide turns the results into money, with a hypothetical price of fifty dollars per assay. A campaign then costs seventeen thousand six hundred dollars for every method.

Random testing costs about nine hundred ninety-two dollars per expected hit. The schedule costs about four hundred fifty-nine dollars, which is fifty-four percent less. A2C costs about four hundred fifty-five dollars, but its gain interval includes zero.

At the observed gain, the RL controller could cost at most about one hundred sixty-nine dollars per campaign before it becomes more expensive per hit than the schedule; at the lower confidence limit, it is already more expensive. And because both methods run eleven batches, earlier discovery saves calendar time only if follow-up work can start before the screen ends.
