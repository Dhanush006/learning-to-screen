# Learning to Screen: video script

Read verbatim. Timings assume 165 words per minute. Slides 1-15 form the video; the appendix scripts are for questions.

Total spoken length of slides 1-15: 4:37 (762 words).

## [0:00 - 0:22]  Slide 1 / 15 · Cover  ·  60 words

Hi everyone! We're Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen.

So, picture a lab that can only afford to test a few hundred genes out of thousands. Round after round, it has to decide what to test next.

Our question: can reinforcement learning make that call better than the best fixed rule we could build?

## [0:22 - 0:44]  Slide 2 / 15 · The setting  ·  61 words

Okay, the setting. A CRISPR screen switches off one gene at a time and measures a readout. We replay two published T-cell screens, for IL-2 and interferon-gamma.

Each campaign gets three thousand genes and three hundred fifty-two assays: one random batch of thirty-two, then ten batches we choose. About one hundred fifty genes are hits, the top five percent by effect.

## [0:44 - 1:11]  Slide 3 / 15 · Formulation  ·  75 words

Now, how does this become an RL problem? Each campaign is a finite-horizon, partially observed MDP. The hidden state is every outcome; the policy sees only thirty-two numbers from measured genes.

Instead of picking genes one by one, the agent picks one of eight batch rules: random, UCB at five exploration levels, k-means, or a neighbourhood rule.

The reward is new hits over one hundred fifty, with gamma one, so the return is basically recall.

## [1:11 - 1:34]  Slide 4 / 15 · Predictor  ·  62 words

Every rule needs a prediction, so, the predictor. Five bootstrapped kernel ridge models on STRING and GenePT embeddings give a mean and an uncertainty.

Ridge alone is pretty weak, so we add a local correction from the sixteen most similar measured genes.

And it helps: two point two more IL-2 hits per campaign, and zero point eight on a held-out tau screen.

## [1:34 - 1:47]  Slide 5 / 15 · Protocol  ·  37 words

To keep things fair, every choice is tuned on validation campaigns, never on test. All methods share the same five hundred paired test pools, and we fixed plus or minus two hits as practical equivalence up front.

## [1:47 - 2:05]  Slide 6 / 15 · Baseline  ·  49 words

So, what does RL have to beat? Out of eighteen schedules, the winner was surprisingly simple: two random rounds, then UCB with beta one. Basically explore-then-exploit, straight from the bandit lectures.

And it's strong: thirty-eight point three hits versus seventeen point seven for random. That's over twice the yield.

## [2:05 - 2:24]  Slide 7 / 15 · Adapting RL  ·  51 words

Next, we brought in six method families from the course. Double DQN learns a value per rule. A2C learns a policy and a critic, starting from a clone of the schedule. Then a GRU and a set encoder add memory and gene-level input, and GAE, PPO and CMA-ES round it out.

## [2:24 - 2:43]  Slide 8 / 15 · Warm start  ·  52 words

The key trick is that warm start. The clone reproduces the schedule exactly, and then A2C fine-tunes it with the full observation.

And here's the interesting part: if A2C sees only the clock, or gamma is zero, it goes greedy and loses about zero point nine hits. Exploration only pays off later.

## [2:43 - 2:59]  Slide 9 / 15 · Learning curves  ·  44 words

So how did training go? DQN improves as exploration decays, then levels off. The clone-start A2C begins a full hit above scratch, and scratch never catches up. And in the last panel, one-step A2C gets more decisive, while GAE and PPO get more random.

## [2:59 - 3:23]  Slide 10 / 15 · Main result  ·  66 words

Alright, the main result: every variant, minus the schedule, with ninety-five percent intervals.

Our primary test, A2C from the clone, is plus zero point three seven hits, from minus zero point four to plus one point one. And every learned controller, DQN, PPO, CMA-ES, all of them, lands inside the plus or minus two hit band.

So RL matched the baseline, but it didn't beat it.

## [3:23 - 3:36]  Slide 11 / 15 · Earlier discovery  ·  37 words

That said, RL did help with timing. A2C switches to UCB earlier, so after ninety-six assays it has eight point one hits versus four point eight. The curves meet by the end: earlier candidates, not fewer assays.

## [3:36 - 3:44]  Slide 12 / 15 · History and gene input  ·  23 words

What about more information? Didn't help. A GRU over the history cost zero point seven hits, and the set-encoder runs collapsed to greedy.

## [3:44 - 4:02]  Slide 13 / 15 · What worked  ·  49 words

So what made a learner work here? The best ones, top right, share four things: a warm start, worth one point four five hits; the full state and the delayed return, about one point two each; and small, low-variance, one-step updates. Lambda-returns and PPO's clipping made the switch later.

## [4:02 - 4:21]  Slide 14 / 15 · Why RL ties  ·  51 words

Now, why only a tie? A probe shows observable features predict only about half a hit between rules, while peeking at hidden outcomes would gain six point four. So most of the value depends on information the lab just doesn't have. That's a limit of this action space, not of RL.

## [4:21 - 4:37]  Slide 15 / 15 · Close  ·  45 words

So, to wrap up. Bandit exploration does the heavy lifting, more than doubling the hits, and the predictor's local evidence adds two to three more. Deep RL matched that baseline and found hits earlier. Next up: gene-level actions or a richer state. Thanks for watching!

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
