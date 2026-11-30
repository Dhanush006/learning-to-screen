# Learning to Screen: video script

Read verbatim. Timings assume 165 words per minute. Slides 1-13 form the video; the appendix scripts are for questions.

Total spoken length of slides 1-13: 5:02 (830 words).

## [0:00 - 0:21]  Slide 1 / 13 · Cover  ·  58 words

Hi, we are Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen.

A lab with a limited budget can test only a few hundred genes out of thousands, so it must decide, round by round, which genes to test next.

Can reinforcement learning make that decision better than the strongest fixed rule we could build?

## [0:21 - 0:45]  Slide 2 / 13 · The setting  ·  65 words

A CRISPR screen switches off one gene at a time and measures a readout. We replay two published screens that measure IL-2 and interferon-gamma in primary T cells.

Each campaign draws three thousand genes and has three hundred fifty-two assays: one random batch of thirty-two, then ten chosen batches of thirty-two. About one hundred fifty genes are hits: the top five percent by absolute effect.

## [0:45 - 1:18]  Slide 3 / 13 · Formulation  ·  91 words

We model a campaign as a finite-horizon, partially observed Markov decision process. The hidden state is every outcome in the pool. The policy observes thirty-two numbers computed only from measured genes.

Picking thirty-two genes out of three thousand is combinatorial, so the action is one of eight batch rules: random, UCB at five exploration levels, k-means, and a neighbourhood rule.

The reward is new hits over one hundred fifty, with gamma equal to one, so the return is recall. A non-interference test checks that no hidden outcome leaks into the observation.

## [1:18 - 1:46]  Slide 4 / 13 · Predictor  ·  78 words

Every rule ranks genes by a prediction. A bootstrap ensemble of five kernel ridge models, on STRING network and GenePT text embeddings, gives a mean and an uncertainty.

Ridge alone is weak, so we add the honest, out-of-fold error of the sixteen most similar measured genes, shrunk towards zero when those neighbours are few.

With the rule held fixed, this hybrid adds two point two IL-2 hits per campaign, and zero point eight on a held-out tau screen.

## [1:46 - 2:09]  Slide 5 / 13 · Protocol  ·  62 words

To keep comparisons fair, every hyperparameter and every baseline is chosen on validation campaigns, never on test.

All methods run on the same five hundred test pools with the same random draws, so every difference is paired. Intervals come from a crossed bootstrap over pools and training seeds, and before any pilot we fixed plus or minus two hits as practical equivalence.

## [2:09 - 2:32]  Slide 6 / 13 · Baseline  ·  64 words

The strongest fixed baseline came from a search over eighteen schedules: two random rounds, then UCB with beta equal to one. That is explore-then-exploit, from the bandit lectures.

For the same budget, it finds thirty-eight point three hits against seventeen point seven for random: two point one six times the yield, and about half the cost per hit. Every learner has to beat this.

## [2:32 - 2:58]  Slide 7 / 13 · Adapting RL  ·  72 words

We adapted six families from the course. Double DQN learns a Q-value for each rule, with full-state, clock-only and gamma-zero variants to locate any gain.

REINFORCE and A2C learn a policy and a critic; a pilot picked A2C, which we start from a clone of the schedule.

A GRU adds memory, a set encoder adds gene-level input, GAE adds lambda-returns, PPO adds a clipped trust region, and CMA-ES searches schedules without gradients.

## [2:58 - 3:24]  Slide 8 / 13 · Warm start  ·  72 words

The key adaptation is the warm start. The clone's first layer reads only the clock, so it reproduces the schedule exactly. A2C then fine-tunes it with the full observation. The clone start is worth one point four five hits over starting from scratch.

With only the clock, or with gamma equal to zero, A2C drops the random rounds, turns greedy, and loses about zero point nine hits. Exploration pays off only later.

## [3:24 - 3:49]  Slide 9 / 13 · Main result  ·  69 words

Here is the main result. Each line is a learner minus the schedule, with a ninety-five percent interval.

The primary test, A2C from the clone, is plus zero point three seven hits, from minus zero point four to plus one point one. DQN, the memory variants, GAE, PPO and CMA-ES all sit inside the plus or minus two hit band.

RL matched the baseline. It did not beat it.

## [3:49 - 4:08]  Slide 10 / 13 · Earlier discovery  ·  52 words

Where RL did help is timing. A2C switches to UCB earlier, so after ninety-six assays it has found eight point one hits, against four point eight for the schedule.

The curves meet by the end. So the lab sees good candidates sooner, a secondary result, but it does not need fewer assays.

## [4:08 - 4:21]  Slide 11 / 13 · History and gene input  ·  34 words

More information did not help. A GRU over the campaign history cost zero point seven hits, a set encoder over individual genes was inconclusive, and all three set-encoder runs collapsed to the greedy rule.

## [4:21 - 4:42]  Slide 12 / 13 · Why RL ties  ·  59 words

Why does RL tie? A probe shows that observable features predict only about half a hit of difference between the rules, while a choice that could see the hidden outcomes would gain six point four.

Most of the value depends on information the lab does not have. That limits this action space and observation, not reinforcement learning in general.

## [4:42 - 5:02]  Slide 13 / 13 · Close  ·  54 words

To sum up. Bandit exploration does the heavy lifting: it more than doubles the hits for the same budget. Local evidence in the predictor adds two to three more.

Deep RL, across six course families, matched that baseline and found hits earlier. Gene-level actions or a richer state are the next test. Thank you.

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
