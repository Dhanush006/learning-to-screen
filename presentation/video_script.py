"""Verbatim video script, one entry per slide, in deck order.

Read aloud exactly as written. Main slides 1-15 form the 5-minute video; the appendix scripts are for questions.
Every number matches report/final_report.tex. build_deck.py puts these into the speaker notes and writes
video_script.md with timestamps computed at WPM words per minute.
"""

WPM = 165

# Full-length version (about 7:30), kept for reference and rehearsal.
SCRIPT_FULL = [
# 1 Cover
"""Hi, we are Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen.

A genetic screen with a limited budget can test only a few hundred genes out of thousands. So the lab has to decide, round by round, which genes to test next.

We asked one question. Can reinforcement learning make that decision better than the strongest fixed rule we could build?""",

# 2 The setting
"""Here is the setting. A CRISPR screen switches off one gene at a time and measures a readout. We use two published screens from Schmidt and colleagues, which measure how much IL-2 and interferon-gamma primary human T cells produce.

We replay these screens offline. Each simulated campaign draws a pool of three thousand genes and has a budget of three hundred fifty-two assays: one random batch of thirty-two, then ten batches of thirty-two that the policy chooses.

About one hundred fifty genes in each pool are hits: the top five percent by absolute effect. The results of a batch arrive only after the whole batch is chosen.""",

# 3 Formulation
"""We model one campaign as a finite-horizon, partially observed Markov decision process.

The hidden state is every outcome in the pool, including the genes nobody has tested. The policy observes thirty-two numbers computed only from measured genes: the clock, proxy-hit rates, how well the model fits, and a summary of what each rule would propose.

Choosing thirty-two genes out of three thousand is combinatorial, so the action is one of eight batch rules: random, an upper-confidence-bound rule at five exploration levels, k-means diversity, and a neighbourhood rule.

The reward is the new hits divided by one hundred fifty, with gamma equal to one, so the return is recall. The true hit cutoff depends on untested genes, so it feeds only the reward, and a non-interference test checks that nothing hidden leaks into the observation.""",

# 4 Predictor
"""Every rule ranks genes by a prediction, so the predictor matters.

We fit a bootstrap ensemble of five kernel ridge models on two gene embeddings: one from the STRING protein network and one from GenePT text. The mean of the members is the prediction, mu, and their spread is the uncertainty, sigma.

Ridge alone explains only a few percent of the variance. So we add a local correction: the average error of the sixteen most similar measured genes, computed out of fold so it is honest, and shrunk towards zero when those neighbours are few or far away.

With the acquisition rule held fixed, this hybrid finds two point two more IL-2 hits per campaign than ridge, and zero point eight more on a tau screen that we held out.""",

# 5 Protocol
"""To keep the comparison fair, we fixed the protocol in advance.

Genes are split once into training, validation and test sets. Every hyperparameter and every baseline is chosen on one hundred validation campaigns, never on test.

All methods then run on the same five hundred IL-2 test pools, with the same random draws in each pool and round, so every difference is paired.

We report each difference with a ninety-five percent interval from a crossed bootstrap, which resamples both the pools and the training seeds. And before any pilot run, we fixed plus or minus two hits as the margin of practical equivalence.""",

# 6 Baseline
"""First, the strongest fixed baseline. A search over eighteen schedules on validation picked a simple one: two random rounds, then the upper-confidence-bound rule with beta equal to one. That is explore-then-exploit, straight from the bandit lectures.

With the same three hundred fifty-two assays, it finds thirty-eight point three hits, against seventeen point seven for random testing. That is two point one six times the yield, so the cost per hit falls by about fifty-four percent.

Every learned controller has to beat this schedule.""",

# 7 Adapting RL
"""We then adapted six families of methods from the course to this problem.

Double DQN learns a Q-value for each of the eight rules. We trained it with the full state, with only the clock, and with gamma equal to zero, to see where any gain would come from.

REINFORCE and A2C learn a policy and a critic directly; a validation pilot selected A2C. We start A2C from a behaviour clone of the schedule.

A GRU gives the policy memory of the campaign, and a set encoder lets it read individual genes. GAE adds lambda-returns, PPO adds a clipped trust region, and CMA-ES searches the ten-round schedule directly, without gradients.""",

# 8 Warm start
"""The key adaptation is the warm start. We first clone the schedule. The clone's first layer reads only the clock, so its greedy action reproduces the schedule exactly in all ten rounds. Then A2C fine-tunes it.

Starting from the clone is worth one point four five hits over starting from scratch.

The ablations explain why. If A2C sees only the clock, or if gamma is zero, it drops the early random rounds, turns greedy, and loses about zero point nine hits. Exploration pays off only later in the campaign, and a learner without the delayed return cannot see that.""",

# 9 Learning curves
"""Here is how each learner trained. Each line is the mean over seeds, and the band spans the best and worst seed. The returns come from the stochastic policy on training campaigns, so they sit about one hit below the greedy test results.

Double DQN improves while its exploration rate decays, then levels off after two thousand episodes; the clock-only variant ends lowest.

The clone-start A2C runs begin about a full hit above the scratch start, and the scratch start never catches up.

In the memory and TC4 panels the returns overlap: the learners differ in how they behave, not in what they earn during training. The entropy panel shows how: one-step A2C becomes more decisive, while GAE and PPO become more random, which delays their switch to UCB. And CMA-ES shows no upward trend: its fitness noise is as large as the differences between schedules.""",

# 10 Main result
"""Here is the main result, with every variant we tested on one scale. Each line is a method minus the schedule, in final hits per campaign, with its ninety-five percent interval, grouped by family: the bandit rules, double DQN, A2C with its ablations, the memory variants, the multi-step and trust-region learners, and CMA-ES.

The primary test is A2C fine-tuned from the clone: plus zero point three seven hits, with an interval from minus zero point four zero to plus one point one one.

Every learned controller, from DQN to PPO to CMA-ES, falls inside the plus or minus two hit band. The single fixed rules and the rule bandit fall below the schedule, and random selection is twenty hits below, off the scale.

So reinforcement learning matched this strong baseline, but it did not beat it.""",

# 10 Earlier discovery
"""There is one place where RL did help: timing. A2C learned to switch from random batches to the UCB rule earlier than the schedule.

After ninety-six assays, it has found eight point one hits on average, against four point eight for the schedule. The two curves meet again by the end, so the final count is the same.

That lifts the discovery-curve area by zero point zero zero nine. This is a secondary result: the lab sees good candidates sooner, but it does not need fewer assays.""",

# 11 TC3
"""Could more information help? We gave A2C a GRU over the whole campaign history, and a set encoder that reads the measured genes and the current proposals.

Neither helped. History cost zero point seven hits, and the richer input changed the result by minus zero point seven, an inconclusive difference. All three set-encoder runs collapsed to the greedy rule.""",

# 12 What worked
"""So which properties made a learner work in this environment? This plot puts final hits against earlier discovery, for the eleven variants that share the same five hundred campaigns.

The best learners sit at the top right, and they share four things. They start from the cloned schedule, which is worth one point four five hits over starting from scratch. They see the full state, and they credit the delayed return: removing either one costs about one point two hits, because a random round pays off only in later rounds.

And they make small, low-variance updates. One-step A2C switched to exploitation earliest. Lambda-returns added the noise of later hit counts, and PPO's clipping kept the policy close to the clone, so both switched later and found hits later.

More capacity did not help either: the GRU cost zero point seven hits, and every set-encoder run collapsed to the greedy rule.""",

# 13 Why RL ties
"""Why does RL tie? We ran a probe on training campaigns. Features that the policy can observe predict only about half a hit of difference between the rules. A choice that could see the hidden outcomes would gain six point four hits.

So most of the gap between rules depends on information that a lab does not have when it chooses.

With eight rule-level actions and this observation, the schedule is already close to what these learners can reach. That is a statement about this action space, not about reinforcement learning in general.""",

# 13 Close
"""To sum up. Bandit exploration does the heavy lifting: two random rounds, then UCB, more than doubles the hits a lab finds for the same budget. Local evidence in the predictor adds two to three more.

Deep RL, across six families from the course, matched that baseline and found hits earlier, but it did not add final hits.

Choosing individual genes, or a richer state, is the natural next test. Thank you.""",

# 14 Appendix chapter
"""This is the end of the presentation. The following slides are backup material for questions.""",

# 15 Hyperparameters
"""Every value in this table was chosen on the one hundred validation campaigns, never on test.

For the predictor, we compared three feature sets and four ridge penalties; both embeddings with lambda three thousand gave the best return of the best rule. Among five predictors, only the hybrid with sixteen neighbours improved both top-thirty-two precision and yield.

The baseline schedule was chosen from nine rules, a rule bandit and eighteen schedules. For DQN we swept the learning rate, the target update and the double target, then ran one pre-declared longer check. For the policy-gradient learners, a sixteen-run pilot selected A2C with learning rate three times ten to the minus four and a clone start. For GAE and PPO we tried two values each and kept lambda zero point eight and epsilon zero point one. CMA-ES was not tuned.""",

# 16 TC4 detail
"""These are the TC4 contrasts, with three seeds per arm.

GAE with lambda zero point eight was zero point three nine hits below one-step A2C, and PPO was zero point six zero below. One-step A2C with new seeds replicated the TC2 result: plus zero point five three hits against the schedule, and a higher area under the discovery curve.

The learners differ mainly in when they switch to UCB. In round two, one-step A2C uses UCB in eighty percent of campaigns, GAE in thirty-seven percent, PPO in fourteen percent, and the schedule in none. The policies that switch earlier also find hits earlier.""",

# 17 Course map
"""This table maps the course to the project.

Bandits give the UCB rules and the schedule. The MDP lectures give the formulation; dynamic programming does not apply, because there is no transition model of a screen. Monte Carlo and temporal-difference learning appear inside REINFORCE, DQN and A2C. Eligibility traces appear in their forward view, as GAE. Trust regions appear as PPO. Imitation learning appears as behaviour cloning, and derivative-free optimisation as CMA-ES. TRPO and DAgger were not run on the final setup.""",

# 18 Cost scenario
"""This slide turns the results into money, with a hypothetical price of fifty dollars per assay. A campaign then costs seventeen thousand six hundred dollars for every method.

Random testing costs about nine hundred ninety-two dollars per expected hit. The schedule costs about four hundred fifty-nine dollars, which is fifty-four percent less. A2C costs about four hundred fifty-five dollars, but its gain interval includes zero.

At the observed gain, the RL controller could cost at most about one hundred sixty-nine dollars per campaign before it becomes more expensive per hit than the schedule; at the lower confidence limit, it is already more expensive. And because both methods run eleven batches, earlier discovery saves calendar time only if follow-up work can start before the screen ends.""",
]


# 5-minute version used in the deck and the video. Written to be spoken, not read: filler words and transitions
# carry one thought into the next. A new paragraph means a real change of thought; inside a paragraph, keep talking.
# Delivery cues are in [square brackets]: they are not spoken and are not counted in the timing.
#   [pause] ~1 s   [short pause] ~0.5 s   [point at ...] gesture or cursor   [smile]
SCRIPT = [
"""Hi everyone! We're Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen. [short pause] So, imagine you're running a lab with thousands of genes to test, but the budget only covers a few hundred. So every round, you have to decide what to test next. [pause]

And that's our question: can reinforcement learning make that call better than the best fixed rule we could build?""",
"""Okay, so the setting. [point at the figure] A CRISPR screen switches off one gene at a time and measures what happens, here, how much IL-2 or interferon-gamma a T cell makes. We replay two published screens offline, so each campaign gets three thousand genes and three hundred fifty-two tests: one random batch of thirty-two, then ten batches we choose. And hidden in there are about one hundred fifty hits, the top five percent, but of course we don't know which ones.""",
"""So how is this an RL problem? [pause] Well, each campaign is a partially observed MDP. The real outcomes are hidden, and the agent only sees thirty-two numbers about the genes we've tested: the clock, the hits so far, how good the model is, and what each rule would pick.

Now, choosing thirty-two genes directly is way too many options, so the agent picks one of eight batch rules instead, like random, UCB at five exploration levels, or k-means. And the reward is the new hits, so the return is just recall.""",
"""Every rule needs a guess about the untested genes, so, the predictor. [point at the figure] Five kernel ridge models on STRING and GenePT embeddings give us a prediction, and their disagreement gives an uncertainty. Ridge alone is pretty weak, though, so we added a local correction: check how wrong the model was on the sixteen most similar tested genes. [short pause] And that helps: about two point two more IL-2 hits per campaign, and it even holds up on a tau screen we never touched.""",
"""To keep things fair, every setting is tuned on validation campaigns, never on test. All methods then run on the same five hundred test campaigns, and we decided up front that anything within plus or minus two hits basically counts as a tie.""",
"""So, what does RL have to beat? [pause] Out of eighteen schedules, the winner was surprisingly simple: two random batches first, then UCB with beta one. That's basically explore-then-exploit, right from the bandit lectures.

And it's really strong. [point at the numbers] Thirty-eight point three hits versus seventeen point seven for random, so over twenty extra hits, two point one six times the yield, and about half the cost per hit.""",
"""Next, we brought in six method families from the course. DQN learns a value per rule. A2C learns a policy and a critic, and it starts from a copy of the schedule, more on that in a second. A GRU and a set encoder add memory and gene-level input, and GAE, PPO and CMA-ES round it out.""",
"""So that copy is the key trick. We train a clone that reproduces the schedule exactly, then let A2C fine-tune it, and that's worth about one point four five hits over starting from scratch. [pause]

And here's the interesting part. If the agent loses the full state, or only cares about the next batch, it skips the random rounds, goes greedy, and loses almost a hit. Basically, exploring early only pays off later, and the agent only sees that if it's looking ahead.""",
"""So how did training go? [point at the panels] DQN improves as exploration decays, then levels off. The clone-start A2C begins a full hit above scratch, and scratch never catches up. And in the last panel, one-step A2C gets more decisive, while GAE and PPO actually get more random.""",
"""Alright, here's the main result. [pause] Each line is a method minus the schedule. Our main test, in gold, A2C from the clone, is plus zero point three seven hits, with an interval from minus zero point four to plus one point one. And every learned controller, DQN, PPO, CMA-ES, all of them, lands inside the plus or minus two band. [pause]

So, RL matched the baseline, but it didn't beat it.""",
"""That said, RL did help with timing. A2C switches to UCB earlier, so after ninety-six tests it's found about eight hits, versus under five for the schedule. The curves meet by the end, so the lab gets good candidates sooner, just not more of them.""",
"""We also asked, okay, what if the agent gets more information? Memory and gene-level input, almost nine times the parameters, and honestly, it didn't help. The GRU cost about zero point seven hits, and the set encoder collapsed to the greedy rule.""",
"""So, what made a learner work? [point at the top right] The best ones start from the clone, see the full state, value the future, and make small, low-noise updates. Take away the future or the state, and the policy goes greedy. Add noise or capacity, and it drifts back to the schedule.""",
"""So why only a tie? [pause] A probe shows that what the agent can see explains only about half a hit between rules, while peeking at the hidden outcomes would be worth six. So most of the value depends on information the lab just doesn't have yet, and that's a limit of this setup, not of RL in general.""",
"""So, to wrap up. [pause] Simple bandit exploration does the heavy lifting, more than doubling the hits, and our predictor adds two to three more. Deep RL matched that baseline and found hits earlier, but not more. Next, we'd love to try gene-level actions and, ideally, a real lab campaign. [smile] Thanks for watching!""",
] + SCRIPT_FULL[15:]
