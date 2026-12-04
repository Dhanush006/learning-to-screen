# Learning to Screen: video script

Read verbatim. Timings assume 165 words per minute. Slides 1-15 form the video; the appendix scripts are for questions.

Total spoken length of slides 1-15: 5:35 (922 words).

## [0:00 - 0:24]  Slide 1 / 15 · Cover  ·  65 words

Hi everyone! We're Dhanush Dhana Shekar and Shruthi Venkataraman, and this is Learning to Screen. [short pause] So, imagine you're running a lab with thousands of genes to test, but the budget only covers a few hundred. So every round, you have to decide what to test next. [pause]

And that's our question: can reinforcement learning make that call better than the best fixed rule we could build?

## [0:24 - 0:52]  Slide 2 / 15 · The setting  ·  78 words

Okay, so the setting. [point at the figure] A CRISPR screen switches off one gene at a time and measures what happens, here, how much IL-2 or interferon-gamma a T cell makes. We replay two published screens offline, so each campaign gets three thousand genes and three hundred fifty-two tests: one random batch of thirty-two, then ten batches we choose. And hidden in there are about one hundred fifty hits, the top five percent, but of course we don't know which ones.

## [0:52 - 1:25]  Slide 3 / 15 · Formulation  ·  91 words

So how is this an RL problem? [pause] Well, each campaign is a partially observed MDP. The real outcomes are hidden, and the agent only sees thirty-two numbers about the genes we've tested: the clock, the hits so far, how good the model is, and what each rule would pick.

Now, choosing thirty-two genes directly is way too many options, so the agent picks one of eight batch rules instead, like random, UCB at five exploration levels, or k-means. And the reward is the new hits, so the return is just recall.

## [1:25 - 1:54]  Slide 4 / 15 · Predictor  ·  80 words

Every rule needs a guess about the untested genes, so, the predictor. [point at the figure] Five kernel ridge models on STRING and GenePT embeddings give us a prediction, and their disagreement gives an uncertainty. Ridge alone is pretty weak, though, so we added a local correction: check how wrong the model was on the sixteen most similar tested genes. [short pause] And that helps: about two point two more IL-2 hits per campaign, and it even holds up on a tau screen we never touched.

## [1:54 - 2:10]  Slide 5 / 15 · Protocol  ·  43 words

To keep things fair, every setting is tuned on validation campaigns, never on test. All methods then run on the same five hundred test campaigns, and we decided up front that anything within plus or minus two hits basically counts as a tie.

## [2:10 - 2:34]  Slide 6 / 15 · Baseline  ·  66 words

So, what does RL have to beat? [pause] Out of eighteen schedules, the winner was surprisingly simple: two random batches first, then UCB with beta one. That's basically explore-then-exploit, right from the bandit lectures.

And it's really strong. [point at the numbers] Thirty-eight point three hits versus seventeen point seven for random, so over twenty extra hits, two point one six times the yield, and about half the cost per hit.

## [2:34 - 2:55]  Slide 7 / 15 · Adapting RL  ·  57 words

Next, we brought in six method families from the course. DQN learns a value per rule. A2C learns a policy and a critic, and it starts from a copy of the schedule, more on that in a second. A GRU and a set encoder add memory and gene-level input, and GAE, PPO and CMA-ES round it out.

## [2:55 - 3:24]  Slide 8 / 15 · Warm start  ·  82 words

So that copy is the key trick. We train a clone that reproduces the schedule exactly, then let A2C fine-tune it, and that's worth about one point four five hits over starting from scratch. [pause]

And here's the interesting part. If the agent loses the full state, or only cares about the next batch, it skips the random rounds, goes greedy, and loses almost a hit. Basically, exploring early only pays off later, and the agent only sees that if it's looking ahead.

## [3:24 - 3:41]  Slide 9 / 15 · Learning curves  ·  45 words

So how did training go? [point at the panels] DQN improves as exploration decays, then levels off. The clone-start A2C begins a full hit above scratch, and scratch never catches up. And in the last panel, one-step A2C gets more decisive, while GAE and PPO actually get more random.

## [3:41 - 4:06]  Slide 10 / 15 · Main result  ·  70 words

Alright, here's the main result. [pause] Each line is a method minus the schedule. Our main test, in gold, A2C from the clone, is plus zero point three seven hits, with an interval from minus zero point four to plus one point one. And every learned controller, DQN, PPO, CMA-ES, all of them, lands inside the plus or minus two band. [pause]

So, RL matched the baseline, but it didn't beat it.

## [4:06 - 4:23]  Slide 11 / 15 · Earlier discovery  ·  45 words

That said, RL did help with timing. A2C switches to UCB earlier, so after ninety-six tests it's found about eight hits, versus under five for the schedule. The curves meet by the end, so the lab gets good candidates sooner, just not more of them.

## [4:23 - 4:38]  Slide 12 / 15 · History and gene input  ·  42 words

We also asked, okay, what if the agent gets more information? Memory and gene-level input, almost nine times the parameters, and honestly, it didn't help. The GRU cost about zero point seven hits, and the set encoder collapsed to the greedy rule.

## [4:38 - 4:55]  Slide 13 / 15 · What worked  ·  48 words

So, what made a learner work? [point at the top right] The best ones start from the clone, see the full state, value the future, and make small, low-noise updates. Take away the future or the state, and the policy goes greedy. Add noise or capacity, and it drifts back to the schedule.

## [4:55 - 5:16]  Slide 14 / 15 · Why RL ties  ·  58 words

So why only a tie? [pause] A probe shows that what the agent can see explains only about half a hit between rules, while peeking at the hidden outcomes would be worth six. So most of the value depends on information the lab just doesn't have yet, and that's a limit of this setup, not of RL in general.

## [5:16 - 5:35]  Slide 15 / 15 · Close  ·  52 words

So, to wrap up. [pause] Simple bandit exploration does the heavy lifting, more than doubling the hits, and our predictor adds two to three more. Deep RL matched that baseline and found hits earlier, but not more. Next, we'd love to try gene-level actions and, ideally, a real lab campaign. [smile] Thanks for watching!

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
