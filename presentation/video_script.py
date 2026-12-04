"""Verbatim video script, one entry per slide, in deck order.

Read aloud exactly as written. Main slides 1-15 form the 5-minute video; the appendix scripts are for questions.
Every number matches report/final_report.tex. build_deck.py puts these into the speaker notes and writes
video_script.md with timestamps computed at WPM words per minute.
"""

WPM = 145

# Full-length version (extended narration), kept for reference and rehearsal.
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

Genes are split once into training, validation and test sets. Every hyperparameter and every baseline is chosen on 100 validation campaigns, never on test.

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
"""Every value in this table was chosen on the 100 validation campaigns, never on test.

For the predictor, we compared 3 feature sets and 4 ridge penalties; both embeddings with lambda 3,000 gave the best return of the best rule. Among 5 predictors, only the hybrid with 16 neighbours improved both top-32 precision and yield.

The baseline schedule was chosen from 9 rules, a rule bandit and 18 schedules. For DQN we swept the learning rate, the target update and the double target, then ran one pre-declared longer check. For the policy-gradient learners, a 16-run pilot selected A2C with learning rate 3e-4 and a clone start. For GAE and PPO we tried 2 values each and kept lambda 0.8 and epsilon 0.1. CMA-ES was not tuned.""",

# 16 TC4 detail
"""These are the TC4 contrasts, with 3 seeds per arm.

GAE with lambda 0.8 was 0.39 hits below one-step A2C, and PPO was 0.60 below. One-step A2C with new seeds replicated the TC2 result: +0.53 hits against the schedule, and a higher area under the discovery curve.

The learners differ mainly in when they switch to UCB. In round 2, one-step A2C uses UCB in 80% of campaigns, GAE in 37%, PPO in 14%, and the schedule in none. The policies that switch earlier also find hits earlier.""",

# 17 Course map
"""This table maps the course to the project.

Bandits give the UCB rules and the schedule. The MDP lectures give the formulation; dynamic programming does not apply, because there is no transition model of a screen. Monte Carlo and temporal-difference learning appear inside REINFORCE, DQN and A2C. Eligibility traces appear in their forward view, as GAE. Trust regions appear as PPO. Imitation learning appears as behaviour cloning, and derivative-free optimisation as CMA-ES. TRPO and DAgger were not run on the final setup.""",

# 18 Cost scenario
"""This slide turns the results into money, with a hypothetical price of $50 per assay. A campaign then costs $17,600 for every method.

Random testing costs about $992 per expected hit. The schedule costs about $459, which is 54% less. A2C costs about $455, but its gain interval includes zero.

At the observed gain, the RL controller could cost at most about $169 per campaign before it becomes more expensive per hit than the schedule; at the lower confidence limit, it is already more expensive. And because both methods run 11 batches, earlier discovery saves calendar time only if follow-up work can start before the screen ends.""",
]


# Recording version. Bracketed directions are silent.
SCRIPT = [
    """[SHRUTHI] Hi, I’m Shruthi, and together with Dhanush, we call our project Learning to Screen. Our question is simple: with only 352 tests, can reinforcement learning, or RL, beat a fixed schedule by learning from each batch?""",

    """[SHRUTHI] We replayed two published screens in T cells, a type of immune cell. Researchers used CRISPR, a gene-editing tool, to switch off genes and measure changes in two immune signals, interleukin-2 and interferon gamma. As the diagram shows, of 3,000 genes, the 5% with the biggest effects are hits. We start with 32 random tests, then choose 10 more batches of 32.""",

    """[SHRUTHI] We only see results for genes we’ve tested. That’s what partially observed means. In terms of observation, action and reward: we see 32 numbers summarizing the campaign so far. We pick 1 of 8 rules for the next batch. Our reward tracks recall, the fraction of the 150 hits we find through those choices.""",

    """[SHRUTHI] How does the predictor learn from the genes we’ve tested? The first part is a bootstrap ridge ensemble. STRING tells us how proteins interact. GenePT turns written gene descriptions into numbers. We combine both in 5 kernel ridge models. Lambda, set to 3,000, controls how strongly we limit overfitting. We average the predictions and use their spread to estimate uncertainty.

The second part is a hybrid correction. Correcting errors using the 16 most similar tested genes added 2.2 hits on the interleukin-2 screen, labeled IL-2, and 0.8 on a separate screen.""",

    """[SHRUTHI] To test that fairly, we split the genes once. Across the three gene groups, we used 6,900 for training, 3,833 for validation, and 4,600 for testing.

We tuned on 100 validation campaigns. Then, for paired evaluation: for the main comparison, we drew 500 pools of 3,000 genes each from those 4,600. Each method faced the same pools and starting batches. We resampled pools and training runs 4,000 times to estimate uncertainty. [Pause] With that setup, Dhanush will walk you through the methods and what we found.""",

    """[DHANUSH] Thanks, Shruthi. So, which fixed schedule came out on top? Two random rounds, then the upper confidence bound rule, or UCB. It favors large predicted effects and gives uncertain candidates a bonus. Looking at the totals, we went from 17.7 hits with random testing to 38.3 with the schedule, cutting testing cost per hit by 54%.""",

    """[DHANUSH] How did we adapt 6 families of methods? Starting with the first two, Double DQN uses a deep Q-network to estimate each rule’s future reward, and we trained it with the full state, the clock only, and gamma set to 0. Our 16-run pilot favored Advantage Actor-Critic, or A2C. The actor picks a rule, and the critic helps judge that choice.

Behaviour cloning gives A2C a warm start by copying the schedule first. A GRU adds memory, and a set encoder lets it read individual genes. GAE, or generalized advantage estimation, blends rewards over several rounds, and PPO, or proximal policy optimization, keeps each update small. And finally, CMA-ES, or covariance matrix adaptation evolution strategy, skips gradients altogether and searches directly over the 10-round schedule.""",

    """[DHANUSH] We taught A2C to copy the schedule. As the pipeline diagram shows, it reproduced all 10 rounds using the clock alone. Then we unlocked the other 30 inputs. That gave us 1.45 more hits than training from scratch. When did that advantage appear?""",

    """[DHANUSH] The learning curves show it immediately. In panel b, which compares how A2C starts, what it sees and how it values the return, the clone-start curve begins about 1 hit above the scratch start, and the bands show how much the runs vary. Over in panel a, Double DQN improves at first and then levels off at around 2,000 episodes.

In panels c and d, which cover memory and gene input and then the TC4 learners, the training curves mostly overlap, and in panel e, the CMA-ES schedule search shows no clear upward trend. And in panel f, policy entropy during training, where entropy measures how random the choices are, we see that for PPO, a method that limits policy changes, entropy rises to 1.3, whilst A2C becomes more decisive, dropping towards 0.4.""",

    """[DHANUSH] Did that translate into more hits? This forest plot shows every variant's final hits against the schedule. Across these 17 variants, 0 means matching the schedule. The first gold line, A2C, finished 0.37 hits ahead. Its 95% confidence interval runs from −0.40 to +1.11, entirely inside our 2-hit margin. [Pause] That’s a practical tie.""",

    """[DHANUSH] The discovery curves show where A2C helped. After 96 tests, A2C had found 8.1 hits versus 4.8. It switched to UCB sooner. By round 2, only 19% of campaigns still chose random testing. But as we keep screening and work through the rest of our budget, 32 assays per round, the hit counts converge, and that early lead nearly disappears by the end.""",

    """[DHANUSH] Could more information preserve that lead? Going from C1, the summary network, to C2 and then C3, we found that adding memory cost 0.70 hits. Adding individual gene inputs cost another 0.69 on average, though that interval crosses 0. All 3 runs ended up choosing whichever genes looked best immediately.""",

    """[DHANUSH] So, looking across all the methods, what actually made a learner work? This plot shows final hits against earlier discovery. Further right means earlier discovery, and higher means more final hits. The upper right is where the A2C clones cluster.

In the comparisons on the right, copying the schedule helped by 1.45 hits. In separate comparisons, seeing the full state and valuing future rewards each helped by 1.24. GAE combines feedback across several rounds. Compared with one-step updates, GAE and PPO reduced the area under the discovery curve by 0.006 and 0.009. Both found hits later. [Pause] Shruthi will take us through why RL tied, and what it means.""",

    """[SHRUTHI] Thanks, Dhanush. So, why was the schedule so hard to beat? Compare the observable and the privileged numbers. Across 3,360 replays, the agent could predict only half a hit of difference between rules. Seeing hidden outcomes could have yielded 6.37 hits. [Pause] Most of that information was out of reach.""",

    """[SHRUTHI] So, to wrap up. The fixed schedule, two random rounds and then UCB, more than doubled the yield of random testing for the same budget, and our predictor's local correction added another 2 to 3 hits. A2C matched that yield and found hits earlier. For a lab, that means fewer wasted assays and roughly half the cost per hit, and promising candidates showing up after the first few rounds, so validation and follow-up experiments could start while the screen is still running. Next, we would like to test gene-level actions and, ideally, a real lab campaign. Thank you.""",
] + SCRIPT_FULL[15:]

# Optional presenter references. Excluded from spoken timings.
GLOSSARY = {
    1: "RL = reinforcement learning. A learner improves its choices using feedback.",
    2: "CRISPR = clustered regularly interspaced short palindromic repeats. Here it refers to the gene-editing tool. IL-2 = interleukin-2. IFN-γ = interferon gamma. Both are signals immune cells use to communicate.",
    3: "MDP = Markov decision process, a model of sequential choices. UCB = upper confidence bound. μ is the predicted effect, σ is uncertainty and β weights the uncertainty bonus. γ controls the weight of future rewards.",
    4: "STRING is a database of protein associations. GenePT represents gene descriptions as numbers. An embedding is a numerical description. CI = confidence interval, a range of plausible values for an estimate.",
    5: "TC1–TC4 label four experimental stages. A bootstrap estimates uncertainty by repeatedly resampling the data.",
    6: "UCB = upper confidence bound. An assay here is one gene test.",
    7: "DQN = deep Q-network. A2C = Advantage Actor-Critic. TD = temporal difference, learning from successive predictions. GRU = gated recurrent unit, a network with memory. GAE = generalized advantage estimation. PPO = proximal policy optimization. CMA-ES = covariance matrix adaptation evolution strategy, a way to search directly for schedules. REINFORCE learns from the rewards following a choice.",
    9: "PPO = proximal policy optimization. Entropy measures randomness in the choices. A seed sets the randomness for one training run.",
    12: "MLP = multilayer perceptron, a feedforward network. GRU = gated recurrent unit, which keeps a memory of earlier batches.",
    13: "AUC = area under the discovery curve. Earlier hits increase this area. GAE = generalized advantage estimation. PPO = proximal policy optimization.",
    17: "kNN = k-nearest neighbors. lr = learning rate, the size of a training update. β weights uncertainty in UCB.",
    18: "AUC = area under the discovery curve. CI = confidence interval. TC4 is the fourth experiment stage.",
    19: "DP = dynamic programming. TD = temporal difference. TRPO = trust region policy optimization. DAgger = dataset aggregation, an imitation learning method.",
}
