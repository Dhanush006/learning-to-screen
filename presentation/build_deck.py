#!/usr/bin/env python3
"""Build the 5-minute HTML presentation for Learning to Screen.

python presentation/build_deck.py
  -> presentation/index.html                (references presentation/assets/)
  -> presentation/Learning_to_Screen.html   (single file: images inlined, speaker notes and presenter window kept)

Keys in the deck: arrows / space navigate, N notes panel, P presenter window (notes, timer, next slide), F fullscreen.
Every number on the slides comes from report/final_report.tex.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
import shutil
import subprocess
from pathlib import Path

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"

FIGS = {
    "fig0.png": ROOT / "report/figures/ai/fig0_problem.png",
    "fig0b.png": ROOT / "report/figures/ai/fig0b_rl_round.png",
    "fig1.png": ROOT / "report/figures/ai/fig1_formulation.png",
    "fig2.png": ROOT / "report/figures/ai/fig2_predictor.png",
    "fig3.png": ROOT / "report/figures/ai/fig3_protocol.png",
    "fig4.png": ROOT / "report/figures/ai/fig4_tc2_pipeline.png",
    "fig9.png": ROOT / "report/figures/ai/fig9_tc3_arch.png",
}

CHROME = "Learning to Screen &middot; RL for budgeted genetic screens"
FOOT = ('<div class="foot"><span>Dhanush Dhana Shekar &middot; Shruthi Venkataraman</span>'
        '<span>CSCE 642 &middot; Texas A&amp;M</span></div>')

# ---------------------------------------------------------------------------------------------------------------
# Charts (inline SVG, drawn from the accepted result tables)
# ---------------------------------------------------------------------------------------------------------------
def forest_svg() -> str:
    rows = [("DQN, full state", "TC1", 0.39, -1.08, 1.80, False),
            ("A2C from clone (primary)", "TC2", 0.37, -0.40, 1.11, True),
            ("A2C, summary MLP", "TC3", 0.51, -0.21, 1.24, False),
            ("A2C, new seeds", "TC4", 0.53, -0.22, 1.28, False),
            ("A2C + GAE(λ = 0.8)", "TC4", 0.14, -0.41, 0.66, False),
            ("PPO (ε = 0.1)", "TC4", -0.07, -0.67, 0.52, False),
            ("CMA-ES schedule", "TC4", -0.19, -1.15, 0.72, False)]
    W, H, x0, x1, top, step = 1630, 620, 540, 1320, 30, 70
    X = lambda v: x0 + (v + 2.5) / 5 * (x1 - x0)
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Forest plot: every learned controller minus the schedule, 95% CI, all inside the plus or minus 2-hit band">']
    s.append(f'<rect x="{X(-2):.0f}" y="10" width="{X(2)-X(-2):.0f}" height="{top+step*7-20}" fill="#C8A870" fill-opacity="0.08"/>')
    for v in (-2, 2):
        s.append(f'<line x1="{X(v):.0f}" y1="10" x2="{X(v):.0f}" y2="{top+step*7-10}" stroke="#C8A870" stroke-width="1.5" stroke-dasharray="6 7"/>')
    s.append(f'<line x1="{X(0):.0f}" y1="10" x2="{X(0):.0f}" y2="{top+step*7-10}" stroke="#E2DCD0" stroke-width="1.5"/>')
    for k, (name, tc, e, lo, hi, prim) in enumerate(rows):
        y = top + 20 + k * step
        col = "#C8A870" if prim else "#AAB4C4"
        fw = "600" if prim else "400"
        s.append(f'<text x="0" y="{y+8}" font-family="DM Sans" font-size="28" font-weight="{fw}" fill="{"#E2DCD0" if not prim else "#C8A870"}">{name}</text>')
        s.append(f'<text x="420" y="{y+8}" font-family="IBM Plex Mono" font-size="20" letter-spacing="2" fill="#6E7A90">{tc}</text>')
        s.append(f'<line x1="{X(lo):.0f}" y1="{y}" x2="{X(hi):.0f}" y2="{y}" stroke="{col}" stroke-width="{6 if prim else 4}" stroke-linecap="round"/>')
        s.append(f'<circle cx="{X(e):.0f}" cy="{y}" r="{12 if prim else 9}" fill="{col}"/>')
        s.append(f'<text x="{x1+24}" y="{y+8}" font-family="IBM Plex Mono" font-size="22" fill="{col}">{e:+.2f} [{lo:+.2f}, {hi:+.2f}]</text>'.replace("-", "−"))
    yb = top + step * 7 + 30
    for v in (-2, -1, 0, 1, 2):
        s.append(f'<text x="{X(v):.0f}" y="{yb}" text-anchor="middle" font-family="IBM Plex Mono" font-size="22" fill="#8A96A8">{v:+d}</text>'.replace("+0", "0").replace("-", "−"))
    s.append(f'<text x="{(x0+x1)/2:.0f}" y="{yb+40}" text-anchor="middle" font-family="DM Sans" font-size="22" fill="#8A96A8">hits per campaign vs the schedule (95% CI) · shaded: ±2-hit equivalence margin</text>')
    s.append("</svg>")
    return "".join(s)


def curve_svg() -> str:
    A = [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352]
    S = {"random": [1.55, 3.10, 4.76, 6.43, 8.06, 9.68, 11.25, 13.00, 14.54, 16.19, 17.74],
         "schedule": [1.55, 3.10, 4.76, 10.32, 14.80, 19.17, 23.45, 27.42, 31.23, 34.81, 38.32],
         "a2c": [1.55, 4.13, 8.12, 12.47, 16.64, 20.72, 24.57, 28.39, 31.98, 35.36, 38.69]}
    W, H, L, R, T, B = 1080, 620, 80, 1060, 20, 540
    X = lambda a: L + (a - 32) / 320 * (R - L)
    Y = lambda h: B - h / 40 * (B - T)
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Mean hits found against assays used on 500 IL-2 test campaigns">']
    for h in (0, 10, 20, 30, 40):
        s.append(f'<line x1="{L}" y1="{Y(h):.0f}" x2="{R}" y2="{Y(h):.0f}" stroke="#CAC4B4" stroke-width="1"/>')
        s.append(f'<text x="{L-16}" y="{Y(h)+7:.0f}" text-anchor="end" font-family="IBM Plex Mono" font-size="20" fill="#5A6270">{h}</text>')
    for a in (32, 96, 160, 224, 288, 352):
        s.append(f'<text x="{X(a):.0f}" y="{B+34}" text-anchor="middle" font-family="IBM Plex Mono" font-size="20" fill="#5A6270">{a}</text>')
    s.append(f'<text x="{(L+R)/2:.0f}" y="{B+74}" text-anchor="middle" font-family="DM Sans" font-size="22" fill="#5A6270">assays used (initial random batch of 32 included)</text>')
    s.append(f'<line x1="{X(96):.0f}" y1="{T}" x2="{X(96):.0f}" y2="{B}" stroke="#1A2030" stroke-width="1.5" stroke-dasharray="5 7"/>')
    sty = {"random": ("#9AA0A8", 3, "8 8"), "schedule": ("#2F5D8A", 5, ""), "a2c": ("#B8862F", 6, "")}
    for k in ("random", "schedule", "a2c"):
        c, w, d = sty[k]
        pts = " ".join(f"{X(a):.0f},{Y(h):.0f}" for a, h in zip(A, S[k]))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"' + (f' stroke-dasharray="{d}"' if d else "") + "/>")
    s.append(f'<circle cx="{X(96):.0f}" cy="{Y(8.12):.0f}" r="9" fill="#B8862F"/><circle cx="{X(96):.0f}" cy="{Y(4.76):.0f}" r="9" fill="#2F5D8A"/>')
    for k, (lab, c, d) in enumerate((("A2C from clone · 38.7 hits", "#B8862F", ""), ("Schedule · 38.3", "#2F5D8A", ""), ("Random · 17.7", "#9AA0A8", "8 8"))):
        yy = 430 + k * 36
        s.append(f'<line x1="{X(224)+30:.0f}" y1="{yy}" x2="{X(224)+80:.0f}" y2="{yy}" stroke="{c}" stroke-width="6"' + (f' stroke-dasharray="{d}"' if d else "") + '/>')
        s.append(f'<text x="{X(224)+94:.0f}" y="{yy+8}" font-family="DM Sans" font-size="24" font-weight="600" fill="{c}">{lab}</text>')
    s.append(f'<text x="{X(96)+12:.0f}" y="{B-14}" font-family="IBM Plex Mono" font-size="20" fill="#1A2030">96 assays</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------------------------------------------------------
# Slides: (title for the presenter, classes, inner HTML, notes)
# ---------------------------------------------------------------------------------------------------------------
S = []

S.append(("Cover", "cover-slide", """
<div class="cover">
  <div class="cover-meta"><span>CSCE 642 &middot; Deep Reinforcement Learning</span><span>Final project &middot; December 2026</span></div>
  <h1 class="display">Learning to <em>Screen</em></h1>
  <div class="rule-short"></div>
  <p class="lead cover-lead">Reinforcement learning for budgeted genetic perturbation screens.<br>
  With 352 assays, a bandit schedule finds <em>2.16&times;</em> the hits of random testing. Can RL do better?</p>
  <div class="cover-foot"><span>Dhanush Dhana Shekar &nbsp;/&nbsp; Shruthi Venkataraman</span><span>Texas A&amp;M University</span></div>
</div>""",
"""[0:00-0:18]  CORE
ON SCREEN:  title and the one-line question.

Learning to Screen. A lab with a few hundred assays must choose which genes to test next, round by round.

We asked one question: can reinforcement learning make that choice better than the strongest fixed rule we could build?"""))

S.append(("The setting", "", f"""
<div class="kicker">The setting</div>
<h2 class="h2">A lab can test only a small part of the <em>library</em></h2>
<div class="fig-wide frame"><img src="assets/fig0.png" alt="The problem: 3,000 candidate genes, about 150 hits unknown in advance, a budget of 352 assays; the question: which 32 genes to test next in each of 11 rounds, by a fixed rule or an RL policy"></div>
<div class="note-strip">Data: the Schmidt et al. CRISPR screens (IL-2 and IFN-&gamma; in primary T cells), replayed offline. A hit is the top 5% of a pool by absolute effect.</div>
""",
"""[0:18-0:40]  CORE
ON SCREEN:  three numbers, then the strip.

The setting. A CRISPR screen switches off one gene and measures a readout, here IL-2 and interferon-gamma in T cells.

We replay these screens offline. Each campaign draws 3,000 genes and has a budget of 352 assays. About 150 genes are hits: the top five percent by absolute effect.

Every round, the lab picks the next 32 genes.

IF ASKED:  the effect is the MAGeCK log-fold change averaged over two donors."""))

S.append(("Formulation", "cream", """
<div class="kicker">Formulation</div>
<h2 class="h2">Each campaign is a partially observed <em>MDP</em></h2>
<div class="data-split">
  <div class="data-fig"><img src="assets/fig0b.png" alt="One round as reinforcement learning: observe 32 numbers, act by choosing one of 8 rules, assay 32 genes, reward new hits over 150, repeat for 10 rounds"></div>
  <div class="data-side">
    <div class="ds"><span class="ds-n">S</span><div><b>Hidden state</b><br><span class="ds-x">Every outcome in the pool, including untested genes.</span></div></div>
    <div class="ds"><span class="ds-n">O</span><div><b>32 observed numbers</b><br><span class="ds-x">Clock, proxy hits, model fit, and a summary of each rule&rsquo;s proposal. Measured genes only.</span></div></div>
    <div class="ds"><span class="ds-n">A</span><div><b>1 of 8 batch rules</b><br><span class="ds-x">Random; UCB |&mu;| + &beta;&sigma;, &beta; &isin; {0, .5, 1, 2, 4}; k-means; local16.</span></div></div>
    <div class="ds"><span class="ds-n">R</span><div><b>New hits &divide; 150</b><br><span class="ds-x">&gamma; = 1, so the return is the recall of the 320 chosen assays.</span></div></div>
    <div class="ds-note"><em>Information boundary.</em> The true hit cutoff depends on unmeasured genes, so it feeds only the reward. A non-interference test enforces this.</div>
  </div>
</div>""",
"""[0:40-1:10]  CORE
ON SCREEN:  the formulation figure, then S, O, A, R on the right.

We model one campaign as a finite-horizon POMDP.

The hidden state is every outcome in the pool. The observation is 32 numbers computed only from measured genes.

The action is one of eight batch rules, not a gene: random, UCB at five betas, k-means, and a neighbour rule.

The reward is new hits over 150, gamma one, so the return is recall. The true hit cutoff depends on unmeasured genes, so it feeds only the reward; a test enforces that.

IF ASKED:  why rules and not genes? Choosing 32 of 3,000 is combinatorial, and about 150 positives per pool cannot train a gene-level policy. An earlier observation leaked the true hit rate; the test catches that leak."""))

S.append(("Predictor", "", """
<div class="kicker">Simulator and predictor</div>
<h2 class="h2">The predictor learns only from <em>measured</em> genes</h2>
<div class="split wide-fig">
  <div class="sp-l frame"><img src="assets/fig2.png" alt="Predictor: embeddings, bootstrap ridge ensemble, kNN residual correction"></div>
  <div class="sp-r">
    <div class="col-h">Two parts</div>
    <div class="item"><div class="item-t">Bootstrap ridge ensemble</div>
      <p class="body">5 kernel-ridge members, &lambda; = 3,000, on STRING network and GenePT text embeddings: a mean &mu; and a spread &sigma; for every untested gene.</p></div>
    <div class="item"><div class="item-t">Hybrid correction</div>
      <p class="body"><span class="mono">&delta; = &Sigma; w&middot;r &divide; (&Sigma; w + 2)</span> over the 16 most similar measured genes, with <em>honest</em> cross-fitted residuals r. The +2 shrinks &delta; when neighbours are few.</p></div>
    <div class="cmp">
      <div class="cmp-r hot"><span>Hybrid &minus; ridge, IL-2 test, same schedule</span><b>+2.21</b></div>
      <div class="cmp-r"><span>95% CI</span><b>[1.15, 3.24]</b></div>
      <div class="cmp-r"><span>Held-out tau screen</span><b>+0.77</b></div>
    </div>
  </div>
</div>""",
"""[1:10-1:38]  CORE
ON SCREEN:  the predictor figure, then the three numbers.

A five-member bootstrap kernel ridge on two gene embeddings, the STRING network and GenePT text, gives a mean and a spread.

Ridge alone explains little, so we add a local correction: the shrunken average error of the 16 most similar measured genes.

This adds 2.2 hits per campaign under the same rule, and 0.8 on a tau screen we held out.

IF ASKED:  lambda and the embeddings were chosen on validation campaigns. The 2-sigma intervals cover only 19 to 38 percent of outcomes, so sigma is a ranking heuristic, not a posterior."""))

S.append(("Protocol", "cream", """
<div class="kicker">Experimental protocol</div>
<h2 class="h2">Every choice on validation, every claim <em>paired</em></h2>
<div class="split wide-fig">
  <div class="sp-l"><img src="assets/fig3.png" alt="Protocol: gene split, paired evaluation, crossed bootstrap and margin"></div>
  <div class="sp-r">
    <ul class="dash">
      <li>Genes split once: 6,900 train &middot; 3,833 validation &middot; 4,600 test.</li>
      <li>Every hyperparameter and baseline chosen on <em>100 validation campaigns</em>, never on test.</li>
      <li>TC1: 200 pools per readout. TC2&ndash;TC4: 500 shared IL-2 pools, each with 3,000 genes drawn from the 4,600 test genes.</li>
      <li>95% CI from a <em>crossed bootstrap</em>: pools resampled jointly, training seeds per method; 4,000 draws.</li>
      <li>Fixed before the pilots: +1 hit is useful, &plusmn;2 hits is practical equivalence.</li>
      <li>Four frozen stages, TC1&ndash;TC4, each with one primary contrast.</li>
    </ul>
  </div>
</div>""",
"""[1:38-2:00]  CORE
ON SCREEN:  the protocol figure, then the six lines.

How we kept it honest.

Genes are split once into train, validation and test. Every choice is made on validation campaigns.

All methods run on the same 500 test pools with shared random draws, so every difference is paired.

The 95 percent interval comes from a crossed bootstrap over pools and training seeds. And before the pilots we fixed plus or minus two hits as practical equivalence.

IF ASKED:  the test genes were inspected in earlier cycles, so we call the test results development evidence. Two other screens, tau and SARS-CoV-2, were held out until the first frozen assessment."""))

S.append(("Baseline", "statement-slide", """
<div class="statement">
  <div class="kicker">The strongest fixed baseline</div>
  <h1 class="h1">Two random rounds, then <em>UCB</em>.</h1>
  <p class="lead" style="margin-top:22px">Explore, then exploit with an uncertainty bonus: a schedule from the bandit lectures, chosen from 18 on validation.</p>
  <div class="result-band">
    <div class="rb"><span class="rb-l">Schedule</span><span class="rb-v">38.3</span><span class="rb-l">hits / campaign</span></div>
    <div class="rb"><span class="rb-l">Random</span><span class="rb-v">17.7</span><span class="rb-l">hits / campaign</span></div>
    <div class="rb"><span class="rb-l">Yield</span><span class="rb-v">2.16&times;</span><span class="rb-l">same 352 assays</span></div>
    <div class="rb"><span class="rb-l">Difference</span><span class="rb-v">+20.6</span><span class="rb-l">[19.8, 21.4]</span></div>
    <div class="rb"><span class="rb-l">Cost per hit</span><span class="rb-v">&minus;54%</span><span class="rb-l">assay-only model</span></div>
  </div>
  <p class="verdict">Every learned controller has to beat <em>this</em>.</p>
</div>""",
"""[2:00-2:20]  CORE
ON SCREEN:  the five numbers. Read the yield.

First, the strongest fixed baseline.

A search over 18 schedules on validation picked: two random rounds, then UCB with beta one. That is explore-then-exploit from the bandit lectures.

It finds 38.3 hits against 17.7 for random: 2.16 times the yield, so the cost per hit falls by 54 percent.

Every learner has to beat this.

IF ASKED:  UCB scores a gene by |mu| plus beta sigma. Absolute value, because a hit is defined by absolute effect."""))

S.append(("Adapting RL", "cream", """
<div class="kicker">Adapting the course methods</div>
<h2 class="h2">Six RL families, one problem, one <em>baseline</em></h2>
<div class="tool-list">
  <div class="tool"><span class="tool-n">Double DQN</span><span class="tool-d">Q over the 8 rules; double target, replay 50k, target sync every 1,000 steps.</span><span class="tool-c">Full state, clock-only and &gamma; = 0 variants isolate where a gain comes from.</span></div>
  <div class="tool"><span class="tool-n">REINFORCE &middot; A2C</span><span class="tool-d">Categorical actor and critic; one-step TD advantage, entropy 0.01, 16 campaigns per update.</span><span class="tool-c">A2C selected in a 16-run validation pilot.</span></div>
  <div class="tool"><span class="tool-n">Behaviour cloning</span><span class="tool-d">The actor starts as an exact clone of the schedule, then RL fine-tunes it.</span><span class="tool-c">Imitation as a warm start, not as the goal.</span></div>
  <div class="tool"><span class="tool-n">GRU &middot; set encoder</span><span class="tool-d">Memory over the campaign; a permutation-invariant view of measured genes and proposals.</span><span class="tool-c">Is the 32-number summary losing information?</span></div>
  <div class="tool"><span class="tool-n">GAE(&lambda;) &middot; PPO</span><span class="tool-d">&lambda;-returns for the advantage; clipped surrogate with 4 epochs per batch.</span><span class="tool-c">Eligibility traces and trust regions.</span></div>
  <div class="tool"><span class="tool-n">CMA-ES</span><span class="tool-d">Derivative-free search over 80 scores: one rule per round for 10 rounds.</span><span class="tool-c">Optimises the schedule directly.</span></div>
</div>""",
"""[2:20-2:55]  CORE
ON SCREEN:  six rows. Name each family, one clause each.

Then we adapted the course's RL families to this problem.

Double DQN learns a Q-value per rule, with full-state, clock-only and gamma-zero variants to isolate any gain.

REINFORCE and A2C learn a policy and critic directly; a pilot picked A2C, which we start from a clone of the schedule.

A GRU and a set encoder add memory and gene-level detail. GAE and PPO add lambda-returns and a trust region. CMA-ES searches schedules directly.

IF ASKED:  every value was tuned on validation only; the full table is in the appendix and in Table 2 of the report."""))

S.append(("Warm start", "", """
<div class="kicker">The key adaptation &middot; TC2</div>
<h2 class="h2">Clone the schedule, then let RL <em>fine-tune</em> it</h2>
<div class="split wide-fig">
  <div class="sp-l frame"><img src="assets/fig4.png" alt="TC2 pipeline: behaviour cloning, A2C fine-tuning and three ablations"></div>
  <div class="sp-r">
    <p class="body">The clone&rsquo;s first layer reads only the clock, so its greedy action <em>equals the schedule</em> in all 10 rounds. The other 30 inputs start at zero but stay trainable.</p>
    <div class="cmp">
      <div class="cmp-r hot"><span>A2C &minus; schedule (primary)</span><b>+0.37</b></div>
      <div class="cmp-r"><span>clone start &minus; scratch start</span><b>+1.45</b></div>
      <div class="cmp-r"><span>full state &minus; clock only</span><b>+1.24</b></div>
      <div class="cmp-r"><span>&gamma; = 1 &minus; &gamma; = 0</span><b>+1.24</b></div>
    </div>
    <p class="body">Without the full state or the delayed return, A2C turns greedy, drops the random rounds and loses <em>about 0.9 hits</em>.</p>
  </div>
</div>""",
"""[2:55-3:20]  CORE
ON SCREEN:  the pipeline figure, then four contrasts.

The key adaptation is the warm start.

We clone the schedule by behaviour cloning. The first layer sees only the clock, so the clone reproduces the schedule exactly. Then RL fine-tunes from there with the full observation.

Starting from the clone beats starting from scratch by 1.45 hits.

Without the full state, or with gamma zero, A2C turns greedy and loses about 0.9 hits: exploration pays off only later.

IF ASKED:  the clone uses an epsilon-soft target, 0.9 teacher and 0.1 uniform, on 200 training campaigns; the critic is pre-fitted to the schedule's returns. 5 seeds times 4,000 campaigns each."""))

S.append(("Learning curves", "", """
<div class="kicker">How the learners trained &middot; mean and seed range &middot; training campaigns</div>
<h2 class="h2">Learning curves: a strong start, then <em>small</em> moves</h2>
<div class="fig-wide frame"><img src="assets/learning_curves.png" alt="Six panels of learning curves: DQN, A2C ablations, TC3 architectures, TC4 learners, CMA-ES fitness and policy entropy"></div>""",
""))

S.append(("Main result", "", f"""
<div class="kicker">Main result &middot; every variant on one scale &middot; IL-2 test</div>
<h2 class="h2">Seventeen variants, one answer: RL <em>ties</em> the schedule</h2>
<div class="fig-wide frame"><img src="assets/landscape_forest.png" alt="Every variant: final hits against the schedule with 95% CI, grouped by family; all learned controllers inside the plus or minus 2-hit band"></div>
""",
"""[3:20-3:45]  KEY
ON SCREEN:  the forest plot. Point at the gold line first.

The main result. Each line is one learner minus the schedule, with its 95 percent interval.

The primary test, in gold: A2C fine-tuned from the clone, plus 0.37, interval minus 0.40 to 1.11.

Every other method also falls inside the plus-minus-two band.

So RL matched the strong baseline. It did not beat it.

IF ASKED:  TC4's one-step A2C with new seeds replicated TC2: plus 0.53 against plus 0.37. CMA-ES returned three different schedules; none beat the original on validation."""))

S.append(("Earlier discovery", "cream", f"""
<div class="kicker">Secondary result</div>
<h2 class="h2">But A2C finds its hits <em>earlier</em></h2>
<div class="split curve-split">
  <div class="sp-l">{curve_svg()}</div>
  <div class="sp-r">
    <div class="cmp">
      <div class="cmp-r hot"><span>Hits after 96 assays: A2C vs schedule</span><b>8.1 vs 4.8</b></div>
      <div class="cmp-r"><span>Difference at 96 assays</span><b>+3.36</b></div>
      <div class="cmp-r"><span>Area under the discovery curve</span><b>+0.0090</b></div>
      <div class="cmp-r"><span>95% CI</span><b>[0.0060, 0.0120]</b></div>
    </div>
    <p class="body">A2C switches to UCB earlier: in round 1 it keeps the random batch in 58% of campaigns and in round 2 only 19%. Same final count, <em>earlier candidates</em>, not fewer assays.</p>
  </div>
</div>""",
"""[3:45-4:02]  CORE
ON SCREEN:  the discovery curve, then the numbers.

Where RL did help: timing.

A2C learned to switch from random batches to UCB earlier than the schedule. After 96 assays it has 8.1 hits against 4.8.

The curves meet by the end; the area under the curve rises by 0.009.

This is a secondary, unadjusted result: earlier candidates, not fewer assays."""))

S.append(("History and gene input", "", """
<div class="kicker">Does more information help? &middot; TC3</div>
<h2 class="h2">Memory and gene-level input did <em>not</em> help</h2>
<div class="fig-wide frame"><img src="assets/fig9.png" alt="TC3 actor architectures: summary MLP, GRU over summary, GRU plus set encoder"></div>
<div class="result-band">
  <div class="rb"><span class="rb-l">History &middot; C2 &minus; C1</span><span class="rb-v">&minus;0.70</span><span class="rb-l">[&minus;1.36, &minus;0.04]</span></div>
  <div class="rb"><span class="rb-l">Gene input &middot; C3 &minus; C2</span><span class="rb-v">&minus;0.69</span><span class="rb-l">[&minus;1.58, 0.18]</span></div>
  <div class="rb"><span class="rb-l">C1 &minus; schedule</span><span class="rb-v">+0.51</span><span class="rb-l">[&minus;0.21, 1.24]</span></div>
  <div class="rb"><span class="rb-l">C3 seeds</span><span class="rb-v">3 / 3</span><span class="rb-l">collapsed to greedy</span></div>
  <div class="rb"><span class="rb-l">Actor size</span><span class="rb-v">6.8k&rarr;61k</span><span class="rb-l">parameters</span></div>
</div>""",
"""[4:02-4:20]  QUICK
ON SCREEN:  the three architectures, then the band.

Could more information help?

We gave A2C a GRU over the history, and a set encoder over measured genes and proposals.

History cost 0.70 hits. Richer input was minus 0.69 and inconclusive. All three set-encoder seeds collapsed to the greedy rule.

IF ASKED:  each comparison changes size and information together, so neither isolates one cause."""))

S.append(("What worked", "", """
<div class="kicker">Across all methods &middot; what made a learner work here</div>
<h2 class="h2">Start strong, see the state, credit the future, <em>update gently</em></h2>
<div class="split wide-fig">
  <div class="sp-l frame"><img src="assets/landscape_scatter.png" alt="Final hits against earlier discovery for eleven variants; the warm-started one-step A2C variants sit top right"></div>
  <div class="sp-r">
    <div class="cmp">
      <div class="cmp-r hot"><span>Warm start: clone &minus; scratch</span><b>+1.45</b></div>
      <div class="cmp-r hot"><span>Delayed return: &gamma; = 1 &minus; &gamma; = 0</span><b>+1.24</b></div>
      <div class="cmp-r hot"><span>State: full &minus; clock only</span><b>+1.24</b></div>
      <div class="cmp-r"><span>&lambda;-returns: GAE &minus; one-step (AUC)</span><b>&minus;0.006</b></div>
      <div class="cmp-r"><span>Trust region: PPO &minus; one-step (AUC)</span><b>&minus;0.009</b></div>
      <div class="cmp-r"><span>Capacity: GRU &minus; MLP</span><b>&minus;0.70</b></div>
    </div>
    <p class="body">Remove the return or the state and the policy turns <em>greedy</em>. Add variance, conservatism or capacity and it drifts back towards the schedule.</p>
  </div>
</div>""",
""))

S.append(("Why RL ties", "cream", """
<div class="kicker">Why RL ties</div>
<h2 class="h2">Most of the value depends on what the policy cannot <em>see</em></h2>
<div class="stat-row light">
  <div class="stat"><div class="stat-v">+0.52</div><div class="stat-l">observable</div></div>
  <div class="stat"><div class="stat-v">+6.37</div><div class="stat-l">privileged</div></div>
  <div class="stat"><div class="stat-v">&minus;0.9</div><div class="stat-l">if greedy</div></div>
  <div class="stat wide"><div class="stat-note">A learnability probe (140 campaigns &times; 3 rounds &times; 8 actions, 3,360 replays): features the policy can see predict about half a hit between rules; a choice that sees hidden outcomes would gain 6.4.</div></div>
</div>
<div class="claims">
  <div class="claim yes"><div class="claim-h">Supported by the evidence</div><ul class="dash">
    <li>Bandit exploration doubles the yield: <em>2.16&times;</em> random.</li>
    <li>Local evidence in the predictor adds 2&ndash;3 hits.</li>
    <li>RL reproduces the schedule and finds hits earlier.</li></ul></div>
  <div class="claim no"><div class="claim-h">Not shown</div><ul class="dash">
    <li>A gain in final hits from any RL method.</li>
    <li>A benefit of history or gene-level input.</li>
    <li>Anything beyond this action set and observation.</li></ul></div>
</div>""",
"""[4:20-4:45]  KEY
ON SCREEN:  three numbers, then two columns.

Why does RL tie?

A probe on training campaigns shows that what the policy can observe predicts only about half a hit of difference between rules. A choice that sees the hidden outcomes would gain 6.4.

So most of the gap is not learnable from what a lab can see.

With eight rule-level actions and this observation, the schedule is close to what these learners can reach. That is a statement about this action space, not about RL in general."""))

S.append(("Close", "statement-slide", """
<div class="statement">
  <div class="kicker">Takeaways</div>
  <h1 class="h1">Bandit exploration does the heavy lifting. RL <em>matches</em> it, and finds hits earlier.</h1>
  <div class="sum-grid">
    <div><div class="sum-k">What worked</div><p class="body">Two random rounds, then UCB: 2.16&times; the hits of random testing for the same budget.</p></div>
    <div><div class="sum-k">What the predictor added</div><p class="body">A local residual correction: +2.2 hits on IL-2, +0.8 on a held-out screen.</p></div>
    <div><div class="sum-k">What RL added</div><p class="body">Six families, one tie on final hits; earlier discovery on a secondary metric.</p></div>
    <div><div class="sum-k">Next test</div><p class="body">Gene-level actions, a richer state, and a prospective laboratory campaign.</p></div>
  </div>
</div>""",
"""[4:45-5:00]  CORE
ON SCREEN:  the headline and four boxes. Then stop.

So: bandit exploration does the heavy lifting. Local evidence in the predictor adds two to three hits. And deep RL, across six families from the course, matched that baseline and found hits earlier.

Gene-level actions or a richer state are the next test.

Thank you."""))

MAIN = len(S)

# ---- appendix --------------------------------------------------------------------------------------------------
S.append(("Appendix", "cream chapter-slide", """
<div class="chapter"><div class="ch-n">APPENDIX</div><h1 class="h1" style="margin-top:18px">For <em>questions</em></h1>
<p class="lead" style="margin-top:20px">Hyperparameters &middot; TC4 contrasts &middot; course map &middot; cost scenario</p></div>""",
"Q&A only. Do not present past here."))

S.append(("Hyperparameters", "cream", """
<div class="kicker">How each value was chosen &middot; validation campaigns only</div>
<h2 class="h2">Hyperparameter selection</h2>
<table class="numbers">
<tr><th>Setting</th><th class="num">Tried</th><th class="src">Chosen</th></tr>
<tr><td>Gene features, ridge &lambda;</td><td class="num">3 sets &times; &lambda; &isin; {300, 1k, 3k, 10k}</td><td class="src">both embeddings, &lambda; = 3,000</td></tr>
<tr><td>Predictor</td><td class="num">ridge; kNN 16, 64; hybrid 16, 64</td><td class="src">hybrid, k = 16</td></tr>
<tr class="hot"><td>Baseline schedule</td><td class="num">9 rules, bandit, 18 schedules</td><td class="src">random &times; 2, then UCB &beta; = 1</td></tr>
<tr><td>DQN optimiser</td><td class="num">lr &times; target sync &times; double, 2 seeds</td><td class="src">lr 1e-3, sync 1,000, double</td></tr>
<tr><td>DQN horizon</td><td class="num">1,000 pilot, one declared 4,000 check</td><td class="src">4,000 episodes</td></tr>
<tr><td>Policy-gradient learner</td><td class="num">REINFORCE/A2C &times; lr &times; clone/scratch</td><td class="src">A2C, lr 3e-4, clone start</td></tr>
<tr><td>GAE &lambda;, PPO &epsilon;</td><td class="num">&lambda; &isin; {0.95, 0.8}; &epsilon; &isin; {0.2, 0.1}</td><td class="src">&lambda; = 0.8; &epsilon; = 0.1</td></tr>
<tr><td>CMA-ES</td><td class="num">not tuned</td><td class="src">&sigma;&#8320; 0.5, pop. 17, 50 generations</td></tr>
</table>""",
"Backup: if asked how a value was chosen. Every choice used the 100 validation campaigns; nothing was tuned on test."))

S.append(("TC4 detail", "", """
<div class="kicker">TC4 &middot; 3 seeds per arm &middot; exploratory, unadjusted</div>
<h2 class="h2">&lambda;-returns, PPO and CMA-ES on the final setup</h2>
<table class="numbers dark">
<tr><th>Contrast</th><th class="num">Final hits [95% CI]</th><th class="src">AUC [95% CI]</th></tr>
<tr><td>A1 GAE(&lambda; = 0.8) &minus; A0 one-step</td><td class="num">&minus;0.39 [&minus;1.04, 0.26]</td><td class="src">&minus;0.0058 [&minus;0.0088, &minus;0.0030]</td></tr>
<tr><td>A2 PPO &minus; A0</td><td class="num">&minus;0.60 [&minus;1.27, 0.06]</td><td class="src">&minus;0.0085 [&minus;0.0116, &minus;0.0056]</td></tr>
<tr class="hot"><td>A0 one-step A2C &minus; schedule</td><td class="num">+0.53 [&minus;0.22, 1.28]</td><td class="src">+0.0094 [0.0063, 0.0126]</td></tr>
<tr><td>A1 &minus; schedule</td><td class="num">+0.14 [&minus;0.41, 0.66]</td><td class="src">+0.0036 [0.0015, 0.0059]</td></tr>
<tr><td>A2 &minus; schedule</td><td class="num">&minus;0.07 [&minus;0.67, 0.52]</td><td class="src">+0.0009 [&minus;0.0010, 0.0028]</td></tr>
<tr><td>A10 CMA-ES &minus; schedule</td><td class="num">&minus;0.19 [&minus;1.15, 0.72]</td><td class="src">+0.0050 [0.0004, 0.0092]</td></tr>
</table>
<div class="note-strip">The learners differ mainly in when they switch to UCB: in round 2, one-step A2C uses UCB &beta; = 1 in 80% of campaigns, GAE in 37%, PPO in 14%, the schedule in 0%.</div>""",
"Backup: TC4 numbers. A0 replicates TC2 with new seeds. Lambda > 0 and PPO found hits later than one-step A2C on AUC."))

S.append(("Course map", "cream", """
<div class="kicker">Relation to the course</div>
<h2 class="h2">Where each lecture appears</h2>
<table class="numbers">
<tr><th>Lecture</th><th class="num">Role here</th><th class="src">Status</th></tr>
<tr><td>Multi-armed bandits</td><td class="num">UCB rules, Thompson bandit, schedule</td><td class="src">tested</td></tr>
<tr><td>MDPs &middot; DP</td><td class="num">finite-horizon POMDP</td><td class="src">formulation; no transition model for DP</td></tr>
<tr><td>Monte Carlo &middot; TD</td><td class="num">REINFORCE pilot; TD inside DQN, A2C</td><td class="src">tested</td></tr>
<tr><td>n-step &middot; eligibility traces</td><td class="num">GAE(&lambda;), forward view</td><td class="src">tested (TC4)</td></tr>
<tr><td>DQN &middot; double DQN</td><td class="num">Q over 8 rules</td><td class="src">tested (TC1)</td></tr>
<tr><td>Policy gradient &middot; actor-critic</td><td class="num">A2C</td><td class="src">tested (TC2&ndash;TC4)</td></tr>
<tr><td>Trust regions</td><td class="num">PPO</td><td class="src">tested (TC4); TRPO not run</td></tr>
<tr><td>Imitation &middot; transfer</td><td class="num">behaviour cloning; zero-shot to other screens</td><td class="src">tested; DAgger not run</td></tr>
<tr><td>Derivative-free</td><td class="num">CMA-ES schedule search</td><td class="src">tested (TC4)</td></tr>
</table>""",
"Backup: which course topics the project used, and which were not applicable or not run."))

S.append(("Cost scenario", "", """
<div class="kicker">Practical significance &middot; hypothetical assay prices</div>
<h2 class="h2">What the gains are worth to a lab</h2>
<table class="numbers dark">
<tr><th>Quantity (TC2, 500 IL-2 campaigns)</th><th class="num">c = $50 per assay</th><th class="src">Reading</th></tr>
<tr><td>Cost per expected hit: random</td><td class="num">$992.22</td><td class="src">17.74 hits for $17,600</td></tr>
<tr class="hot"><td>Cost per expected hit: schedule</td><td class="num">$459.31</td><td class="src">&minus;53.7% against random</td></tr>
<tr><td>Cost per expected hit: A2C</td><td class="num">$454.95</td><td class="src">gain interval includes zero</td></tr>
<tr><td>Break-even controller cost, observed gain</td><td class="num">$168.84</td><td class="src">per campaign</td></tr>
<tr><td>Break-even at the lower 95% limit</td><td class="num">&minus;$182.83</td><td class="src">RL may cost more per hit</td></tr>
</table>
<div class="note-strip">Both methods run 11 batches, so earlier discovery saves calendar time only if follow-up can start before the screen ends.</div>""",
"Backup: cost per hit = 352c / mean hits. Break-even K = S (H_new - H_old) / H_old."))

# ---------------------------------------------------------------------------------------------------------------
sys.path.insert(0, str(HERE))
from video_script import SCRIPT, SCRIPT_FULL, WPM, GLOSSARY  # noqa: E402


def _int_words(n: int) -> int:
    """Number of spoken words for a whole number, e.g. 352 -> three hundred fifty-two -> 3."""
    if n < 100:
        return 1
    if n < 1000:
        return 2 + (n % 100 > 0)
    return _int_words(n // 1000) + 1 + (_int_words(n % 1000) if n % 1000 else 0)


def _num_words(tok: str) -> int:
    """Spoken words for a numeral token such as 3,360 / 0.37 / -0.40 / +1.11 / 54% / 96."""
    m = re.search(r"(\d[\d,]*)(?:\.(\d+))?", tok)
    whole, frac = int(m.group(1).replace(",", "")), m.group(2) or ""
    w = (0 if whole == 0 and frac else _int_words(whole)) + (1 + len(frac) if frac else 0)
    return w + bool(re.search(r"[%−+-]", tok))      # "percent", "minus", "plus"


def nwords(text: str) -> int:
    """Spoken words only: delivery cues in [square brackets] are not read aloud; numerals count as read aloud."""
    toks = re.sub(r"\[[^\]]*\]", " ", text).split()
    return sum(_num_words(t) if re.search(r"\d", t) and not re.search(r"[A-Za-z]", t) else 1 for t in toks)


def speaker(text: str) -> str:
    m = re.match(r"\s*\[(SHRUTHI|DHANUSH)\]", text)
    return f"{m.group(1).title()} · " if m else ""

assert len(SCRIPT) == len(S), (len(SCRIPT), len(S))


def mmss(sec: float) -> str:
    return f"{int(sec // 60)}:{int(round(sec % 60)):02d}" if round(sec % 60) < 60 else f"{int(sec // 60) + 1}:00"


def timed_notes():
    """Speaker notes = the verbatim script, headed by its time slot (main deck) or 'Backup' (appendix)."""
    out, md, t0 = {}, [], 0.0
    md.append("# Learning to Screen: video script\n")
    md.append(f"Slides 1-{MAIN} form the video; timings allow {WPM} words per minute with one second per slide change and each [Pause]. Other bracketed cues are silent and overlap speech; "
              "the appendix scripts are for questions.\n")
    for n, ((title, *_), text) in enumerate(zip(S, SCRIPT), 1):
        words = nwords(text)
        if n <= MAIN:
            t1 = t0 + words / WPM * 60 + text.count("[Pause]")
            head = f"{speaker(text)}Slide {n} / {MAIN} · {title}  ·  {words} words"
            head = f"{mmss(t0)}–{mmss(t1)} · {head}"
            t0 = t1 + int(n < MAIN)
        else:
            head = f"[Backup]  {title}  ·  {words} words"
        out[str(n)] = head + "\n\n" + text
        if n in GLOSSARY:
            out[str(n)] += "\n\nReference only (silent)\n" + GLOSSARY[n]
        md.append(f"## {head}\n\n{text}\n")
    md.append("## Terminology for questions (not spoken)\n")
    for slide, entry in GLOSSARY.items():
        md.append(f"**Slide {slide}** — {entry}\n")
    md.insert(2, f"Spoken words on slides 1-{MAIN}: {sum(nwords(s) for s in SCRIPT[:MAIN])}.\n")
    return out, "\n".join(md), t0


CSS = (HERE / "deck.css").read_text()
JS = (HERE / "deck.js").read_text()


def build(inline: bool) -> str:
    total = len(S)
    sec = []
    for n, (title, cls, inner, notes) in enumerate(S, 1):
        if "cover-slide" in cls or "statement-slide" in cls or "chapter-slide" in cls:
            sec.append(f'<section class="slide {cls}" data-n="{n}"><div class="body-region anim">{inner}</div></section>')
        else:
            label = CHROME if n <= MAIN else "Appendix"
            pos = f"{n:02d} / {MAIN:02d}" if n <= MAIN else f"A{n-MAIN-1}"
            sec.append(f'<section class="slide {cls}" data-n="{n}"><div class="chrome"><span>{label}</span><span>{pos}</span></div>'
                       f'<div class="body-region anim">{inner}</div>{FOOT}</section>')
    notes, _, _ = timed_notes()
    titles = {str(n): s[0] for n, s in enumerate(S, 1)}
    html = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Learning to Screen</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400;1,8..60,600&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body>
<div class="deck-viewport"><div class="deck-stage" id="stage">
{chr(10).join(sec)}
</div></div>
<div class="progress" id="prog"></div>
<div class="hint">&larr; &rarr; navigate &nbsp;&middot;&nbsp; N notes &nbsp;&middot;&nbsp; P presenter &nbsp;&middot;&nbsp; F fullscreen</div>
<aside id="notes"><h4>Speaker notes</h4><pre id="notetext"></pre></aside>
<script>
const NOTES={json.dumps(notes)};
const TITLES={json.dumps(titles)};
const MAIN={MAIN};
{JS}
</script>
</body></html>"""
    if inline:
        for rel in sorted(set(re.findall(r'src="(assets/[^"]+)"', html))):
            p = HERE / rel
            mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            html = html.replace(f'src="{rel}"', f'src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"')
    return html


def main():
    ASSETS.mkdir(exist_ok=True)
    for name, src in FIGS.items():
        if src.exists() or not (ASSETS / name).exists():
            shutil.copyfile(src, ASSETS / name)
    (HERE / "index.html").write_text(build(inline=False))
    (HERE / "Learning_to_Screen.html").write_text(build(inline=True))
    _, md, total = timed_notes()
    (HERE / "video_script.md").write_text(md)
    words_full = sum(len(s.split()) for s in SCRIPT_FULL[:MAIN])
    full = ["# Learning to Screen: full-length script (rehearsal; about %s at %d wpm)\n" % (mmss(words_full / WPM * 60), WPM)]
    for n, ((title, *_), text) in enumerate(zip(S, SCRIPT_FULL), 1):
        full.append(f"## Slide {n} · {title}\n\n{text}\n")
    (HERE / "video_script_full.md").write_text("\n".join(full))
    print(f"{len(S)} slides ({MAIN} main); video script {sum(nwords(s) for s in SCRIPT[:MAIN])} words, "
          "-> presentation/video_script.md")


if __name__ == "__main__":
    main()
