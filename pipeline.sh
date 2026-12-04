#!/usr/bin/env bash
# Learning to Screen: the whole pipeline behind one executable.
#
#   ./pipeline.sh setup              create .venv and install the package (Python 3.11)
#   ./pipeline.sh data               download the raw screens and embeddings, build the caches, run the sanity checks
#   ./pipeline.sh test               run the unit tests (118 tests)
#   ./pipeline.sh demo               run every stage end to end on CPU at toy scale (about 5 minutes):
#                                    simulator + predictor, baselines, DQN (TC1), behaviour cloning + A2C (TC2),
#                                    GRU / set-encoder A2C (TC3), GAE, PPO and CMA-ES (TC4), held-out test evaluation
#   ./pipeline.sh local              setup + data + test + demo (what a grader can run on a laptop)
#   ./pipeline.sh cluster <stage>    submit the full-scale runs used in the report to Slurm (A100 GPUs, TAMU Grace):
#                                    stage = tc1 | tc2 | tc3 | tc4. Stages run in this order; each stage chains its
#                                    steps with afterok dependencies. Set REPO and L2S_ENV for your cluster.
#   ./pipeline.sh analyze            rebuild every result table from results/ (after the cluster runs)
#   ./pipeline.sh figures            rebuild the report figures from results/
#   ./pipeline.sh report             build report/final_report.pdf and the contribution statements (tectonic)
#   ./pipeline.sh slides             build the HTML presentation and the video script
#
# The full-scale runs take several GPU-hours (about 6.2 A100-hours over TC1-TC4) and cannot run as one local job;
# `demo` runs the same code paths with small budgets, and `cluster` lists the exact commands behind every number.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
DEMO=${DEMO:-results/demo}

say() { printf '\n== %s\n' "$*"; }

setup() {
  say "setup: .venv with Python 3.11"
  [ -x .venv/bin/python ] || python3.11 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -e .
  .venv/bin/python -c "import l2s, torch, cma; print('l2s ok; torch', torch.__version__)"
}

data() {
  say "data: download raw inputs (about 2 GB, mostly GenePT)"
  PY="$PY" ./scripts/download_data.sh
  say "data: build the common-gene caches (STRING, GenePT, both) and sanity checks"
  "$PY" -m l2s.data build-common
  say "data: build the reserved screens (tau, SARS-CoV-2)"
  "$PY" -m l2s.data build-independent
}

test_() {
  say "test: unit tests"
  "$PY" -m pytest -q
}

demo() {
  local V="--set eval.n_val_pools=4 --set eval.batch=4"          # 4 validation campaigns per evaluation
  local T="--set eval.mode=test --set eval.n_test_pools=8 --set eval.batch=8"   # 8 held-out test campaigns
  local CL="--set clone.path=$DEMO/tc2/clone/clone.pt"
  local T3="--set tc3.ledger=null --set tc3.clone_dir=$DEMO/tc3/clone --set tc3.preproc=$DEMO/tc3/clone/preproc.pt"
  T3="$T3 --set tc3.corpus=8 --set tc3.clone_epochs=50 --set tc3.recovery_pools=4"
  mkdir -p "$DEMO"
  say "demo TC1: fixed rules, bandit schedule, Double DQN (40 episodes)"
  "$PY" -m l2s.run_torch --config configs/tc1/rule.yaml --readout il2 --set agent.rule=0 --set name=random \
      --out "$DEMO/tc1/random" $V --device cpu
  "$PY" -m l2s.run_torch --config configs/tc1/schedule.yaml --readout il2 --out "$DEMO/tc1/schedule" $V --device cpu
  "$PY" -m l2s.run_torch --config configs/tc1/dqn.yaml --readout il2 --set train.episodes=40 --set train.vec_n=8 \
      --out "$DEMO/tc1/dqn_full" $V --device cpu
  say "demo TC2: behaviour clone of the schedule, then A2C fine-tuning (32 campaigns)"
  "$PY" -m l2s.run_pg --config configs/tc2/pg.yaml --method clone_build --set clone.corpus=8 --set clone.epochs=50 \
      $CL --out "$DEMO/tc2/clone" $V --device cpu
  "$PY" -m l2s.run_pg --config configs/tc2/pg.yaml --method pg --set agent.algo=a2c --set agent.lr=0.0003 \
      --set agent.init=clone --set train.episodes=32 $CL --out "$DEMO/tc2/a2c_warm" $V --device cpu
  "$PY" -m l2s.run_pg --config configs/tc2/pg.yaml --method pg --set agent.algo=a2c --set agent.lr=0.0003 \
      --set agent.init=scratch --set train.episodes=32 $CL --out "$DEMO/tc2/a2c_scratch" $V --device cpu
  say "demo TC3: clones for the three actors, then GRU + set-encoder A2C (32 campaigns)"
  "$PY" -m l2s.run_tc3 --config configs/tc3/hist.yaml --method clone_build $T3 --out "$DEMO/tc3/clone" $V --device cpu
  "$PY" -m l2s.run_tc3 --config configs/tc3/hist.yaml --method pg --set tc3.condition=gru_rich --set train.episodes=32 \
      $T3 --out "$DEMO/tc3/gru_rich" $V --device cpu
  say "demo TC4: A2C with GAE(lambda), PPO, CMA-ES over schedules"
  "$PY" -m l2s.run_tc4 --config configs/tc4/p1.yaml --method pg --set agent.algo=a2c_gae --set agent.lam=0.8 \
      --set train.episodes=32 $CL --out "$DEMO/tc4/gae" $V
  "$PY" -m l2s.run_tc4 --config configs/tc4/p1.yaml --method pg --set agent.algo=ppo --set agent.lam=0.95 \
      --set agent.clip_eps=0.1 --set train.episodes=32 $CL --out "$DEMO/tc4/ppo" $V
  "$PY" -m l2s.run_tc4 --config configs/tc4/p1.yaml --method cma --set cma.generations=2 --set cma.pools=4 \
      --set cma.batch=16 $CL --out "$DEMO/tc4/cma" $V
  say "demo: held-out test campaigns (paired pools) for the trained A2C and the schedule"
  "$PY" -m l2s.run_pg --config configs/tc2/pg.yaml --method eval --policy ckpt --policy_from "$DEMO/tc2/a2c_warm" \
      $CL $T --out "$DEMO/test/a2c_warm" --device cpu
  "$PY" -m l2s.run_pg --config configs/tc2/pg.yaml --method eval --policy schedule $CL $T \
      --out "$DEMO/test/schedule" --device cpu
  "$PY" scripts/demo_summary.py "$DEMO"
}

# ---- full scale on Slurm --------------------------------------------------------------------------------------------
submit() {  # submit <joblist> <slurm script> <lines per task> [dependency job id]; prints the job id
  local list=$1 script=$2 per=$3 dep=${4:-}
  local n; n=$(grep -cv '^\s*#' "$list")
  local arr=$(( (n + per - 1) / per - 1 ))
  sbatch --parsable ${dep:+--dependency=afterok:$dep} --export=ALL,JOBLIST="$list",PER="$per" \
      --array=0-"$arr" "$script"
}

cluster() {
  command -v sbatch >/dev/null || { echo "sbatch not found: run 'cluster' on a Slurm login node"; exit 1; }
  mkdir -p logs
  case "${1:-}" in
    tc1)  # predictor choice -> fixed-rule portfolio and schedule search -> DQN pilot -> DQN confirmation -> test
      j=$(submit configs/jobs/tc1/gpu_pred.txt      slurm/gpu.slurm 4)
      j=$(submit configs/jobs/tc1/gpu_portfolio.txt slurm/gpu.slurm 6 "$j")
      j=$(submit configs/jobs/tc1/gpu_pilot.txt     slurm/gpu.slurm 3 "$j")
      j=$(submit configs/jobs/tc1/gpu_confirm.txt   slurm/gpu.slurm 3 "$j")
      j=$(submit configs/jobs/tc1/gpu_final.txt     slurm/gpu.slurm 6 "$j")
      j=$(submit configs/jobs/tc1/gpu_final_ridge.txt slurm/gpu.slurm 4 "$j")
      submit configs/jobs/tc1/gpu_v2.txt slurm/gpu.slurm 8 "$j" ;;
    tc2)  # clone + diagnostics -> 16-run REINFORCE/A2C pilot -> main runs and ablations -> paired test evaluation
      j=$(submit configs/jobs/tc2/setup.txt slurm/gpu_cmd.slurm 3)
      j=$(submit configs/jobs/tc2/pilot.txt slurm/gpu_cmd.slurm 4 "$j")
      j=$(submit configs/jobs/tc2/main.txt  slurm/gpu_cmd.slurm 2 "$j")
      submit configs/jobs/tc2/final.txt slurm/gpu_cmd.slurm 1 "$j" ;;
    tc3)  # one serial GPU job under the compute ledger: clones, learnability probe, 9 training runs, test evaluation
      sbatch --parsable slurm/tc3_stageB.slurm ;;
    tc4)  # one GPU job: pilot -> frozen selection -> main runs (validation + test) -> analysis tables
      sbatch --parsable slurm/tc4_p1.slurm ;;
    *) echo "usage: ./pipeline.sh cluster tc1|tc2|tc3|tc4"; exit 1 ;;
  esac
}

analyze() {
  say "analyze: result tables for TC1-TC4 and the practical analysis"
  "$PY" scripts/tc1_final_analysis.py
  "$PY" scripts/tc2_analysis.py
  "$PY" scripts/tc2_impact.py
  "$PY" scripts/tc3_analysis.py
  "$PY" scripts/tc4_analysis.py
  "$PY" scripts/practical_gain.py
}

figures() { say "figures"; "$PY" scripts/report_figures.py; }

report() {
  say "report"
  (cd report && tectonic final_report.tex)
  "$PY" scripts/make_contributions.py
  (cd report/contributions && for f in contribution_*.tex; do tectonic "$f"; done)
}

slides() { say "slides"; "$PY" presentation/build_deck.py; }

case "${1:-}" in
  setup) setup ;;  data) data ;;  test) test_ ;;  demo) demo ;;
  local) setup; data; test_; demo ;;
  cluster) shift; cluster "$@" ;;
  analyze) analyze ;;  figures) figures ;;  report) report ;;  slides) slides ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
