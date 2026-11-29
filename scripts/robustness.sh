set -euo pipefail
source "$(dirname "$0")/base.sh"
CFG=configs/pilot.yaml
CFG6=configs/pilot_L6.yaml
sed 's/^layer: .*/layer: 6/' $CFG > $CFG6

echo "[$(ts)] === A1: layer 13 seeds 1 2"
CFG=$CFG SEEDS="1 2" SKIP_TOY=1 bash scripts/03_train.sh
echo "[$(ts)] === A2: layer 13 evaluation, seeds 0 1 2 -> results/summary_L13_seeds.csv"
CFG=$CFG SEEDS="0 1 2" EVAL_ARGS="--tag seeds" bash scripts/04_evaluate.sh
echo "[$(ts)] === A3: layer 13 capture test, seeds 0 1 2"
$PY -m run.capture_test --config $CFG --tag seeds \
  --runs L13_topk_sae_b1_s{0,1,2} L13_grassmann_b2_s{0,1,2} L13_vanilla_b2_s{0,1,2}

echo "[$(ts)] === B1: layer 6 cache"
CFG=$CFG6 bash scripts/02_cache.sh
echo "[$(ts)] === B2: layer 6 training, seed 0"
CFG=$CFG6 SEEDS=0 SKIP_TOY=1 bash scripts/03_train.sh
echo "[$(ts)] === B3: layer 6 evaluation and capture test (+ Gemma Scope 16k)"
CFG=$CFG6 SEEDS=0 bash scripts/04_evaluate.sh
$PY -m run.capture_test --config $CFG6 \
  --runs L6_topk_sae_b1_s0 L6_grassmann_b2_s0 L6_vanilla_b2_s0 --gemmascope 16k
echo "[$(ts)] === robustness done"
