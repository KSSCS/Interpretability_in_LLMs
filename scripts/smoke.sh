set -euo pipefail
source "$(dirname "$0")/base.sh"
[[ "${SKIP_TINY_MODEL:-0}" == "1" ]] || $PY -m run.make_tiny_model
export CFG=configs/smoke.yaml DEVICE=${SMOKE_DEVICE:-cpu}
cp configs/smoke.yaml configs/smoke.yaml.bak
trap 'mv configs/smoke.yaml.bak configs/smoke.yaml' EXIT
bash scripts/00_check.sh
bash scripts/01_benchmark.sh
bash scripts/02_cache.sh
TOY_ARGS="--steps 300 --device cpu" bash scripts/03_train.sh
bash scripts/04_evaluate.sh
TOY_ARGS="--steps 300 --seeds 1 --device cpu" ANTILOCK_EVERY=50 bash scripts/05_block_sizes.sh
STEER_ARGS="--n_t 5" bash scripts/06_steer.sh
PATCH_ARGS="--das_steps 10" bash scripts/07_patch.sh
echo "SMOKE TEST PASSED"
