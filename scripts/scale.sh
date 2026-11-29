set -euo pipefail
source "$(dirname "$0")/base.sh"
CFG=configs/pilot.yaml
TOKENS=${TOKENS:-3e8}
T=$($PY -c "print(int(float('$TOKENS')/1e6))")

echo "[$(ts)] === S1: streaming training, $TOKENS tokens"
$PY -m run.train_streaming --config $CFG --total_dims 65536 --tokens $TOKENS --data_seed 0 \
  --spec mode=topk_sae --spec mode=grassmann,b=2 --spec mode=vanilla,b=2 ${STREAM_ARGS:-}

R="L13_topk_sae_b1_w64k_t${T}m_s0 L13_grassmann_b2_w64k_t${T}m_s0 L13_vanilla_b2_w64k_t${T}m_s0"
echo "[$(ts)] === S2: capture test vs Gemma Scope 65k -> results/capture_diag_L13_scale*.csv"
$PY -m run.capture_test --config $CFG --tag scale --runs $R --gemmascope 65k
echo "[$(ts)] === S3: evaluation -> results/summary_L13_scale.csv"
$PY -m run.evaluate --config $CFG --tag scale --runs $R
echo "[$(ts)] === S4: steering and patching on the Grassmann run"
$PY -m run.steer --config $CFG --run L13_grassmann_b2_w64k_t${T}m_s0 --sae_run L13_topk_sae_b1_w64k_t${T}m_s0
$PY -m run.patch --config $CFG --run L13_grassmann_b2_w64k_t${T}m_s0
echo "[$(ts)] === scale test done"
