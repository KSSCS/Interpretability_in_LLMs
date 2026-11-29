source "$(dirname "$0")/base.sh"
CFG=${CFG:-configs/pilot.yaml}
WIDTHS=${WIDTHS:-"16384 32768 65536 131072"}
TOKENS=${TOKENS:-3e8}
SNAPS=${SNAPS:-"2.5e7 5e7 1e8 2e8"}
TAGS="25 50 100 200 300"
L=$($PY -c "from manifolds.config import load_config; print(load_config('$CFG')['layer'])")
mkdir -p logs

RUNS_DIR=$($PY -c "from manifolds.config import load_config, resolve_path; print(resolve_path(load_config('$CFG'), 'runs'))")
RES=$($PY -c "from manifolds.config import load_config, resolve_path; print(resolve_path(load_config('$CFG'), 'results'))")
echo "[$(ts)] snapshots need ~4.5 / 9 / 18 / 36 GB for 16k / 32k / 64k / 128k (15 runs each). Free space:"
df -h "$RUNS_DIR" | tail -1
wait_for_gpu_jobs

for W in $WIDTHS; do
  K=$((W / 1024))k
  if [ -f "logs/sweep_done_w$K" ]; then
    echo "[$(ts)] width $K already done, skipping"
    continue
  fi
  BUF=4e6
  [ "$W" -ge 131072 ] && BUF=2e6
  SPECS="--spec mode=topk_sae --spec mode=vanilla,b=2 --spec mode=grassmann,b=2"
  echo "[$(ts)] ===== width $K: streaming training, $TOKENS tokens, snapshots at $SNAPS"
  if ! $PY -m run.train_streaming --config $CFG --total_dims $W --tokens $TOKENS --data_seed 0 \
        --snapshot_tokens $SNAPS --name_tag sw --buffer_tokens $BUF $SPECS; then
    echo "[$(ts)] joint run failed (likely GPU memory); training each featurizer on its own"
    for S in "mode=topk_sae" "mode=vanilla,b=2" "mode=grassmann,b=2"; do
      $PY -m run.train_streaming --config $CFG --total_dims $W --tokens $TOKENS --data_seed 0 \
        --snapshot_tokens $SNAPS --name_tag sw --buffer_tokens $BUF --spec $S || exit 1
    done
  fi
  RUNS=""
  for F in topk_sae_b1 vanilla_b2 grassmann_b2; do
    for T in $TAGS; do RUNS="$RUNS L${L}_${F}_w${K}_t${T}m_sw_s0"; done
  done
  echo "[$(ts)] ===== width $K: capture test for 15 snapshots"
  $PY -m run.capture_test --config $CFG --tag sweep_w$K --runs $RUNS || echo "capture test failed for $K"
  echo "[$(ts)] ===== width $K: reconstruction (FVU; delta CE for the 300M runs only)"
  $PY -m run.evaluate --config $CFG --tag sweep_w$K --skip_ce --runs $RUNS || echo "evaluate failed for $K"
  FINALS=""
  for F in topk_sae_b1 vanilla_b2 grassmann_b2; do FINALS="$FINALS L${L}_${F}_w${K}_t300m_sw_s0"; done
  $PY -m run.evaluate --config $CFG --tag sweep_w${K}_ce --runs $FINALS || echo "CE eval failed for $K"
  touch "logs/sweep_done_w$K"
  echo "[$(ts)] width $K done"
done

if [ ! -f "$RES/capture_diag_L${L}_sweep_gs.csv" ]; then
  echo "[$(ts)] ===== Gemma Scope reference points (16k, 65k; 32k / 131k if published)"
  $PY -m run.capture_test --config $CFG --tag sweep_gs --gemmascope 16k 65k || true
  for G in 32k 131k; do
    $PY -m run.capture_test --config $CFG --tag sweep_gs_$G --gemmascope $G || true
  done
fi
echo "[$(ts)] ===== figures"
$PY -m run.figures --config $CFG
echo "[$(ts)] WIDTH SWEEP DONE"
