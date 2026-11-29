source "$(dirname "$0")/base.sh"
set -o pipefail
G3=${G3:-$HOME/Documents/Models/gemma3-4b}
LAYER=${LAYER:-17}
TOTAL=${TOTAL:-65536}
ACTIVE=${ACTIVE:-128}
TOKENS=${TOKENS:-3e8}
BUF=${BUF:-2e6}
BASE_CFG=${BASE_CFG:-configs/pilot.yaml}
CFG=${CFG_OUT:-configs/g3_blocks.yaml}
CACHE_TOK=${CACHE_TOK:-2e6}
EVAL_TOK=${EVAL_TOK:-5e5}
SHARD_TOK=${SHARD_TOK:-5e5}
CHECK_LAYERS=${CHECK_LAYERS:-"3 6 9 11 14 17 20 23 26 29"}
SWEEP_LAYERS=${SWEEP_LAYERS:-"9 $LAYER"}
GS2=${GS2-"65k:medium 16k:medium"}
TEXT_DIR=${TEXT_DIR:-}
NET_WAIT=${NET_WAIT:-60}
TAG=${TAG:-g3}
if (( TOTAL % 1024 == 0 )); then K=$((TOTAL / 1024))k; else K=$TOTAL; fi
mkdir -p logs
done_mark() { touch "logs/${TAG}_done_$1"; echo "[$(ts)] step $1 done"; }
is_done() { [ -f "logs/${TAG}_done_$1" ]; }

GROUP_A="--spec mode=topk_sae --spec mode=vanilla,b=2 --spec mode=vanilla,b=6 --spec mode=vanilla,b=8"
GROUP_B="--spec mode=vanilla,b=12 --spec mode=vanilla,b=16 --spec mode=anchored,b=6 --spec mode=anchored,b=12"
TT=$($PY -c "t=float('$TOKENS'); print(f't{int(round(t/1e6))}m' if t >= 1e6 else f't{int(round(t/1e3))}k')")
RUNS=""
for F in topk_sae_b1 vanilla_b2 vanilla_b6 vanilla_b8 vanilla_b12 vanilla_b16 anchored_b6 anchored_b12; do
  RUNS="$RUNS L${LAYER}_${F}_w${K}_${TT}_s0"
done
SAE_RUN="L${LAYER}_topk_sae_b1_w${K}_${TT}_s0"

wait_for_gpu_jobs

$PY -m run.make_variant_config --base $BASE_CFG --out $CFG --model "$G3" --layer $LAYER \
  --suffix _g3 --store_dtype float32 --cache_tokens $CACHE_TOK --eval_tokens $EVAL_TOK --shard_tokens $SHARD_TOK \
  --total_dims $TOTAL --active_dims $ACTIVE ${TEXT_DIR:+--text_dir "$TEXT_DIR"} || exit 1
RES=$($PY -c "from manifolds.config import load_config, resolve_path; print(resolve_path(load_config('$CFG'), 'results'))")
RUNS_DIR=$($PY -c "from manifolds.config import load_config, resolve_path; print(resolve_path(load_config('$CFG'), 'runs'))")
echo "[$(ts)] results -> $RES | runs -> $RUNS_DIR"
df -h "$RUNS_DIR" 2>/dev/null | tail -1 || df -h "$(dirname "$RUNS_DIR")" | tail -1

if ! is_done 1; then
  echo "[$(ts)] ===== 1. benchmark + ground truth (all 34 layers)"
  CFG=$CFG AUTO_LAYER=0 bash scripts/01_benchmark.sh && done_mark 1 || exit 1
fi
if ! is_done 2; then
  echo "[$(ts)] ===== 2. causal layer check + how many dimensions Gemma 3 uses"
  $PY -m run.causal_layers --config $CFG --layers $CHECK_LAYERS &&
  $PY -m run.causal_layers --config $CFG --dims_sweep $SWEEP_LAYERS && done_mark 2 || exit 1
fi

if [ -n "$TEXT_DIR" ]; then
  N=$(find "$TEXT_DIR" -name "*.jsonl" 2>/dev/null | wc -l)
  [ "$N" -gt 0 ] || { echo "[$(ts)] TEXT_DIR=$TEXT_DIR has no .jsonl files (run python -m run.download_text)"; exit 1; }
  echo "[$(ts)] text: $N local parts in $TEXT_DIR ($(cat "$TEXT_DIR/progress.json" 2>/dev/null))"
elif ! is_done 5; then
  for ((m = 0; ; m += 5)); do
    $PY -c "import httpx,sys; sys.exit(0 if httpx.head('https://huggingface.co', timeout=20).status_code < 500 else 1)" \
        2>/dev/null && break
    if (( m >= NET_WAIT )); then
      echo "[$(ts)] Hugging Face unreachable for $NET_WAIT min. Check: curl -I https://huggingface.co"
      echo "  or download the text once and rerun with TEXT_DIR=<folder> (python -m run.download_text)"
      exit 1
    fi
    echo "[$(ts)] Hugging Face unreachable; checking again in 5 min ($m/$NET_WAIT)"
    sleep 300
  done
  echo "[$(ts)] text: streaming from Hugging Face"
fi

if ! is_done 3; then
  echo "[$(ts)] ===== 3. activation cache, layer $LAYER ($CACHE_TOK train + $EVAL_TOK eval tokens, float32)"
  $PY -m run.cache_activations --config $CFG && done_mark 3 || exit 1
fi

train_group() {
  local step=$1; shift
  if is_done "$step"; then return 0; fi
  echo "[$(ts)] ===== $step. streaming training: $*"
  $PY -m run.train_streaming --config $CFG --total_dims $TOTAL --active_dims $ACTIVE --tokens $TOKENS \
      --buffer_tokens $BUF --data_seed 0 "$@" && done_mark "$step" && return 0
  echo "[$(ts)] joint run failed (likely GPU memory); training these one at a time"
  local args=("$@") i
  for ((i = 0; i < ${#args[@]}; i += 2)); do
    $PY -m run.train_streaming --config $CFG --total_dims $TOTAL --active_dims $ACTIVE --tokens $TOKENS \
        --buffer_tokens $BUF --data_seed 0 "${args[i]}" "${args[i+1]}" || return 1
  done
  done_mark "$step"
}
train_group 4 $GROUP_A || exit 1
train_group 5 $GROUP_B || exit 1

if ! is_done 6; then
  echo "[$(ts)] ===== 6. reconstruction (FVU) and delta CE"
  $PY -m run.evaluate --config $CFG --tag blocks --runs $RUNS && done_mark 6 || echo "evaluate failed (continuing)"
fi
if ! is_done 7; then
  echo "[$(ts)] ===== 7. capture test: presence, position inside the block, causal span (up to 16 dims)"
  $PY -m run.capture_test --config $CFG --tag blocks --runs $RUNS ${GS2:+--gs2 $GS2} \
      --causal_dims 2 4 6 8 12 16 && done_mark 7 || echo "capture test failed (continuing)"
fi
if ! is_done 8; then
  echo "[$(ts)] ===== 8. steering and patching for every block featurizer"
  for R in $RUNS; do
    [ "$R" = "$SAE_RUN" ] && continue
    $PY -m run.steer --config $CFG --run $R --sae_run $SAE_RUN || echo "steer failed: $R"
    $PY -m run.patch --config $CFG --run $R || echo "patching failed: $R"
  done
  done_mark 8
fi
echo "[$(ts)] ===== 9. figures"
$PY -m run.figures --config $CFG
echo "[$(ts)] G3 BLOCKS DONE   (figures: $RES/figures/A10_block_width.png and the rest)"
