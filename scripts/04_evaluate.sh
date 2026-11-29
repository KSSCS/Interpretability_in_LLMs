source "$(dirname "$0")/env.sh"
RUNS=""
for s in $SEEDS; do
  RUNS="$RUNS L${L}_topk_sae_b1_s$s L${L}_vanilla_b2_s$s L${L}_grassmann_b2_s$s"
  RUNS="$RUNS L${L}_grouplasso_b2_s$s L${L}_vanilla_b3_s$s L${L}_vanilla_b4_s$s"
done
GSARG=""
[[ -n "${GS:-}" ]] && GSARG="--gemmascope $GS"
$PY -m run.evaluate --config $CFG --runs $RUNS $GSARG ${EVAL_ARGS:-}
