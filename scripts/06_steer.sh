source "$(dirname "$0")/env.sh"
RUN=${RUN:-L${L}_vanilla_b2_s0}
SAE=${SAE:-L${L}_topk_sae_b1_s0}
$PY -m run.steer --config $CFG --run $RUN --sae_run $SAE ${STEER_ARGS:-}
