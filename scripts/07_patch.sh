source "$(dirname "$0")/env.sh"
RUN=${RUN:-L${L}_vanilla_b2_s0}
$PY -m run.patch --config $CFG --run $RUN ${PATCH_ARGS:-}
