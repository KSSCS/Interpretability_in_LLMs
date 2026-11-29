source "$(dirname "$0")/env.sh"
$PY -m run.cache_activations --config $CFG --layer ${LAYER:-$L}
