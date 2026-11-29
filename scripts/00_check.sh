source "$(dirname "$0")/env.sh"
$PY -m run.check_model --config $CFG
