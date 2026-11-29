source "$(dirname "$0")/env.sh"
$PY -m run.build_benchmark --config $CFG
$PY -m run.layer_sweep --config $CFG
if [[ "${AUTO_LAYER:-1}" == "1" ]]; then
  $PY -m run.set_layer --config $CFG
else
  echo ">>> check results/groundtruth_*.png, then run: python -m run.set_layer --layer N"
fi
