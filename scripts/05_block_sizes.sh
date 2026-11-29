source "$(dirname "$0")/env.sh"
[[ "${SKIP_TOY:-0}" == "1" ]] || $PY -m run.toy_block_sizes ${TOY_ARGS:-}
AL=${ANTILOCK_EVERY:-2000}
RUNS=""
for s in $SEEDS; do
  $PY -m run.train_cached --config $CFG --data_seed $s \
    --spec mode=mixed,sizes=1-2-3,select=raw,seed=$s \
    --spec mode=mixed,sizes=1-2-3,select=sqrt,seed=$s \
    --spec mode=mixed,sizes=1-2-3,select=calib_z,seed=$s \
    --spec mode=mixed,sizes=1-2-3,select=calib_chi,seed=$s \
    --spec mode=mixed,sizes=1-2-3,select=calib_chi,antilock=$AL,seed=$s ${TRAIN_ARGS:-}
  for sel in raw sqrt calib_z calib_chi; do
    RUNS="$RUNS L${L}_mixed123_${sel}_s$s"
  done
  RUNS="$RUNS L${L}_mixed123_calib_chi_al_s$s"
done
$PY -m run.evaluate --config $CFG --runs $RUNS ${EVAL_ARGS:-}
