source "$(dirname "$0")/env.sh"
[[ "${SKIP_TOY:-0}" == "1" ]] || $PY -m run.toy_check ${TOY_ARGS:-}
for s in $SEEDS; do
  $PY -m run.train_cached --config $CFG --data_seed $s \
    --spec mode=topk_sae,seed=$s \
    --spec mode=vanilla,b=2,seed=$s \
    --spec mode=grassmann,b=2,seed=$s \
    --spec mode=grouplasso,b=2,seed=$s \
    --spec mode=vanilla,b=3,seed=$s \
    --spec mode=vanilla,b=4,seed=$s ${TRAIN_ARGS:-}
done
