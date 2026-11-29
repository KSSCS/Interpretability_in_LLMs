source "$(dirname "$0")/base.sh"
[ $# -eq 0 ] && set -- "$HOME/Documents/Models/gemma3:gemma3_1b"
wait_for_gpu_jobs
for item in "$@"; do
  model="${item%%:*}"
  tag="${item##*:}"
  if [ ! -f "$model/config.json" ]; then
    echo "[$(ts)] SKIP $tag: no config.json in $model"
    continue
  fi
  sed "s|^model_path: .*|model_path: $model|" configs/pilot.yaml > "configs/xling_$tag.yaml"
  echo "[$(ts)] ===== $tag ($model)"
  $PY -m run.crosslingual --config "configs/xling_$tag.yaml" --layers_frac 0.23 0.5 --out_tag "$tag" \
      --gs2 16k:medium 65k:medium \
    && echo "[$(ts)] $tag DONE" || echo "[$(ts)] $tag FAILED"
done
echo "[$(ts)] XLING GEMMA3 QUEUE DONE"
