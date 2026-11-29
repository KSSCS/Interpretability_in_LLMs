cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python}
GPU_JOBS="run\.(train_streaming|train_cached|crosslingual|circle_plots|capture_test|evaluate|steer|patch|cache_activations)"
ts() { date "+%m-%d %H:%M:%S"; }
wait_for_gpu_jobs() {
  echo "[$(ts)] waiting for other GPU jobs of this project to finish..."
  while pgrep -f "$GPU_JOBS" > /dev/null; do sleep 60; done
}
