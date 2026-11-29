
source "$(dirname "$0")/base.sh"
wait_for_gpu_jobs
$PY -m run.crosslingual --config configs/pilot.yaml --layers 6 13 \
  --sae 13:L13_topk_sae_b1_w64k_t300m_s0 13:L13_topk_sae_b1_s0 6:L6_topk_sae_b1_s0 \
  --gemmascope 13:65k 6:16k \
  && echo "[$(ts)] XLING DONE" || echo "[$(ts)] XLING FAILED"
