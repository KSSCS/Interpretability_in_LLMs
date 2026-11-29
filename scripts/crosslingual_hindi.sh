source "$(dirname "$0")/base.sh"
G3=${G3:-$HOME/Documents/Models/gemma3-4b}
wait_for_gpu_jobs

echo "[$(ts)] ===== Gemma 2 (layers 6, 13; our SAEs + Gemma Scope)"
$PY -m run.crosslingual --config configs/pilot.yaml --layers 6 13 --out_tag hi_gemma2 \
  --sae 13:L13_topk_sae_b1_w64k_t300m_s0 13:L13_topk_sae_b1_s0 6:L6_topk_sae_b1_s0 \
  --gemmascope 13:65k 6:16k \
  && echo "[$(ts)] gemma2 DONE" || echo "[$(ts)] gemma2 FAILED"

echo "[$(ts)] ===== Gemma 3 4B (layers 9, 11, 14, 17; Gemma Scope 2)"
sed "s|^model_path: .*|model_path: $G3|" configs/pilot.yaml > configs/xling_gemma3_4b.yaml
HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/bhoonidhi_rd/norm/hf_cache} \
$PY -m run.crosslingual --config configs/xling_gemma3_4b.yaml --layers 9 11 14 17 --out_tag hi_gemma3_4b \
  --gs2 16k:medium 65k:medium \
  && echo "[$(ts)] gemma3 DONE" || echo "[$(ts)] gemma3 FAILED"
echo "[$(ts)] XLING HINDI DONE"
