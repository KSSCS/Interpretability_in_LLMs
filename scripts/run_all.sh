source "$(dirname "$0")/base.sh"
mkdir -p logs
backup=results_backup_$(date +%m%d_%H%M)
cp -r results "$backup" && echo "backed up results -> $backup"
echo "[$(ts)] robustness start (log: logs/robustness.log)"
bash scripts/robustness.sh > logs/robustness.log 2>&1 && echo "[$(ts)] robustness OK" \
  || echo "[$(ts)] robustness FAILED (see logs/robustness.log)"
echo "[$(ts)] scale test start (log: logs/scale.log)"
bash scripts/scale.sh > logs/scale.log 2>&1 && echo "[$(ts)] scale OK" \
  || echo "[$(ts)] scale FAILED (see logs/scale.log)"
echo "[$(ts)] all done"
