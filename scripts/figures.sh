source "$(dirname "$0")/base.sh"
G3=${G3:-$HOME/Documents/Models/gemma3-4b}
echo "== 1. figures from saved results"
$PY -m run.figures --config configs/pilot.yaml
echo "== 2. language circles, Gemma 2 (layers 2 6 13 20)"
$PY -m run.circle_plots --config configs/pilot.yaml --tag gemma2 --layers 2 6 13 20
echo "== 3. language circles, Gemma 3 4B (layers 3 9 14 17 25)"
sed "s|^model_path: .*|model_path: $G3|" configs/pilot.yaml > configs/xling_gemma3_4b.yaml
$PY -m run.circle_plots --config configs/xling_gemma3_4b.yaml --tag gemma3_4b --layers 3 9 14 17 25
echo "REPORT FIGURES DONE"
