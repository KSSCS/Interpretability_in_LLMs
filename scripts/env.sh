set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/base.sh"
CFG=${CFG:-configs/pilot.yaml}
SEEDS=${SEEDS:-0}
L=$($PY -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['layer'])")
