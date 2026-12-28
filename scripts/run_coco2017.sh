#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
ACTION="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
case "$ACTION" in
  generate)
    exec "$PYTHON" "$ROOT/run.py" generate --backend flux \
      --manifest "$ROOT/manifests/coco2017.json" --modes dense,stack_dynamic \
      --preset flux_fast "$@"
    ;;
  clip|imagereward)
    exec "$PYTHON" "$ROOT/run.py" coco --manifest "$ROOT/manifests/coco2017.json" \
      --metric "$ACTION" "$@"
    ;;
  fidelity)
    exec "$PYTHON" "$ROOT/run.py" fidelity --manifest "$ROOT/manifests/coco2017.json" "$@"
    ;;
  help|-h|--help)
    cat <<'HELP'
Usage:
  run_coco2017.sh generate --model-path PATH --gpus IDS --output DIR [options]
  run_coco2017.sh clip --root DIR --clip-model PATH --gpu ID [options]
  run_coco2017.sh imagereward --root DIR --gpu ID [options]
  run_coco2017.sh fidelity --root DIR --reference DIR --gpu ID [options]
Set PYTHON to select the environment, including the separate ImageReward environment.
Additional run.py options override defaults, including --manifest, --modes, --preset, and --threshold.
HELP
    ;;
  *) echo "Unknown action: $ACTION (use --help)" >&2; exit 2 ;;
esac
