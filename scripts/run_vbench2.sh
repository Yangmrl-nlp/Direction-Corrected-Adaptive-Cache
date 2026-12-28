#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
ACTION="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
case "$ACTION" in
  generate)
    BACKEND="${1:-}"
    case "$BACKEND" in
      wan|h3) PRESET="${BACKEND}_fast" ;;
      hunyuan) PRESET=hunyuan_default ;;
      *) echo "Choose a backend: wan, h3, or hunyuan" >&2; exit 2 ;;
    esac
    shift
    exec "$PYTHON" "$ROOT/run.py" generate --backend "$BACKEND" \
      --manifest "$ROOT/manifests/vbench2.json" --modes dense,stack_dynamic \
      --preset "$PRESET" "$@"
    ;;
  evaluate)
    exec "$PYTHON" "$ROOT/run.py" vbench --manifest "$ROOT/manifests/vbench2.json" "$@"
    ;;
  fidelity)
    exec "$PYTHON" "$ROOT/run.py" fidelity --manifest "$ROOT/manifests/vbench2.json" "$@"
    ;;
  help|-h|--help)
    cat <<'HELP'
Usage:
  run_vbench2.sh generate {wan|h3|hunyuan} --model-path PATH --gpus IDS --output DIR [options]
  run_vbench2.sh evaluate --root DIR --vbench-repo PATH --runtime-root PATH --eval-python PATH --gpu ID [options]
  run_vbench2.sh fidelity --root DIR --reference DIR --gpu ID [options]
Set PYTHON to select the environment. Wan/Hunyuan generation also needs --native-repo.
Additional run.py options override defaults, including --manifest, --modes, --preset, and --threshold.
HELP
    ;;
  *) echo "Unknown action: $ACTION (use --help)" >&2; exit 2 ;;
esac
