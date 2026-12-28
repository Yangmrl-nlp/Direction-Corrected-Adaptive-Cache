#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
RUNNER="$ROOT/benchmarks/drawbench"
ACTION="${1:-}"

need() {
  if [[ -z "${!1:-}" ]]; then echo "Set $1 first" >&2; exit 2; fi
}

usage() {
  echo "Usage: $0 {dense-prepare|dense-generate|compare-prepare|validate|generate|metrics}"
}

case "$ACTION" in
  dense-prepare)
    need DENSE_RUN; need FLUX_MODEL; need DRAWBENCH_CSV
    "$PYTHON" "$RUNNER/evaluate_comparison.py" prepare \
      --output "$DENSE_RUN" --csv "$DRAWBENCH_CSV" --model "$FLUX_MODEL" \
      --steps 20 --width 1024 --height 1024 --guidance 3.5
    ;;
  dense-generate)
    need DENSE_RUN; need FLUX_MODEL; need DRAWBENCH_SHARD; need DRAWBENCH_SHARDS; need CUDA_VISIBLE_DEVICES
    "$PYTHON" "$RUNNER/evaluate_comparison.py" generate \
      --output "$DENSE_RUN" --model "$FLUX_MODEL" \
      --shard "$DRAWBENCH_SHARD" --shards "$DRAWBENCH_SHARDS"
    ;;
  compare-prepare)
    need RUN; need DENSE_RUN
    "$PYTHON" "$RUNNER/run_comparison.py" prepare --output "$RUN" --reference "$DENSE_RUN"
    ;;
  validate|generate)
    need RUN; need DENSE_RUN; need CUDA_VISIBLE_DEVICES
    "$PYTHON" "$RUNNER/run_comparison.py" generate \
      --output "$RUN" --reference "$DENSE_RUN" \
      --gpu "${GPU_INDEX:-${CUDA_VISIBLE_DEVICES%%,*}}" \
      --methods ours_slow,ours_fast \
      --phase "$ACTION"
    ;;
  metrics)
    need RUN; need DENSE_RUN; need CLIP_MODEL; need IMAGEREWARD_WEIGHTS
    need IMAGEREWARD_MED_CONFIG; need IMAGEREWARD_BERT
    for method in dense ours_slow ours_fast; do
      "$PYTHON" "$RUNNER/evaluate_comparison.py" evaluate \
        --output "$RUN/$method" --clip "$CLIP_MODEL" \
        --reward "$IMAGEREWARD_WEIGHTS" --med-config "$IMAGEREWARD_MED_CONFIG" \
        --bert "$IMAGEREWARD_BERT"
      "$PYTHON" "$RUNNER/run_comparison.py" fidelity \
        --output "$RUN/$method" --reference "$DENSE_RUN"
    done
    "$PYTHON" "$RUNNER/run_comparison.py" table --output "$RUN" --reference "$DENSE_RUN"
    ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
