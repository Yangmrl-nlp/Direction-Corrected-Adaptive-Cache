#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
RUNNER="$ROOT/benchmarks/geditbench"
ACTION="${1:-}"

need() {
  if [[ -z "${!1:-}" ]]; then echo "Set $1 first" >&2; exit 2; fi
}

usage() {
  echo "Usage: $0 {prepare|dense|dca2-slow|dca2-fast|validate-slow|validate-fast|score|summarize}"
}

generate() {
  need GED_RUN; need QWEN_EDIT_MODEL; need CUDA_VISIBLE_DEVICES
  "$PYTHON" "$RUNNER/run_gedit_qwen.py" \
    --model "$QWEN_EDIT_MODEL" --manifest "$GED_RUN/manifest.json" \
    --output "$GED_RUN" --method "$1" --steps 20 --phase "$2"
}

case "$ACTION" in
  prepare)
    need GED_DATASET; need GED_RUN
    "$PYTHON" "$RUNNER/prepare_manifest.py" --dataset "$GED_DATASET" --output "$GED_RUN"
    ;;
  dense) generate dense generate ;;
  dca2-slow) generate dca2_slow generate ;;
  dca2-fast) generate dca2_fast generate ;;
  validate-slow) generate dca2_slow validate ;;
  validate-fast) generate dca2_fast validate ;;
  score)
    need GED_DATASET; need GED_RUN; need GED_SCORES; need VIESCORE_REPO
    "$PYTHON" "$RUNNER/geditbench_eval_sglang.py" \
      --dataset "$GED_DATASET" --images-root "$GED_RUN" --out "$GED_SCORES" \
      --viescore-root "$VIESCORE_REPO" \
      --endpoint "${JUDGE_ENDPOINT:-http://127.0.0.1:32080}" \
      --judge-model "${JUDGE_MODEL:-Qwen2.5-VL-72B-Instruct-AWQ}" \
      --methods dense dca2_slow dca2_fast --workers "${JUDGE_WORKERS:-4}"
    ;;
  summarize)
    need GED_SCORES
    "$PYTHON" "$RUNNER/geditbench_summarize.py" --results-root "$GED_SCORES"
    ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
