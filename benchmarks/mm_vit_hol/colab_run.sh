#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-GPU cloud / Colab A100 / H100 / PRO 6000 pipelined benchmark launcher.
#
# Usage:
#   bash benchmarks/mm_vit_hol/colab_run.sh <gpu_tag> [preset] [source]
#
# Examples:
#   # Colab A100 80GB (4 small anchors + 4 large VLMs, HF download + auto disk cleanup):
#   bash benchmarks/mm_vit_hol/colab_run.sh a100_80g dc80g hf
#
#   # Colab H100 80GB (skip 38B if it OOM'd on A100):
#   bash benchmarks/mm_vit_hol/colab_run.sh h100_80g dc80g_no38b hf
#
#   # PRO 6000 96GB (all large + anchors including 38B):
#   bash benchmarks/mm_vit_hol/colab_run.sh pro6000_96g dc80g hf

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <gpu_tag> [dc80g|dc80g_no38b|dc80g_30bmoe|large5|all] [hf|modelscope]" >&2
  exit 1
fi

GPU_TAG="$1"
PRESET="${2:-dc80g}"
SOURCE="${3:-hf}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="$SCRIPT_DIR/results/$GPU_TAG"
DL_DIR="${DOWNLOAD_DIR:-/tmp/vllm_issue69844_models}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "=== Host GPU & Disk Check ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
df -h "$DL_DIR" "$REPO_ROOT" 2>/dev/null || df -h /tmp "$REPO_ROOT"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" "$SCRIPT_DIR/run_pipeline.py" \
  --models "$PRESET" \
  --source "$SOURCE" \
  --download-dir "$DL_DIR" \
  --delete-after-run "${DELETE_AFTER_RUN:-auto}" \
  --stages "${STAGES:-partA,partB_img,partB_vid}" \
  --cg-models "${CG_MODELS:-qwen2_5_vl_7b,qwen3_vl_8b,qwen3_vl_30b_a3b}" \
  --attention-backend "${ATTENTION_BACKEND:-auto}" \
  --out-dir "$OUT_DIR" \
  --skip-existing
