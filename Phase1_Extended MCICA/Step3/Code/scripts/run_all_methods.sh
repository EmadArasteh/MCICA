#!/usr/bin/env bash
set -euo pipefail

ROOT="/scratch/earasteh/MCICA/Code"
CONFIG="${1:-$ROOT/configs/benchmark_default.json}"
OUTDIR="${2:-/scratch/earasteh/MCICA/Results/benchmark_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-/scratch/earasteh/EEG_fMRI_denoising/Base Model/Version2/venv/bin/python}"
REQUIRE_GPU="${REQUIRE_GPU:-1}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig_mcica}"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[MCICA] Python: $PYTHON_BIN"
echo "[MCICA] Config: $CONFIG"
echo "[MCICA] Output: $OUTDIR"
echo "[MCICA] REQUIRE_GPU: $REQUIRE_GPU"

if [[ "$REQUIRE_GPU" == "1" ]]; then
  nvidia-smi || true
  "$PYTHON_BIN" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available, but REQUIRE_GPU=1.")
    sys.exit(1)
print("CUDA device count:", torch.cuda.device_count())
print("CUDA current device:", torch.cuda.current_device())
print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
PY
fi

"$PYTHON_BIN" "$ROOT/run_benchmark.py" --config "$CONFIG" --output-dir "$OUTDIR"
"$PYTHON_BIN" "$ROOT/generate_report.py" --summary "$OUTDIR/summary.json" --compile-pdf

echo "[MCICA] Done. Report: $OUTDIR/mcica_report.pdf"
