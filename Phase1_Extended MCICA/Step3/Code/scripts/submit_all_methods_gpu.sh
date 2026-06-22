#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-/scratch/earasteh/MCICA/Code/configs/benchmark_default.json}"
OUTDIR="${2:-/scratch/earasteh/MCICA/Results/benchmark_$(date +%Y%m%d_%H%M%S)}"
SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-def-mmckeown_gpu}"
SBATCH_PARTITION="${SBATCH_PARTITION:-gpubase_bygpu_b5}"
SBATCH_TIME="${SBATCH_TIME:-03:00:00}"
SBATCH_CPUS="${SBATCH_CPUS:-8}"
SBATCH_MEM="${SBATCH_MEM:-48G}"
SBATCH_GRES="${SBATCH_GRES:-gpu:1}"

echo "[MCICA] Submitting GPU benchmark"
echo "[MCICA] account=$SBATCH_ACCOUNT partition=$SBATCH_PARTITION gres=$SBATCH_GRES cpus=$SBATCH_CPUS mem=$SBATCH_MEM time=$SBATCH_TIME"
sbatch \
  --account="$SBATCH_ACCOUNT" \
  --partition="$SBATCH_PARTITION" \
  --time="$SBATCH_TIME" \
  --cpus-per-task="$SBATCH_CPUS" \
  --mem="$SBATCH_MEM" \
  --gres="$SBATCH_GRES" \
  /scratch/earasteh/MCICA/Code/scripts/run_all_methods.sbatch "$CONFIG_PATH" "$OUTDIR"
