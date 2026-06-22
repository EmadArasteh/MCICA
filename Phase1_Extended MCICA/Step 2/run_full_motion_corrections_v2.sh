#!/usr/bin/env bash
#SBATCH --job-name=mcica_step2_v2
#SBATCH --account=def-mmckeown_gpu
#SBATCH --partition=gpubase_bygpu_b5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --time=12:00:00
#SBATCH --chdir=/scratch/earasteh/MCICA/Step\ 2
#SBATCH --output=/scratch/earasteh/MCICA/Step\ 2/Results/logs/mcica_step2_v2_%j.out
#SBATCH --error=/scratch/earasteh/MCICA/Step\ 2/Results/logs/mcica_step2_v2_%j.err




set -euo pipefail

STEP_ROOT="/scratch/earasteh/MCICA/Step 2"
CODE_ROOT="$STEP_ROOT/Code"
PYTHON_BIN="${PYTHON_BIN:-$STEP_ROOT/.venv/bin/python}"
SYSTEM_PYTHON_BIN="${SYSTEM_PYTHON_BIN:-python3}"
LOG_DIR="${LOG_DIR:-$STEP_ROOT/Results/logs}"
SCRIPT_PATH="$STEP_ROOT/run_full_motion_corrections_v2.sh"

SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-def-mmckeown_gpu}"
SBATCH_PARTITION="${SBATCH_PARTITION:-gpubase_bygpu_b5}"
SBATCH_TIME="${SBATCH_TIME:-24:00:00}"
SBATCH_CPUS="${SBATCH_CPUS:-8}"
SBATCH_MEM="${SBATCH_MEM:-48G}"
SBATCH_GRES="${SBATCH_GRES:-gpu:nvidia_h100_80gb_hbm3_3g.40gb:1}"

MODE="local"
CONFIG="$CODE_ROOT/configs/benchmark_v2_debug.yaml"
ENABLE_FSL=0
REBUILD_REPORT=0
CLEAN_DERIVED=0
SETUP_VENV=0
REFRESH_VENV=0
EXTRA_ARGS=()
OUT_ROOT_SET=0

create_or_refresh_venv() {
  echo "[MCICA v2][setup] STEP_ROOT=$STEP_ROOT"
  echo "[MCICA v2][setup] Venv path: $STEP_ROOT/.venv"
  if [[ ! -x "$STEP_ROOT/.venv/bin/python" || "$REFRESH_VENV" == "1" ]]; then
    if [[ "$REFRESH_VENV" == "1" && -d "$STEP_ROOT/.venv" ]]; then
      echo "[MCICA v2][setup] Refresh requested; removing old venv"
      rm -rf "$STEP_ROOT/.venv"
    fi
    "$SYSTEM_PYTHON_BIN" -m venv "$STEP_ROOT/.venv"
  fi
  "$STEP_ROOT/.venv/bin/python" -m pip install --upgrade pip
  "$STEP_ROOT/.venv/bin/python" -m pip install -r "$CODE_ROOT/requirements-step2.txt"
  echo "[MCICA v2][setup] Done"
}

ensure_venv_ready() {
  if [[ ! -x "$STEP_ROOT/.venv/bin/python" ]]; then
    echo "[MCICA v2][setup] Step 2 venv missing; creating it now"
    create_or_refresh_venv
  fi
  PYTHON_BIN="$STEP_ROOT/.venv/bin/python"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup|--setup-venv)
      SETUP_VENV=1
      shift
      ;;
    --refresh-venv)
      SETUP_VENV=1
      REFRESH_VENV=1
      shift
      ;;
    --full)
      CONFIG="$CODE_ROOT/configs/benchmark_v2_default.yaml"
      ENABLE_FSL=1
      shift
      ;;
    --debug)
      CONFIG="$CODE_ROOT/configs/benchmark_v2_debug.yaml"
      shift
      ;;
    --submit)
      MODE="submit"
      shift
      ;;
    --local)
      MODE="local"
      shift
      ;;
    --enable-fsl)
      ENABLE_FSL=1
      EXTRA_ARGS+=("--enable-fsl")
      shift
      ;;
    --no-fsl)
      ENABLE_FSL=0
      EXTRA_ARGS+=("--no-fsl")
      shift
      ;;
    --rebuild-report|--rebuild-from-corrected)
      REBUILD_REPORT=1
      shift
      ;;
    --resume-completed)
      EXTRA_ARGS+=("--resume-completed")
      shift
      ;;
    --no-compile-pdf)
      EXTRA_ARGS+=("--no-compile-pdf")
      shift
      ;;
    --clean-derived)
      CLEAN_DERIVED=1
      shift
      ;;
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --output-root)
      EXTRA_ARGS+=("--output-root" "$2")
      OUT_ROOT_SET=1
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

mkdir -p "$LOG_DIR" "$STEP_ROOT/Results"

if [[ "$SETUP_VENV" == "1" ]]; then
  create_or_refresh_venv
  echo "[MCICA v2][setup] Use this launcher directly for future runs:"
  echo "  bash \"$SCRIPT_PATH\" --full --submit"
  exit 0
fi

ensure_venv_ready

if [[ "$OUT_ROOT_SET" == "0" ]]; then
  EXTRA_ARGS+=("--output-root" "$STEP_ROOT/Results/current")
fi

if [[ "$MODE" == "submit" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "[MCICA v2] Submitting Slurm job"
  SUBMIT_SCRIPT_ARGS=("--local" "--config" "$CONFIG")
  if [[ "$REBUILD_REPORT" == "1" ]]; then
    SUBMIT_SCRIPT_ARGS+=("--rebuild-report")
  fi
  if [[ "$ENABLE_FSL" == "1" ]]; then
    SUBMIT_SCRIPT_ARGS+=("--enable-fsl")
  fi
  exec sbatch \
    --account="$SBATCH_ACCOUNT" \
    --partition="$SBATCH_PARTITION" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SBATCH_CPUS" \
    --mem="$SBATCH_MEM" \
    --gres="$SBATCH_GRES" \
    --time="$SBATCH_TIME" \
    --chdir="$STEP_ROOT" \
    --output="$LOG_DIR/mcica_step2_v2_%j.out" \
    --error="$LOG_DIR/mcica_step2_v2_%j.err" \
    --export=ALL \
    "$SCRIPT_PATH" "${SUBMIT_SCRIPT_ARGS[@]}" "${EXTRA_ARGS[@]}"
fi

if [[ "$ENABLE_FSL" == "1" && "$REBUILD_REPORT" == "0" ]]; then
  module load fsl/6.0.7.20
  if ! command -v mcflirt >/dev/null 2>&1; then
    echo "[MCICA v2][ERROR] FSL requested but mcflirt is unavailable after module load." >&2
    exit 1
  fi
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-$LOG_DIR/mpl_config}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOG_DIR/cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

echo "[MCICA v2] Python: $PYTHON_BIN"
echo "[MCICA v2] Config: $CONFIG"
echo "[MCICA v2] Extra args: ${EXTRA_ARGS[*]:-}"
echo "[MCICA v2] FSL enabled: $ENABLE_FSL"
echo "[MCICA v2] Rebuild report: $REBUILD_REPORT"
echo "[MCICA v2] Clean derived: $CLEAN_DERIVED"

ENTRYPOINT="$CODE_ROOT/run_benchmark_v2.py"
if [[ "$REBUILD_REPORT" == "1" ]]; then
  ENTRYPOINT="$CODE_ROOT/rebuild_v2_report.py"
  if [[ "$CLEAN_DERIVED" == "1" ]]; then
    EXTRA_ARGS+=("--clean-derived")
  fi
elif [[ "$CLEAN_DERIVED" == "1" ]]; then
  echo "[MCICA v2][WARN] Ignoring --clean-derived for run_benchmark_v2.py; that flag is rebuild-only."
fi

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOCAL_STDOUT="$LOG_DIR/mcica_step2_v2_local_${RUN_STAMP}.out"
LOCAL_STDERR="$LOG_DIR/mcica_step2_v2_local_${RUN_STAMP}.err"
echo "[MCICA v2] Local stdout log: $LOCAL_STDOUT"
echo "[MCICA v2] Local stderr log: $LOCAL_STDERR"

"$PYTHON_BIN" -u "$ENTRYPOINT" --config "$CONFIG" "${EXTRA_ARGS[@]}" \
  > >(tee "$LOCAL_STDOUT") \
  2> >(tee "$LOCAL_STDERR" >&2)
