#!/bin/bash
# =============================================================================
# run_step4_synthetic.sh — unified Step4 Synthetic MCICA launcher (BrainWeb)
#
# Merged from:
#   run_step4_synthetic_one_subject.sh
#   run_step4_synthetic_smoke.sh
#   run_step4_synthetic_preflight_submit.sh
#   submit_step4_synthetic_one_subject.sbatch
#
# Usage:
#   bash scripts/run_step4_synthetic.sh --local              # run pipeline locally
#   bash scripts/run_step4_synthetic.sh --submit             # sbatch full GPU run
#   bash scripts/run_step4_synthetic.sh --smoke              # reduced smoke test
#   bash scripts/run_step4_synthetic.sh --preflight          # smoke then sbatch full run
#   NO_SUBMIT=1 bash scripts/run_step4_synthetic.sh --preflight
#   bash scripts/run_step4_synthetic.sh --help
#
# Environment overrides (full run defaults shown):
#   SUBJECT=sub-bw01
#   DATA_ROOT=/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs
# =============================================================================
#SBATCH --account=def-mmckeown
#SBATCH --time=72:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=mcica_step4_syn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --chdir=/scratch/earasteh/MCICA/Step4_Syntehtic
#SBATCH --output=/scratch/earasteh/MCICA/Step4_Syntehtic/Results/slurm_mcica_step4_synthetic_%j.out
#SBATCH --error=/scratch/earasteh/MCICA/Step4_Syntehtic/Results/slurm_mcica_step4_synthetic_%j.err

set -euo pipefail

# Cluster nodes cannot run the macOS FSL copy under Source_Localization; strip it from PATH
# so `bash`, `sh`, and module-loaded cluster FSL are used instead.
sanitize_path() {
  local IFS=':'
  local part cleaned=()
  for part in $PATH; do
    [[ "$part" == *Source_Localization/FSL* ]] && continue
    cleaned+=("$part")
  done
  PATH="${cleaned[*]}"
  export PATH
}
sanitize_path

STEP4_ROOT="/scratch/earasteh/MCICA/Step4_Syntehtic"
SCRIPT_PATH="${BASH_SOURCE[0]}"
DATA_ROOT="${DATA_ROOT:-/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs}"
STEP4_CODE="$STEP4_ROOT/Code"
STEP4_REPORT="$STEP4_ROOT/Report"
SUBJECT="${SUBJECT:-sub-bw01}"
PAPER_CONFIG="${PAPER_CONFIG:-liao_full_375_pca100}"
PYTHON_BIN="${PYTHON_BIN:-}"
NO_SUBMIT="${NO_SUBMIT:-0}"

MODE="run"
LOCAL_RUN=0
FORWARD_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --local)
      LOCAL_RUN=1
      ;;
    --submit)
      MODE="submit"
      ;;
    --smoke)
      MODE="smoke"
      LOCAL_RUN=1
      ;;
    --preflight)
      MODE="preflight"
      LOCAL_RUN=1
      ;;
    --help|-h)
      sed -n '1,25p' "$SCRIPT_PATH" | tail -n +2
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$arg")
      ;;
  esac
done

if [[ "$MODE" == "submit" ]]; then
  echo "[Step4 Synthetic] Submitting Slurm job (BrainWeb dataset, subject=${SUBJECT})"
  sbatch --export=ALL "$SCRIPT_PATH" --local "${FORWARD_ARGS[@]}"
  exit 0
fi

if [[ "$MODE" == "preflight" ]]; then
  bash "$SCRIPT_PATH" --smoke "${FORWARD_ARGS[@]}"
  if [[ "$NO_SUBMIT" == "1" ]]; then
    echo "[Step4 Synthetic preflight] Smoke passed; NO_SUBMIT=1 so sbatch was skipped."
    exit 0
  fi
  sbatch --export=ALL "$SCRIPT_PATH" --local "${FORWARD_ARGS[@]}"
  exit 0
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  LOCAL_RUN=1
fi

if [[ "$LOCAL_RUN" != "1" && "$MODE" == "run" ]]; then
  echo "[Step4 Synthetic] Not in Slurm and --local not set; use --submit, --smoke, --preflight, or --local."
  exit 1
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  module load cuda/12.6 || true
  module load fsl/6.0.7.20 || true
  echo "[Step4 Synthetic] job_id=${SLURM_JOB_ID}"
  echo "[Step4 Synthetic] node=${SLURMD_NODENAME:-unknown}"
  nvidia-smi || true
fi

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$STEP4_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$STEP4_ROOT/.venv/bin/python"
  elif [[ -x "/scratch/earasteh/MCICA/Step 2/.venv/bin/python" ]]; then
    PYTHON_BIN="/scratch/earasteh/MCICA/Step 2/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

export PYTHONPATH="$STEP4_CODE:$STEP4_CODE/scripts:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$STEP4_ROOT/Results/mpl_config}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$STEP4_ROOT/Results/cache}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$STEP4_REPORT" "$STEP4_ROOT/Results"

if [[ "$MODE" == "smoke" ]]; then
  RESULTS_ROOT="${RESULTS_ROOT:-$STEP4_ROOT/Results/liao_smoke_one_subject_synthetic_$(date +%Y%m%d_%H%M%S)}"
  SMOKE_STATUS="$RESULTS_ROOT/logs/smoke_status.txt"
  mkdir -p "$RESULTS_ROOT/logs"

  if [[ ! -f "$DATA_ROOT/$SUBJECT/func/${SUBJECT}_task-motorloc_bold.nii.gz" ]]; then
    echo "Missing subject BOLD file under $DATA_ROOT" | tee "$SMOKE_STATUS"
    exit 1
  fi
  if [[ ! -f "$DATA_ROOT/$SUBJECT/func/${SUBJECT}_task-motorloc_bold.json" ]]; then
    echo "Missing subject JSON file under $DATA_ROOT" | tee "$SMOKE_STATUS"
    exit 1
  fi

  if command -v pdflatex >/dev/null 2>&1; then
    export MCICA_STEP4_COMPILE_PDF=1
  else
    export MCICA_STEP4_COMPILE_PDF=0
    echo "pdflatex not found; smoke will validate Markdown/TEX outputs only." | tee "$SMOKE_STATUS"
  fi

  export DATA_ROOT SUBJECT RESULTS_ROOT
  export PAPER_CONFIG="${PAPER_CONFIG:-liao_small_54_pca20}"
  export MCICA_STEP4_RUN_CORE=1
  export MCICA_STEP4_RUN_FIG11_FIG15=1
  export MCICA_STEP4_RUN_FULL_FC=0
  export MCICA_STEP4_RUN_FINAL_LONGFORM=1
  export MCICA_STEP4_RUN_INTERMEDIATE_REPORTS=0
  export MCICA_STEP4_ENABLE_FSL=0
  export MCICA_STEP4_USE_GPU=0
  export MCICA_STEP4_COMPONENT_MCICA=0
  export MCICA_STEP4_N_TIMEPOINTS=2
  export MCICA_STEP4_METHOD_PROFILE="${MCICA_STEP4_METHOD_PROFILE:-smoke}"
  export MCICA_STEP4_DIAG_MCICA_STEPS=40
  export MCICA_STEP4_SWEEP_MCICA_MODE="${MCICA_STEP4_SWEEP_MCICA_MODE:-none}"
  export MCICA_STEP4_DIAG_TRANSLATION_VALUES="${MCICA_STEP4_DIAG_TRANSLATION_VALUES:--0.25,0.0,0.25}"
  export MCICA_STEP4_DIAG_ROTATION_VALUES="${MCICA_STEP4_DIAG_ROTATION_VALUES:--1.0,0.0,1.0}"
  export MCICA_STEP4_DIAG_COMPONENT_K_VALUES="${MCICA_STEP4_DIAG_COMPONENT_K_VALUES:-5,20}"
  export MCICA_STEP4_DIAG_COMPONENT_DISPLACEMENTS="${MCICA_STEP4_DIAG_COMPONENT_DISPLACEMENTS:-paper_representative}"
  export MCICA_STEP4_BENCH_LIAO_STEPS=40
  export MCICA_STEP4_FLOW_STEPS=2
  export MCICA_STEP4_DIRECT_MAXITER=2
  export MCICA_STEP4_FIG11_FIG15_PROFILE=smoke
  export MCICA_STEP4_FIG11_FIG15_MAX_FRAMES="${MCICA_STEP4_FIG11_FIG15_MAX_FRAMES:-1}"
  export MCICA_STEP4_FIG11_FIG15_MAX_MOTION_CASES="${MCICA_STEP4_FIG11_FIG15_MAX_MOTION_CASES:-1}"
  export MCICA_STEP4_FIG11_LIAO_STEPS=40
  export MCICA_STEP4_FIG11_LEGACY_STEPS=12
  export MCICA_STEP4_FIG11_CEM_STEPS=2
  export MCICA_STEP4_FIG11_FLOW_STEPS=0
  export MCICA_STEP4_FIG11_DIRECT_MAXITER=1
  export MCICA_STEP4_FIG11_OBJECTIVE_VOXELS=1000
  export MCICA_STEP4_FIG11_BATCH_VOXELS=2000
  export MCICA_STEP4_FIG15_TIMEPOINTS=4
  export MCICA_STEP4_FIG15_MI_BINS=32
  export MCICA_STEP4_FINAL_REPORT_MIN_PAGES="${MCICA_STEP4_FINAL_REPORT_MIN_PAGES:-40}"
  export MCICA_STEP4_FINAL_REPORT_TIMEOUT="${MCICA_STEP4_FINAL_REPORT_TIMEOUT:-1200}"
else
  export DATA_ROOT SUBJECT
  export MCICA_STEP4_RUN_CORE="${MCICA_STEP4_RUN_CORE:-1}"
  export MCICA_STEP4_RUN_FIG11_FIG15="${MCICA_STEP4_RUN_FIG11_FIG15:-1}"
  export MCICA_STEP4_FIG11_FIG15_PROFILE="${MCICA_STEP4_FIG11_FIG15_PROFILE:-full}"
  export MCICA_STEP4_USE_GPU="${MCICA_STEP4_USE_GPU:-1}"
  export MCICA_STEP4_COMPILE_PDF="${MCICA_STEP4_COMPILE_PDF:-1}"
  export MCICA_STEP4_RUN_FINAL_LONGFORM="${MCICA_STEP4_RUN_FINAL_LONGFORM:-1}"
  export MCICA_STEP4_RUN_INTERMEDIATE_REPORTS="${MCICA_STEP4_RUN_INTERMEDIATE_REPORTS:-0}"
  export MCICA_STEP4_FINAL_REPORT_MIN_PAGES="${MCICA_STEP4_FINAL_REPORT_MIN_PAGES:-101}"
  export MCICA_STEP4_FINAL_REPORT_TIMEOUT="${MCICA_STEP4_FINAL_REPORT_TIMEOUT:-1200}"
  export MCICA_STEP4_ENABLE_FSL="${MCICA_STEP4_ENABLE_FSL:-1}"
  export MCICA_STEP4_SWEEP_MCICA_MODE="${MCICA_STEP4_SWEEP_MCICA_MODE:-all}"
  export MCICA_STEP4_COMPONENT_MCICA="${MCICA_STEP4_COMPONENT_MCICA:-1}"
  export MCICA_STEP4_DIAG_MCICA_STEPS="${MCICA_STEP4_DIAG_MCICA_STEPS:-600}"
  export MCICA_STEP4_N_TIMEPOINTS="${MCICA_STEP4_N_TIMEPOINTS:-6}"
  export MCICA_STEP4_BENCH_LIAO_STEPS="${MCICA_STEP4_BENCH_LIAO_STEPS:-300}"
  export MCICA_STEP4_FLOW_STEPS="${MCICA_STEP4_FLOW_STEPS:-15}"
  export MCICA_STEP4_DIRECT_MAXITER="${MCICA_STEP4_DIRECT_MAXITER:-12}"
  export MCICA_STEP4_FIG11_LIAO_STEPS="${MCICA_STEP4_FIG11_LIAO_STEPS:-300}"
  export MCICA_STEP4_FIG11_FLOW_STEPS="${MCICA_STEP4_FIG11_FLOW_STEPS:-10}"
  export MCICA_STEP4_FIG11_CEM_STEPS="${MCICA_STEP4_FIG11_CEM_STEPS:-3}"
  export MCICA_STEP4_FIG11_DIRECT_MAXITER="${MCICA_STEP4_FIG11_DIRECT_MAXITER:-12}"
  export MCICA_STEP4_FIG11_OBJECTIVE_VOXELS="${MCICA_STEP4_FIG11_OBJECTIVE_VOXELS:-0}"
  export MCICA_STEP4_FIG11_BATCH_VOXELS="${MCICA_STEP4_FIG11_BATCH_VOXELS:-12000}"
  export MCICA_STEP4_FIG15_TIMEPOINTS="${MCICA_STEP4_FIG15_TIMEPOINTS:-10}"
  export MCICA_STEP4_FIG15_MI_BINS="${MCICA_STEP4_FIG15_MI_BINS:-64}"
  export MCICA_STEP4_RUN_FULL_FC="${MCICA_STEP4_RUN_FULL_FC:-0}"

  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    RESULTS_ROOT="${RESULTS_ROOT:-$STEP4_ROOT/Results/liao_integrated_one_subject_synthetic_${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)}"
  else
    RESULTS_ROOT="${RESULTS_ROOT:-$STEP4_ROOT/Results/liao_integrated_one_subject_synthetic_$(date +%Y%m%d_%H%M%S)}"
  fi
fi

mkdir -p "$RESULTS_ROOT/logs"
export RESULTS_ROOT

RUN_CORE="${MCICA_STEP4_RUN_CORE:-1}"
RUN_FIG11_FIG15="${MCICA_STEP4_RUN_FIG11_FIG15:-1}"
RUN_FULL_FC="${MCICA_STEP4_RUN_FULL_FC:-0}"
RUN_FINAL_LONGFORM="${MCICA_STEP4_RUN_FINAL_LONGFORM:-1}"
RUN_INTERMEDIATE_REPORTS="${MCICA_STEP4_RUN_INTERMEDIATE_REPORTS:-0}"
FIG11_FIG15_PROFILE="${MCICA_STEP4_FIG11_FIG15_PROFILE:-full}"
COMPILE_PDF="${MCICA_STEP4_COMPILE_PDF:-1}"

if [[ "$COMPILE_PDF" != "1" ]]; then
  echo "[Step4 Synthetic] PDF compilation disabled for this run."
fi

echo "[Step4 Synthetic] Mode: $MODE"
echo "[Step4 Synthetic] Python: $PYTHON_BIN"
echo "[Step4 Synthetic] Subject: $SUBJECT"
echo "[Step4 Synthetic] Dataset root: $DATA_ROOT"
echo "[Step4 Synthetic] Results: $RESULTS_ROOT"
echo "[Step4 Synthetic] Paper config: $PAPER_CONFIG"
echo "[Step4 Synthetic] Run core: $RUN_CORE"
echo "[Step4 Synthetic] Run Fig11/Fig15 add-on: $RUN_FIG11_FIG15 ($FIG11_FIG15_PROFILE)"
echo "[Step4 Synthetic] Run full-series FC completion: $RUN_FULL_FC"
echo "[Step4 Synthetic] Run final long-form report: $RUN_FINAL_LONGFORM"
echo "[Step4 Synthetic] Run intermediate reports: $RUN_INTERMEDIATE_REPORTS"

if [[ "$RUN_CORE" == "1" ]]; then
  DIAG_EXTRA=()
  if [[ "${MCICA_STEP4_COMPONENT_MCICA:-0}" == "1" ]]; then
    DIAG_EXTRA+=("--component-mcica")
  fi
  if [[ -n "${MCICA_STEP4_DIAG_TRANSLATION_VALUES:-}" ]]; then
    DIAG_EXTRA+=("--translation-values=${MCICA_STEP4_DIAG_TRANSLATION_VALUES}")
  fi
  if [[ -n "${MCICA_STEP4_DIAG_ROTATION_VALUES:-}" ]]; then
    DIAG_EXTRA+=("--rotation-values=${MCICA_STEP4_DIAG_ROTATION_VALUES}")
  fi
  if [[ -n "${MCICA_STEP4_DIAG_COMPONENT_K_VALUES:-}" ]]; then
    DIAG_EXTRA+=("--component-k-values=${MCICA_STEP4_DIAG_COMPONENT_K_VALUES}")
  fi
  if [[ -n "${MCICA_STEP4_DIAG_COMPONENT_DISPLACEMENTS:-}" ]]; then
    DIAG_EXTRA+=("--component-displacements=${MCICA_STEP4_DIAG_COMPONENT_DISPLACEMENTS}")
  fi

  BENCH_EXTRA=()
  if [[ "${MCICA_STEP4_ENABLE_FSL:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--enable-fsl")
  fi
  if [[ "${MCICA_STEP4_RUN_DRB:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--run-drb")
  fi
  if [[ "${MCICA_STEP4_USE_GPU:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--use-gpu")
  fi
  if [[ -n "${MCICA_STEP4_METHOD_PROFILE:-}" ]]; then
    BENCH_EXTRA+=("--method-profile" "${MCICA_STEP4_METHOD_PROFILE}")
  fi

  "$PYTHON_BIN" -u "$STEP4_CODE/scripts/run_liao_fig10_fig11_diagnostics.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --mcica-steps "${MCICA_STEP4_DIAG_MCICA_STEPS:-600}" \
    --mcica-sweep-mode "${MCICA_STEP4_SWEEP_MCICA_MODE:-all}" \
    "${DIAG_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/liao_fig10_fig11_diagnostics.out") \
    2> >(tee "$RESULTS_ROOT/logs/liao_fig10_fig11_diagnostics.err" >&2)

  "$PYTHON_BIN" -u "$STEP4_CODE/scripts/run_step3_one_subject_benchmark.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --n-timepoints "${MCICA_STEP4_N_TIMEPOINTS:-6}" \
    --liao-steps "${MCICA_STEP4_BENCH_LIAO_STEPS:-300}" \
    --flow-steps "${MCICA_STEP4_FLOW_STEPS:-15}" \
    --direct-maxiter "${MCICA_STEP4_DIRECT_MAXITER:-12}" \
    "${BENCH_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/one_subject_benchmark.out") \
    2> >(tee "$RESULTS_ROOT/logs/one_subject_benchmark.err" >&2)

  "$PYTHON_BIN" -u "$STEP4_CODE/scripts/generate_visual_overlay_figures.py" \
    --results-root "$RESULTS_ROOT" \
    --subject "$SUBJECT" \
    > >(tee "$RESULTS_ROOT/logs/generate_visual_overlay_figures.out") \
    2> >(tee "$RESULTS_ROOT/logs/generate_visual_overlay_figures.err" >&2)

  if [[ "$RUN_INTERMEDIATE_REPORTS" == "1" ]]; then
    REPORT_ARGS=(--results-root "$RESULTS_ROOT" --report-root "$STEP4_REPORT" --report-mode step4)
    if [[ "$COMPILE_PDF" == "1" ]]; then
      REPORT_ARGS+=(--compile-pdf)
    fi
    "$PYTHON_BIN" -u "$STEP4_CODE/scripts/generate_step4_synthetic_liao_report.py" \
      "${REPORT_ARGS[@]}" \
      > >(tee "$RESULTS_ROOT/logs/generate_step4_report.out") \
      2> >(tee "$RESULTS_ROOT/logs/generate_step4_report.err" >&2)
  fi
fi

if [[ "$RUN_FULL_FC" == "1" ]]; then
  FULL_FC_MARKER="$RESULTS_ROOT/metrics/full_fc_completion_meta.json"
  FULL_FC_FIG="$RESULTS_ROOT/figures/M6_fc_distribution_exploratory.png"
  if [[ -s "$FULL_FC_MARKER" && -s "$FULL_FC_FIG" && "${MCICA_STEP4_FORCE_FULL_FC:-0}" != "1" ]]; then
    echo "[Step4 Synthetic] Full-series FC already complete; skipping."
  else
    BENCH_EXTRA=()
    if [[ "${MCICA_STEP4_ENABLE_FSL:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--enable-fsl")
    fi
    if [[ "${MCICA_STEP4_RUN_DRB:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--run-drb")
    fi
    if [[ "${MCICA_STEP4_USE_GPU:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--use-gpu")
    fi
    if [[ -n "${MCICA_STEP4_FULL_FC_METHOD_PROFILE:-}" ]]; then
      BENCH_EXTRA+=("--method-profile" "${MCICA_STEP4_FULL_FC_METHOD_PROFILE}")
    elif [[ -n "${MCICA_STEP4_METHOD_PROFILE:-}" ]]; then
      BENCH_EXTRA+=("--method-profile" "${MCICA_STEP4_METHOD_PROFILE}")
    fi

    "$PYTHON_BIN" -u "$STEP4_CODE/scripts/run_step3_one_subject_benchmark.py" \
      --subject "$SUBJECT" \
      --results-root "$RESULTS_ROOT" \
      --data-root "$DATA_ROOT" \
      --paper-config "$PAPER_CONFIG" \
      --n-timepoints "${MCICA_STEP4_FULL_FC_N_TIMEPOINTS:-0}" \
      --liao-steps "${MCICA_STEP4_FULL_FC_LIAO_STEPS:-${MCICA_STEP4_BENCH_LIAO_STEPS:-300}}" \
      --flow-steps "${MCICA_STEP4_FULL_FC_FLOW_STEPS:-${MCICA_STEP4_FLOW_STEPS:-15}}" \
      --direct-maxiter "${MCICA_STEP4_FULL_FC_DIRECT_MAXITER:-${MCICA_STEP4_DIRECT_MAXITER:-12}}" \
      --fc-voxel-sample "${MCICA_STEP4_FULL_FC_VOXELS:-2500}" \
      --fc-pair-sample "${MCICA_STEP4_FULL_FC_PAIRS:-100000}" \
      --fc-hist-bins "${MCICA_STEP4_FULL_FC_HIST_BINS:-120}" \
      "${BENCH_EXTRA[@]}" \
      > >(tee "$RESULTS_ROOT/logs/full_fc_one_subject_benchmark.out") \
      2> >(tee "$RESULTS_ROOT/logs/full_fc_one_subject_benchmark.err" >&2)

    "$PYTHON_BIN" - <<PY
import json
from pathlib import Path
root = Path("$RESULTS_ROOT")
meta = {
    "status": "complete",
    "subject": "$SUBJECT",
    "source": "run_step3_one_subject_benchmark.py",
    "n_timepoints_requested": "${MCICA_STEP4_FULL_FC_N_TIMEPOINTS:-0}",
    "fc_voxel_sample": "${MCICA_STEP4_FULL_FC_VOXELS:-2500}",
    "fc_pair_sample": "${MCICA_STEP4_FULL_FC_PAIRS:-100000}",
    "fc_hist_bins": "${MCICA_STEP4_FULL_FC_HIST_BINS:-120}",
    "figure": str(root / "figures" / "M6_fc_distribution_exploratory.png"),
    "ecdf_figure": str(root / "figures" / "M6_fc_distribution_full_ecdf.png"),
    "summary": str(root / "metrics" / "fc_distribution_summary.csv"),
    "metadata": str(root / "metrics" / "fc_distribution_metadata.json"),
}
(root / "metrics" / "full_fc_completion_meta.json").write_text(json.dumps(meta, indent=2) + "\\n", encoding="utf-8")
PY
    echo "[Step4 Synthetic] Full-series FC completion done."
  fi
fi

if [[ "$RUN_FIG11_FIG15" == "1" ]]; then
  VALIDATION_EXTRA=()
  if [[ "${MCICA_STEP4_FIG11_FIG15_EXTENDED:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--run-extended-methods")
  fi
  if [[ "${MCICA_STEP4_FIG11_FIG15_SKIP_BETWEEN_SLICE:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--skip-between-slice")
  fi
  if [[ -n "${MCICA_STEP4_FIG11_FIG15_MAX_FRAMES:-}" ]]; then
    VALIDATION_EXTRA+=("--max-frames" "$MCICA_STEP4_FIG11_FIG15_MAX_FRAMES")
  fi
  if [[ -n "${MCICA_STEP4_FIG11_FIG15_MAX_MOTION_CASES:-}" ]]; then
    VALIDATION_EXTRA+=("--max-motion-cases" "$MCICA_STEP4_FIG11_FIG15_MAX_MOTION_CASES")
  fi
  if [[ "${MCICA_STEP4_USE_GPU:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--use-gpu")
  fi

  "$PYTHON_BIN" -u "$STEP4_CODE/scripts/run_liao_fig11_fig15_validation.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --runtime-profile "$FIG11_FIG15_PROFILE" \
    --sample-stride "${MCICA_STEP4_FIG11_SAMPLE_STRIDE:-200}" \
    --liao-steps "${MCICA_STEP4_FIG11_LIAO_STEPS:-80}" \
    --legacy-steps "${MCICA_STEP4_FIG11_LEGACY_STEPS:-40}" \
    --cem-steps "${MCICA_STEP4_FIG11_CEM_STEPS:-3}" \
    --flow-steps "${MCICA_STEP4_FIG11_FLOW_STEPS:-0}" \
    --direct-maxiter "${MCICA_STEP4_FIG11_DIRECT_MAXITER:-2}" \
    --objective-voxels "${MCICA_STEP4_FIG11_OBJECTIVE_VOXELS:-5000}" \
    --joint-batch-voxels "${MCICA_STEP4_FIG11_BATCH_VOXELS:-6000}" \
    --mi-bins "${MCICA_STEP4_FIG15_MI_BINS:-64}" \
    --mi-timepoints "${MCICA_STEP4_FIG15_TIMEPOINTS:-10}" \
    "${VALIDATION_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/liao_fig11_fig15_validation.out") \
    2> >(tee "$RESULTS_ROOT/logs/liao_fig11_fig15_validation.err" >&2)

  if [[ "$RUN_INTERMEDIATE_REPORTS" == "1" ]]; then
    REPORT_ARGS=(--results-root "$RESULTS_ROOT" --report-root "$STEP4_REPORT" --report-mode fig11_fig15)
    if [[ "$COMPILE_PDF" == "1" ]]; then
      REPORT_ARGS+=(--compile-pdf)
    fi
    "$PYTHON_BIN" -u "$STEP4_CODE/scripts/generate_step4_synthetic_liao_report.py" \
      "${REPORT_ARGS[@]}" \
      > >(tee "$RESULTS_ROOT/logs/generate_step4_fig11_fig15_report.out") \
      2> >(tee "$RESULTS_ROOT/logs/generate_step4_fig11_fig15_report.err" >&2)
  fi
fi

if [[ "$RUN_FINAL_LONGFORM" == "1" ]]; then
  if [[ "$COMPILE_PDF" == "1" ]]; then
    "$PYTHON_BIN" -u "$STEP4_CODE/scripts/generate_step4_synthetic_longform_final_report.py" \
      --results-root "$RESULTS_ROOT" \
      --report-root "$STEP4_REPORT" \
      --archive-root "$STEP4_ROOT/Results/archive" \
      --min-pages "${MCICA_STEP4_FINAL_REPORT_MIN_PAGES:-101}" \
      --compile-timeout "${MCICA_STEP4_FINAL_REPORT_TIMEOUT:-1200}" \
      > >(tee "$RESULTS_ROOT/logs/generate_step4_final_report.out") \
      2> >(tee "$RESULTS_ROOT/logs/generate_step4_final_report.err" >&2)
  else
    echo "[Step4 Synthetic] Skipping final long-form PDF report because PDF compilation is disabled." | tee "$RESULTS_ROOT/logs/generate_step4_final_report.out"
  fi
fi

echo "[Step4 Synthetic] Done"
echo "[Step4 Synthetic] Results root: $RESULTS_ROOT"
if [[ "$RUN_CORE" == "1" ]]; then
  echo "[Step4 Synthetic] Method summary: $RESULTS_ROOT/metrics/one_subject_method_summary.csv"
fi
if [[ "$RUN_FIG11_FIG15" == "1" ]]; then
  echo "[Step4 Synthetic] Fig. 11 summary: $RESULTS_ROOT/metrics/liao_fig11_frame_motion_method_summary.csv"
  echo "[Step4 Synthetic] Fig. 15 MI summary: $RESULTS_ROOT/metrics/liao_fig15_mi_summary.csv"
fi
if [[ "$RUN_FINAL_LONGFORM" == "1" ]]; then
  echo "[Step4 Synthetic] Final report: $STEP4_REPORT/latest_step4_synthetic_liao_final_report.pdf"
fi

if [[ "$MODE" == "smoke" ]]; then
  required=(
    "$RESULTS_ROOT/metrics/liao_fig10_translation_sweep.csv"
    "$RESULTS_ROOT/metrics/one_subject_method_summary.csv"
    "$RESULTS_ROOT/metrics/liao_fig11_frame_motion_method_summary.csv"
    "$RESULTS_ROOT/metrics/liao_fig15_mi_summary.csv"
    "$RESULTS_ROOT/metrics/visual_overlay_figure_manifest.json"
    "$RESULTS_ROOT/figures/M1_one_subject_ssim_psnr_mae_bar.png"
    "$RESULTS_ROOT/figures/figure2_motion_intuition.png"
    "$RESULTS_ROOT/figures/figure13_residual_examples.png"
    "$RESULTS_ROOT/figures/liao_fig11_mae_by_motion_case.png"
    "$STEP4_REPORT/latest_step4_synthetic_liao_final_report.tex"
    "$STEP4_REPORT/FINAL_REPORT_MANIFEST.txt"
  )
  for path in "${required[@]}"; do
    if [[ ! -e "$path" ]]; then
      echo "Missing required smoke artifact: $path" | tee -a "$SMOKE_STATUS"
      exit 1
    fi
  done
  if [[ "${MCICA_STEP4_COMPILE_PDF:-0}" == "1" ]]; then
    if [[ ! -f "$STEP4_REPORT/latest_step4_synthetic_liao_final_report.pdf" ]]; then
      echo "Missing expected smoke PDF artifact: $STEP4_REPORT/latest_step4_synthetic_liao_final_report.pdf" | tee -a "$SMOKE_STATUS"
      exit 1
    fi
  fi
  echo "Smoke passed" | tee -a "$SMOKE_STATUS"
  echo "Results root: $RESULTS_ROOT" | tee -a "$SMOKE_STATUS"
fi
