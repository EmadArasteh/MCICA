#!/usr/bin/env bash
set -euo pipefail

STEP3_ROOT="/scratch/earasteh/MCICA/Step3"
DATA_ROOT="${DATA_ROOT:-/scratch/earasteh/MCICA/Data}"
STEP3_CODE="$STEP3_ROOT/Code"
STEP3_REPORT="$STEP3_ROOT/Report"
SUBJECT="${SUBJECT:-sub-xp101}"
PAPER_CONFIG="${PAPER_CONFIG:-liao_full_375_pca100}"
PYTHON_BIN="${PYTHON_BIN:-}"

RUN_CORE="${MCICA_STEP3_RUN_CORE:-1}"
RUN_FIG11_FIG15="${MCICA_STEP3_RUN_FIG11_FIG15:-1}"
RUN_FULL_FC="${MCICA_STEP3_RUN_FULL_FC:-0}"
RUN_FINAL_LONGFORM="${MCICA_STEP3_RUN_FINAL_LONGFORM:-1}"
FIG11_FIG15_PROFILE="${MCICA_STEP3_FIG11_FIG15_PROFILE:-full}"

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$STEP3_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$STEP3_ROOT/.venv/bin/python"
  elif [[ -x "/scratch/earasteh/MCICA/Step 2/.venv/bin/python" ]]; then
    PYTHON_BIN="/scratch/earasteh/MCICA/Step 2/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

export PYTHONPATH="$STEP3_CODE:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$STEP3_ROOT/Results/mpl_config}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$STEP3_ROOT/Results/cache}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$STEP3_REPORT" "$STEP3_ROOT/Results"

RESULTS_ROOT="${RESULTS_ROOT:-$STEP3_ROOT/Results/liao_integrated_one_subject_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RESULTS_ROOT/logs"

echo "[Step3 Liao Integrated] Python: $PYTHON_BIN"
echo "[Step3 Liao Integrated] Subject: $SUBJECT"
echo "[Step3 Liao Integrated] Results: $RESULTS_ROOT"
echo "[Step3 Liao Integrated] Paper config: $PAPER_CONFIG"
echo "[Step3 Liao Integrated] Run core Step3: $RUN_CORE"
echo "[Step3 Liao Integrated] Run Fig11/Fig15 add-on: $RUN_FIG11_FIG15 ($FIG11_FIG15_PROFILE)"
echo "[Step3 Liao Integrated] Run full-series FC completion: $RUN_FULL_FC"
echo "[Step3 Liao Integrated] Run final long-form report: $RUN_FINAL_LONGFORM"

if [[ "$RUN_CORE" == "1" ]]; then
  DIAG_EXTRA=()
  if [[ "${MCICA_STEP3_COMPONENT_MCICA:-0}" == "1" ]]; then
    DIAG_EXTRA+=("--component-mcica")
  fi

  BENCH_EXTRA=()
  if [[ "${MCICA_STEP3_ENABLE_FSL:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--enable-fsl")
  fi
  if [[ "${MCICA_STEP3_RUN_DRB:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--run-drb")
  fi
  if [[ "${MCICA_STEP3_USE_GPU:-0}" == "1" ]]; then
    BENCH_EXTRA+=("--use-gpu")
  fi

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/run_liao_fig10_fig11_diagnostics.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --mcica-steps "${MCICA_STEP3_DIAG_MCICA_STEPS:-600}" \
    --mcica-sweep-mode "${MCICA_STEP3_SWEEP_MCICA_MODE:-all}" \
    "${DIAG_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/liao_fig10_fig11_diagnostics.out") \
    2> >(tee "$RESULTS_ROOT/logs/liao_fig10_fig11_diagnostics.err" >&2)

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/run_step3_one_subject_benchmark.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --n-timepoints "${MCICA_STEP3_N_TIMEPOINTS:-6}" \
    --liao-steps "${MCICA_STEP3_BENCH_LIAO_STEPS:-300}" \
    "${BENCH_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/one_subject_benchmark.out") \
    2> >(tee "$RESULTS_ROOT/logs/one_subject_benchmark.err" >&2)

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/generate_visual_overlay_figures.py" \
    --results-root "$RESULTS_ROOT" \
    --subject "$SUBJECT" \
    > >(tee "$RESULTS_ROOT/logs/generate_visual_overlay_figures.out") \
    2> >(tee "$RESULTS_ROOT/logs/generate_visual_overlay_figures.err" >&2)

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/generate_step3_liao_report.py" \
    --results-root "$RESULTS_ROOT" \
    --report-root "$STEP3_REPORT" \
    --report-mode step3 \
    --compile-pdf \
    > >(tee "$RESULTS_ROOT/logs/generate_step3_report.out") \
    2> >(tee "$RESULTS_ROOT/logs/generate_step3_report.err" >&2)
fi

if [[ "$RUN_FULL_FC" == "1" ]]; then
  FULL_FC_MARKER="$RESULTS_ROOT/metrics/full_fc_completion_meta.json"
  FULL_FC_FIG="$RESULTS_ROOT/figures/M6_fc_distribution_exploratory.png"
  if [[ -s "$FULL_FC_MARKER" && -s "$FULL_FC_FIG" && "${MCICA_STEP3_FORCE_FULL_FC:-0}" != "1" ]]; then
    echo "[Step3 Liao Integrated] Full-series FC already complete; skipping."
    echo "[Step3 Liao Integrated] Marker: $FULL_FC_MARKER"
  else
    BENCH_EXTRA=()
    if [[ "${MCICA_STEP3_ENABLE_FSL:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--enable-fsl")
    fi
    if [[ "${MCICA_STEP3_RUN_DRB:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--run-drb")
    fi
    if [[ "${MCICA_STEP3_USE_GPU:-0}" == "1" ]]; then
      BENCH_EXTRA+=("--use-gpu")
    fi

    "$PYTHON_BIN" -u "$STEP3_CODE/scripts/run_step3_one_subject_benchmark.py" \
      --subject "$SUBJECT" \
      --results-root "$RESULTS_ROOT" \
      --data-root "$DATA_ROOT" \
      --paper-config "$PAPER_CONFIG" \
      --n-timepoints "${MCICA_STEP3_FULL_FC_N_TIMEPOINTS:-0}" \
      --liao-steps "${MCICA_STEP3_FULL_FC_LIAO_STEPS:-${MCICA_STEP3_BENCH_LIAO_STEPS:-300}}" \
      --flow-steps "${MCICA_STEP3_FULL_FC_FLOW_STEPS:-${MCICA_STEP3_FLOW_STEPS:-15}}" \
      --direct-maxiter "${MCICA_STEP3_FULL_FC_DIRECT_MAXITER:-${MCICA_STEP3_DIRECT_MAXITER:-12}}" \
      --fc-voxel-sample "${MCICA_STEP3_FULL_FC_VOXELS:-2500}" \
      --fc-pair-sample "${MCICA_STEP3_FULL_FC_PAIRS:-100000}" \
      --fc-hist-bins "${MCICA_STEP3_FULL_FC_HIST_BINS:-120}" \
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
    "n_timepoints_requested": "${MCICA_STEP3_FULL_FC_N_TIMEPOINTS:-0}",
    "fc_voxel_sample": "${MCICA_STEP3_FULL_FC_VOXELS:-2500}",
    "fc_pair_sample": "${MCICA_STEP3_FULL_FC_PAIRS:-100000}",
    "fc_hist_bins": "${MCICA_STEP3_FULL_FC_HIST_BINS:-120}",
    "figure": str(root / "figures" / "M6_fc_distribution_exploratory.png"),
    "ecdf_figure": str(root / "figures" / "M6_fc_distribution_full_ecdf.png"),
    "summary": str(root / "metrics" / "fc_distribution_summary.csv"),
    "metadata": str(root / "metrics" / "fc_distribution_metadata.json"),
}
(root / "metrics" / "full_fc_completion_meta.json").write_text(json.dumps(meta, indent=2) + "\\n", encoding="utf-8")
PY
    echo "[Step3 Liao Integrated] Full-series FC completion done."
  fi
fi

if [[ "$RUN_FIG11_FIG15" == "1" ]]; then
  VALIDATION_EXTRA=()
  if [[ "${MCICA_STEP3_FIG11_FIG15_EXTENDED:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--run-extended-methods")
  fi
  if [[ "${MCICA_STEP3_FIG11_FIG15_SKIP_BETWEEN_SLICE:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--skip-between-slice")
  fi
  if [[ -n "${MCICA_STEP3_FIG11_FIG15_MAX_FRAMES:-}" ]]; then
    VALIDATION_EXTRA+=("--max-frames" "$MCICA_STEP3_FIG11_FIG15_MAX_FRAMES")
  fi
  if [[ -n "${MCICA_STEP3_FIG11_FIG15_MAX_MOTION_CASES:-}" ]]; then
    VALIDATION_EXTRA+=("--max-motion-cases" "$MCICA_STEP3_FIG11_FIG15_MAX_MOTION_CASES")
  fi
  if [[ "${MCICA_STEP3_USE_GPU:-0}" == "1" ]]; then
    VALIDATION_EXTRA+=("--use-gpu")
  fi

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/run_liao_fig11_fig15_validation.py" \
    --subject "$SUBJECT" \
    --results-root "$RESULTS_ROOT" \
    --data-root "$DATA_ROOT" \
    --paper-config "$PAPER_CONFIG" \
    --runtime-profile "$FIG11_FIG15_PROFILE" \
    --sample-stride "${MCICA_STEP3_FIG11_SAMPLE_STRIDE:-200}" \
    --liao-steps "${MCICA_STEP3_FIG11_LIAO_STEPS:-80}" \
    --legacy-steps "${MCICA_STEP3_FIG11_LEGACY_STEPS:-40}" \
    --cem-steps "${MCICA_STEP3_FIG11_CEM_STEPS:-3}" \
    --flow-steps "${MCICA_STEP3_FIG11_FLOW_STEPS:-0}" \
    --direct-maxiter "${MCICA_STEP3_FIG11_DIRECT_MAXITER:-2}" \
    --objective-voxels "${MCICA_STEP3_FIG11_OBJECTIVE_VOXELS:-5000}" \
    --joint-batch-voxels "${MCICA_STEP3_FIG11_BATCH_VOXELS:-6000}" \
    --mi-bins "${MCICA_STEP3_FIG15_MI_BINS:-64}" \
    --mi-timepoints "${MCICA_STEP3_FIG15_TIMEPOINTS:-10}" \
    "${VALIDATION_EXTRA[@]}" \
    > >(tee "$RESULTS_ROOT/logs/liao_fig11_fig15_validation.out") \
    2> >(tee "$RESULTS_ROOT/logs/liao_fig11_fig15_validation.err" >&2)

  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/generate_step3_liao_report.py" \
    --results-root "$RESULTS_ROOT" \
    --report-root "$STEP3_REPORT" \
    --report-mode fig11_fig15 \
    --compile-pdf \
    > >(tee "$RESULTS_ROOT/logs/generate_fig11_fig15_report.out") \
    2> >(tee "$RESULTS_ROOT/logs/generate_fig11_fig15_report.err" >&2)
fi

if [[ "$RUN_FINAL_LONGFORM" == "1" ]]; then
  "$PYTHON_BIN" -u "$STEP3_CODE/scripts/generate_step3_longform_final_report.py" \
    --results-root "$RESULTS_ROOT" \
    --report-root "$STEP3_REPORT" \
    --archive-root "$STEP3_ROOT/Results/archive" \
    --min-pages "${MCICA_STEP3_FINAL_REPORT_MIN_PAGES:-101}" \
    --compile-timeout "${MCICA_STEP3_FINAL_REPORT_TIMEOUT:-1200}" \
    > >(tee "$RESULTS_ROOT/logs/generate_step3_final_report.out") \
    2> >(tee "$RESULTS_ROOT/logs/generate_step3_final_report.err" >&2)
fi

echo "[Step3 Liao Integrated] Done"
echo "[Step3 Liao Integrated] Results root: $RESULTS_ROOT"
if [[ "$RUN_CORE" == "1" ]]; then
  echo "[Step3 Liao Integrated] Core report PDF: $STEP3_REPORT/latest_step3_liao_report.pdf"
  echo "[Step3 Liao Integrated] Method summary: $RESULTS_ROOT/metrics/one_subject_method_summary.csv"
fi
if [[ "$RUN_FIG11_FIG15" == "1" ]]; then
  echo "[Step3 Liao Integrated] Fig11/Fig15 report PDF: $STEP3_REPORT/latest_step3_liao_fig11_fig15_report.pdf"
  echo "[Step3 Liao Integrated] Fig. 11 summary: $RESULTS_ROOT/metrics/liao_fig11_frame_motion_method_summary.csv"
  echo "[Step3 Liao Integrated] Fig. 15 MI summary: $RESULTS_ROOT/metrics/liao_fig15_mi_summary.csv"
fi
if [[ "$RUN_FINAL_LONGFORM" == "1" ]]; then
  echo "[Step3 Liao Integrated] Final report PDF: $STEP3_REPORT/latest_step3_liao_final_report.pdf"
fi
