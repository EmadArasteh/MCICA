#!/bin/bash
#SBATCH --job-name=mcica_full_gpu
#SBATCH --account=def-mmckeown_gpu
#SBATCH --partition=gpubase_bygpu_b2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --chdir=/scratch/earasteh/MCICA
#SBATCH --output=/scratch/earasteh/MCICA/Results/logs/mcica_full_gpu_%j.out
#SBATCH --error=/scratch/earasteh/MCICA/Results/logs/mcica_full_gpu_%j.err

set -euo pipefail

ROOT="/scratch/earasteh/MCICA"
CODE_ROOT="$ROOT/Code"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
TEMPLATE_CFG="${TEMPLATE_CFG:-$CODE_ROOT/configs/benchmark_full_template.json}"
PYTHON_BIN="${PYTHON_BIN:-/scratch/earasteh/EEG_fMRI_denoising/Base Model/Version2/venv/bin/python}"
LOG_DIR="${LOG_DIR:-$ROOT/Results/logs}"
DEFAULT_SUBJECTS="sub-xp101,sub-xp102,sub-xp103,sub-xp104,sub-xp105,sub-xp106,sub-xp107,sub-xp108,sub-xp109,sub-xp110"
EXPECTED_METHODS_CSV="${EXPECTED_METHODS_CSV:-corrupted,baseline_mcica,amortized_mcica,flow_mcica,adaptive_basis_mcica}"

SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-def-mmckeown_gpu}"
SBATCH_PARTITION="${SBATCH_PARTITION:-gpubase_bygpu_b2}"
SBATCH_TIME="${SBATCH_TIME:-12:00:00}"
SBATCH_CPUS="${SBATCH_CPUS:-8}"
SBATCH_MEM="${SBATCH_MEM:-48G}"
SBATCH_GRES="${SBATCH_GRES:-gpu:1}"

MODE="submit"
if [[ "${1:-}" == "--local" ]]; then
  MODE="local"
  shift
elif [[ "${1:-}" == "submit" ]]; then
  shift
fi

OUT_ROOT="${1:-${MCICA_OUT_ROOT:-$ROOT/Results/full_multisub_$(date +%Y%m%d_%H%M%S)}}"
SUBJECTS_CSV="${2:-${MCICA_SUBJECTS_CSV:-$DEFAULT_SUBJECTS}}"

mkdir -p "$LOG_DIR" "$OUT_ROOT"

if [[ "$MODE" != "local" && -z "${SLURM_JOB_ID:-}" ]]; then
  echo "[MCICA] Submitting GPU Slurm job ..."
  echo "[MCICA] account=$SBATCH_ACCOUNT partition=$SBATCH_PARTITION gres=$SBATCH_GRES cpus=$SBATCH_CPUS mem=$SBATCH_MEM time=$SBATCH_TIME"
  exec sbatch \
    --account="$SBATCH_ACCOUNT" \
    --partition="$SBATCH_PARTITION" \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$SBATCH_CPUS" \
    --mem="$SBATCH_MEM" \
    --gres="$SBATCH_GRES" \
    --time="$SBATCH_TIME" \
    --chdir="$ROOT" \
    --output="$LOG_DIR/mcica_full_gpu_%j.out" \
    --error="$LOG_DIR/mcica_full_gpu_%j.err" \
    --export=ALL \
    "$SCRIPT_PATH" --local "$OUT_ROOT" "$SUBJECTS_CSV"
fi

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  EXPECTED_STDOUT="$LOG_DIR/mcica_full_gpu_${SLURM_JOB_ID}.out"
  EXPECTED_STDERR="$LOG_DIR/mcica_full_gpu_${SLURM_JOB_ID}.err"
  if [[ ! -e "$EXPECTED_STDOUT" && ! -e "$EXPECTED_STDERR" ]]; then
    exec > >(tee -a "$EXPECTED_STDOUT") 2> >(tee -a "$EXPECTED_STDERR" >&2)
  fi
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-$LOG_DIR/mpl_config}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$LOG_DIR/cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$OUT_ROOT/configs"

echo "[MCICA] Runtime mode: ${MODE}"
echo "[MCICA] Output root: $OUT_ROOT"
echo "[MCICA] Subjects csv: $SUBJECTS_CSV"
echo "[MCICA] Python: $PYTHON_BIN"
echo "[MCICA] Host: $(hostname)"
nvidia-smi || true

"$PYTHON_BIN" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. This launcher is GPU-only.")
    sys.exit(1)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
print("CUDA current device:", torch.cuda.current_device())
print("CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
PY

IFS=',' read -r -a SUBJECTS <<< "$SUBJECTS_CSV"
IFS=',' read -r -a EXPECTED_METHODS <<< "$EXPECTED_METHODS_CSV"

write_subject_cfg() {
  local sub="$1"
  local sub_cfg="$2"
  "$PYTHON_BIN" - <<PY
import json
from pathlib import Path

t = json.loads(Path("$TEMPLATE_CFG").read_text())
t["subject"] = "$sub"
t["use_gpu_if_available"] = True
t["require_gpu"] = True
Path("$sub_cfg").write_text(json.dumps(t, indent=2) + "\\n")
PY
}

subject_complete() {
  local sub_cfg="$1"
  local sub_out="$2"
  local methods_csv="$3"
  "$PYTHON_BIN" - <<PY
import csv
import json
import sys
from pathlib import Path

sub_cfg = Path("$sub_cfg")
sub_out = Path("$sub_out")
methods = [x.strip() for x in "$methods_csv".split(",") if x.strip()]

req_files = [
    sub_out / "summary.json",
    sub_out / "case_metrics.csv",
    sub_out / "mcica_report.pdf",
    sub_out / "figures" / "data_structure.txt",
    sub_out / "figures" / "training_history.png",
]
if not all(p.exists() for p in req_files):
    print("INCOMPLETE missing required files")
    sys.exit(0)

try:
    cfg = json.loads(sub_cfg.read_text())
except Exception:
    print("INCOMPLETE could not parse subject config")
    sys.exit(0)

n_eval = int(cfg.get("n_eval_cases", 0))
if n_eval <= 0:
    print("INCOMPLETE invalid n_eval_cases")
    sys.exit(0)

try:
    summary_payload = json.loads((sub_out / "summary.json").read_text())
except Exception:
    print("INCOMPLETE summary.json parse error")
    sys.exit(0)

rows = []
seen_methods = set()
with open(sub_out / "case_metrics.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)
        seen_methods.add(str(r.get("method", "")).strip())

def _has_finite_value(v):
    if v is None:
        return False
    s = str(v).strip()
    if s == "":
        return False
    try:
        x = float(s)
    except Exception:
        return False
    return x == x and x not in (float("inf"), float("-inf"))

objective_required_methods = {"baseline_mcica", "amortized_mcica", "flow_mcica", "adaptive_basis_mcica"}
objective_ok = True
for r in rows:
    m = str(r.get("method", "")).strip()
    if m in objective_required_methods and not _has_finite_value(r.get("objective")):
        objective_ok = False
        break

expected_rows = n_eval * len(methods)
has_all_methods = all(m in seen_methods for m in methods)
vis = summary_payload.get("visualization", {})
fig_dir = sub_out / "figures"
slice_comp_ok = False
slice_err_ok = False
training_ok = False
hotspot_overlay_ok = False

if vis.get("slice_comparison_figure"):
    p = sub_out / vis["slice_comparison_figure"]
    slice_comp_ok = p.exists()
else:
    slice_comp_ok = any(fig_dir.glob("slice_comparison_*.png"))

if vis.get("slice_error_figure"):
    p = sub_out / vis["slice_error_figure"]
    slice_err_ok = p.exists()
else:
    slice_err_ok = any(fig_dir.glob("slice_error_*.png"))

hotspot_overlay_ok = bool(vis.get("slice_hotspot_overlay", False))

if vis.get("training_history_figure"):
    p = sub_out / vis["training_history_figure"]
    training_ok = p.exists()
else:
    training_ok = (fig_dir / "training_history.png").exists()

opt_traces = summary_payload.get("optimization_traces", {})
if not isinstance(opt_traces, dict):
    opt_traces = {}

def has_trace(method):
    d = opt_traces.get(method, {})
    if not isinstance(d, dict):
        return False
    tr = d.get("objective_trace")
    return isinstance(tr, list) and len(tr) > 0

amort = summary_payload.get("amortized_training", {})
if not isinstance(amort, dict):
    amort = {}
amort_curve = amort.get("train_loss_curve")
amort_ok = isinstance(amort_curve, list) and len(amort_curve) > 0
trace_ok = has_trace("baseline_mcica") and has_trace("flow_mcica") and has_trace("adaptive_basis_mcica")
post = summary_payload.get("postprocessing", {})
if not isinstance(post, dict):
    post = {}
sharp_recon_ok = bool(post.get("extended_sharp_reconstruction", False))

if len(rows) >= expected_rows and has_all_methods and slice_comp_ok and slice_err_ok and hotspot_overlay_ok and training_ok and amort_ok and trace_ok and objective_ok and sharp_recon_ok:
    print("COMPLETE")
else:
    print(
        "INCOMPLETE "
        f"rows={len(rows)} expected_at_least={expected_rows} has_all_methods={has_all_methods} "
        f"slice_comp_ok={slice_comp_ok} slice_err_ok={slice_err_ok} "
        f"hotspot_overlay_ok={hotspot_overlay_ok} "
        f"training_ok={training_ok} amort_ok={amort_ok} trace_ok={trace_ok} objective_ok={objective_ok} "
        f"sharp_recon_ok={sharp_recon_ok}"
    )
PY
}

skipped=0
executed=0
failed=0
FAILED_SUBJECTS=()

for sub in "${SUBJECTS[@]}"; do
  sub_cfg="$OUT_ROOT/configs/${sub}_benchmark.json"
  sub_out="$OUT_ROOT/${sub}"

  write_subject_cfg "$sub" "$sub_cfg"
  status="$(subject_complete "$sub_cfg" "$sub_out" "$EXPECTED_METHODS_CSV" | tail -n 1)"
  if [[ "$status" == COMPLETE* ]]; then
    echo "[MCICA] Skipping $sub (already complete)"
    skipped=$((skipped + 1))
    continue
  fi

  echo "[MCICA] Running subject $sub ($status)"
  if REQUIRE_GPU=1 bash "$CODE_ROOT/scripts/run_all_methods.sh" "$sub_cfg" "$sub_out"; then
    executed=$((executed + 1))
  else
    echo "[MCICA][WARN] Subject failed: $sub"
    failed=$((failed + 1))
    FAILED_SUBJECTS+=("$sub")
    continue
  fi
done

echo "[MCICA] Building extended multi-subject report ..."
if "$PYTHON_BIN" "$CODE_ROOT/generate_multisubject_report.py" --results-root "$OUT_ROOT" --compile-pdf; then
  echo "[MCICA] Extended report generated: $OUT_ROOT/mcica_multisubject_extended_report.pdf"
else
  echo "[MCICA][WARN] Extended report generation failed"
  failed=$((failed + 1))
fi

echo "[MCICA] Full run complete: $OUT_ROOT"
echo "[MCICA] Subjects executed: $executed"
echo "[MCICA] Subjects skipped:  $skipped"
echo "[MCICA] Subjects failed:   $failed"

if [[ ${#FAILED_SUBJECTS[@]} -gt 0 ]]; then
  echo "[MCICA] Failed subjects: ${FAILED_SUBJECTS[*]}"
fi

if [[ "$failed" -gt 0 ]]; then
  exit 1
fi
