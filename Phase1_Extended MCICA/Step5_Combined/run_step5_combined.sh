#!/usr/bin/env bash
# Step5 combined MCICA — full or smoke runner
set -euo pipefail

STEP5_ROOT="/scratch/earasteh/MCICA/Step5_Combined"
CODES="$STEP5_ROOT/Codes"
CONFIG="${CONFIG:-$CODES/config/step5_config.yaml}"
PROFILE="${PROFILE:-full}"
PYTHON_BIN="${PYTHON_BIN:-}"

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$STEP5_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$STEP5_ROOT/.venv/bin/python"
  elif [[ -x "/scratch/earasteh/MCICA/Step 2/.venv/bin/python" ]]; then
    PYTHON_BIN="/scratch/earasteh/MCICA/Step 2/.venv/bin/python"
  elif [[ -x "/scratch/earasteh/MCICA/Step3/.venv/bin/python" ]]; then
    PYTHON_BIN="/scratch/earasteh/MCICA/Step3/.venv/bin/python"
  else
    echo "[Step5] ERROR: no venv python found" >&2
    exit 1
  fi
fi
echo "[Step5] python=$PYTHON_BIN"

export PYTHONPATH="$CODES:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$STEP5_ROOT/logs/mpl_config}"
mkdir -p "$MPLCONFIGDIR" "$STEP5_ROOT/logs" "$STEP5_ROOT/Results" "$STEP5_ROOT/Figures"

TS="$(date +%Y%m%d_%H%M%S)"
LOG="$STEP5_ROOT/logs/run_${PROFILE}_${TS}.log"
exec > >(tee -a "$LOG") 2>&1

echo "[Step5] profile=$PROFILE python=$PYTHON_BIN"

if [[ "$PROFILE" == "smoke" ]]; then
  "$PYTHON_BIN" -u "$CODES/pipeline/smoke_test.py" --config "$CONFIG"
  exit $?
fi

RESULTS="$STEP5_ROOT/Results/$PROFILE"
mkdir -p "$RESULTS"

# Discover subjects from config via Python
readarray -t REAL_SUBS < <("$PYTHON_BIN" - <<PY
import sys; sys.path.insert(0, "$CODES")
from config.load_config import load_config
c = load_config("$CONFIG", profile="$PROFILE")
print("\\n".join(c["active_real_subjects"]))
PY
)
readarray -t SYN_SUBS < <("$PYTHON_BIN" - <<PY
import sys; sys.path.insert(0, "$CODES")
from config.load_config import load_config
c = load_config("$CONFIG", profile="$PROFILE")
print("\\n".join(c["active_synthetic_subjects"]))
PY
)

run_subject() {
  local dataset="$1" subject="$2"
  local out="$RESULTS/$dataset/$subject"
  echo "[Step5] benchmark $dataset/$subject -> $out"
  "$PYTHON_BIN" -u "$CODES/pipeline/run_subject.py" \
    --dataset "$dataset" --subject "$subject" \
    --output-dir "$out" --config "$CONFIG" --profile "$PROFILE" \
    ${USE_GPU:+--use-gpu}
}

run_sweep() {
  local dataset="$1" subject="$2" pool="$3" pca="$4"
  local out="$RESULTS/$dataset/$subject/sweep_pool${pool}_pca${pca}"
  echo "[Step5] sweep $dataset/$subject pool=$pool pca=$pca"
  "$PYTHON_BIN" -u "$CODES/sweeps/basis_pca_sweep.py" \
    --dataset "$dataset" --subject "$subject" \
    --output-dir "$out" --config "$CONFIG" --profile "$PROFILE" \
    --pool-size "$pool" --pca-k "$pca"
}

for sub in "${REAL_SUBS[@]}"; do
  [[ -z "$sub" ]] && continue
  run_subject real "$sub"
done
for sub in "${SYN_SUBS[@]}"; do
  [[ -z "$sub" ]] && continue
  run_subject synthetic "$sub"
done

# Sweeps — read grid from config
readarray -t POOLS < <("$PYTHON_BIN" - <<PY
import sys; sys.path.insert(0, "$CODES")
from config.load_config import load_config
c = load_config("$CONFIG", profile="$PROFILE")
for p in c.get("sweep_pool_sizes", []): print(p)
PY
)
readarray -t PCAS < <("$PYTHON_BIN" - <<PY
import sys; sys.path.insert(0, "$CODES")
from config.load_config import load_config
c = load_config("$CONFIG", profile="$PROFILE")
for p in c.get("sweep_pca_components", []): print(p)
PY
)

for sub in "${REAL_SUBS[@]}"; do
  [[ -z "$sub" ]] && continue
  for pool in "${POOLS[@]}"; do
    for pca in "${PCAS[@]}"; do
      run_sweep real "$sub" "$pool" "$pca" || echo "[Step5] sweep failed real/$sub pool=$pool pca=$pca (continuing)"
    done
  done
done
for sub in "${SYN_SUBS[@]}"; do
  [[ -z "$sub" ]] && continue
  for pool in "${POOLS[@]}"; do
    for pca in "${PCAS[@]}"; do
      run_sweep synthetic "$sub" "$pool" "$pca" || echo "[Step5] sweep failed synthetic/$sub pool=$pool pca=$pca (continuing)"
    done
  done
done

"$PYTHON_BIN" -u "$CODES/pipeline/aggregate.py" --config "$CONFIG" --profile "$PROFILE"
"$PYTHON_BIN" -u "$CODES/report/build_report.py" --config "$CONFIG" --profile "$PROFILE"
"$PYTHON_BIN" -u "$CODES/paper/build_paper.py" --config "$CONFIG" --profile "$PROFILE"

echo "[Step5] Done. Results: $RESULTS"
echo "[Step5] Log: $LOG"
