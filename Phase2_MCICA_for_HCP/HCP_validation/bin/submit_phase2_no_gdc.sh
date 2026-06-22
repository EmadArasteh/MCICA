#!/usr/bin/env bash
set -euo pipefail

PROJECT=/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
SBATCH_SCRIPT="${PROJECT}/HCP_validation/slurm/phase2_stage.sbatch"

usage() {
    cat <<'EOF'
Usage:
  submit_phase2_no_gdc.sh --scope smoke|all [--submit] \
    [--confirm-no-gdc-nonparity YES] [--array-limit N]

Without --submit, print the planned dependency chain without submitting jobs.

Scopes:
  smoke  one bounded run: 151526 / rfMRI_REST1_LR (manifest index 0)
  all    all 8 selected subject/run units, followed by REST1-vs-REST2 metrics
EOF
}

SCOPE=""
SUBMIT="NO"
CONFIRM=""
ARRAY_LIMIT=2
while [[ $# -gt 0 ]]; do
    case "$1" in
        --scope)
            SCOPE="${2:-}"
            shift 2
            ;;
        --submit)
            SUBMIT="YES"
            shift
            ;;
        --confirm-no-gdc-nonparity)
            CONFIRM="${2:-}"
            shift 2
            ;;
        --array-limit)
            ARRAY_LIMIT="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$SCOPE" != "smoke" && "$SCOPE" != "all" ]]; then
    echo "--scope must be smoke or all" >&2
    exit 2
fi
if ! [[ "$ARRAY_LIMIT" =~ ^[1-8]$ ]]; then
    echo "--array-limit must be an integer from 1 through 8" >&2
    exit 2
fi

if [[ "$SCOPE" == "smoke" ]]; then
    ARRAY="0"
    INDICES="0"
else
    ARRAY="0-7%${ARRAY_LIMIT}"
    INDICES="0-7"
fi

echo "Phase 2 plan"
echo "  scope: ${SCOPE}"
echo "  analysis: NO-GDC SENSITIVITY / NON-PARITY"
echo "  run indices: ${INDICES}"
echo "  archives/data trees: read-only"
echo "  branches: H0 and D0, no FIX"
echo "  production submission requested: ${SUBMIT}"

stages=(
    preflight
    common
    gate_e
    gate_h
    dynamic
    gate_g_h0
    gate_i
    gate_j
)
for stage in "${stages[@]}"; do
    echo "  -> ${stage}"
done
if [[ "$SCOPE" == "all" ]]; then
    echo "  -> reproducibility"
fi
echo "  -> final"

if [[ "$SUBMIT" != "YES" ]]; then
    echo
    echo "Dry plan only. Add --submit --confirm-no-gdc-nonparity YES to submit."
    exit 0
fi
if [[ "$CONFIRM" != "YES" ]]; then
    echo "Submission requires --confirm-no-gdc-nonparity YES" >&2
    exit 3
fi
if [[ ! -x "$SBATCH_SCRIPT" ]]; then
    echo "Missing executable Slurm worker: $SBATCH_SCRIPT" >&2
    exit 4
fi
command -v sbatch >/dev/null 2>&1 || {
    echo "sbatch is unavailable" >&2
    exit 5
}

mkdir -p "${PROJECT}/HCP_validation/logs"

submit_single() {
    local stage="$1"
    local dependency="$2"
    local time="$3"
    local cpus="$4"
    local memory="$5"
    local array="${6:-}"
    local arguments=(
        --parsable
        --job-name="p2_${stage}"
        --time="$time"
        --cpus-per-task="$cpus"
        --mem="$memory"
        --export="ALL,PHASE2_STAGE=${stage},PHASE2_NO_GDC_AUTHORIZED=YES,PHASE2_INDICES=${INDICES}"
    )
    if [[ -n "$dependency" ]]; then
        arguments+=(--dependency="afterok:${dependency}")
    fi
    if [[ -n "$array" ]]; then
        arguments+=(--array="$array")
    fi
    sbatch "${arguments[@]}" "$SBATCH_SCRIPT"
}

preflight_job="$(submit_single preflight "" 01:00:00 4 16G)"
common_job="$(submit_single common "$preflight_job" 12:00:00 8 64G "$ARRAY")"
gate_e_job="$(submit_single gate_e "$common_job" 24:00:00 8 48G "$ARRAY")"
gate_h_job="$(submit_single gate_h "$gate_e_job" 24:00:00 8 64G "$ARRAY")"
dynamic_job="$(submit_single dynamic "$gate_h_job" 2-00:00:00 16 96G "$ARRAY")"
gate_g_job="$(submit_single gate_g_h0 "$dynamic_job" 02:00:00 4 16G "$ARRAY")"
gate_i_job="$(submit_single gate_i "$gate_g_job" 24:00:00 8 64G "$ARRAY")"
gate_j_job="$(submit_single gate_j "$gate_i_job" 12:00:00 8 96G "$ARRAY")"

final_dependency="$gate_j_job"
repro_job=""
if [[ "$SCOPE" == "all" ]]; then
    repro_job="$(submit_single reproducibility "$gate_j_job" 02:00:00 4 16G)"
    final_dependency="$repro_job"
fi
final_job="$(submit_single final "$final_dependency" 02:00:00 4 16G)"

echo
echo "Submitted Phase 2 dependency chain:"
echo "  preflight:       $preflight_job"
echo "  common:          $common_job"
echo "  Gate E:          $gate_e_job"
echo "  Gate H:          $gate_h_job"
echo "  Dynamic + G/H:   $dynamic_job"
echo "  Gate G (H0):     $gate_g_job"
echo "  Gate I:          $gate_i_job"
echo "  Gate J:          $gate_j_job"
if [[ -n "$repro_job" ]]; then
    echo "  reproducibility: $repro_job"
fi
echo "  final validation:$final_job"
echo
monitor_jobs="${preflight_job},${common_job},${gate_e_job},${gate_h_job},${dynamic_job},${gate_g_job},${gate_i_job},${gate_j_job}"
if [[ -n "$repro_job" ]]; then
    monitor_jobs="${monitor_jobs},${repro_job}"
fi
monitor_jobs="${monitor_jobs},${final_job}"
echo "Monitor with: squeue -j ${monitor_jobs}"
