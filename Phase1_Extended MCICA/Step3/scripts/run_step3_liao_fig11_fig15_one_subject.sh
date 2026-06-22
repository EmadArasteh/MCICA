#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. The single integrated Step3 entrypoint is:
#   /scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject.sh
#
# This wrapper runs only the Fig. 11/Fig. 15 add-on section through that
# integrated script, so there is one source of pipeline logic.

export MCICA_STEP3_RUN_CORE="${MCICA_STEP3_RUN_CORE:-0}"
export MCICA_STEP3_RUN_FIG11_FIG15="${MCICA_STEP3_RUN_FIG11_FIG15:-1}"
export MCICA_STEP3_FIG11_FIG15_PROFILE="${MCICA_STEP3_FIG11_FIG15_PROFILE:-full}"
export RESULTS_ROOT="${RESULTS_ROOT:-/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_$(date +%Y%m%d_%H%M%S)}"

exec /scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject.sh
