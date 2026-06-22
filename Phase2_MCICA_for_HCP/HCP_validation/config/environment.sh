#!/usr/bin/env bash

# Phase 2 MCICA/HCP host audit/development environment.
# This is not the selected scientific runtime. Production/smoke processing
# must use the verified QuNex 1.4.3 image and its container overrides.

module purge
module load fsl/6.0.7.20
module load afni/26.0.09
module load apptainer/1.4.5
module load connectomeworkbench/2.0.1

unset FREESURFER_HOME SUBJECTS_DIR FUNCTIONALS_DIR
unset PYTHONPATH PYTHONHOME

export PHASE2_ROOT="/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP"
export HCP_VALIDATION_ROOT="${PHASE2_ROOT}/HCP_validation"
export HCP_DATA_ROOT="/scratch/earasteh/Datasets/HCP_YA_2025"
export HCP_RESOURCE_ROOT="${HCP_DATA_ROOT}/resources"
export HCP_GRADIENT_COEFF_PATH="${HCP_RESOURCE_ROOT}/software/gradient_coefficients/coeff_SC72C_Skyra.grad"
export HCPPIPEDIR="${HCP_RESOURCE_ROOT}/software/HCPpipelines-v5.0.0"
export HCPPIPEDIR_Config="${HCPPIPEDIR}/global/config"
export HCPPIPEDIR_Global="${HCPPIPEDIR}/global/scripts"
export HCPPIPEDIR_Templates="${HCPPIPEDIR}/global/templates"
export CARET7DIR="$(dirname "$(command -v wb_command)")"
export PHASE2_PYTHON="${HCP_RESOURCE_ROOT}/software/phase2_env/bin/python"
export PATH="${HCP_RESOURCE_ROOT}/software/phase2_env/bin:${PATH}"
export PYTHONPATH="${PHASE2_ROOT}/src"
export FS_LICENSE="${HCP_RESOURCE_ROOT}/licenses/freesurfer/license.txt"

# HCP_GDC_MODE is intentionally not assigned here. Every future launcher must
# require an explicit value: "parity" or "no-gdc-sensitivity". Missing
# coefficients must never trigger an implicit fallback to NONE.

# Host FreeSurfer is intentionally not loaded. The selected QuNex image
# provides FreeSurfer 6.0.0 and receives the verified host license through the
# documented read-only bind. Do not mix host modules into QuNex processing.
