#!/usr/bin/env bash
set -eo pipefail

usage() {
    echo "Usage: $0 --input FILE --sbref FILE --run-root DIR --expected-frames N --expected-tr SEC --script-checksums FILE"
}

INPUT=""
SBREF=""
RUN_ROOT=""
EXPECTED_FRAMES=""
EXPECTED_TR=""
SCRIPT_CHECKSUMS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input) INPUT="$2"; shift 2 ;;
        --sbref) SBREF="$2"; shift 2 ;;
        --run-root) RUN_ROOT="$2"; shift 2 ;;
        --expected-frames) EXPECTED_FRAMES="$2"; shift 2 ;;
        --expected-tr) EXPECTED_TR="$2"; shift 2 ;;
        --script-checksums) SCRIPT_CHECKSUMS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for value in INPUT SBREF RUN_ROOT EXPECTED_FRAMES EXPECTED_TR SCRIPT_CHECKSUMS; do
    if [[ -z "${!value}" ]]; then
        echo "Missing required value: ${value}" >&2
        exit 2
    fi
done

if [[ "${QUNEX_SOURCED:-}" != "TRUE" ]]; then
    source /opt/qunex/env/qunex_environment.sh
fi
export FSL_FIXDIR=/opt/fsl/fsl/bin
export FS_LICENSE=/opt/freesurfer/freesurfer/license.txt

HCP_ROOT=/opt/HCP/HCPpipelines
MOTION_SCRIPT="${HCP_ROOT}/fMRIVolume/scripts/MotionCorrection.sh"
GENERIC_SCRIPT="${HCP_ROOT}/fMRIVolume/GenericfMRIVolumeProcessingPipeline.sh"
MCFLIRT_SCRIPT="${HCP_ROOT}/global/scripts/mcflirt.sh"
FLIRT_SCRIPT="${HCP_ROOT}/global/scripts/mcflirt_acc.sh"

mkdir -p \
    "${RUN_ROOT}/motion/matrices" \
    "${RUN_ROOT}/diagnostics" \
    "${RUN_ROOT}/logs" \
    "${RUN_ROOT}/validation" \
    "${RUN_ROOT}/workspace/motion_correction"

sha256sum -c "${SCRIPT_CHECKSUMS}" >"${RUN_ROOT}/validation/installed_script_checksum_verification.txt"

{
    printf 'QuNex: '
    qunex --version 2>&1 | head -n 1
    printf 'HCP Pipelines: Post-v5.0.0-'
    git -C "${HCP_ROOT}" rev-parse --short HEAD
    printf 'HCP Pipelines commit: '
    git -C "${HCP_ROOT}" rev-parse HEAD
    printf 'FSL: '
    cat /opt/fsl/fsl/etc/fslversion
    printf '\nFreeSurfer: '
    recon-all -version 2>&1 | head -n 1
    printf 'Workbench: '
    wb_command -version 2>&1 | head -n 1
    printf 'Python: '
    python --version 2>&1
    printf 'FSL_FIXDIR: %s\n' "${FSL_FIXDIR}"
} >"${RUN_ROOT}/runtime_versions.txt"

WORK="${RUN_ROOT}/workspace/motion_correction"
TEMP_BASE="${RUN_ROOT}/workspace/temporary_resampled_series"
REGRESSOR_BASE="${RUN_ROOT}/motion/movement_regressors"
MATRIX_DIR="${RUN_ROOT}/motion/matrices"

{
    printf '%q ' \
        "${MOTION_SCRIPT}" \
        "${WORK}" \
        "${INPUT}" \
        "${SBREF}" \
        "${TEMP_BASE}" \
        "${REGRESSOR_BASE}" \
        "${MATRIX_DIR}" \
        "MAT_" \
        "FLIRT" \
        "linear"
    printf '\n'
} >"${RUN_ROOT}/exact_official_invocation.sh"

cat >"${RUN_ROOT}/diagnostics/frozen_flirt_command_template.txt" <<'EOF'
flirt -in FRAME -ref SBREF -nosearch -dof 6 -o TEMP_FRAME -paddingsize 1 -omat MAT_FILE
registration cost inherited from frozen FSL 6.0.7.19: correlation ratio
temporary output interpolation inherited from frozen FSL 6.0.7.19: trilinear
EOF

set +e
"${MOTION_SCRIPT}" \
    "${WORK}" \
    "${INPUT}" \
    "${SBREF}" \
    "${TEMP_BASE}" \
    "${REGRESSOR_BASE}" \
    "${MATRIX_DIR}" \
    "MAT_" \
    "FLIRT" \
    "linear" \
    >"${RUN_ROOT}/logs/container_stdout.log" \
    2>"${RUN_ROOT}/logs/container_stderr.log"
status=$?
set -e
printf '%s\n' "${status}" >"${RUN_ROOT}/logs/container_exit_status.txt"
if [[ ${status} -ne 0 ]]; then
    exit "${status}"
fi

mv "${WORK}/temporary_resampled_series.par" "${RUN_ROOT}/motion/motion_parameters.par"
if [[ -f "${WORK}/temporary_resampled_series.ecclog" ]]; then
    mv "${WORK}/temporary_resampled_series.ecclog" "${RUN_ROOT}/diagnostics/ecclog"
fi
if [[ -f "${WORK}/temporary_resampled_series_mask.nii.gz" ]]; then
    mv "${WORK}/temporary_resampled_series_mask.nii.gz" \
        "${RUN_ROOT}/diagnostics/transformed_fov_coverage_count.nii.gz"
    printf 'retained_from_installed_mcflirt_acc_output\n' \
        >"${RUN_ROOT}/diagnostics/coverage_count_derivation.txt"
else
    # MotionCorrection.sh does not always retain mcflirt_acc.sh's summary
    # coverage image. Reconstruct the diagnostic from the frozen matrices
    # using the exact all-ones FLIRT coverage procedure in mcflirt_acc.sh.
    COVERAGE_WORK="${RUN_ROOT}/workspace/coverage_reconstruction"
    mkdir -p "${COVERAGE_WORK}"
    "${FSLDIR}/bin/fslmaths" "${SBREF}" -mul 0 -add 1 "${COVERAGE_WORK}/allones"
    coverage_masks=()
    for matrix in "${MATRIX_DIR}"/MAT_*; do
        frame="$(basename "${matrix}")"
        mask="${COVERAGE_WORK}/${frame}_coverage"
        "${FSLDIR}/bin/flirt" \
            -in "${COVERAGE_WORK}/allones" \
            -ref "${SBREF}" \
            -o "${mask}" \
            -paddingsize 1 \
            -setbackground 0 \
            -init "${matrix}" \
            -applyxfm \
            -noresampblur
        coverage_masks+=("${mask}")
    done
    "${FSLDIR}/bin/fslmerge" -t "${COVERAGE_WORK}/coverage_stack" "${coverage_masks[@]}"
    "${FSLDIR}/bin/fslmaths" \
        "${COVERAGE_WORK}/coverage_stack" \
        -Tmean -mul "${EXPECTED_FRAMES}" \
        "${RUN_ROOT}/diagnostics/transformed_fov_coverage_count.nii.gz"
    printf 'reconstructed_from_official_matrices_using_installed_hcp_coverage_algorithm\n' \
        >"${RUN_ROOT}/diagnostics/coverage_count_derivation.txt"
    rm -rf "${COVERAGE_WORK}"
fi
"${FSLDIR}/bin/fslmaths" \
    "${RUN_ROOT}/diagnostics/transformed_fov_coverage_count.nii.gz" \
    -thr "${EXPECTED_FRAMES}" -bin \
    "${RUN_ROOT}/diagnostics/common_transformed_fov_coverage_mask.nii.gz"

printf '%s\n' "${TEMP_BASE}.nii.gz" >"${RUN_ROOT}/validation/temporary_series_path.txt"
printf 'container_runner_completed\n' >"${RUN_ROOT}/validation/container_runner_status.txt"
