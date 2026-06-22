#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 SUBJECT_ID RUN_NAME SBREF SPIN_ECHO_LR SPIN_ECHO_RL SUBJECT_ROOT OUTPUT_DIR"
}

if [[ $# -ne 7 ]]; then
    usage >&2
    exit 2
fi

SUBJECT_ID="$1"
RUN_NAME="$2"
SBREF="$3"
SPIN_ECHO_LR="$4"
SPIN_ECHO_RL="$5"
SUBJECT_ROOT="$6"
OUTPUT_DIR="$7"

case "$RUN_NAME" in
    *_LR) UNWARP_DIR="x-" ;;
    *_RL) UNWARP_DIR="x" ;;
    *)
        echo "Unsupported HCP-YA phase-encoding suffix: $RUN_NAME" >&2
        exit 3
        ;;
esac

for path in \
    "$SBREF" \
    "$SPIN_ECHO_LR" \
    "$SPIN_ECHO_RL" \
    "$SUBJECT_ROOT/T1w/T1w_acpc_dc.nii.gz" \
    "$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore.nii.gz" \
    "$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore_brain.nii.gz" \
    "$SUBJECT_ROOT/T1w/BiasField_acpc_dc.nii.gz" \
    "$SUBJECT_ROOT/T1w/$SUBJECT_ID/mri/transforms/eye.dat"
do
    if [[ ! -s "$path" ]]; then
        echo "Missing or empty common-resource input: $path" >&2
        exit 4
    fi
done

DISTORTION_SCRIPT="/opt/HCP/HCPpipelines/fMRIVolume/scripts/DistortionCorrectionAndEPIToT1wReg_FLIRTBBRAndFreeSurferBBRbased.sh"
TOPUP_CONFIG="/opt/HCP/HCPpipelines/global/config/b02b0.cnf"
if [[ ! -x "$DISTORTION_SCRIPT" || ! -s "$TOPUP_CONFIG" ]]; then
    echo "Required installed HCP script or TOPUP configuration is unavailable" >&2
    exit 5
fi

. "$FSLDIR/etc/fslconf/fsl.sh"
export SUBJECTS_DIR="$SUBJECT_ROOT/T1w"

strip_nii() {
    local value="$1"
    value="${value%.gz}"
    value="${value%.nii}"
    printf '%s' "$value"
}

SBREF_BASE="$(strip_nii "$SBREF")"
LR_BASE="$(strip_nii "$SPIN_ECHO_LR")"
RL_BASE="$(strip_nii "$SPIN_ECHO_RL")"

mkdir -p "$OUTPUT_DIR/work"

# OneStepResampling requires an explicit relative GDC field even when GDC is
# disabled. The raw fMRI and its SBRef share the same spatial grid.
fslmaths "$SBREF_BASE" -mul 0 "$OUTPUT_DIR/work/zero_gdc_component"
fslmerge -t \
    "$OUTPUT_DIR/zero_gdc_warp" \
    "$OUTPUT_DIR/work/zero_gdc_component" \
    "$OUTPUT_DIR/work/zero_gdc_component" \
    "$OUTPUT_DIR/work/zero_gdc_component"
fslmaths "$OUTPUT_DIR/zero_gdc_warp" -mul 0 "$OUTPUT_DIR/zero_gdc_warp"

command_file="$OUTPUT_DIR/exact_command.sh"
{
    echo '#!/usr/bin/env bash'
    printf '%q ' "$DISTORTION_SCRIPT" \
        "--workingdir=$OUTPUT_DIR/work" \
        "--scoutin=$SBREF_BASE" \
        "--t1=$SUBJECT_ROOT/T1w/T1w_acpc_dc" \
        "--t1restore=$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore" \
        "--t1brain=$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore_brain" \
        "--fmapmag=NONE" \
        "--fmapphase=NONE" \
        "--fmapcombined=NONE" \
        "--echodiff=NONE" \
        "--SEPhaseNeg=$LR_BASE" \
        "--SEPhasePos=$RL_BASE" \
        "--echospacing=0.00058" \
        "--unwarpdir=$UNWARP_DIR" \
        "--owarp=$OUTPUT_DIR/fmri2struct" \
        "--biasfield=$SUBJECT_ROOT/T1w/BiasField_acpc_dc" \
        "--oregim=$OUTPUT_DIR/registered_sbref" \
        "--freesurferfolder=$SUBJECT_ROOT/T1w" \
        "--freesurfersubjectid=$SUBJECT_ID" \
        "--gdcoeffs=NONE" \
        "--qaimage=$OUTPUT_DIR/qa_t1w_mul_epi" \
        "--method=TOPUP" \
        "--topupconfig=$TOPUP_CONFIG" \
        "--ojacobian=$OUTPUT_DIR/topup_jacobian_t1w" \
        "--dof=6" \
        "--fmriname=$RUN_NAME" \
        "--subjectfolder=$SUBJECT_ROOT" \
        "--biascorrection=LEGACY" \
        "--usejacobian=TRUE" \
        "--preregistertool=epi_reg"
    echo
} > "$command_file"
chmod 0444 "$command_file"

{
    echo "GradientDistortionCoeffs=NONE"
    echo "analysis=NO-GDC_SENSITIVITY_NON-PARITY"
    echo "susceptibility_method=TOPUP"
    echo "effective_echo_spacing_seconds=0.00058"
    echo "unwarp_direction=$UNWARP_DIR"
    echo "bias_correction=LEGACY"
    echo "FSL=$(cat "$FSLDIR/etc/fslversion")"
    echo "FreeSurfer=$(recon-all -version 2>&1 | head -n 1)"
    echo "HCP_Pipelines=$("$HCPPIPEDIR/show_version" --short 2>/dev/null || true)"
    echo "distortion_script_sha256=$(sha256sum "$DISTORTION_SCRIPT" | awk '{print $1}')"
    echo "topup_config_sha256=$(sha256sum "$TOPUP_CONFIG" | awk '{print $1}')"
} > "$OUTPUT_DIR/runtime_versions.txt"

"$DISTORTION_SCRIPT" \
    "--workingdir=$OUTPUT_DIR/work" \
    "--scoutin=$SBREF_BASE" \
    "--t1=$SUBJECT_ROOT/T1w/T1w_acpc_dc" \
    "--t1restore=$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore" \
    "--t1brain=$SUBJECT_ROOT/T1w/T1w_acpc_dc_restore_brain" \
    "--fmapmag=NONE" \
    "--fmapphase=NONE" \
    "--fmapcombined=NONE" \
    "--echodiff=NONE" \
    "--SEPhaseNeg=$LR_BASE" \
    "--SEPhasePos=$RL_BASE" \
    "--echospacing=0.00058" \
    "--unwarpdir=$UNWARP_DIR" \
    "--owarp=$OUTPUT_DIR/fmri2struct" \
    "--biasfield=$SUBJECT_ROOT/T1w/BiasField_acpc_dc" \
    "--oregim=$OUTPUT_DIR/registered_sbref" \
    "--freesurferfolder=$SUBJECT_ROOT/T1w" \
    "--freesurfersubjectid=$SUBJECT_ID" \
    "--gdcoeffs=NONE" \
    "--qaimage=$OUTPUT_DIR/qa_t1w_mul_epi" \
    "--method=TOPUP" \
    "--topupconfig=$TOPUP_CONFIG" \
    "--ojacobian=$OUTPUT_DIR/topup_jacobian_t1w" \
    "--dof=6" \
    "--fmriname=$RUN_NAME" \
    "--subjectfolder=$SUBJECT_ROOT" \
    "--biascorrection=LEGACY" \
    "--usejacobian=TRUE" \
    "--preregistertool=epi_reg"
