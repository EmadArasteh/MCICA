#!/usr/bin/env bash
set -euo pipefail

EXPECTED_SCRIPT_SHA256="5916767340958dead222101466a5207437ff08cddab3b3e318d5c9cf75590066"
ONE_STEP_SCRIPT="/opt/HCP/HCPpipelines/fMRIVolume/scripts/OneStepResampling.sh"

usage() {
    echo "Usage: $0 WORKDIR INPUT_FMRI T1_IMAGE FINAL_RES FMRI_FOLDER FMRI2STRUCT STRUCT2STD OUTPUT_WARP OUTPUT_INV_WARP MOTION_DIR MOTION_PREFIX OUTPUT_FMRI BRAIN_MASK_NO_EXT BIAS_FIELD ZERO_GDC_WARP SCOUT SCOUT_GDC OUTPUT_SCOUT OUTPUT_JACOBIAN EXPECTED_FRAMES"
}

if [[ $# -ne 20 ]]; then
    usage >&2
    exit 2
fi

WORKDIR="$1"
INPUT_FMRI="$2"
T1_IMAGE="$3"
FINAL_RES="$4"
FMRI_FOLDER="$5"
FMRI2STRUCT="$6"
STRUCT2STD="$7"
OUTPUT_WARP="$8"
OUTPUT_INV_WARP="$9"
MOTION_DIR="${10}"
MOTION_PREFIX="${11}"
OUTPUT_FMRI="${12}"
BRAIN_MASK_NO_EXT="${13}"
BIAS_FIELD="${14}"
ZERO_GDC_WARP="${15}"
SCOUT="${16}"
SCOUT_GDC="${17}"
OUTPUT_SCOUT="${18}"
OUTPUT_JACOBIAN="${19}"
EXPECTED_FRAMES="${20}"

. "$FSLDIR/etc/fslconf/fsl.sh"

actual_hash="$(sha256sum "$ONE_STEP_SCRIPT" | awk '{print $1}')"
if [[ "$actual_hash" != "$EXPECTED_SCRIPT_SHA256" ]]; then
    echo "Installed OneStepResampling.sh checksum mismatch" >&2
    echo "expected=$EXPECTED_SCRIPT_SHA256 actual=$actual_hash" >&2
    exit 3
fi

for path in \
    "$INPUT_FMRI" \
    "$T1_IMAGE" \
    "$FMRI2STRUCT" \
    "$STRUCT2STD" \
    "${BRAIN_MASK_NO_EXT}.nii.gz" \
    "$BIAS_FIELD" \
    "$ZERO_GDC_WARP" \
    "$SCOUT" \
    "$SCOUT_GDC"
do
    if [[ ! -s "$path" ]]; then
        echo "Missing or empty input: $path" >&2
        exit 4
    fi
done

actual_frames="$(fslval "$INPUT_FMRI" dim4 | awk '{print int($1)}')"
if [[ "$actual_frames" -ne "$EXPECTED_FRAMES" ]]; then
    echo "Frame-count mismatch: expected=$EXPECTED_FRAMES actual=$actual_frames" >&2
    exit 5
fi

matrix_count="$(find "$MOTION_DIR" -maxdepth 1 -type f -name "${MOTION_PREFIX}[0-9][0-9][0-9][0-9]" | wc -l)"
if [[ "$matrix_count" -ne "$EXPECTED_FRAMES" ]]; then
    echo "Motion-matrix count mismatch: expected=$EXPECTED_FRAMES actual=$matrix_count" >&2
    exit 6
fi

read -r warp_min warp_max <<<"$(fslstats "$ZERO_GDC_WARP" -R)"
if [[ "$warp_min" != "0.000000" || "$warp_max" != "0.000000" ]]; then
    echo "No-GDC warp is not exactly zero: min=$warp_min max=$warp_max" >&2
    exit 7
fi

mkdir -p \
    "$WORKDIR" \
    "$FMRI_FOLDER" \
    "$(dirname "$OUTPUT_WARP")" \
    "$(dirname "$OUTPUT_INV_WARP")" \
    "$(dirname "$OUTPUT_FMRI")" \
    "$(dirname "$OUTPUT_SCOUT")" \
    "$(dirname "$OUTPUT_JACOBIAN")"

command_file="$WORKDIR/exact_command.sh"
{
    echo '#!/usr/bin/env bash'
    printf '%q ' "$ONE_STEP_SCRIPT" \
        "--workingdir=$WORKDIR" \
        "--infmri=$INPUT_FMRI" \
        "--t1=$T1_IMAGE" \
        "--fmriresout=$FINAL_RES" \
        "--fmrifolder=$FMRI_FOLDER" \
        "--fmri2structin=$FMRI2STRUCT" \
        "--struct2std=$STRUCT2STD" \
        "--owarp=$OUTPUT_WARP" \
        "--oiwarp=$OUTPUT_INV_WARP" \
        "--motionmatdir=$MOTION_DIR" \
        "--motionmatprefix=$MOTION_PREFIX" \
        "--ofmri=$OUTPUT_FMRI" \
        "--freesurferbrainmask=$BRAIN_MASK_NO_EXT" \
        "--biasfield=$BIAS_FIELD" \
        "--gdfield=$ZERO_GDC_WARP" \
        "--scoutin=$SCOUT" \
        "--scoutgdcin=$SCOUT_GDC" \
        "--oscout=$OUTPUT_SCOUT" \
        "--ojacobian=$OUTPUT_JACOBIAN" \
        "--fmrirefpath=NONE" \
        "--fmrirefreg=linear" \
        "--wb-resample=FALSE"
    echo
} > "$command_file"
chmod 0444 "$command_file"

{
    echo "FSL=$(cat "$FSLDIR/etc/fslversion")"
    echo "HCP_Pipelines=$("$HCPPIPEDIR/show_version" --short 2>/dev/null || true)"
    echo "OneStepResampling_sha256=$actual_hash"
    echo "GradientDistortionCoeffs=NONE"
    echo "wb_resample=FALSE"
    echo "interpolation=FSL_applywarp_spline"
} > "$WORKDIR/runtime_versions.txt"

"$ONE_STEP_SCRIPT" \
    "--workingdir=$WORKDIR" \
    "--infmri=$INPUT_FMRI" \
    "--t1=$T1_IMAGE" \
    "--fmriresout=$FINAL_RES" \
    "--fmrifolder=$FMRI_FOLDER" \
    "--fmri2structin=$FMRI2STRUCT" \
    "--struct2std=$STRUCT2STD" \
    "--owarp=$OUTPUT_WARP" \
    "--oiwarp=$OUTPUT_INV_WARP" \
    "--motionmatdir=$MOTION_DIR" \
    "--motionmatprefix=$MOTION_PREFIX" \
    "--ofmri=$OUTPUT_FMRI" \
    "--freesurferbrainmask=$BRAIN_MASK_NO_EXT" \
    "--biasfield=$BIAS_FIELD" \
    "--gdfield=$ZERO_GDC_WARP" \
    "--scoutin=$SCOUT" \
    "--scoutgdcin=$SCOUT_GDC" \
    "--oscout=$OUTPUT_SCOUT" \
    "--ojacobian=$OUTPUT_JACOBIAN" \
    "--fmrirefpath=NONE" \
    "--fmrirefreg=linear" \
    "--wb-resample=FALSE"
