#!/usr/bin/env bash
set -euo pipefail

echo "FSL_FIXDIR=${FSL_FIXDIR:-UNSET}"

test "${FSL_FIXDIR:-}" = "/opt/fsl/fsl/bin"
test -x "$FSL_FIXDIR/fix"
test -x "$FSL_FIXDIR/convert_fix_model"

echo "FIX launcher: PASS"
echo "convert_fix_model launcher: PASS"

echo
echo "Core executables:"
for cmd in flirt recon-all wb_command fix python; do
    command -v "$cmd"
done

echo
echo "Versions:"
cat "$FSLDIR/etc/fslversion"
recon-all -version 2>&1 | head -1
wb_command -version 2>&1 | head -3
python --version

echo
echo "Required PyFIX models:"
MODELROOT=/opt/fsl/fsl/lib/python3.12/site-packages/pyfix/resources/models

test -f "$MODELROOT/HCP25_hp2000.pyfix_model"
test -f "$MODELROOT/HCP_Style_Single_Multirun_Dedrift.pyfix_model"

echo "HCP25 model: PASS"
echo "HCP multi-run model: PASS"

echo
echo "HCP Pipelines:"
test -d "$HCPPIPEDIR"
"$HCPPIPEDIR/show_version" --short 2>/dev/null || true

echo
echo "QUNEX RUNTIME VALIDATION: PASS"
