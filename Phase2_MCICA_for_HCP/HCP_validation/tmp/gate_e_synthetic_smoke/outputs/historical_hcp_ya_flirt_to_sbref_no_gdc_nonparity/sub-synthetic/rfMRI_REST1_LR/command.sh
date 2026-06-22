#!/usr/bin/env bash
set -eo pipefail
source /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/config/environment.sh
export FSL_FIXDIR=/opt/fsl/fsl/bin
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/phase2_env/bin/python /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/bin/qunex_container --container=/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/containers/qunex_suite-1.4.3.sif --bind=/scratch/earasteh:/scratch/earasteh,/scratch/earasteh/Datasets/HCP_YA_2025/resources/licenses/freesurfer/license.txt:/opt/freesurfer/freesurfer/license.txt:ro --script=/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/tmp/gate_e_synthetic_smoke/outputs/historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity/sub-synthetic/rfMRI_REST1_LR/container_payload.sh --logfolder=/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/tmp/gate_e_synthetic_smoke/outputs/historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity/sub-synthetic/rfMRI_REST1_LR/logs/qunex
