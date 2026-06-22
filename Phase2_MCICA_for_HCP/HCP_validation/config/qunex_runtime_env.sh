#!/usr/bin/env bash

# QuNex 1.4.3 environment override.
# FSL 6.0.7.19 contains modern PyFIX here.
export FSL_FIXDIR=/opt/fsl/fsl/bin

# The host license must be bound read-only to this path on every processing
# launch:
# /scratch/earasteh/Datasets/HCP_YA_2025/resources/licenses/freesurfer/license.txt
#   -> /opt/freesurfer/freesurfer/license.txt:ro
export FS_LICENSE=/opt/freesurfer/freesurfer/license.txt
