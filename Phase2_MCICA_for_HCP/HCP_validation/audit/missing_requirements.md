# Current Remaining Requirements

Updated: `2026-06-20T00:26:03-07:00`

Data acquisition, integrity verification, extraction, StructuralRecommended
merge, subject ingestion, strict validation, the QuNex runtime, and Gates
E–J code implementation are complete.

## Next requirement for the no-GDC comparison

1. **Run one bounded real-data smoke**
   - Unit: `151526/rfMRI_REST1_LR`.
   - Label all outputs **NO-GDC SENSITIVITY / NON-PARITY**.
   - Use the guarded dependency-ordered launcher:

     ```bash
     cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
     bash HCP_validation/bin/submit_phase2_no_gdc.sh \
       --scope smoke \
       --submit \
       --confirm-no-gdc-nonparity YES
     ```

2. **Review the smoke before expanding**
   - Inspect TOPUP and EPI-to-T1w BBR registration.
   - Verify LR orientation and transformed coverage.
   - Review H0/D0 motion trajectories and Gate J technical QC.
   - Confirm Slurm memory/runtime requirements.

3. **Run all eight units only after the smoke passes review**
   - Use `--scope all --array-limit 2`.
   - Review all outputs before scientific interpretation.

## Separate future HCP-parity requirement

4. **Authorized Siemens Connectome Skyra gradient coefficient file**
   - Required path:
     `/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/gradient_coefficients/coeff_SC72C_Skyra.grad`.
   - Validate and hash-freeze it after authorized receipt.
   - Until then, results remain no-GDC sensitivity/non-parity results.

## No longer missing

- Ten BALSA ZIPs and sidecars; 10/10 MD5 PASS.
- Complete ten-archive SHA-256 inventory.
- StructuralRecommended archives and merge.
- Two extracted/ingested subject trees.
- Strict core subject validation: 42 PASS, 0 MISSING, 0 FAIL.
- Supplemental all-run audit: 8/8 PASS.
- QuNex 1.4.3 and read-only FreeSurfer license bind.
- Gates E, G, H, I, and J executable code, validation, and tests.
- Full current Python suite: 125 passed.
- Dependency-ordered Slurm launcher.
- Separate FreeSurfer/FSL installation is not required while QuNex remains
  valid.

No additional BALSA package, Smith template, FIX model, Python environment, or
local FSL/FreeSurfer installation must be downloaded for the bounded no-GDC
smoke.
