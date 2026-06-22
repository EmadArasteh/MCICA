# HCP-YA 2025 Acquisition and Ingestion Record

Updated: `2026-06-19`

## Current state

Acquisition and ingestion are complete for the selected BALSA predefined
100 Unrelated Subjects:

- `151526` — high motion; mean relative RMS `0.25085350`; highest of 100.
- `792564` — mid-motion/near-median reference; mean relative RMS
  `0.07995540`; cohort median `0.07971329`. It is not a low-motion subject.

The HCP S1200 `Movement_RelativeRMS_mean.txt` files were used only for subject
selection. Imaging archives are from the HCP-Young Adult 2025 BALSA release.

Verified state:

```text
10 ZIP archives
10 matching .zip.md5 files
10 MD5 PASS
0 MD5 FAIL
2 extracted and ingested subject trees
42 strict core validation PASS
0 MISSING
0 FAIL
8/8 run units pass supplemental all-run validation
```

## Package-to-archive mapping

Five ZIP archives were required per subject:

```text
UnprocRfmri
    -> *_3T_rfMRI_REST1_unproc.zip
    -> *_3T_rfMRI_REST2_unproc.zip

StructuralExtended
    -> *_StructuralExtended.zip

StructuralRecommended
    -> *_StructuralRecommended.zip

RestFmriRecommended
    -> *_Rest3TRecommended.zip
```

`StructuralExtended` and `StructuralRecommended` are complementary.
StructuralRecommended supplied the core structural references, transforms,
brain mask, BiasField, and wmparc paths missing after the original extraction.

## Integrity inventories

Historical eight-archive SHA-256 inventory:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives.sha256
```

Complete ten-archive SHA-256 inventory:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives_complete.sha256
```

Both validate successfully.

## Extraction and merge provenance

Original collision-safe extraction and StructuralRecommended merge are
complete. Original archives and sidecars remain unchanged.

```text
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/
```

The original extraction added 829 files for `151526` and 757 files for
`792564`. StructuralRecommended then added 189 files per subject with zero
conflicts.

Do not rerun extraction or merge unless actual corruption is demonstrated.
Do not overwrite subject files.

## Safe revalidation

Archive integrity:

```bash
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/phase2_env/bin/python \
  /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/workflow/validate_hcp_data.py \
  --data-root /scratch/earasteh/Datasets/HCP_YA_2025 \
  --project-root /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation \
  --stage archives
```

Extracted subject trees:

```bash
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/phase2_env/bin/python \
  /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation/workflow/validate_hcp_data.py \
  --data-root /scratch/earasteh/Datasets/HCP_YA_2025 \
  --project-root /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation \
  --stage subjects
```

`UnprocStruc` is not required now because the current structural validation
passes. Do not mix HCP-YA 2025 imaging data with S1200 imaging archives.
