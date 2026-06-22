# HCP-YA 2025 Selected Subjects Acquisition Audit

- Audit execution time: `2026-06-18T23:58:38-07:00`
- Approximate manual acquisition date: `2026-06-18`
- Project: `/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP`
- Data root: `/scratch/earasteh/Datasets/HCP_YA_2025`
- Downloads: `/scratch/earasteh/Datasets/HCP_YA_2025/downloads`

## Selected subjects and motion provenance

The selected subjects are from the BALSA predefined **100 Unrelated Subjects**
group:

| Subject | Motion group | Motion role | Mean relative RMS | Rank/selection note |
|---|---|---|---:|---|
| `151526` | high | highest-motion candidate among 100 unrelated subjects | `0.25085350` | rank 1; highest motion |
| `792564` | mid | nearest-to-median reference subject | `0.07995540` | rank 50; nearest to cohort median `0.07971329` |

Subject `792564` is a mid-motion subject selected because it is very close to
the cohort median. It is not a low-motion subject.

The frozen motion source is:

`/scratch/earasteh/Datasets/HCP_YA_2025/manifests/motion_summary_s1200.csv`

It averages the four official HCP S1200 `Movement_RelativeRMS_mean.txt` values
for `rfMRI_REST1_LR`, `rfMRI_REST1_RL`, `rfMRI_REST2_LR`, and
`rfMRI_REST2_RL`. These S1200 values were used only for subject selection.
The motion-summary SHA-256 sidecar was verified successfully and was not
replaced.

The actual Phase 2 imaging archives are from the **HCP-Young Adult 2025 BALSA
release**, not S1200 imaging archives.

## Package-to-archive mapping

The roadmap's three package types are represented by four ZIP archives per
subject:

```text
UnprocRfmri
    -> *_3T_rfMRI_REST1_unproc.zip
    -> *_3T_rfMRI_REST2_unproc.zip

StructuralExtended
    -> *_StructuralExtended.zip

RestFmriRecommended
    -> *_Rest3TRecommended.zip
```

## Exact download inventory

The download folder contains exactly 16 selected-subject files: eight ZIP
archives and eight matching `.zip.md5` files. No zero-byte files, `.zip`
directories, unexpected selected-subject entries, or partial extraction
directories were found.

| File | Type | Size (bytes) | Filesystem modification time |
|---|---|---:|---|
| `151526_3T_rfMRI_REST1_unproc.zip` | ZIP | 2801617853 | `2026-06-18 15:25:02 -0700` |
| `151526_3T_rfMRI_REST1_unproc.zip.md5` | MD5 sidecar | 67 | `2026-06-18 15:25:02 -0700` |
| `151526_3T_rfMRI_REST2_unproc.zip` | ZIP | 2807237286 | `2026-06-18 15:25:27 -0700` |
| `151526_3T_rfMRI_REST2_unproc.zip.md5` | MD5 sidecar | 67 | `2026-06-18 15:25:27 -0700` |
| `151526_Rest3TRecommended.zip` | ZIP | 11642192029 | `2026-06-18 15:27:09 -0700` |
| `151526_Rest3TRecommended.zip.md5` | MD5 sidecar | 63 | `2026-06-18 15:27:09 -0700` |
| `151526_StructuralExtended.zip` | ZIP | 2070526754 | `2026-06-18 15:27:27 -0700` |
| `151526_StructuralExtended.zip.md5` | MD5 sidecar | 64 | `2026-06-18 15:27:27 -0700` |
| `792564_3T_rfMRI_REST1_unproc.zip` | ZIP | 2188806851 | `2026-06-18 15:27:47 -0700` |
| `792564_3T_rfMRI_REST1_unproc.zip.md5` | MD5 sidecar | 67 | `2026-06-18 15:27:47 -0700` |
| `792564_3T_rfMRI_REST2_unproc.zip` | ZIP | 2194546532 | `2026-06-18 15:28:06 -0700` |
| `792564_3T_rfMRI_REST2_unproc.zip.md5` | MD5 sidecar | 67 | `2026-06-18 15:28:06 -0700` |
| `792564_Rest3TRecommended.zip` | ZIP | 11687573700 | `2026-06-18 15:29:50 -0700` |
| `792564_Rest3TRecommended.zip.md5` | MD5 sidecar | 63 | `2026-06-18 15:29:50 -0700` |
| `792564_StructuralExtended.zip` | ZIP | 1770967433 | `2026-06-18 15:30:06 -0700` |
| `792564_StructuralExtended.zip.md5` | MD5 sidecar | 64 | `2026-06-18 15:30:06 -0700` |

## BALSA MD5 validation

The sidecars use the standard 32-hex-digest plus filename format with Unix
line endings. Each expected digest was compared with a digest computed from
the matching ZIP without extraction.

| Subject | Archive | Package role | Size (bytes) | Expected MD5 | Computed MD5 | Status |
|---|---|---|---:|---|---|---|
| `151526` | `151526_3T_rfMRI_REST1_unproc.zip` | `UnprocRfmri` | 2801617853 | `16ed7a2b296c7aedfd85ba4259479bce` | `16ed7a2b296c7aedfd85ba4259479bce` | PASS |
| `151526` | `151526_3T_rfMRI_REST2_unproc.zip` | `UnprocRfmri` | 2807237286 | `deb54afdb158eacce390fa2b9d286588` | `deb54afdb158eacce390fa2b9d286588` | PASS |
| `151526` | `151526_Rest3TRecommended.zip` | `RestFmriRecommended` | 11642192029 | `dff97475b34e5ff0542ab01b8f50ade8` | `dff97475b34e5ff0542ab01b8f50ade8` | PASS |
| `151526` | `151526_StructuralExtended.zip` | `StructuralExtended` | 2070526754 | `6309473f9dd7906ed06ddb0ce9296c29` | `6309473f9dd7906ed06ddb0ce9296c29` | PASS |
| `792564` | `792564_3T_rfMRI_REST1_unproc.zip` | `UnprocRfmri` | 2188806851 | `1204f50206836c7588fc0df1ff843615` | `1204f50206836c7588fc0df1ff843615` | PASS |
| `792564` | `792564_3T_rfMRI_REST2_unproc.zip` | `UnprocRfmri` | 2194546532 | `ae3470a421f5b66146c2fedfad371c72` | `ae3470a421f5b66146c2fedfad371c72` | PASS |
| `792564` | `792564_Rest3TRecommended.zip` | `RestFmriRecommended` | 11687573700 | `de73412339eb2584dd6059800dccafda` | `de73412339eb2584dd6059800dccafda` | PASS |
| `792564` | `792564_StructuralExtended.zip` | `StructuralExtended` | 1770967433 | `d95588a24c4d4248bb6056cf289d2700` | `d95588a24c4d4248bb6056cf289d2700` | PASS |

Result: **8 PASS, 0 FAIL**.

Package-level results:

- `UnprocRfmri`: COMPLETE at archive level; 4/4 ZIPs pass MD5.
- `StructuralExtended`: COMPLETE at archive level; 2/2 ZIPs pass MD5.
- `RestFmriRecommended`: COMPLETE at archive level; 2/2 ZIPs pass MD5.

## Frozen SHA-256 inventory

The deterministic eight-ZIP inventory is:

`/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives.sha256`

All eight entries were rechecked successfully with `sha256sum -c`.

## Manifest updates

`/scratch/earasteh/Datasets/HCP_YA_2025/manifests/subject_manifest.tsv`
now records:

- the two selected subject IDs;
- all four resting-state runs;
- high and mid motion groups and explicit roles;
- frozen mean relative RMS values;
- S1200 motion-selection provenance;
- HCP-Young Adult 2025 imaging provenance;
- package names and archive-integrity status.

## Documentation and checklist updates

Current status was propagated to:

- `REQUIREMENTS_CHECKLIST.md`
- `HCP_DATA_DOWNLOAD_INSTRUCTIONS.md`
- `Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md` (authoritative
  consolidation created 2026-06-19)
- `HCP_validation/audit/data_inventory.tsv`
- `HCP_validation/audit/download_manifest.tsv`
- `HCP_validation/audit/missing_requirements.md`
- `HCP_validation/audit/server_audit.md`
- the dataset `README_PHASE2_RESOURCES.md`

## Code and validation audit

The original `validate_hcp_data.py` validated extracted subject directories
only, knew only the first smoke-test run, did not check the eight BALSA ZIPs or
their MD5 sidecars, and told the user to download archives even when they were
already present.

A separate `--stage archives` mode was added. It:

- knows the two frozen subject IDs;
- understands the REST1/REST2 `UnprocRfmri` split;
- checks the exact 8 ZIP + 8 sidecar inventory;
- rejects missing, zero-byte, malformed, renamed, or MD5-mismatched archives;
- emits explicit `archive_present`, `archive_checksum_valid`,
  `archive_extracted`, `subject_tree_valid`, and `production_ready` fields;
- writes `archive_validation.tsv`, `archive_validation.json`, and
  `reports/archive_validation.md`.

The extracted-tree mode remains scientifically distinct. It does not silently
accept ZIP archives as equivalent to extracted and validated HCP subject
trees.

## Safe checks performed

| Command/check | Exit status | Outcome |
|---|---:|---|
| `validate_hcp_data.py --stage archives` | 0 | 8 PASS, 0 FAIL; acquisition and archive integrity complete |
| `validate_hcp_data.py --stage subjects --allow-empty` | 0 | 0 extracted subjects; extraction/ingestion explicitly pending |
| `pytest -q` | 0 | 9 tests passed |
| `python -m compileall -q src HCP_validation/workflow HCP_validation/tests` | 0 | Python compilation passed |
| `bash -n` on `environment.sh` and `lock_raw_data.sh` | 0 | Shell syntax passed |
| archive SHA-256 inventory verification | 0 | 8/8 entries OK |
| motion-summary SHA-256 verification | 0 | OK |
| sourced environment + `verify_environment.py` | 0 | listed commands/modules available; audit environment verified |

The environment check still confirms that production requirements are not
fully resolved: FSL is 6.0.7.20 rather than the roadmap's 6.0.7.15 pin,
`FREESURFER_HOME` is unset, and no QuNex production image is staged.

## Readiness assessment

- Archive acquisition readiness: **COMPLETE**
- Archive integrity readiness: **COMPLETE**
- Extraction/ingestion readiness: **PENDING / NOT STARTED**
- Extracted subject-tree readiness: **PENDING**
- Pipeline runtime readiness: **BLOCKED**
- Production processing readiness: **BLOCKED / NOT STARTED**

The archives were not extracted. No HCP preprocessing, FreeSurfer, FSL
production workflow, FIX, ICA, MCICA, or production Slurm job was started.

## Remaining blockers

1. Proprietary Siemens `coeff_SC72C_Skyra.grad`.
2. Final production runtime decision: QuNex 1.0.x, or local FreeSurfer 6.0
   plus the intended FSL pin.
3. Resolution of FSL 6.0.7.15 versus the available 6.0.7.20 module.
4. Reviewed archive extraction/merge and subject-ingestion procedure.
5. Post-extraction HCP subject-tree validation.
6. HCP/FSL matrix adapter.
7. Frozen HCP initializer.
8. Final validated production configuration.

## What must be added now

### Already added

- Two unrelated subject IDs.
- High-motion subject archives.
- Mid-motion subject archives.
- REST1 and REST2 unprocessed archives.
- `StructuralExtended` archives.
- `RestFmriRecommended` archives.
- BALSA MD5 files.
- Frozen motion summary and checksum.
- Frozen SHA-256 archive inventory.

### Must be added or resolved next

1. Proprietary Siemens `coeff_SC72C_Skyra.grad`.
2. Final production runtime decision.
3. QuNex 1.0.x container if QuNex is selected, or FreeSurfer 6.0 if the local
   stack is selected.
4. Exact validated FSL version/pin.
5. Archive extraction and ingestion procedure.
6. Post-extraction HCP subject-tree validation.
7. HCP/FSL matrix adapter, frozen initializer, and final production
   configuration.

### Not required now

- `UnprocStruc`, unless `StructuralExtended` proves incomplete.
- MSM for initial volumetric metrics.
- Additional HCP subjects before the two-subject smoke test.
- New Smith templates.
- New FIX models.
- A new Python environment.

## Exact next recommended action

Review and approve a non-destructive extraction/merge and ingestion procedure
for the four verified archives per subject. In the subsequent authorized task,
extract into a staging location, merge into
`/scratch/earasteh/Datasets/HCP_YA_2025/subjects/<SubjectID>/`, and run the
subject-tree validator before making the trees read-only or starting any
processing.
