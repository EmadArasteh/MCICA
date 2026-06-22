# Phase 2 No-GDC Readiness Audit

> Historical pre-extraction/pre-implementation snapshot. Its blocked Gate
> E–J state is preserved for provenance and is not current. Current authority:
> `../../REQUIREMENTS_CHECKLIST.md` and
> `Phase2_Gates_E_to_J_Code_Readiness_20260620.md`.

Execution date: `2026-06-19`

Project:

```text
/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
```

HCP-YA 2025 data:

```text
/scratch/earasteh/Datasets/HCP_YA_2025
```

## Executive conclusion

The repository is **not ready for a scientific baseline-versus-Dynamic
comparison**.

The verified development mode is:

> **NO-GDC SENSITIVITY / NON-PARITY**

Archive acquisition, archive integrity, the selected QuNex runtime, and the
explicit GDC-mode policy are ready. The first failed ordered gate is archive
extraction/ingestion. The baseline wrapper, transform adapter, initializer,
comparison harness, and executable metrics are also incomplete.

Overall state:

> **BLOCKED BEFORE SCIENTIFIC COMPARISON**

HCP methodological parity is separately blocked by the absent proprietary
Siemens `coeff_SC72C_Skyra.grad`.

No ZIP archive was extracted and no production processing or Slurm job was
started during this audit.

## Subjects and design

| Subject | Motion assignment | Mean relative RMS |
|---|---|---:|
| `151526` | high; highest-motion candidate among the selected 100 unrelated subjects | `0.25085350` |
| `792564` | mid; nearest-to-median reference | `0.07995540` |

Cohort median: `0.07971329`.

Subject `792564` is a mid-motion/near-median reference and must not be
described as low motion.

The frozen selection source is the average of the four official HCP S1200
`Movement_RelativeRMS_mean.txt` values for REST1_LR, REST1_RL, REST2_LR, and
REST2_RL. S1200 was used only for subject selection. Imaging archives are from
the HCP-Young Adult 2025 BALSA release.

Planned comparison size: two subjects × four resting-state runs = eight
run-level comparison units.

## Archive and checksum state

- Eight expected ZIP archives are present.
- Eight matching BALSA MD5 sidecars are present.
- All archives are non-zero.
- Archive validator: 8 PASS, 0 FAIL.
- Frozen SHA-256 inventory: 8/8 OK.
- Motion-summary SHA-256: OK.
- `subjects/` is empty (4 KiB directory metadata only).

Archive-level status fields correctly distinguish:

```text
archive_present
archive_checksum_valid
archive_extracted
subject_tree_valid
production_ready
```

The archive validator does not claim that a verified ZIP is equivalent to an
extracted and validated HCP subject tree.

## Selected runtime

Container:

```text
HCP_validation/containers/qunex_suite-1.4.3.sif
```

Size:

```text
19527876608 bytes
```

SHA-256:

```text
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34
```

Verified embedded components:

| Component | Result |
|---|---|
| QuNex | 1.4.3 |
| HCP Pipelines | Post-v5.0.0-2463d59 |
| FSL | 6.0.7.19 |
| FreeSurfer | 6.0.0 |
| Workbench | 2.1.0 |
| Python | 3.12.11 |
| FIX | PASS |
| `convert_fix_model` | PASS |
| HCP25 PyFIX model | PASS |
| HCP multi-run PyFIX model | PASS |

Required runtime settings:

```text
FSL_FIXDIR=/opt/fsl/fsl/bin
FS_LICENSE=/opt/freesurfer/freesurfer/license.txt
```

The host FreeSurfer license was bound read-only and validated as existing,
non-empty, and readable in the container. Its contents were not printed.

The older instructions to register/download QuNex or separately install
FreeSurfer 6.0 and FSL 6.0.7.15 are obsolete. Host modules must not be mixed
into the selected container.

## Gate audit

| Gate | Status | Finding |
|---|---|---|
| A — archive acquisition/integrity | **PASS** | 16/16 selected-subject files; 8/8 MD5 and SHA-256 |
| B — extraction/subject trees | **FAIL** | intentionally not started; subject trees absent |
| C — runtime/license | **PASS** | selected image, hash, embedded tools, FIX/PyFIX, and license bind verified |
| D — GDC mode policy | **PASS** | explicit parity/no-GDC modes; fail closed; no implicit fallback |
| E — HCP-style baseline | **FAIL** | upstream scripts exist, but project wrapper/configuration is not frozen |
| F — Dynamic Method B | **PASS at method/synthetic level** | transform-only `[T,6]` implementation and deterministic seeded behavior |
| G — matrix adapter | **FAIL** | no validated NIfTI/HCP/FSL world-matrix conversion |
| H — initializer | **FAIL** | required `initial_params` source not frozen |
| I — comparison harness/resampling | **FAIL** | no eight-run isolated harness or executable one-resampling policy |
| J — metrics/acceptance tests | **FAIL** | required comparison metrics remain unimplemented |

## Baseline audit

The container contains these upstream candidates:

```text
fMRIVolume/GenericfMRIVolumeProcessingPipeline.sh
fMRIVolume/MotionCorrection.sh
global/scripts/mcflirt.sh
global/scripts/mcflirt_acc.sh
```

They support MCFLIRT/FLIRT paths, scout/SBRef reference inputs, motion
matrices/parameters, and later one-step resampling. Phase 2 still needs a
small auditable wrapper that freezes the selected path, exact reference,
arguments, outputs, transforms, interpolation, no-GDC label, and provenance.

The intended label is:

> **HCP-STYLE BASELINE / NO-GDC / NON-PARITY**

## Dynamic audit

Selected method:

```text
adaptive_dynamic_mcica_B_confidence_adaptive
```

Verified:

- transform-only return shape `[T,6]`;
- translations in voxels;
- rotations in degrees;
- rotation order `Rz @ Ry @ Rx`;
- rotation center at the array center;
- deterministic behavior with a fixed seed;
- no image resampling inside the method.

Missing:

- tested NIfTI/HCP/FSL matrix adapter;
- frozen per-volume initializer;
- integration with the common one-resampling harness.

## Validator change

The archive-only validator previously hard-coded a blocked runtime result.
That was outside its scope and became false after runtime validation. It now
reports:

```text
Pipeline runtime readiness: NOT EVALUATED BY THIS DATA VALIDATOR
```

The JSON uses:

```json
{
  "pipeline_runtime_evaluated": false,
  "pipeline_runtime_ready": null
}
```

A regression test was added. No extracted-data validation was weakened.

## Safe commands and outcomes

| Command/check | Exit/result |
|---|---|
| `pytest` with `PYTHONPATH=src` | `0`; 17 passed |
| Python `compileall` / `py_compile` | `0` |
| `bash -n` on actual shell scripts | `0` |
| archive-stage `validate_hcp_data.py` | `0`; 8 PASS, 0 FAIL |
| archive SHA-256 verification | `0`; 8/8 OK |
| motion-summary SHA-256 verification | `0`; OK |
| QuNex image and wrapper SHA-256 verification | `0`; OK |
| QuNex functional validation | PASS |
| FreeSurfer read-only license-bind validation | PASS |

An initial test invocation without `PYTHONPATH=src` failed import collection;
the correctly configured invocation passed. An initial `bash -n` invocation
included the Python `qunex_container` launcher; it was correctly checked with
`py_compile` instead. These were invocation corrections, not implementation
failures.

## Files synchronized

Current operational truth was synchronized in:

- `REQUIREMENTS_CHECKLIST.md`;
- `Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md`;
- QuNex container/runtime records;
- current missing-requirements, software-version, download, and server audit
  inventories;
- archive validator and tests.

Historical dated acquisition and GDC-policy reports were preserved.

## Already complete

- selected high-motion and mid-motion subject IDs;
- all eight BALSA ZIP archives and sidecars;
- REST1/REST2 unprocessed, StructuralExtended, and RestFmriRecommended
  packages;
- archive MD5 and SHA-256 integrity;
- motion summary;
- selected QuNex runtime and license bind;
- explicit no-GDC versus parity policy;
- Dynamic Method B transform-only implementation.

## Required before a no-GDC scientific comparison

1. Approve collision-safe archive extraction/merge.
2. Extract and validate both subject trees in a separate task.
3. Freeze the HCP-style SBRef baseline wrapper/configuration.
4. Implement and validate the Dynamic-to-HCP/FSL matrix adapter.
5. Freeze the Dynamic initializer.
6. Implement the isolated eight-run comparison harness.
7. Implement and verify the one-resampling policy.
8. Implement metrics and acceptance/failure tests.
9. Freeze a bounded no-GDC smoke configuration.
10. Explicitly authorize the first Slurm smoke job.

## Required later for HCP parity

- authorized `coeff_SC72C_Skyra.grad`;
- checksum and provenance validation;
- frozen GDC-enabled configuration;
- matched GDC-enabled baseline and Dynamic runs.

## Not required now

- `UnprocStruc`, unless extracted structural validation finds a real gap;
- MSM for initial volumetric metrics;
- additional HCP subjects;
- new Smith templates;
- new FIX models;
- new Python environment;
- separate local FSL/FreeSurfer software while QuNex remains valid.

## Exact next action

> Review and approve collision-safe extraction of the eight verified HCP
> archives into the two subject trees.

This audit did not authorize or perform that extraction.
