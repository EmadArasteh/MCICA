# Phase 2 MCICA for HCP — Authoritative Operational Requirements Checklist

Updated and consolidated: `2026-06-20T00:26:03-07:00`

Project:

```text
/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
```

Data:

```text
/scratch/earasteh/Datasets/HCP_YA_2025
```

Scientific roadmap:
[`Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md`](Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md)

This checklist is the current operational readiness authority. It distinguishes
verified data/runtime readiness from scientific-comparison readiness.
It incorporates the useful provenance and resource information from the
pre-audit checklist; that superseded backup was removed after consolidation.

## Current decision

The authorized development mode is:

> **NO-GDC SENSITIVITY / NON-PARITY**

The intended comparison is:

```text
HCP-style six-degree-of-freedom SBRef-referenced rigid motion correction
versus
Dynamic Adaptive MCICA
```

Both branches must use the same explicit no-GDC state and must be labelled
non-parity.

The future primary mode remains:

> **HCP-PARITY / GDC-ENABLED**

It is blocked until the authorized proprietary Siemens file is received:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/gradient_coefficients/coeff_SC72C_Skyra.grad
```

The file is absent as of this audit. Its absence does not block data audit,
baseline-wrapper development, transform testing, initializer development,
metric implementation, or a future explicitly approved no-GDC smoke test. It
does block any claim of full HCP methodological parity.

## Overall readiness

> **CODE-READY FOR AN EXPLICITLY AUTHORIZED NO-GDC REAL-DATA SMOKE**

Data acquisition, integrity verification, extraction, StructuralRecommended
merge, subject ingestion, strict core subject validation, and selected runtime
setup are complete. Gates E, G, H, I, and J now have executable
implementations, fail-closed validation, tests, and a dependency-ordered Slurm
launcher.

The next incomplete ordered gate is execution, not missing code:

> **Stage 1 — one bounded real HCP run, QC review, then the eight-run no-GDC comparison**

No full HCP preprocessing, ICA/FIX production processing, MCICA production
processing, real-data H0/D0 comparison, or production Slurm job was started by
this code-completion pass. Passing code/tests does not imply scientific
superiority or HCP parity.

## Selected subjects and run design

| Subject | Motion group | Role | Mean relative RMS |
|---|---|---|---:|
| `151526` | high | highest-motion candidate among the BALSA predefined 100 Unrelated Subjects | `0.25085350` |
| `792564` | mid | near-median reference | `0.07995540` |

Cohort median: `0.07971329`.

Subject `792564` is a **mid-motion near-median reference**, not a low-motion
subject.

Motion selection used the four official HCP S1200
`Movement_RelativeRMS_mean.txt` files for REST1_LR, REST1_RL, REST2_LR, and
REST2_RL. S1200 was used only for subject selection. Phase 2 imaging comes
from the HCP-Young Adult 2025 BALSA release.

Expected runs for each subject:

```text
rfMRI_REST1_LR
rfMRI_REST1_RL
rfMRI_REST2_LR
rfMRI_REST2_RL
```

Total intended comparison units:

```text
2 subjects × 4 runs = 8 run-level units
```

## Ordered readiness gates

| Gate | Requirement | Status | Verified evidence / remaining work |
|---|---|---|---|
| A | Archive acquisition and integrity | **PASS** | 10 ZIPs + 10 MD5 sidecars; 20/20 files; 10 MD5 PASS, 0 FAIL; complete SHA-256 inventory verifies |
| B | Extraction, ingestion, and subject validation | **PASS** | two subject trees; collision-safe original extraction; StructuralRecommended merge; strict validator 42 PASS, 0 MISSING, 0 FAIL; supplemental all-run audit 8/8 PASS |
| C | Selected QuNex runtime and license | **PASS** | QuNex 1.4.3 image/wrapper hashes, embedded tools, FIX/PyFIX, and read-only FreeSurfer license bind revalidated |
| D | Explicit GDC policy | **PASS** | no-GDC resolves explicitly; parity fails closed while coefficient is absent; no implicit fallback |
| E | Frozen HCP-style baseline wrapper/configuration | **PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION** | historical 3T HCP-YA FLIRT-to-SBRef method, installed Post-v5.0.0 scripts, no-GDC configuration, exact eight-run discovery, provenance/output schemas, dry-runs, tests, and five-frame container smoke pass; real-data smoke not authorized |
| F | Dynamic Adaptive MCICA Method B | **PASS — SYNTHETIC/METHOD LEVEL ONLY** | selected method is importable, transform-only, finite, deterministic with fixed inputs/seed, and returns `[T,6]`; no real-data integration claim |
| G | Dynamic-to-HCP/FSL matrix adapter | **PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION** | active source-to-SBRef NIfTI/world convention, Dynamic and FLIRT conversion, strict geometry/rigidity checks, 8/8 HCP header audit, 22 adapter tests, provenance/output validation, and frozen-container Workbench cross-check pass |
| H | Frozen per-volume initializer | **PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION** | physical Phase 1 principal-axes frame-to-run-specific-SBRef initializer, persistent parameters/matrices, diagnostics/provenance, 8/8 dry-runs, 14 tests, and five-frame smoke pass; real-data execution not authorized |
| I | Common eight-run comparison harness and one-resampling policy | **PASS — EXECUTABLE IMPLEMENTATION; REAL DATA NOT RUN** | isolated H0/D0 invariants; shared no-GDC TOPUP/EPI-to-T1w BBR resource stage; official HCP-YA echo spacing/polarity; exact eight-run dry-run; installed OneStepResampling checksum; zero no-GDC warp; one FSL spline resampling; shared coverage-mask policy; safe resume; synthetic container equality smoke; dependency-ordered Slurm stages |
| J | Executable metrics and acceptance tests | **PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION** | fixed-template volumetric dual regression; frozen external HCP movement trace; GM/WM/CSF/edge metrics; motion diagnostics; registration, sharpness, temporal-preservation and false-win guardrails; branch-identical Smith template and tissue-resource builder; output schemas, missing-value rules, reproducibility, QC, tests, and synthetic smoke |

## Archive inventory and integrity

Current verified totals:

| Item | Result |
|---|---|
| ZIP archives | **10 / 10 present** |
| BALSA `.zip.md5` sidecars | **10 / 10 present** |
| Selected-subject files | **20 / 20 present** |
| Zero-byte ZIPs | **0** |
| Unexpected selected-subject entries | **0** |
| BALSA MD5 validation | **10 PASS, 0 FAIL** |

Package mapping:

```text
UnprocRfmri
    -> *_3T_rfMRI_REST1_unproc.zip
    -> *_3T_rfMRI_REST2_unproc.zip

RestFmriRecommended
    -> *_Rest3TRecommended.zip

StructuralExtended
    -> *_StructuralExtended.zip

StructuralRecommended
    -> *_StructuralRecommended.zip
```

`StructuralExtended` and `StructuralRecommended` are complementary. The
initial four-package-per-subject extraction showed that StructuralExtended
did not contain seven required core structural files per subject. The two
StructuralRecommended archives supplied those 14 files and additional
recommended structural products.

Package status:

| Package | Files | Status |
|---|---:|---|
| `UnprocRfmri` | 4 ZIPs + 4 sidecars | **COMPLETE — 4/4 MD5 PASS** |
| `RestFmriRecommended` | 2 ZIPs + 2 sidecars | **COMPLETE — 2/2 MD5 PASS** |
| `StructuralExtended` | 2 ZIPs + 2 sidecars | **COMPLETE — 2/2 MD5 PASS** |
| `StructuralRecommended` | 2 ZIPs + 2 sidecars | **COMPLETE — 2/2 MD5 PASS** |

Detailed MD5 table:

```text
HCP_validation/reports/archive_validation.md
```

## Frozen SHA-256 inventories

Historical eight-archive inventory, preserved unchanged:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives.sha256
```

Current complete ten-archive inventory:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives_complete.sha256
```

Both inventories validate successfully with `sha256sum -c`. The complete file
contains all ten ZIP archives in deterministic filename order.

## Extraction and StructuralRecommended merge

Current state:

| Item | Status |
|---|---|
| Original eight-archive extraction | **COMPLETE** |
| Collision audit | **PASS — zero conflicting duplicate paths** |
| Subject `151526` tree | **PRESENT — approximately 21 GB** |
| Subject `792564` tree | **PRESENT — approximately 20 GB** |
| Active partial/extracting directories | **NONE** |
| StructuralRecommended pre-merge audit | **PASS** |
| `151526` StructuralRecommended merge | **COMPLETE — 189 new, 0 conflicts** |
| `792564` StructuralRecommended merge | **COMPLETE — 189 new, 0 conflicts** |
| Subject ingestion | **COMPLETE** |

Provenance:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/archive_layout_audit.txt
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/151526_extraction_manifest_20260619_034508.tsv
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/792564_extraction_manifest_20260619_034508.tsv
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/StructuralRecommended_merge_audit.txt
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/151526_StructuralRecommended_merge_20260619_053749.tsv
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/extraction/792564_StructuralRecommended_merge_20260619_053749.tsv
```

Job interpretation:

- `45051859`: extraction itself passed; its later validation stage exposed
  missing StructuralRecommended content.
- `45054557`: strict validation returned nonzero because 14 structural checks
  were missing; this was a data-completeness finding, not archive corruption.
- `45056728`: StructuralRecommended merge and final validation passed.

Logs:

```text
HCP_validation/logs/hcp_extract_45051859.{out,err}
HCP_validation/logs/hcp_validate_45054557.{out,err}
HCP_validation/logs/hcp_struct_merge_45056728.{out,err}
```

## Subject-tree validation

Strict Phase 2 core validator:

```text
subjects discovered: 2
PASS: 42
WARN: 0
MISSING: 0
FAIL: 0
exit code: 0
```

Outputs:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/data_validation.tsv
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/data_validation.json
HCP_validation/reports/data_validation.md
```

The 42-check validator currently uses `rfMRI_REST1_LR` as its detailed core
NIfTI/movement validation run. A separate read-only audit verified all eight
subject/run units:

- all eight raw 4D NIfTI files exist and are non-zero;
- each raw run is readable, has 1200 frames, TR 0.72 seconds, and a finite
  affine;
- all eight SBRefs are readable and non-zero;
- both LR/RL spin-echo field maps are readable for every run;
- all eight recommended-output run directories exist;
- `Movement_RelativeRMS.txt` has 1200 rows for every run;
- `Movement_RelativeRMS_mean.txt` exists with one value for every run.

Supplemental all-run result:

```text
8 PASS
0 FAIL
```

Core structural files now present for both subjects:

```text
T1w/T1w_acpc_dc_restore.nii.gz
T1w/T1w_acpc_dc_restore_brain.nii.gz
MNINonLinear/xfms/acpc_dc2standard.nii.gz
MNINonLinear/xfms/standard2acpc_dc.nii.gz
MNINonLinear/brainmask_fs.nii.gz
T1w/BiasField_acpc_dc.nii.gz
T1w/wmparc.nii.gz
```

Each path is recorded as `NEW` in its subject-specific
StructuralRecommended merge manifest. Similarly named `.2` files were not
used as substitutes.

## Selected QuNex runtime

Container:

```text
HCP_validation/containers/qunex_suite-1.4.3.sif
```

Size and SHA-256:

```text
19527876608 bytes
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34
```

Verified runtime:

| Component | Result |
|---|---|
| QuNex | `1.4.3` |
| HCP Pipelines | `Post-v5.0.0-2463d59` |
| FSL | `6.0.7.19` |
| FreeSurfer | `6.0.0` |
| Workbench | `2.1.0` |
| Python | `3.12.11` |
| FIX | **PASS** |
| `convert_fix_model` | **PASS** |
| HCP25 PyFIX model | **PASS** |
| HCP multi-run PyFIX model | **PASS** |
| FreeSurfer license read-only bind | **PASS** |

Mandatory override:

```bash
export FSL_FIXDIR=/opt/fsl/fsl/bin
```

Mandatory license mapping:

```text
host:
/scratch/earasteh/Datasets/HCP_YA_2025/resources/licenses/freesurfer/license.txt

container:
/opt/freesurfer/freesurfer/license.txt:ro
```

The image and wrapper SHA-256 files revalidate. The functional runtime check
was rerun successfully during this audit without exposing license contents.

The older proposed QuNex 1.0.x, FSL 6.0.7.15, and Workbench 2.0.1 pins are
not current requirements. Do not mix host FSL/FreeSurfer modules into the
selected container.

Runtime support paths retained from the pre-audit checklist:

```text
wrapper:
HCP_validation/bin/qunex_container

runtime override:
HCP_validation/config/qunex_runtime_env.sh

runtime record:
HCP_validation/containers/container_image.txt

functional validation:
HCP_validation/containers/qunex_suite-1.4.3.functional_validation.txt

license-bind validation:
HCP_validation/containers/qunex_suite-1.4.3.license_bind_validation.txt
```

## GDC policy

| Mode | Status | Verified behavior |
|---|---|---|
| **NO-GDC SENSITIVITY / NON-PARITY** | **AUTHORIZED DEVELOPMENT MODE** | explicit mode resolves with `GradientDistortionCoeffs=NONE`, `gdc_enabled=false`, `hcp_parity=false`, and non-parity output labels |
| **HCP-PARITY / GDC-ENABLED** | **BLOCKED — WAITING FOR AUTHORIZED SIEMENS FILE** | parity command exits nonzero and does not fall back to no-GDC |

Implemented policy:

```text
HCP_validation/config/gdc/hcp_fmrivolume_gdc_parity.yaml
HCP_validation/config/gdc/hcp_fmrivolume_no_gdc_sensitivity.yaml
HCP_validation/workflow/gdc_policy.py
HCP_validation/workflow/prepare_hcp_run.py
HCP_validation/audit/gradient_distortion_status.yaml
```

## Gate E — HCP-style baseline wrapper

Gate E is frozen as:

```text
historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity
```

Description:

```text
Historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline,
reproduced using the installed official HCP/FSL implementation under
an explicit no-GDC, non-parity configuration.
```

The selected installed chain is:

```text
$HCPPIPEDIR/fMRIVolume/scripts/MotionCorrection.sh
  -> FLIRT branch
$HCPPIPEDIR/global/scripts/mcflirt_acc.sh
  -> FSL flirt
```

FLIRT is the sole primary Gate E comparator. MCFLIRT remains an unselected
future sensitivity option.

Each original frame is registered with six DOF to its own run-specific SBRef.
No `--fmriref` cross-run reference is used:

```text
cross_run_reference_used: false
fMRIReferenceReg_argument: linear
fMRIReferenceReg_effective_role: NOT_APPLICABLE
```

The matrix contract is strictly limited to FSL coordinates:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

`MAT_t` is a FLIRT matrix in FSL scaled-mm, fixed-handedness coordinates. Gate
G now converts it, using source and reference geometry, into an active
source-to-SBRef NIfTI RAS+ world matrix.

The historical command does not explicitly set cost or interpolation.
Frozen FSL 6.0.7.19 therefore supplies correlation-ratio registration cost
and trilinear interpolation for the temporary output. That output is
validated and deleted after complete motion/provenance validation; it is
never a scientific result. Gate I owns final matched one-resampling.

Verified Gate E evidence:

- exact 8/8 run discovery and input validation;
- explicit `GradientDistortionCoeffs=NONE` and non-parity namespace;
- parity fail-closed while the Siemens coefficient is absent;
- installed-script and SIF SHA-256 verification;
- full motion parameters, regressors, matrices, `ecclog`, transformed-FOV
  coverage diagnostics, commands, runtime versions, logs, provenance, and
  output validation;
- collision refusal and identity-bound safe resume;
- eight no-GDC dry-runs;
- five-frame synthetic QuNex/HCP/FSL container smoke;
- temporary resampled series validated then deleted;
- no full HCP run and no Slurm submission.

```text
Real-data smoke: NOT YET AUTHORIZED
```

## Gate F — Dynamic Adaptive MCICA

Selected method:

```text
adaptive_dynamic_mcica_B_confidence_adaptive
```

Interface:

```text
run_dynamic_adaptive_mcica_b()
```

Verified method-level behavior:

- accepts time-first `[T,X,Y,Z]` data;
- returns finite rigid parameters with shape `[T,6]`;
- is transform-only and does not resample images;
- translations are in voxels;
- rotations are in degrees;
- Euler order is `Rz @ Ry @ Rx`;
- rotation center is the array center;
- fixed random seed behavior is reproducible;
- invalid array shapes raise visible errors.

Gate F is not upgraded to real-data comparison readiness.

## Gates G–J

### Gate G — matrix adapter: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION

Gate G implements the common active source-frame to run-specific-SBRef
convention:

```text
x_reference_world = W_t × x_source_world
```

The project-owned adapter converts both the frozen Dynamic Method B
voxel/degrees trajectory and Gate E FSL scaled-mm matrices without modifying
either estimator. It enforces a strict qform/sform policy, source/reference
direction, FSL determinant-dependent X reflection, proper-rigid matrices, and
matching isotropic orthogonal Dynamic grids. It preserves original Dynamic
parameters beside converted matrices and performs no resampling.

Validation passes identity, signed translations, axis rotations, inverse and
round-trip tests, LR/determinant cases, failure modes, output checksums,
collision refusal, all eight selected HCP raw/SBRef header pairs, and an
independent Workbench 2.1.0 cross-check inside the frozen QuNex SIF.

### Gate H — initializer: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION

Gate H freezes:

```text
phase1_principal_axes_to_run_specific_sbref_physical_initializer
```

It is the physical gross-alignment stage inherited from the Phase 1 Liao
basis construction. It estimates one active voxel-coordinate frame-to-SBRef
rigid transform per time point. PCA/eigenimage weights and corrected-image
reconstructions are explicitly excluded from the motion contract.

The implementation preserves persistent `[T,6]` parameters, Gate G matrix
exports, per-frame diagnostics, runtime, full checksums, and failure details.
It has no identity fallback or silent clipping. Eight input/dry runs and a
five-frame synthetic persistence smoke pass. Real-data initializer execution
remains not authorized.

### Gate I — comparison harness/resampling: PASS — IMPLEMENTATION AND SYNTHETIC CONTAINER VALIDATION

The executable harness discovers all eight run units and freezes isolated:

```text
hcp_style_no_gdc_nonparity
dynamic_adaptive_mcica_no_gdc_nonparity
```

All non-motion inputs and settings are required to match. The harness uses the
checksum-verified installed `OneStepResampling.sh` with a zero no-GDC relative
warp, `wb-resample=FALSE`, and one FSL spline `applywarp` operation from each
original raw frame. The Gate E temporary series is forbidden.

The five-frame frozen-container smoke produces bit-identical H0/D0 outputs
when supplied identical motion matrices, retains TR and dimensions, creates
the common transformed-field-of-view coverage mask, and passes hash-matched
safe resume.

The downloaded recommended outputs do not contain the native EPI-to-T1w warp
required by `OneStepResampling.sh`. That integration gap is now handled by a
separate shared resource stage:

```text
HCP_validation/workflow/gate_i_common_resources.py
HCP_validation/bin/run_gate_i_common_resources_container.sh
HCP_validation/config/comparison/gate_i_common_no_gdc_resources.yaml
```

It freezes TOPUP, effective echo spacing `0.00058 s`, LR=`x-`, RL=`x`,
six-DOF EPI registration plus FreeSurfer BBR, `LEGACY` HCP-YA structural bias
handling, and `GradientDistortionCoeffs=NONE`. It estimates no motion and
resamples no scientific time series. The resulting non-motion resources are
used unchanged by H0 and D0.

### Gate J — metrics: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION

Gate J now provides:

- deterministic fixed-template volumetric dual regression using the frozen
  ten-component Smith 2009 template;
- absolute zero-lag and ±1-lag component association with the official HCP
  `Movement_RelativeRMS.txt` trace;
- GM, WM, CSF, and brain-edge concentration;
- diagnostic Power and Jenkinson FD from each branch trajectory;
- spatial FWHM, edge sharpness, temporal SD, tSNR, lag-1 autocorrelation,
  effective temporal degrees of freedom, GM BOLD variance, registration NCC
  and NMI, failed/censored-frame accounting, runtime, and explicit unavailable
  resource values;
- false-win guardrails for smoothing or signal loss;
- REST1-versus-REST2 spatial, Dice, and connectivity reproducibility;
- branch-identical resource preparation from the Smith template, subject
  `Atlas_wmparc.2`, subject brain mask, and the intersection of H0/D0
  all-frame coverage;
- machine-readable TSV/JSON/YAML outputs, no primary-value imputation, QC
  report, output validation, authorization guard, and synthetic tests.

The tissue weights are explicitly frozen binary hard masks serialized as
`float32` 0/1; they are not described as probabilistic segmentations.

Real-data Gate I/J execution has not yet occurred.

## Stepwise execution launcher

The supported launcher is:

```text
HCP_validation/bin/submit_phase2_no_gdc.sh
```

It submits dependency-ordered Slurm stages:

```text
preflight
  -> shared TOPUP/EPI-to-T1w resources
  -> Gate E historical FLIRT baseline
  -> Gate H frozen initializer
  -> Dynamic Method B plus Gate G matrices
  -> Gate G conversion of Gate E matrices
  -> Gate I matched one-step H0/D0 resampling
  -> Gate J resources and paired metrics
  -> REST1-versus-REST2 reproducibility (eight-run scope)
  -> final validation report
```

The default invocation is non-mutating and only prints the plan:

```bash
bash HCP_validation/bin/submit_phase2_no_gdc.sh --scope smoke
```

The first recommended real-data action is the bounded high-motion
`151526/rfMRI_REST1_LR` smoke:

```bash
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope smoke \
  --submit \
  --confirm-no-gdc-nonparity YES
```

Only after that output and QC are reviewed should all eight run units be
submitted:

```bash
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope all \
  --array-limit 2 \
  --submit \
  --confirm-no-gdc-nonparity YES
```

Both commands are explicitly no-GDC/non-parity. They do not run FIX. The
launcher refuses submission without the exact confirmation flag and never
falls back from parity to no-GDC.

## Supporting resources retained from the pre-audit checklist

### Frozen motion-selection evidence

```text
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/motion_summary_s1200.csv
/scratch/earasteh/Datasets/HCP_YA_2025/manifests/motion_summary_s1200.csv.sha256
```

The motion-summary checksum revalidates. This evidence is for subject
selection only and does not change the HCP-YA 2025 imaging provenance.

### Phase 2 Python environment

```text
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/phase2_env
```

The environment contains the validated audit/development dependencies,
including NumPy, SciPy, pandas, nibabel, nilearn, scikit-learn, statsmodels,
matplotlib, psutil, pydantic, pytest, PyYAML, PyTorch, and gradunwarp.
The host environment verifier passes. The login node is not expected to expose
a GPU; previous bounded GPU verification succeeded on an H100 MIG allocation.

### Frozen templates and FIX models

```text
/scratch/earasteh/Datasets/HCP_YA_2025/resources/templates/Smith2009_PNAS_rsn10.nii.gz
/scratch/earasteh/Datasets/HCP_YA_2025/resources/templates/Smith2009_rsn20.nii.gz
/scratch/earasteh/Datasets/HCP_YA_2025/resources/templates/Smith2009_rsn70.nii.gz
/scratch/earasteh/Datasets/HCP_YA_2025/resources/templates/fix_models/HCP25_hp2000.pyfix_model
/scratch/earasteh/Datasets/HCP_YA_2025/resources/templates/fix_models/HCP_Style_Single_Multirun_Dedrift.pyfix_model
```

These resources are present. The two PyFIX models also pass inside the
selected QuNex runtime. No replacement templates, models, or Python
environment are required for the current stage.

## Consolidated historical transition

The superseded pre-audit checklist accurately represented an earlier server
state in which:

- only the original eight archives and eight sidecars had been registered;
- archive integrity was 8/8 PASS;
- extraction and subject-tree validation had not yet completed;
- Gate B was therefore the first failed gate;
- the QuNex 1.4.3 runtime, GDC policy, and Dynamic Method B synthetic
  implementation were already validated.

Subsequent verified work added the two StructuralRecommended archives,
produced the complete ten-archive inventory, extracted and merged both subject
trees, and achieved 42/42 strict core validation plus 8/8 supplemental
all-run validation. Therefore those older Gate B and extraction-pending
statements are retained here only as provenance and are not current
requirements.

## Safe validation results

| Check | Result |
|---|---|
| Archive validator | **PASS — 10 PASS, 0 FAIL** |
| Strict core subject validator | **PASS — 42 PASS, 0 MISSING, 0 FAIL** |
| Supplemental all-run data audit | **PASS — 8/8 run units** |
| Historical eight-archive SHA-256 | **PASS — 8/8** |
| Complete ten-archive SHA-256 | **PASS — 10/10** |
| QuNex image and wrapper SHA-256 | **PASS** |
| QuNex functional/runtime/license check | **PASS** |
| GDC no-GDC render | **PASS** |
| GDC parity fail-closed check | **PASS — expected nonzero exit because file is absent** |
| Python tests | **PASS — 125 passed** |
| Python compilation | **PASS** |
| Shell/Slurm script syntax | **PASS** |
| Host audit environment verifier | **PASS** |
| Full preprocessing/comparison | **NOT RUN** |

## What is already complete

- Two selected subjects and frozen motion stratification.
- Ten BALSA ZIP archives and ten BALSA MD5 sidecars.
- Ten of ten BALSA MD5 checks.
- Historical and complete SHA-256 archive inventories.
- Collision-safe original extraction.
- StructuralRecommended collision audit and merge.
- Two complete subject trees.
- Four raw REST runs and four SBRefs per subject.
- LR/RL spin-echo field maps for every run.
- Four official recommended-output run directories per subject.
- Official movement files for all eight runs.
- Core structural references, transforms, brain masks, BiasField, and wmparc.
- Strict core validation: 42/42 PASS.
- Supplemental all-run validation: 8/8 PASS.
- QuNex runtime, image hash, embedded versions, FIX/PyFIX, and license bind.
- Explicit parity versus no-GDC fail-closed policy.
- Dynamic Method B transform-only synthetic/method implementation.
- Frozen historical HCP-YA FLIRT-to-SBRef Gate E implementation.
- Exact eight-run Gate E discovery and eight no-GDC dry-runs.
- Gate E synthetic container smoke and temporary-output cleanup validation.
- Gate G affine-aware Dynamic/FLIRT-to-NIfTI-world adapter.
- Gate G 8/8 HCP geometry audit and frozen-container Workbench cross-check.
- Gate H frozen physical frame-to-SBRef initializer.
- Gate H 8/8 dry-runs and five-frame synthetic persistence smoke.
- Gate I isolated H0/D0 comparison harness and installed-script one-resampling path.
- Gate I 8/8 dry-runs and five-frame frozen-container equality/resume smoke.
- Shared no-GDC TOPUP/EPI-to-T1w BBR resource wrapper and validation.
- Gate J fixed-template dual regression and executable paired metric suite.
- Gate J branch-identical template/tissue/shared-coverage resource builder.
- Gate J synthetic smoke, output validation, QC, and reproducibility code.
- Dependency-ordered, resume-aware Slurm stage worker and guarded submit script.

## Remaining requirements before scientific interpretation

1. Submit and complete the bounded `151526/rfMRI_REST1_LR` no-GDC smoke.
2. Review TOPUP/BBR registration, LR orientation, transformed coverage,
   trajectories, Gate J technical QC, and Slurm resource usage.
3. If the bounded smoke passes review, submit the eight-run two-subject chain.
4. Review all eight outputs before interpreting paired metrics.

## Additional requirement for future HCP parity

- Authorized `coeff_SC72C_Skyra.grad`.
- Basic validation and frozen SHA-256 provenance.
- Frozen matched GDC-enabled configuration for both methods.

## No longer required

- Download QuNex.
- Install a separate FreeSurfer 6 runtime.
- Install a separate FSL runtime.
- Download StructuralRecommended.
- Extract the selected archives.
- Merge StructuralRecommended.
- Run the current strict subject-tree validator.

## Not required now

- `UnprocStruc`, because current structural validation passes.
- MSM for the initial volumetric comparison.
- Additional HCP subjects before the two-subject design is validated.
- New Smith templates.
- New FIX models.
- A new Python environment.
- A separate local FSL/FreeSurfer stack while QuNex remains valid.

## Exact next recommended action

> **Run the bounded one-run no-GDC smoke, then inspect its registration,
> transform, coverage, and Gate J QC before submitting all eight runs.**

Command:

```bash
cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope smoke \
  --submit \
  --confirm-no-gdc-nonparity YES
```

No additional BALSA package, Smith template, FIX model, Python environment, or
local FSL/FreeSurfer installation must be manually downloaded for this
no-GDC Stage-1 smoke. The Siemens coefficient remains required only for future
GDC-enabled HCP parity.
