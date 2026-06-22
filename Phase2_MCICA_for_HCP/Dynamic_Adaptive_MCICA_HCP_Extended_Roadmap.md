# Authoritative Extended Roadmap: HCP Feasibility, Integrity, and Efficiency Validation of Dynamic Adaptive MCICA

**Status:** authoritative Phase 2 roadmap, consolidated and updated
2026-06-19. It supersedes the two prior roadmap drafts, which have been
deleted after their compatible detail and decision history were incorporated
here.

**Project root:** `/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP`

**Data root:** `/scratch/earasteh/Datasets/HCP_YA_2025`

**Project focus:** determine whether *Dynamic Adaptive MCICA*—the Phase 1 Step 7 method labelled **B adaptive weights** (`adaptive_dynamic_mcica_B_confidence_adaptive`)—can replace the standard HCP rigid-body motion-correction stage in a way that is **technically faithful, computationally characterized, and scientifically defensible**. Code reconciliation performed for Phase 2 shows that this method is a confidence-adaptive temporal refinement of six rigid parameters seeded by Adaptive Direct Refine; it does **not** jointly optimize an ICA unmixing matrix W and basis weights p. See `DYNAMIC_ADAPTIVE_MCICA_METHOD.md`.

**Primary comparison**

```
HCP standard motion correction   vs.   Dynamic Adaptive MCICA
```

with every later operation held byte-for-byte identical where possible.

---

## Executive decision record

The following decisions are frozen unless a new, dated amendment is added to
this roadmap before scientific results are inspected:

| Decision | Selected path | Reason |
|---|---|---|
| Imaging release | HCP-Young Adult 2025 only | Current BALSA release and matching package structure |
| Motion-selection source | Official HCP S1200 motion summaries, selection only | Frozen ranking exists for the predefined 100 Unrelated Subjects |
| Two-subject smoke-test sample | `151526` high motion; `792564` mid/near-median | Tests the motion tail against a representative reference; `792564` is not low motion |
| Dynamic algorithm | Step 7 Method B, `adaptive_dynamic_mcica_B_confidence_adaptive` | Actual recovered Phase 1 implementation |
| Transform interface | Option A: one rigid transform per volume | Faithful to Method B and avoids double interpolation |
| Primary run | `rfMRI_REST1_LR` | Smallest defensible first end-to-end test |
| Primary analysis | Fixed ICA templates and identical dual regression | Avoids component-order and selection bias |
| Denoising order | H0/D0 without FIX first, then identical HF/DF pyfix | Separates motion-estimation effects from denoising effects |
| Runtime | Verified QuNex 1.4.3 container | Selected image contains HCP Pipelines Post-v5.0.0, FSL 6.0.7.19, FreeSurfer 6.0.0, Workbench 2.1.0, FIX, and the required PyFIX models |
| Runtime contingency | Separate local stack only if the selected container fails real-data validation | Avoid unnecessary duplicate software staging and version mixing |
| Current GDC mode | **NO-GDC SENSITIVITY / NON-PARITY** | Authorized while the Siemens coefficient is absent; every output must be explicitly labelled non-parity |
| Future parity mode | GDC enabled and matched in both branches | Requires the authorized Skyra coefficient; motion must be the only changed processing block |
| `UnprocStruc` | Not required now | Current complementary StructuralExtended + StructuralRecommended inputs pass validation |
| MSM/MSMAll | Deferred for initial volumetric metrics | Not required for the first volumetric comparison |
| Scaling | No expansion beyond authorized stage gates | Prevents costly production before transform and integrity validation |

## Current verified state

As of 2026-06-19:

- Repository/data audit is complete.
- The selected subject manifest is frozen.
- Archive acquisition is complete: ten ZIP archives and ten BALSA MD5
  sidecars, including complementary `StructuralRecommended` archives.
- Archive integrity is complete: 10/10 MD5 checks pass; the historical
  eight-archive and complete ten-archive SHA-256 inventories both re-verify.
- Collision-safe extraction and the StructuralRecommended merge are complete
  for both subjects with zero conflicts.
- Strict core subject-tree validation passes with 42 PASS, 0 MISSING, and
  0 FAIL; a supplemental read-only audit passes all eight run units.
- The selected QuNex 1.4.3 SIF is present and its SHA-256 verifies:
  `af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34`.
- Functional runtime validation passes with HCP Pipelines
  `Post-v5.0.0-2463d59`, FSL 6.0.7.19, FreeSurfer 6.0.0, Workbench 2.1.0,
  Python 3.12.11, FIX, `convert_fix_model`, and both selected PyFIX models.
- The staged FreeSurfer license was validated through the required read-only
  bind at `/opt/freesurfer/freesurfer/license.txt`.
- `coeff_SC72C_Skyra.grad` is absent.
- The current authorized comparison mode is **NO-GDC SENSITIVITY /
  NON-PARITY**; HCP-parity processing remains blocked.
- The project-owned historical HCP-YA FLIRT-to-SBRef baseline is frozen and
  passes implementation plus synthetic container validation.
- The affine-aware Dynamic/FLIRT-to-NIfTI-world Gate G adapter passes
  implementation and synthetic validation, including all eight selected HCP
  header geometries and an independent frozen-container Workbench cross-check.
- The physical Phase 1 principal-axes frame-to-run-specific-SBRef initializer
  is frozen and passes implementation plus synthetic validation.
- The isolated H0/D0 harness and installed historical one-spline-resampling
  path pass implementation and synthetic container validation.
- Gate J executable metrics, branch-identical resource preparation, and the
  guarded dependency-ordered Slurm launcher are implemented and synthetically
  validated.
- The next incomplete gate is the bounded real-data Stage-1 smoke and manual
  QC, not missing Gate E-J code.
- No production preprocessing or scientific run has started.

The authoritative operational checklist is `REQUIREMENTS_CHECKLIST.md`.

## Responsibility boundary for access-controlled resources

Some requirements cannot be obtained merely through filesystem access:

1. **QuNex container — complete**
   - The authorized QuNex 1.4.3 image is present in
     `HCP_validation/containers/`.
   - Its size, SHA-256, embedded versions, FIX functionality, PyFIX models,
     wrapper, and read-only FreeSurfer license bind have been validated.
   - Credentials, passwords, session cookies, license contents, or access
     tokens must never be placed in the repository or shared in logs.

2. **Siemens Connectome Skyra gradient coefficients**
   - The required filename is `coeff_SC72C_Skyra.grad`.
   - It must be obtained from Siemens or an authorized HCP source by the user
     or institution.
   - Place the authorized file at
     `/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/gradient_coefficients/coeff_SC72C_Skyra.grad`.
   - Codex can then verify presence, permissions, checksum, and pipeline
     configuration, but cannot bypass proprietary distribution restrictions.

3. **Public local-runtime contingency**
   - A separate local stack is not currently required.
   - Reconsider it only if the selected QuNex image fails a documented
     real-data validation that cannot be corrected through configuration.
   - The existing FreeSurfer license must never be copied into Git or reports.

---

## Part 0 — Consolidation corrections and rationale

### Phase 2 code-reconciliation addendum

Inspection of the actual Step 7 source corrected an ambiguity in the earlier
roadmap wording. The selected "B adaptive weights" implementation:

- refines a per-volume rigid seed against a reference mean;
- constructs local quadratic reference-loss terms;
- derives per-frame velocity and acceleration penalties from normalized seed
  badness;
- solves a robust temporally regularized six-parameter trajectory.

It outputs rigid parameters in voxel/degrees convention. It does not update
W/p, and it does not require a non-rigid PCA/eigenimage output. Consequently,
the publication-quality Phase 2 default is the rigid-transform interface
(Part 4 Option A). Options B/C apply only if a different non-rigid MCICA
reconstruction is added and evaluated as a separate method.

The former feasibility roadmap was methodologically useful but contained
outdated software pins and unresolved alternatives. The consolidated roadmap
retains its detailed skeleton while applying five corrections:

1. **Success criterion reframed.** Phase 1 synthetic evidence (Step4 BrainWeb report) does **not** show deployable MCICA beating a known-transform cubic-inverse floor on voxelwise fidelity (0/42 global-MAE wins; the only wins came from the truth-using LMS/PCA *diagnostic*, 6/42). The MI "win" was real but far smaller than plain cubic's. This roadmap therefore treats "beats HCP" as a **hypothesis to be disproven**, leads with feasibility/integrity, and builds guardrails so a quality "win" cannot come from smoothing or signal loss.
2. **The transform interface is explicit and tested** (Part 4). Code reconciliation
   establishes rigid-transform output as the faithful interface for the selected
   Step 7 Method B. Corrected-image and hybrid interfaces remain separately
   named future extensions rather than alternatives silently attributed to B.
3. **Subject selection is motion-stratified** (Part 5.3). HCP-YA is a cooperative population but is **not** uniformly low-motion; it has a real high-motion tail, and the fast TR (720 ms) makes per-frame FD look artificially small. The headroom for any motion method lives in the tail, so the design includes a frozen high-motion subject and a mid/near-median reference.
4. **Gradient-distortion-correction (GDC) parity is now a non-negotiable design rule** (Part 3.7). The official HCP rfMRI had GDC applied; if the Dynamic branch re-runs `fMRIVolume` without matched GDC, the two branches differ by more than motion and the single-variable claim collapses.
5. **Environment is container-first with a corrected version matrix** (Part B). The former pins (FSL 6.0.7.22, Workbench 2.1.0, FreeSurfer unspecified) do not match HCP Pipelines v5.0.0's validated matrix, and the earlier document omitted several hard dependencies (gradunwarp + the Siemens coefficient file, the FreeSurfer license, FIX trained weights, `topup`, `fsl_sub`).

---

## Part 1 — Central question and success criteria

### 1.1 Question

> When inserted in place of the standard HCP motion-estimation stage — with identical distortion correction, registration, masks, denoising, ICA model, and statistics — does Dynamic Adaptive MCICA produce ICA networks with **lower residual motion association** and **lower non-neuronal tissue/edge concentration**, *without* degrading signal preservation or test–retest reproducibility, at a **measured and acceptable** computational cost?

### 1.2 What we will NOT claim

- That Dynamic MCICA is globally superior to the full HCP-YA 2025 cleaning system (Reclean + multi-run FIX + temporal ICA).
- That a cleaner-looking ICA map alone constitutes success.
- That lower self-estimated FD implies a better method (circular).

### 1.3 Ordered success criteria

A result is reported in this strict order, and each layer must hold before the next is interpreted:

1. **Technical fidelity** — integrates through a documented interface, no unintended extra resampling, GDC/registration parity verified.
2. **Reliability** — completes automatically on ≥90% of runs, restartable, reproducible.
3. **Efficiency (characterized, not assumed superior)** — wall time, CPU/GPU-hours, memory, storage measured against the HCP motion stage. Expectation: Dynamic MCICA is *slower*; the goal is to quantify the cost, not to win on it.
4. **Residual motion contamination** — lower ICA–FD association vs frozen reference traces.
5. **Anatomical plausibility** — higher gray-matter, lower CSF/WM/edge concentration of neuronal components, computed on volumetric maps.
6. **Signal preservation & reproducibility** — no excess smoothing / tSNR loss / dof loss; REST1–REST2 reliability not degraded.

---

## Part 2 — Scientific framing and honest priors

Three objects must never be conflated:

- **Known-transform interpolation floor** — perfect motion knowledge, still pays interpolation cost. The hardest honest comparator.
- **Truth-using diagnostics (LMS/PCA)** — oracle, non-deployable; only bound the *representational capacity* of the basis.
- **Deployable estimators (Dynamic MCICA, FLIRT/HCP)** — use references and an objective, no truth.

**Prior from Phase 1 (state it in the paper).** On one synthetic subject (smoke profile), deployable MCICA underperformed the cubic floor on MAE/SSIM, and direct-refine/hybrid (essentially masked-MSE registration) were the best deployable performers. This is *cautionary*, but Phase 2 measures different quantities (ICA–FD, tissue concentration) that are not voxelwise fidelity and can move independently. The honest expectation is therefore **ambiguous benefit**, which is exactly why the Part G guardrails are load-bearing.

---

## Part 3 — Non-negotiable design rules

### 3.1 Change only the motion-correction transforms
Both branches share identical distortion correction, registration, target grid, interpolation, masks, denoising, ICA model, templates, and statistics. Differences may exist **only** in the per-volume motion estimate.

### 3.2 Pair every subject/run across branches
Never compare different subjects/runs as the main comparison.

### 3.3 Avoid unintended interpolation
The Dynamic branch must not (a) resample inside MCICA, (b) save a corrected 4D, then (c) let HCP resample it again. The chosen interface (Part 4) defines the single legitimate resampling path, and a `resampling_audit.json` counts operations per run.

### 3.4 Do not use each method's own FD as its score
Use **frozen reference motion traces** identical across branches:
- primary: official HCP `Movement_Regressors.txt`-derived FD;
- sensitivity: an independent trace from AFNI `3dvolreg`, estimated once from raw data.
These are proxies, not ground truth.

### 3.5 Two-factor (motion × denoising) design
| Motion correction | Denoising |
|---|---|
| HCP standard | none (H0) |
| Dynamic Adaptive MCICA | none (D0) |
| HCP standard | identical pyfix (HF) |
| Dynamic Adaptive MCICA | identical pyfix (DF) |

### 3.6 Tissue-overlap metrics on volumetric maps, before CIFTI restriction
CIFTI grayordinates pre-restrict to gray matter and would trivially inflate GM overlap. Compute GM/CSF/WM/edge concentration on volumetric NIfTI ICA maps in the same space, with identical masks.

### 3.7 Gradient-distortion-correction parity
The official HCP rfMRI had GDC applied. The Dynamic branch's `fMRIVolume` must apply **the same GDC** (same `gradunwarp` version, same Siemens coefficient file) — or, if GDC is disabled, it must be disabled in *both* branches and the divergence from official outputs documented. Parity here is part of "change only motion."

### 3.8 One interface, decided up front
The rigid-vs-corrected-image question (Part 4) is decided before any scientific run, recorded in `transform_interface_spec.md`, and frozen.

---

## Part 3A — Gradient-distortion correction policy and no-GDC sensitivity analysis

### 3A.1 Scientific policy

The official HCP methodological-parity baseline includes scanner
gradient-nonlinearity correction using the Siemens SC72 coefficient file.
The canonical authorized-file path is:

```text
/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/gradient_coefficients/coeff_SC72C_Skyra.grad
```

The file must come from Siemens or an authorized HCP source. It must not be
copied into Git, printed in full, redistributed, or replaced by content from
an unverified mirror.

Two and only two explicit GDC modes are supported:

| Mode | Scientific label | HCP argument | Interpretation |
|---|---|---|---|
| `parity` | **HCP-PARITY / GDC-ENABLED** | canonical `.grad` path | primary methodological-parity configuration |
| `no-gdc-sensitivity` | **NO-GDC SENSITIVITY / NON-PARITY** | `GradientDistortionCoeffs=NONE` | gradient-distortion correction intentionally skipped |

`NONE` never means equivalent to official HCP preprocessing. It means the GDC
warp is intentionally omitted.

### 3A.2 Fail-closed behavior

Every future launcher must require an explicit mode:

```text
--gdc-mode parity
```

or:

```text
--gdc-mode no-gdc-sensitivity
```

The environment variable equivalents, if used by a future wrapper, are:

```text
HCP_GDC_MODE=parity
HCP_GDC_MODE=no-gdc-sensitivity
```

No mode may be inferred from file availability. Required behavior:

- parity + valid authorized file → configuration may proceed;
- parity + absent/invalid file → fail before processing;
- explicit no-GDC sensitivity → use `NONE` and non-parity labels;
- omitted or unknown mode → fail;
- missing coefficient → never switch automatically to no-GDC.

The implemented configuration and guard are:

```text
HCP_validation/config/gdc/hcp_fmrivolume_gdc_parity.yaml
HCP_validation/config/gdc/hcp_fmrivolume_no_gdc_sensitivity.yaml
HCP_validation/workflow/gdc_policy.py
HCP_validation/workflow/prepare_hcp_run.py
```

The no-GDC output namespace must include `no_gdc` and `nonparity`; the current
component is:

```text
hcp_fmrivolume_no_gdc_nonparity
```

### 3A.3 Current state and Gate GDC-1

As of 2026-06-19, the canonical coefficient file is absent.

**Gate GDC-1**

- **PASS for primary production** only when the authorized file is present,
  readable, nonempty, not an error/download wrapper, passes basic
  coefficient-format checks, is SHA-256 checksummed, and is linked into the
  frozen runtime.
- **CONDITIONAL PASS** for method/configuration development and explicitly
  selected no-GDC sensitivity work.
- **FAIL** for claims of full HCP methodological parity while the coefficient
  file is absent or invalid.

The no-GDC branch does not remove or satisfy the coefficient-file requirement.
When the authorized file arrives, the GDC-enabled primary analysis must be
run. Final claims comparing Dynamic Adaptive MCICA against the HCP baseline
must prioritize the GDC-enabled parity analysis.

### 3A.4 Comparison design

When the coefficient file is available:

| ID | Comparison branch |
|---|---|
| A | Official HCP-YA 2025 recommended output |
| B | HCP fMRIVolume reproduction — HCP-PARITY / GDC-ENABLED |
| C | Baseline MCICA — HCP-PARITY / GDC-ENABLED transform chain |
| D | Dynamic Adaptive MCICA — HCP-PARITY / GDC-ENABLED transform chain |
| E | Optional HCP fMRIVolume — NO-GDC SENSITIVITY / NON-PARITY |
| F | Optional Baseline MCICA — NO-GDC SENSITIVITY / NON-PARITY |
| G | Optional Dynamic Adaptive MCICA — NO-GDC SENSITIVITY / NON-PARITY |

While the coefficient file is unavailable:

| ID | Available development/sensitivity branch |
|---|---|
| A | Official HCP-YA 2025 recommended output |
| B | HCP fMRIVolume no-GDC sensitivity — non-parity |
| C | Baseline MCICA no-GDC sensitivity — non-parity |
| D | Dynamic Adaptive MCICA no-GDC sensitivity — non-parity |

In that state:

> The HCP-parity reproduction remains pending and must be run later when the
> authorized coefficient file becomes available.

Methods should be paired within the same GDC state. A GDC-enabled result must
not be compared with a no-GDC result as though motion correction were the only
pipeline difference.

### 3A.5 No-GDC metrics and interpretation

The sensitivity branch uses the same frozen metrics as the primary analysis:

- ICA–FD correlation;
- gray-matter concentration;
- edge/CSF and white-matter leakage;
- motion-parameter agreement and framewise displacement;
- temporal smoothness of the motion trajectory;
- image sharpness and interpolation-related blurring;
- reference similarity and registration quality;
- runtime, memory, completion, and failure rate.

When both modes exist, paired GDC-enabled versus no-GDC comparisons quantify
effects on rigid motion estimates, spatial-overlap metrics, ICA–FD
association, edge/CSF contamination, image sharpness, and whether the
Dynamic-versus-baseline conclusion changes. This is a dependency-robustness
analysis, not evidence that GDC is unnecessary.

### 3A.6 Required provenance and warnings

Every future result must contain:

```text
subject_id
motion_group
pipeline_name
pipeline_version
runtime_name
runtime_version
hcp_gdc_mode
gdc_enabled
hcp_parity
gradient_coefficient_path
gradient_coefficient_sha256
interpolation
reference_image
motion_initializer
mcica_method
analysis_timestamp
git_commit
configuration_file
```

For no-GDC results, coefficient path and SHA-256 are null, `hcp_parity=false`,
and every report title, output path, filename prefix, metadata record, and
figure caption must include an unambiguous no-GDC/non-parity marker. Reports
and metadata must include:

> This result was generated without scanner gradient-nonlinearity correction
> because the proprietary Siemens SC72 coefficient file was not available. It
> is a non-parity sensitivity analysis and must not be reported as
> reproduction of the official HCP minimal preprocessing pipeline.

---

## Part 4 — The transform-interface decision

HCP motion correction is 6-DOF FLIRT of each frame to the SBRef, folded into one-step spline resampling. The selected Step 7 Method B is itself a six-parameter trajectory method, so preserving its implemented mechanism requires exporting rigid transforms, not corrected PCA/eigenimages.

### Gate E frozen baseline record

Gate E freezes the primary historical comparator as:

```text
historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity
```

This is the historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline,
reproduced with QuNex 1.4.3, HCP Pipelines
`Post-v5.0.0-2463d59`, and FSL 6.0.7.19. MCFLIRT is not a second primary
baseline; it remains an unselected future sensitivity.

Each run is independent and uses its own run-specific SBRef. No `--fmriref`
cross-run reference is supplied. `MotionCorrection.sh` receives the required
positional `fMRIReferenceReg_argument=linear`, but its effective role is
`NOT_APPLICABLE`.

The frozen matrix contract is limited to FSL coordinates:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

`MAT_t` is a FLIRT matrix in FSL scaled-mm, fixed-handedness coordinates, not
a NIfTI voxel or world affine. Gate G converts it with source and reference
geometry into an active source-to-SBRef NIfTI RAS+ world matrix.

### Gate G frozen common convention

```text
x_reference_world = W_t × x_source_world
```

For source/reference voxel-to-world affines `A_s`, `A_r` and FSL scaled-mm
matrices `S_s`, `S_r`:

```text
W_t = A_r × inverse(S_r) × MAT_t × S_s × inverse(A_s)
```

For the Dynamic source-voxel to reference-voxel matrix `H_t`:

```text
W_t = A_r × H_t × inverse(A_s)
```

Gate G preserves the original Dynamic `[T,6]` values, rejects ambiguous or
non-rigid geometry, and performs no image resampling.

The official FLIRT path inherits correlation-ratio registration cost and
trilinear interpolation for its temporary output from FSL 6.0.7.19 because
the historical command specifies neither option. That temporary series is
validated and deleted after successful motion-output/provenance validation;
it is never used as the final comparison output. Gate I retains ownership of
the matched one-resampling policy from original raw frames.

### Option A — Rigid transform out (selected default)
Dynamic MCICA exports one 4×4 rigid matrix per volume; HCP does the single resampling.
- **Pro:** zero extra interpolation; clean single-variable comparison; trivially HCP-compatible.
- **Con:** you are comparing a confidence-adaptive rigid trajectory estimate to FLIRT. On the low-motion HCP bulk, FLIRT is very hard to beat.

### Option B — Corrected image out (separate extension, not current Method B)
Dynamic MCICA outputs a corrected 4D; HCP applies the remaining transforms.
- **Pro:** could evaluate a separate non-rigid MCICA reconstruction.
- **Con:** reintroduces a second resampling unless you fold MCICA's correction into HCP's one-step path via a deformation field; risk of smoothing-based false wins. Requires careful `resampling_audit` and a smoothness guardrail.

### Option C — Conditional hybrid (separate future extension)
Per volume: if estimated motion is below a frozen threshold, emit a **rigid** transform (Option A path); above it, allow the **non-rigid** reconstruction (Option B path), folded into one resampling.
- **Rationale:** the low-motion bulk is where rigid is unbeatable and where extra interpolation only hurts; the high-motion tail is where non-rigid effects (spin-history, dropout, within-TR motion) live and where MCICA's reconstruction could plausibly help. This is also where the Part 5.3 motion stratification pays off.
- **Con:** most complex; the threshold becomes a documented, pre-registered hyperparameter; needs the strongest resampling/smoothness auditing.

### Stage 1 validation
Validate Option A on 1 synthetic case + 1 HCP run: coordinate conventions,
matrix direction, resampling-operation count, spatial smoothness/FWHM, edge
sharpness, tSNR, ICA–FD, and tissue concentration. Options B/C are not part of
the selected Method B pilot unless they are explicitly implemented and named
as separate algorithms.

---

# Part A — Data

## 5. Release and packages

### 5.1 Release
Use **HCP Young Adult 2025** only (ConnectomeDB powered by BALSA). Do **not** mix with S1200. The 2025 release eliminated movement-regressor regression from cleaning, added multi-run FIX (task), and added Reclean (spatial ICA) and Temporal ICA. Record the release string in every manifest and auto-reject mixed inputs.

Docs to read first:
- HCP-YA 2025 release page (humanconnectome.org/study/hcp-young-adult).
- `HCP-YA_2025_Release_Appendix_III.pdf` (Files and Directory Structure) — **authoritative for exact package names**.

### 5.2 Confirmed package and archive mapping

The required HCP-YA 2025 package roles and delivered BALSA archive names were
confirmed from the acquired files and Appendix III:

| Role | Confirmed package | Delivered archive name | Why needed |
|---|---|---|---|
| Experimental input | `UnprocRfmri` | `*_3T_rfMRI_REST1_unproc.zip` and `*_3T_rfMRI_REST2_unproc.zip` | raw rest, SBRef, reversed-PE field maps, physio |
| Experimental input | `StructuralExtended` | `*_StructuralExtended.zip` | extended structural derivatives and surfaces |
| Required complement | `StructuralRecommended` | `*_StructuralRecommended.zip` | core T1w references, masks, nonlinear transforms, BiasField, and wmparc required by the validated design |
| Benchmark/reference | `RestFmriRecommended` | `*_Rest3TRecommended.zip` | official processed rest, movement files, Reclean/tICA references |

`StructuralExtended` and `StructuralRecommended` are complementary in the
acquired HCP-YA 2025 layout. `UnprocStruc` is not required for the current
validated comparison inputs.

**Acquisition checkpoint (2026-06-18):** the selected subjects are `151526`
(high motion; mean relative RMS `0.25085350`; highest of the predefined 100
Unrelated Subjects) and `792564` (mid motion / nearest-to-median reference;
mean `0.07995540`, cohort median `0.07971329`). Subject `792564` is not a
low-motion subject. The S1200 motion files were used only for selection; the
imaging archives are HCP-Young Adult 2025 BALSA data.

The current four package roles map to five ZIPs per subject because
`UnprocRfmri` is split into `*_3T_rfMRI_REST1_unproc.zip` and
`*_3T_rfMRI_REST2_unproc.zip`. `StructuralExtended`,
`StructuralRecommended`, and `RestFmriRecommended` each map to one ZIP per
subject. Acquisition and BALSA MD5 validation are complete (10 ZIPs,
10 sidecars, 10/10 PASS). Extraction, StructuralRecommended merge, ingestion,
and subject-tree validation are complete.

### 5.3 Subject selection — motion-stratified
HCP-YA is cooperative but has a substantial high-motion tail; per-frame FD looks small partly because TR = 720 ms. Sampling the median wastes power (no method can differ where motion is negligible).

Procedure:
1. Compute a frozen motion summary per run from the **official** files (`Movement_RelativeRMS_mean.txt`, plus Power-FD and Jenkinson-FD from `Movement_Regressors.txt`). Record once; never recompute per branch.
2. Define tertiles (low / mid / high) of `Movement_RelativeRMS_mean` over usable unrelated subjects.
3. **Over-sample the high tertile** (and include some mid) rather than sampling uniformly; avoid only-extreme outliers that fail QC.
4. Keep families within the same split-half partition.

Frozen manifest columns:
```
subject_id, included_runs, release, download_packages,
reference_RelativeRMS_mean, FD_Power_mean, FD_Jenkinson_mean,
motion_tertile, exclusion_reason
```
Never change the sample after seeing which method wins unless the rule was pre-written.

## 6 (data). Data-integrity checks
Generic checks (exist/readable, dims, n timepoints, TR/units, affine/orientation, SBRef present, LR/RL ↔ phase-encoding agreement, spin-echo field maps present, movement files length-match, no partial download, checksum) **plus** explicit assertion that the structural package contains the files `fMRIVolume` actually consumes:
```
T1w_acpc_dc_restore.nii.gz, T1w_acpc_dc_restore_brain.nii.gz
acpc_dc2standard.nii.gz   (native -> MNI nonlinear warp)
standard2acpc_dc.nii.gz
brainmask_fs.nii.gz / wmparc-derived final brain mask
BiasField_acpc_dc.nii.gz
fsaverage_LR32k/*.surf.gii and native surfaces
GM/WM/CSF probability or label maps for tissue metrics
```
Emit `data_manifest.tsv`, `run_manifest.tsv`, `data_validation.json`, `reports/data_validation.md`.

---

# Part B — Environment (container-first)

## 7. Decided execution-environment path

**Selected path: the verified QuNex 1.4.3 container.** The image is installed,
hash-frozen, and functionally validated:

| Tool | Verified result |
|---|---|
| QuNex | 1.4.3 |
| HCP Pipelines | Post-v5.0.0-2463d59 |
| FSL | 6.0.7.19 |
| FreeSurfer | 6.0.0 |
| Connectome Workbench | 2.1.0 |
| Python | 3.12.11 |
| FIX / `convert_fix_model` | pass |
| Selected PyFIX models | pass |
| FreeSurfer license | host license validated through mandatory read-only bind |
| Skyra coefficient | absent; required only for the future GDC parity mode |

Container SHA-256:
`af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34`.

The required override is `FSL_FIXDIR=/opt/fsl/fsl/bin`. The license bind and
`FS_LICENSE=/opt/freesurfer/freesurfer/license.txt` are documented in
`HCP_validation/config/qunex_runtime_env.sh`.

**Contingency path:** build a separate local stack only if the selected
container later fails a documented real-data requirement.

Notes that matter:
- **pyfix** is the default since FSL 6.0.7.8 and in HCP Pipelines v5.0.0; it avoids the legacy R + MATLAB-Compiler-Runtime install. Commit to pyfix explicitly.
- Do not mix host FSL or FreeSurfer modules into the selected container
  runtime.
- Any future runtime change requires a dated amendment, new functional
  validation, and new frozen provenance before scientific results are read.

## 8. Directory layout

The actual Phase 2 layout is:

```
/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/
├── src/dynamic_adaptive_mcica/
├── provenance/step7_b_adaptive/
├── HCP_validation/
│   ├── audit/
│   ├── config/
│   ├── containers/
│   ├── design/
│   ├── logs/
│   ├── manifests/
│   ├── reports/
│   ├── tests/
│   └── workflow/
└── REQUIREMENTS_CHECKLIST.md

/scratch/earasteh/Datasets/HCP_YA_2025/
├── downloads/       # immutable acquired ZIPs and BALSA MD5 sidecars
├── subjects/        # future merged extracted subject trees
├── manifests/
├── checksums/
└── resources/
    ├── documentation/
    ├── licenses/
    ├── software/
    └── templates/
```

The archives remain in `downloads/`; extracted trees will be created only
under `subjects/`. Raw archives and validated subject trees become read-only
after their respective integrity checks. Derivatives must never be written
inside either raw-data location.

## 9. Server + software audit (Stage 0)

### 9.1 Hardware/scheduler
```bash
uname -a; cat /etc/os-release; lscpu; free -h; nvidia-smi
which sbatch && sbatch --version; which squeue; which sinfo
# Slurm job limits: max walltime, RAM/GPU caps, array limits, purge policy
```

### 9.2 Storage/quota (and size budgeting)
```bash
df -h /scratch; df -i /scratch; du -sh /scratch/earasteh/MCICA; quota -s 2>/dev/null || true
```
Add an explicit **download size estimate** (unprocessed rest run ≈ ~1 GB; StructuralExtended is multi-GB/subject; official processed rest is large). Budget before downloading two subjects.

### 9.3 FSL (check the tools the pipeline actually calls)
```bash
for t in fslmaths flirt fnirt mcflirt topup applytopup applywarp convertwarp \
         melodic fix dual_regression fugue fsl_sub; do which $t || echo "MISSING $t"; done
flirt -version 2>&1 | head; cat $FSLDIR/etc/fslversion 2>/dev/null
```
The required command audit includes `flirt`, `fnirt`, `topup`/`applytopup`,
`fugue`, and `fsl_sub`. On Slurm, verify the `fsl_sub` **Slurm plugin** is
configured, or jobs may run locally.

### 9.4 HCP Pipelines
```bash
echo "$HCPPIPEDIR"; git -C "$HCPPIPEDIR" describe --tags --always
ls "$HCPPIPEDIR"/global/config            # look for gradient coefficient file(s)
```

### 9.5 Connectome Workbench / FreeSurfer
```bash
which wb_command; wb_command -version
echo "$FREESURFER_HOME"; recon-all -version    # must be 6.0.x, not 7.x
test -f "$FREESURFER_HOME/license.txt" || echo "MISSING FreeSurfer license"
```

### 9.6 Hard dependencies — explicit checks
```bash
# gradient distortion correction
which gradient_unwarp.py || echo "MISSING gradunwarp (need HCP version >= 1.2.3)"
ls "$HCPPIPEDIR"/global/config/*.grad 2>/dev/null || echo "VERIFY Siemens gradient coefficient file (coeff_SC72C_Skyra.grad)"
# MSM (only if MSMSulc/MSMAll is later authorized)
ls "$HCPPIPEDIR"/MSMBinaries/msm 2>/dev/null || which msm || echo "MSM binary absent (OK if not re-running surface registration)"
# FIX trained weights for HCP-like data
find / -name 'HCP_hp2000.RData' 2>/dev/null | head || echo "Obtain FIX HCP weights (or pyfix equivalent)"
# FreeSurfer license already checked above
```
Recorded decisions:

- The Siemens coefficient file is absent and remains a hard production
  blocker.
- MSM/MSMAll is deferred because the initial primary metrics are volumetric.
- The FreeSurfer license exists; FreeSurfer 6.0 software does not.
- QuNex is preferred but not yet acquired.

### 9.7 Python / MCICA deps + AFNI + container runtime
```bash
python --version; python -m pip freeze | grep -Ei 'numpy|scipy|pandas|nibabel|nilearn|scikit-learn|statsmodels|matplotlib|psutil|pydantic|pytest|pyyaml'
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
which 3dvolreg; afni -ver        # optional independent motion proxy
which apptainer && apptainer --version || (which singularity && singularity --version)
```
Record image hash, lock file, Git commit, env vars, command line, random seed.

---

# Part C — Existing MCICA implementation audit

## 10. Questions the code audit must answer (extended)

### 10.1 Inputs / basis
4D NIfTI accepted? fixed reference (first/mean/SBRef/generated)? voxel-size/orientation assumptions? brain-mask vs all-voxels vs sampled? how are basis volumes generated per run? cost of basis generation?

### 10.2 Outputs (target for Option A)
One 4×4 rigid matrix per time point, plus six parameters, seed/reference loss,
local curvature, per-volume velocity and acceleration lambdas, IRLS status,
fallback status, and per-stage runtime. A deformation field is outside the
selected Method B implementation.

### 10.3 Coordinate conventions (the Stage-1 gate)
rotation order; rad vs deg; mm vs voxel; world vs voxel; active vs passive; source→ref vs ref→source; rotation center; qform/sform handling; LR/AP/SI signs; FSL FLIRT matrix compatibility.

### 10.4 Reference & determinism
how baseline MCICA seeds Dynamic MCICA; can the HCP SBRef be the reference; can init fail; deterministic? seeds.

### 10.5 Runtime drivers (for the efficiency story)
I/O, initial rigid estimation, Adaptive Direct Refine seed generation, local
quadratic construction, confidence-adaptive lambda calculation, sparse IRLS
trajectory solve, matrix export, resampling, and QC.

### 10.6 Interface feasibility
The copied code emits six rigid parameters in voxel/degrees convention.
Implement the NIfTI-affine-aware FSL/HCP matrix exporter, retain the parameters
directly rather than recovering them from corrected images, and validate the
rigid interface before production.

---

# Part D — Pipeline architecture

## 11. Branches (with GDC parity)

```
H0:  raw rfMRI -> HCP motion θ -> [same GDC] -> same EPI-distortion+registration
        -> one-step resampling -> no FIX -> fixed-template dual regression -> metrics
D0:  raw rfMRI -> Dynamic MCICA (interface per Part 4) -> [same GDC] -> same EPI-distortion+registration
        -> one-step resampling -> no FIX -> same dual regression -> metrics
HF = H0 + identical pyfix
DF = D0 + identical pyfix
```
Every branch writes `resampling_audit.json` (operation count, interpolation kind, target grid, reference frame) and a provenance record.

## 12. Fixed templates first
Primary analysis = fixed network templates + identical dual regression (motor, visual, default-mode, auditory, frontoparietal). Removes component-order/splitting/selection bias; pairs metrics component-by-component; cheap. Candidate templates: HCP group-ICA at fixed dim; Smith 2009 RSNs; a locked group-ICA template from independent HCP subjects. Smith 2009 sensorimotor acceptable for the first motor test.

## 13. De-novo group ICA is secondary
After fixed-template works: matched de-novo group ICA per branch (same subjects, dim, temporal preprocessing, variance normalization, seed, group-PCA, mask). Dim 25 (pilot) / 50 (confirmation). Match with absolute spatial correlation + Hungarian algorithm. Use MIGP / HCP group-PCA at scale.

## 14. FIX fairness (pyfix)
A classifier trained on HCP-corrected data may behave differently on Dynamic outputs. Sequence: (1) no-FIX; (2) same fixed pyfix classifier + HCP weights; (3) manual-label sensitivity on equal samples from both branches; (4) balanced retraining only if required.

---

# Part E — Transform integration and validation

## 15. Rigid adapter
Adapter converts Method B output to FSL/HCP convention:
`MAT_0000 … MAT_NNNN` plus `motion_parameters.tsv` containing timepoint,
tx/ty/tz mm, rx/ry/rz rad, seed loss, final local loss, curvature,
lambda_velocity, lambda_acceleration, convergence/fallback state, and runtime.

## 16. Transform tests (Stage-1 gate)
Identity; ±1 mm X/Y/Z; small X/Y/Z rotations; transform-then-inverse; the existing BrainWeb known-motion test; one HCP SBRef alignment; LR-flip and affine checks. Fail on NaN/singular/non-rigid/mismatched.

## 17. Resampling + GDC parity audit
Both branches: same interpolation, target grid, GDC, distortion field, registration, and **operation count**. `resampling_audit.json` per run; mismatch is a hard stop.

---

# Part F — Metrics

## 18. ICA–FD association (frozen reference)
For network k, with frozen reference FD:
```
R_FD,k         = | corr( a_k(t), FD_ref(t) ) |
R_FD,k^max     = max over l in {-1,0,+1} | corr( a_k(t), FD_ref(t+l) ) |
```
Lower is better. Primary reference = official HCP movement trace; sensitivity = AFNI `3dvolreg`. Across subjects, also test whether network strength/connectivity depends on mean reference FD.

## 19. Gray-matter concentration (volumetric, before CIFTI)
```
O_GM,k = sum_v |Z_k(v)| P_GM(v)  /  sum_v |Z_k(v)|
```
Higher is better for components identified as neuronal (identity fixed by templates).

## 20. CSF / WM / edge concentration
```
O_CSF,k, O_WM,k as above with P_CSF, P_WM
edge = brain_mask - erode(brain_mask, 1–2 voxels)
O_edge,k = sum_v |Z_k(v)| M_edge(v) / sum_v |Z_k(v)|
```
Lower is better. Identical masks across branches.

---

# Part G — Mandatory guardrails (so a "win" is real)

## 21. Signal-preservation / anti-smoothing panel
Always report, per branch: spatial smoothness (FWHM), edge sharpness, temporal SD, tSNR, temporal autocorrelation, variance removed by FIX, effective temporal dof, network amplitude, gray-matter BOLD variance, failed/censored frames. **A valid improvement reduces contamination without disproportionate loss of signal, sharpness, or dof.** A contamination drop accompanied by smoothness increase / tSNR loss / dof loss is flagged as a likely false win.

## 22. Reproducibility
REST1 vs REST2 per branch: spatial correlation, thresholded Dice, subject-level dual-regression map correlation, network-connectivity reliability, ICC where appropriate. Dynamic must not degrade reproducibility relative to HCP.

---

# Part H — Feasibility and efficiency (characterize, do not assume a win)

## 23. Technical success
completion, failure stage, retries, manual interventions, converged vs fallback volumes, invalid transforms, NaN/Inf, output completeness, QC pass/fail.
```
completion_rate = successful_runs / attempted_runs
```

## 24. Resource metrics
wall time, CPU-hours, GPU-hours, peak RAM, peak VRAM, disk I/O, temp/final storage, time/volume, time/iteration, runs/day. Split Dynamic runtime into: loading, mask prep, initial rigid estimation, Adaptive Direct Refine, local quadratic construction, adaptive lambda calculation, sparse IRLS trajectory solve, matrix export, resampling, and QC.

## 25. Efficiency comparisons (expect Dynamic to cost more)
```
E_time = T_Dynamic / T_HCP_motion
E_GPU  = GPU-hours_Dynamic / GPU-hours_HCP
```
Report each primary quality metric separately *before* any composite quality-per-cost score. Frame efficiency as a cost to quantify, not an advantage to claim.

## 26. Scaling tests
full-res vs current sampling; reduced basis count; fewer iterations; early stopping; mixed precision (if safe); CPU vs GPU; cached vs rebuilt basis; serial vs batched volumes.

---

# Part I — Statistics and preregistration

## 27. Paired structure
Compare within subject × run × network × denoising condition.
Expected directions (to be tested, not assumed): ICA–FD lower; GM higher; CSF/WM/edge lower; signal-preservation unchanged; reproducibility unchanged.

## 28. Pilot analysis
Raw paired differences, median/IQR, bootstrap CIs, failure distributions, individual-subject paired-line plots. Do not over-interpret p-values in tiny samples.

## 29. Confirmatory analysis (preregister)
```
metric ~ motion_method * denoising + run + network + (1 | subject)
```
Predefine: network set, FD reference, map thresholding, masks, ICA dimension,
rigid transform convention, initializer, adaptive-lambda rule, outlier rule,
missing-data rule, and multiple-comparison correction. Held-out subjects.
Freeze before unblinding.

---

# Part J — Stages and go/no-go gates

| Stage | Current status | Scale | Goal | Gate to pass |
|---|---|---|---|---|
| 0A Repository/data audit | **COMPLETE** | server, repository, archives | inventory, selected subjects, package mapping, checksums | audit records and archive validator pass |
| 0B Runtime completion | **COMPLETE** | selected QuNex 1.4.3 environment | retain verified image, overrides, and read-only license bind | exact versions/hash recorded; functional checks pass |
| GDC-1 Primary parity | **BLOCKED** | GDC dependency | validate authorized Skyra coefficient | primary PASS only with valid checksummed file; conditional development/no-GDC sensitivity otherwise |
| 0C Extraction/ingestion | **COMPLETE** | 2 subjects | merge five archives per subject without modifying originals | collision audits pass; strict validator 42 PASS/0 MISSING/0 FAIL; all eight run units pass supplemental audit |
| 1 Transform compatibility | **CODE COMPLETE; REAL HCP RUN PENDING** | 1 synthetic + 1 HCP run | conventions, signs, reference, rigid adapter, shared TOPUP/BBR resources, one-step resampling | synthetic/geometry tests pass; bounded `151526/rfMRI_REST1_LR` execution and visual QC remain |
| 2 Two-subject smoke | **EXECUTABLE; NOT RUN** | 2 subjects × `rfMRI_REST1_LR` | H0/D0 end-to-end without FIX | outputs/metrics/logs complete; no gross misregistration, LR flip, extra interpolation, or false smoothing win |
| 3 Feasibility pilot | **NOT AUTHORIZED YET** | ~10 motion-stratified subjects, REST1 LR+RL | runtime, failure rate, storage, effect direction | ≥90% automatic completion; no systematic transform failures or major signal loss |
| 4 Scientific pilot | **NOT AUTHORIZED YET** | ~20–40 subjects, REST1+REST2 | paired effects and reproducibility | consistent effects, interpretable no-FIX/FIX results, REST1/REST2 not degraded |
| 5 Confirmatory | **NOT AUTHORIZED YET** | ~60–100 powered subjects | preregistered held-out confirmation | preregistration honored; complete reproducible workflow |

Do not process hundreds of subjects until Stages 1–3 pass.

---

# Part K — Required outputs

## 30. Machine-readable
```
environment_manifest.json  software_versions.txt  container_image.txt
data_manifest.tsv  subject_manifest.tsv  run_manifest.tsv
transform_manifest.tsv  transform_interface_spec.md  resampling_audit.json
runtime_metrics.tsv  resource_metrics.tsv
component_metrics.tsv  subject_summary.tsv  failures.tsv  analysis_config.yaml
```

## 31. Per-subject/run/branch QC
provenance; mean/SD images; SBRef & T1w overlays; motion traces + reference FD; convergence/λ plots; edge map; tissue-overlap views; ICA maps at identical thresholds; ICA time courses with FD; runtime/memory plots; HTML/Markdown report. Warnings: LR flip, affine mismatch, extra resampling, GDC mismatch, missing volumes, extreme transforms, failed convergence, excessive smoothing, high CSF/edge overlap.

## 32. Final figures
1 single-changed-block pipeline diagram; 2 completion/failure; 3 runtime/memory; 4 paired ICA–FD; 5 paired GM overlap; 6 paired CSF/edge overlap; 7 signal-preservation; 8 REST1–REST2; 9 quality-vs-cost; 10 representative ICA maps at identical thresholds; 11 rigid-adapter validation and adaptive-lambda diagnostics.

---

# Part L — Risks and mitigation

| # | Risk | Mitigation |
|---|---|---|
| 1 | Premise weaker than hoped (Phase 1 cautionary) | Feasibility-first framing; "beats HCP" is a falsifiable hypothesis; guardrails prevent smoothing wins |
| 2 | Roadmap name implies a different W/p algorithm | Pin the selected Step 7 identifier and preserve code/provenance; report the actual rigid confidence-adaptive method |
| 3 | Step 7 recovered parameters from saved corrected images | Save seed and final rigid parameters directly in Phase 2; never recover production transforms from images |
| 4 | Coordinate mismatch | Identity/translation/rotation/inverse/overlay tests before scaling (Stage-1 gate) |
| 5 | Extra interpolation | One legitimate resampling path; `resampling_audit.json` |
| 6 | **GDC mismatch** breaks single-variable claim | GDC parity rule (3.7); confirm coeff file + gradunwarp; QC warns on mismatch |
| 7 | FIX classifier bias | no-FIX → same-FIX → balanced manual-label sensitivity |
| 8 | Trivial CIFTI overlap | volumetric maps before grayordinate restriction |
| 9 | Network-selection bias | fixed templates + locked Hungarian matching |
| 10 | Smoothing-based false win | full signal-preservation panel (Part 21) |
| 11 | Release mixing | record release; auto-reject mixed inputs |
| 12 | **Runtime drift / host-container mixing** | retain the hash-frozen QuNex 1.4.3 image, required overrides, and read-only license bind; revalidate any image or runtime change |
| 13 | **Sampling the low-motion median** wastes power | motion-stratified selection over-sampling the high tertile (5.3) |
| 14 | Excessive cost | profile first; cache basis; careful early stopping; parallelize by run; report quality/cost |

---

# Part M — Codex prompt sequence (updated)

Run sequentially; do not build everything at once.

**Prompt 1 — audit and acquisition record: COMPLETE.** Preserve the current
audit, selected-subject acquisition record, checksums, software inventory, and
two-stage archive/subject validator. Re-run only when data or runtime changes.

**Prompt 2 — Dynamic MCICA code + transform audit: PARTIALLY COMPLETE.** Code
reconciliation identified the selected Step 7 Method B, Adaptive Direct Refine
seed, local quadratic terms, confidence-lambda schedule, and sparse IRLS
trajectory solve. The remaining work is to formalize the affine/SE(3)
conventions, rigid NIfTI/FSL adapter, and initializer in
`design/mcica_code_audit.md`, `design/transform_interface_spec.md`,
`design/runtime_hotspots.md`, and `design/open_questions.md`.

**Prompt 3 — HCP-YA 2025 data validator: ARCHIVE MODE COMPLETE, SUBJECT MODE
PENDING.** The validator recognizes the exact eight archives, REST1/REST2
split, two selected subjects, BALSA MD5 sidecars, and explicit archive versus
subject-tree readiness. After extraction it must validate raw/SBRef/field
maps/dimensions/TR/affines, movement lengths, release markers, and the named
structural files in Part 6. The motion-selection summary is already frozen.

**Prompt 4 — rigid transform adapter.** From `transform_interface_spec.md`,
implement and test one 4×4 matrix/timepoint with explicit source/target
direction, rotation center, NIfTI affine, FLIRT compatibility,
identity/translation/rotation/inverse/known-motion tests, and failure on
NaN/singular/non-rigid output. Preserve original voxel/degrees parameters.

**Prompt 5 — rigid Method B experiment + two-branch workflow.** Restartable,
config-driven, one subject/run. Run H0/D0 (HF/DF optional), record seed and
final trajectories, adaptive lambdas, resampling count, smoothness/FWHM, tSNR,
ICA–FD, and tissue concentration; enforce GDC/registration parity; write
`resampling_audit.json`; capture command/env/Git/seed/runtime/memory/exit. Do
not launch more than one subject without approval.

**Prompt 6 — fixed-template ICA metrics.** Fixed templates + identical dual regression; volumetric maps + time courses; frozen HCP reference (optional AFNI sensitivity); R_FD and lagged R_FD; GM/CSF/WM/edge weighted overlap **before CIFTI restriction**; smoothness/sharpness/variance/tSNR/autocorr/dof; identical masks; synthetic tissue-placement tests. Output `component_metrics.tsv`, `subject_summary.tsv`.

**Prompt 7 — feasibility/efficiency profiler.** Instrument wall time, CPU/GPU-hours, peak RAM/VRAM, I/O, storage, time/volume, convergence, fallback, failure stage, retries, manual intervention; split Dynamic runtime by stage. Output `runtime_metrics.tsv`, `resource_metrics.tsv`, `failures.tsv`, `reports/efficiency_report.md`, runtime/memory/scaling/quality-vs-cost figures. Measure before optimizing.

**Prompt 8 — automated QC.** Versioned per-subject/run comparing H0/D0/HF/DF + interface choice; provenance, mean/SD, overlays, motion traces, λ/convergence, ICA maps at identical thresholds, ICA time courses with FD, tissue/edge overlap, smoothness/sharpness/tSNR/variance, runtime/memory, failures. Warn on LR flip, affine mismatch, extra resampling, **GDC mismatch**, missing volumes, extreme transforms, failed convergence, excessive smoothing, high CSF/edge overlap.

**Prompt 9 — pilot statistics.** Paired QC-passed runs only; subject/run/network structure; individual points + paired lines; paired differences, effect sizes, bootstrap CIs; mixed model for larger pilots; predefined multiple-testing correction; HCP- and AFNI-reference sensitivity; separate feasibility from efficacy. Output `statistical_results.tsv`, `pilot_results.md`, figures.

**Prompt 10 — integrated report.** Exact release, subjects/runs, packages,
software versions (or container hash), selected Step 7 Method B identifier,
initializer, rigid coordinate convention, adaptive-lambda rule, branch
differences, downstream equivalence, GDC parity, resampling audit,
completion/failures, runtime/resources, all primary metrics, guardrails,
no-FIX/same-FIX, and REST1/REST2. Separate technical feasibility,
computational efficiency, residual motion contamination, anatomical
plausibility, and signal preservation.

---

# Part N — Immediate execution order

1. **Complete:** repository/server/data audit.
2. **Complete:** code reconciliation established that Method B emits six
   rigid parameters in voxel/degrees convention and requires an affine-aware
   HCP/FSL adapter.
3. **Complete:** package/archive mapping, selected-subject manifest, BALSA
   acquisition, MD5 checks, and SHA-256 inventory.
4. **Complete:** QuNex 1.4.3 runtime, image hash, embedded versions, FIX/PyFIX,
   wrapper, and read-only FreeSurfer license bind are verified.
5. **Complete:** original archive extraction, StructuralRecommended
   collision-safe merge, two-subject ingestion, strict core validation, and
   supplemental all-run validation.
6. **Complete:** frozen project-owned historical HCP-YA FLIRT-to-SBRef
   wrapper, no-GDC configuration, exact eight-run discovery, dry-runs,
   provenance/output validation, and synthetic container smoke.
7. **Complete:** transform-interface specification, rigid NIfTI/FSL adapter,
   coordinate convention, and physical per-volume initializer.
8. **Complete:** isolated comparison harness, shared no-GDC TOPUP/BBR
   resources, and installed-script one-resampling policy.
9. **Complete:** executable paired metrics, frozen branch-identical resources,
   signal-preservation guardrails, output schemas, failure/QC records, and
   REST1-versus-REST2 reproducibility.
10. **Complete:** guarded dependency-ordered Slurm launcher with non-submitting
    plan mode, one-run smoke scope, all-eight-run scope, safe resume, and final
    validation.
11. **Current next action:** run one authorized no-GDC
    `151526/rfMRI_REST1_LR` H0/D0 smoke test, then manual QC.
12. Add identical HF/DF pyfix only after H0/D0 are valid.
13. Expand to all eight subject/run units only after the first run passes.
14. Obtain and validate `coeff_SC72C_Skyra.grad` before any HCP-parity run.
15. Consider a ten-subject pilot only after the two-subject gate passes and
    additional subjects are separately approved/acquired.

---

# Part O — Decision rules

**Feasible** if Dynamic MCICA integrates through the frozen interface, preserves GDC/registration parity, avoids unintended resampling, runs automatically on most runs, fits the compute allocation, and is restartable/reproducible.

**Scientifically promising** if, on paired runs with guardrails satisfied (no excess smoothing / tSNR-or-dof loss, reproducibility preserved):
```
ICA–FD association decreases
gray-matter concentration increases
CSF/WM/edge concentration decreases
```

**Efficient enough to scale** only after quality gains are weighed jointly against CPU/GPU-hours, storage, failure rate, and throughput — with the explicit prior that Dynamic MCICA likely costs more than FLIRT and must justify that cost with quality.

---

## Final principle

The first defensible result is **not** "the Dynamic ICA maps look better." It is:

> Dynamic Adaptive MCICA can be inserted into an HCP-compatible workflow through a documented transform interface, with matched gradient-distortion correction and no unintended resampling; it completes reliably at a measured computational cost; and it produces paired ICA outputs whose motion association and non-neuronal tissue/edge concentration are lower **without** suppressing neural signal or degrading test–retest reproducibility — or, where it does not, this is reported honestly.

---

# Part P — Core references

1. Glasser MF et al. *The Minimal Preprocessing Pipelines for the Human Connectome Project.* NeuroImage, 2013.
2. Smith SM et al. *Resting-state fMRI in the Human Connectome Project.* NeuroImage, 2013.
3. Salimi-Khorshidi G et al. *Automatic denoising of fMRI data: ICA + hierarchical fusion of classifiers (FIX).* NeuroImage, 2014.
4. Griffanti L et al. *ICA-based artefact removal and accelerated fMRI for improved RSN imaging.* NeuroImage, 2014.
5. Smith SM et al. *Correspondence of the brain's functional architecture during activation and rest.* PNAS, 2009.
6. Glasser MF et al. *Using temporal ICA to selectively remove global noise while preserving global signal in fMRI.* NeuroImage, 2019. (movement-regression-policy change)
7. Power JD et al. *Spurious but systematic correlations in FC MRI from subject motion.* NeuroImage, 2012.
8. Siegel JS et al. *Data quality influences observed links between functional connectivity and behavior* / HCP motion-denoising evaluations.
9. HCP-YA 2025 release documentation + `Appendix III`.
10. Selected QuNex 1.4.3 runtime provenance: HCP Pipelines
    Post-v5.0.0-2463d59, FSL 6.0.7.19, FreeSurfer 6.0.0, Workbench 2.1.0,
    FIX/PyFIX functional probes, and frozen image SHA-256.
11. FSL MELODIC, pyfix, Dual Regression documentation.
12. HCP900 Group-ICA / node-timeseries / netmats technical summary.

---

# Part Q — Operational implementation specification

## Q.1 Runtime acceptance checklist

The selected QuNex runtime has passed the archive-independent acceptance
checks:

1. The authorized image is present in `HCP_validation/containers/`.
2. SHA-256 is frozen in `HCP_validation/containers/container_image.txt`.
3. QuNex 1.4.3 and all embedded tool versions are recorded.
4. FIX, `convert_fix_model`, and both selected PyFIX models pass.
5. The existing FreeSurfer license is mounted read-only and recognized.
6. Required runtime variables are documented.
7. Functional no-data command probes succeed.
8. No credentials, license contents, or registration data are stored in the
   project.

Runtime and Gate E-J code acceptance do not imply scientific success.
Real-data acceptance now remains behind the bounded smoke, visual/technical
QC, and then the two-subject eight-run execution.

## Q.2 Extraction and ingestion design

Extraction is a separate authorized task. It must:

1. Re-verify BALSA MD5 and frozen SHA-256 before extraction.
2. Extract each ZIP into a temporary subject-specific staging directory, not
   directly into the final `subjects/` tree.
3. Reject absolute paths, `..` traversal, unexpected subject IDs, symlinks
   escaping staging, and collisions with unequal content.
4. Merge REST1, REST2, structural, and recommended outputs under exactly one
   tree per subject.
5. Preserve the original ZIP and `.md5` files unchanged.
6. Record archive-to-file provenance and extraction command versions.
7. Run `validate_hcp_data.py --stage subjects`.
8. Inspect release markers to exclude mixed S1200 imaging content.
9. Lock validated subject trees read-only only after validation succeeds.
10. Keep failed staging trees isolated for diagnosis; never patch scientific
    files merely to satisfy validation.

## Q.3 Transform adapter contract

The adapter must accept the original Method B six-parameter trajectory and
produce:

- one rigid 4×4 matrix per time point;
- original voxel/degrees parameters;
- converted mm/radian parameters;
- explicit source and target images;
- transform direction and rotation center;
- NIfTI qform/sform choice;
- convergence, fallback, seed-loss, final-loss, curvature, lambda, and runtime
  diagnostics.

It must fail closed on NaN/Inf, singular matrices, determinant/reflection
errors, non-rigid scale/shear, timepoint mismatch, invalid affines, or
ambiguous transform direction.

## Q.4 Workflow invariants

Every H0/D0/HF/DF run must share:

- subject and run;
- raw source files;
- SBRef/reference;
- GDC coefficient and gradunwarp version;
- topup inputs and configuration;
- structural transforms;
- target grid;
- interpolation;
- mask;
- temporal filtering;
- ICA templates and dimensionality;
- pyfix model and threshold when FIX is enabled;
- downstream metric code.

Only the per-volume motion trajectory may differ between HCP and Dynamic
branches.

## Q.5 Reproducibility and restartability

Each run records:

- immutable input hashes or manifest references;
- runtime/container hash;
- Git or source snapshot identifier;
- configuration file and command line;
- random seeds;
- start/end time and exit status;
- host/job ID and requested resources;
- per-stage completion markers;
- output hashes;
- warnings, retries, and manual interventions.

Resume behavior must skip only stages whose inputs, configuration, and output
hashes still match. Partial outputs are never promoted to complete.

## Q.6 Stop conditions

Stop the workflow immediately if:

- an archive or extracted input fails integrity checks;
- the runtime version matrix is unresolved;
- parity is selected and the Skyra coefficient is absent or invalid;
- no-GDC is reached without the explicit `no-gdc-sensitivity` mode;
- any no-GDC output lacks the non-parity label/warning;
- H0 and D0 differ in any non-motion configuration;
- transform direction or affine convention is ambiguous;
- resampling counts differ;
- an LR flip, grid mismatch, invalid transform, or systematic fallback occurs;
- outputs show a contamination reduction explained by excessive smoothing,
  signal loss, or degrees-of-freedom loss.

## Q.7 Exact next action

Run the guarded one-run no-GDC smoke:

```bash
cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope smoke \
  --submit \
  --confirm-no-gdc-nonparity YES
```

Review registration, orientation, transforms, shared coverage, trajectories,
Gate J guardrails, and resource usage before using the all-eight-run scope.

The separate HCP-parity branch remains blocked until the authorized
`coeff_SC72C_Skyra.grad` is received, validated, and hash-frozen. No
production run is authorized by this roadmap alone.
