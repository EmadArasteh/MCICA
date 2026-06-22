# Gate E Paper–Roadmap–Method–Code Crosswalk

Decision date: `2026-06-19`

| Requirement | Glasser 2013 evidence | Extended roadmap requirement | Dynamic MCICA method implication | Installed HCP code evidence | Gate E implementation decision | Remaining uncertainty |
|---|---|---|---|---|---|---|
| Motion target | PDF p.18: every frame is aligned to the SBRef | Change only per-frame motion trajectory | Dynamic output must ultimately target the same SBRef | Generic pipeline lines 68, 748–755; MotionCorrection lines 73–80 | Run-specific SBRef is mandatory | None |
| Motion algorithm | PDF p.18: 6-DOF FLIRT per frame | Historical HCP comparator must be explicit | Compare Method B trajectory with frozen rigid estimator | v5.0.0 example lines 257–260 says 3T HCP-YA used FLIRT; installed MotionCorrection lines 101–108 | FLIRT primary; MCFLIRT unselected sensitivity | None |
| Degrees of freedom | PDF p.18: six DOF | Rigid transform only | Method B also emits six rigid parameters | `mcflirt_acc.sh` line 50: `-dof 6` | Freeze six DOF | None |
| Input image state | GDC precedes motion in parity pipeline | Current comparison is matched no-GDC | Dynamic estimator receives the same raw no-GDC state | Generic pipeline lines 797–833 copies original input when coefficients are `NONE` | Original raw run and raw SBRef in explicit no-GDC mode | Parity awaits coefficient and later authorized integration |
| GDC state | PDF pp.11,18: GDC recommended and may be disabled | Explicit parity/no-GDC branches; never fallback | GDC remains outside Method B | Generic pipeline lines 799–833 | `GradientDistortionCoeffs=NONE`, non-parity labels | Parity blocked |
| SBRef handling | PDF pp.7,18: SBRef has contrast needed for motion and EPI-to-T1w registration | Same run-specific reference in both methods | Later Dynamic adapter must target this image | Generic lines 68, 751–755; supplied multi-volume scout is truncated upstream | Gate E rejects multi-volume SBRef rather than silently truncating | None |
| Output parameter format | PDF p.18 describes translations and rotations plus derivatives | Preserve auditable parameters | Dynamic original voxel/degree parameters remain separate | `mcflirt_acc.sh` lines 53–66; MotionCorrection lines 171–229 | Six columns: mm then degrees; 12-column regressors retained | None |
| Per-frame matrix output | Implied by per-frame transform composition | One matrix per original frame | Gate G needs an equivalent matrix series | `mcflirt_acc.sh` lines 44–50; MotionCorrection lines 142–163 | Retain `MAT_0000…MAT_NNNN` | None |
| Transform direction | Each frame is registered to SBRef | Must be explicit before Gate G | Dynamic conversion must match direction | FLIRT `-in frame -ref SBRef -omat`; FSL guide defines input-to-reference | `x_sbref_FSL = MAT_t × x_frame_FSL` | Gate G now converts both branches to active source-to-SBRef NIfTI/world matrices |
| Coordinate convention | Paper does not define matrix coordinates | Record exact convention | Current Dynamic matrices are voxel-array transforms, not FSL matrices | FSL FLIRT documentation: scaled-mm, fixed handedness | Record FSL-only contract; make no NIfTI/world claim in Gate E | Gate G conversion implemented and validated |
| Interpolation during estimation | Paper focuses on final one-step spline policy | Separate estimation from final resampling | Method B remains transform-only | `mcflirt_acc.sh` line 50 omits `-interp`; FSL 6.0.7.19 default is trilinear | Temporary trilinear output only because official script produces it | None |
| Registration cost | Not specified | Do not invent settings | Fair comparison requires a frozen baseline | `mcflirt_acc.sh` line 50 omits `-cost`; FSL 6.0.7.19 default is correlation ratio | Inherit correlation ratio; add no cost flag | None |
| Final resampling | PDF p.18 and Fig.19: concatenate transforms, one spline interpolation | Gate I controls matched one-resampling | Dynamic supplies transforms, not corrected images | Installed `OneStepResampling.sh`; Gate I freezes `wb-resample=FALSE` | Gate E never promotes temporary resampled series | Gate I implementation and synthetic container validation pass |
| Distortion correction relationship | PDF p.18: follows motion in transform chain | TOPUP excluded from Gate E | Same future field in both branches | Generic pipeline runs separate distortion stage after motion | No TOPUP in Gate E | Gate I unfinished |
| Functional-to-structural relationship | PDF p.18: corrected SBRef registered to T1w | Registration must be shared later | Dynamic must retain same SBRef target | Installed generic pipeline uses SBRef/scout downstream | No structural registration in Gate E | Gate I unfinished |
| Cross-run reference | Not part of the run-specific baseline description | Runs are independent units | Dynamic comparison is per run | `--fmriref` is optional and not supplied | `cross_run_reference_used=false`; `fMRIReferenceReg_effective_role=NOT_APPLICABLE` | None |
| Coverage diagnostic | Not discussed | Preserve diagnostics without confusing them with brain masks | Useful for later matched-FOV audits | `mcflirt_acc.sh` lines 45, 51–52, 69–71 creates transformed all-ones coverage | Retain coverage-count image and all-frame common coverage mask; neither is a brain mask | None |
| Provenance | Reproducibility principle | Runtime/config/input hashes required | Dynamic branch must use comparable provenance | Installed paths and commit are available in frozen image | Full hashes, commands, versions, logs, status, validation | Project is not a Git repository |
| No-GDC label | Not equivalent to official pipeline | Every path/report must say non-parity | Dynamic branch carries same label | Generic supports `gdcoeffs=NONE` | `HCP-STYLE BASELINE / NO-GDC / NON-PARITY` | None |
| Parity label | Official pipeline includes GDC | Fail closed without authorized Siemens file | Both branches must match GDC | Installed GDC path accepts a coefficient file | Parity configuration exists but cannot render or execute | Authorized file absent |

## Frozen full SHA-256 values

```text
QuNex SIF
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34

/opt/HCP/HCPpipelines/fMRIVolume/GenericfMRIVolumeProcessingPipeline.sh
1a4dc8c9928d5c04fe638cba0570d33ff7f66cacd124fd3e971d4f972cc08547

/opt/HCP/HCPpipelines/fMRIVolume/scripts/MotionCorrection.sh
5a8a39fcd77219cbcea2c496ee96dffbb5c3e44f1edd946546a3666c50a08bcb

/opt/HCP/HCPpipelines/global/scripts/mcflirt.sh
76a7dca4ea95122a6f0a0442ea0f7fb31fe2cc3162aa530c8ec52d4d041e2a0d

/opt/HCP/HCPpipelines/global/scripts/mcflirt_acc.sh
146187c008da2358c05f67e89cd14b9d6c343bc5ca0b75ce5bb30cbf981f014a

Gate E configuration contract
4c240e122f2cbe649d4b4ebb8dae31fd81ac539a6eb24fb18ed9e6602cfb8eae

Gate E configuration file
d96df04435774c7454f0c39093f606e3cec9942aceed9e06cfb1793dc75a7dab

Gate E host wrapper
bc9b4050bee90727ac96bff0e7ab8a587c7c743a87e48d401ecdafd78ff35480

Gate E container runner
7e343996334f5ae52a23ca76607c9acc92ba72489897032218dc3936f8f45ae2

Glasser 2013 source paper
567901babdff7d2a7d18c708fb927c5fb62caafeccd55d3a325e19fc30516481

Extended roadmap used for the decision
9589c7a8b9b00329b6bf7b8045bbd51036cedf6b3ca48ab1a2adc8cf3027bbae

Dynamic MCICA method document used for the decision
30a2d7fce0a4761cdf7f95741769c233001215d2e2c954f905114e33a8802716
```
