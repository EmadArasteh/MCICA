# Gate E Motion-Method Decision

Decision date: `2026-06-19`

## Decision

The primary Gate E method is:

```text
historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity
```

Description:

> Historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline,
> reproduced using the installed official HCP/FSL implementation under
> an explicit no-GDC, non-parity configuration.

MCFLIRT is not a second primary baseline. It remains an unselected future
sensitivity option.

## Evidence

### Glasser 2013

Glasser et al., PDF page 18, describes motion correction as six-degree-of-
freedom FLIRT registration of each frame to the single-band reference. The
same section states that motion is combined with later distortion and
registration transforms for one final spline interpolation.

Paper SHA-256:

```text
567901babdff7d2a7d18c708fb927c5fb62caafeccd55d3a325e19fc30516481
```

### Installed HCP implementation

The selected QuNex image contains HCP Pipelines
`Post-v5.0.0-2463d59`, commit:

```text
2463d59492a4552874f94a318358614b44cce5bc
```

`GenericfMRIVolumeProcessingPipeline.sh` accepts both `MCFLIRT` and `FLIRT`
and currently defaults to `MCFLIRT` (lines 68–70). Its own example batch
script explicitly records that 3T HCP-YA used `FLIRT`, while MCFLIRT is now
recommended (v5.0.0 example lines 257–260).

`MotionCorrection.sh` lines 101–108 dispatch:

```text
MCFLIRT -> global/scripts/mcflirt.sh
FLIRT   -> global/scripts/mcflirt_acc.sh
```

The FLIRT path runs one registration per frame with:

```text
-nosearch -dof 6 -paddingsize 1
```

It does not explicitly set registration cost or temporary output
interpolation. Under frozen FSL `6.0.7.19`, the inherited defaults are
correlation ratio and trilinear interpolation.

### HCP-YA delivered-output evidence

The acquired recommended packages contain the original run-level movement
files and SBRefs dated April 2014. They contain no saved command or matrix
provenance that identifies the executable directly. The installed HCP
example scripts resolve the ambiguity by explicitly stating that 3T HCP-YA
processing used FLIRT.

## Frozen interpretation

- Each run uses its own raw run and its own run-specific SBRef.
- No `--fmriref` cross-run reference is used.
- `fMRIReferenceReg_argument: linear` is supplied only because
  `MotionCorrection.sh` has that positional interface.
- `fMRIReferenceReg_effective_role: NOT_APPLICABLE`.
- GDC is explicitly disabled for this non-parity sensitivity configuration.
- The temporary FLIRT-resampled series is an implementation intermediate,
  not a scientific output.
- Gate I will later apply the matched final transform chain to original raw
  frames.

## Remaining uncertainty

No unresolved choice blocks Gate E. Whether MCFLIRT is useful as a later
sensitivity analysis remains outside Gate E.

