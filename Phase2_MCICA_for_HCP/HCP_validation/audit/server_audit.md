# Phase 2 Server Audit

Audit date: 2026-06-18; data/runtime readiness addendum: 2026-06-19

## Compute and scheduler

- OS: AlmaLinux 9.7, Linux 5.14.
- Login host: 64 logical AMD EPYC CPUs and 377 GiB RAM.
- Scheduler: Slurm 24.11.6.
- GPU verification: job `44953463` completed on an NVIDIA H100 80 GB HBM3
  MIG 1g.10gb device.
- PyTorch 2.11.0, CUDA build 12.9: `cuda_available=True` on the GPU node.
- Slurm array maximum reported by the controller: 10,000.

## Storage

- `/scratch` available during final audit: approximately 17 TiB.
- Phase 2 staged software, templates, and audit artifacts: approximately 2.9 GiB.
- HCP-YA staging contains ten selected-subject ZIP archives and ten BALSA MD5
  sidecars, plus extraction/merge manifests and checksums.
- All ten archive MD5 checks pass. Two subject trees are present
  (approximately 21 GB and 20 GB).
- Collision-safe extraction and StructuralRecommended merge completed with
  zero conflicts.
- Strict core subject validation passes 42/42; supplemental all-run validation
  passes 8/8 run units.

## Working software

- Selected QuNex 1.4.3 container, SHA-256
  `af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34`.
- Container-functional HCP Pipelines `Post-v5.0.0-2463d59`, FSL 6.0.7.19,
  FreeSurfer 6.0.0, Workbench 2.1.0, Python 3.12.11, FIX,
  `convert_fix_model`, and both selected PyFIX models.
- FreeSurfer license bind/readability validation passed at the required
  read-only container path.
- HCP Pipelines v5.0.0, commit
  `b97bfeafc20acdbac3b26c2d04e19b031b525c35`.
- FSL 6.0.7.20 module with all required commands and Slurm `fsl_sub`.
- Connectome Workbench 2.0.1.
- AFNI 26.0.09.
- Apptainer 1.4.5.
- HCP gradunwarp 1.2.3.
- Dedicated Python 3.11.5 environment with all roadmap packages.
- Smith 2009 RSN templates and HCP pyfix models.

## Hard gaps

- The proprietary Connectome Skyra gradient coefficient file is not present.
- The HCP-style baseline wrapper/configuration is not frozen.
- The Dynamic-to-HCP/FSL matrix adapter and initializer are not frozen.
- The eight-run comparison harness, one-resampling implementation, executable
  metrics, and acceptance tests are not implemented.

Host module-version differences are no longer production blockers because the
selected QuNex image supplies the runtime. Host FSL/FreeSurfer modules must
not be mixed into container runs.

## Verification evidence

- `environment_verification.json`
- `logs/clean_shell_environment_check.log`
- `logs/hcppipelines_show_version.log`
- `logs/gpu_verify_44953463.log`
- `reports/data_validation.md`
- `reports/archive_validation.md`
