# Selected QuNex Runtime

The selected candidate runtime is installed and functionally validated:

- image: `qunex_suite-1.4.3.sif`
- size: `19527876608` bytes
- SHA-256:
  `af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34`
- QuNex: 1.4.3
- FSL: 6.0.7.19
- FreeSurfer: 6.0.0
- Workbench: 2.1.0
- Python: 3.12.11
- HCP Pipelines: `Post-v5.0.0-2463d59`

The functional validator passes for core executables, FIX,
`convert_fix_model`, and both required PyFIX models.

Every future QuNex launch must:

1. source `../config/qunex_runtime_env.sh` inside the container so
   `FSL_FIXDIR=/opt/fsl/fsl/bin`;
2. bind the host FreeSurfer license read-only:

   ```text
   /scratch/earasteh/Datasets/HCP_YA_2025/resources/licenses/freesurfer/license.txt
     -> /opt/freesurfer/freesurfer/license.txt:ro
   ```

3. preserve `FS_LICENSE=/opt/freesurfer/freesurfer/license.txt`;
4. record the image hash and runtime versions in run provenance.

The older `--env_status` report can display a blank `FSL_FIXDIR`; the
functional validation after `--bash_post` is authoritative for this override.

The image is a selected candidate runtime, but this alone does not make the
scientific comparison ready. Extracted data, baseline configuration, matrix
adapter, initializer, harness, metrics, and an authorized smoke-test
configuration remain separate gates.

Authoritative roadmap:
`../../Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md`.
