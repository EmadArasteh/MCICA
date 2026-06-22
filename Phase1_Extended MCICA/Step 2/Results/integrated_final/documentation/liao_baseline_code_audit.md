# Liao-faithful Baseline MCICA Code Audit

Generated: 2026-05-21

## Paper/source audit scope

- Local Step 2 references inspected: `reference_v1/mcica_multisubject_extended_report.pdf`, `reference_v1/mcica_multisubject_extended_summary.json`.
- External metadata checked: PubMed record for Liao/McKeown/Krolik 2006 (`https://pubmed.ncbi.nlm.nih.gov/16676336/`), Duke Scholars record for TMI MCICA 2005 (`https://scholars.duke.edu/display/pub687250`), and Duke Scholars record for extended MCICA MICCAI/LNCS 2005 (`https://scholars.duke.edu/individual/pub687242`). Full equation-level text was not locally available in machine-readable form, so the implementation treats the unit-length/unit-L2 motion-compensation vector constraint as the paper-faithful default unless a later full-text check proves otherwise. The convex simplex constraint is retained only as a diagnostic ablation.

## 1. Historical baseline implementation

### 1.1 Basis and PCA

- `Code/mcica/synthetic.py:479` defines `build_basis_from_corrupted`, described as paper-style basis construction with principal-axes prealignment.
- `Code/mcica/synthetic.py:502` estimates gross principal-axes alignment from corrupted target to mean reference.
- `Code/mcica/synthetic.py:514` builds a rotation/translation delta pool, composes it with the coarse alignment at `Code/mcica/synthetic.py:526`, then truncates/spreads to a fixed `n_basis` at `Code/mcica/synthetic.py:534`-`Code/mcica/synthetic.py:565`.
- `Code/mcica/synthetic.py:567` generates raw transformed-copy basis rows by applying each transform to the corrupted volume.
- `Code/run_benchmark_v2.py:3474` builds this shared raw transformed-copy basis once per target frame and passes it to methods.
- `Code/mcica/methods/baseline_mcica.py:385` defines `run_baseline_mcica`, but `Code/mcica/methods/baseline_mcica.py:397` immediately executes `del basis_matrix`. Therefore the historical baseline discards the runner-provided basis matrix.
- The historical baseline builds its own transform pool at `Code/mcica/methods/baseline_mcica.py:423`, selects candidates at `Code/mcica/methods/baseline_mcica.py:461`, and constructs raw transformed-copy rows at `Code/mcica/methods/baseline_mcica.py:473`.
- No PCA/eigenimage basis is used inside the historical baseline. `no_comps` controls movement-IC projection / objective dimensionality, not PCA eigenimages used for final reconstruction.
- Current integrated config `Results/integrated_final/configs/current/config_resolved.json` sets `n_basis=32`, while the historical baseline overrides use `no_basis=24`, `no_comps=10`, and `joint_steps=80`. Thus the current baseline is intentionally small and short-run compared with a dense Liao-style reproduction.

### 1.2 Weight constraint

- The historical optimizer initializes with L2 normalization at `Code/mcica/methods/baseline_mcica.py:313`.
- During joint updates it optionally clips weights nonnegative at `Code/mcica/methods/baseline_mcica.py:353` and projects to unit L2 at `Code/mcica/methods/baseline_mcica.py:355`.
- The Lagrange multiplier update penalizes `||p||_2^2 - 1` at `Code/mcica/methods/baseline_mcica.py:359`.
- Final weights are clipped nonnegative at `Code/mcica/methods/baseline_mcica.py:377` and L2-normalized at `Code/mcica/methods/baseline_mcica.py:379`.
- Conclusion: the current historical baseline is not simplex constrained. It is effectively unit-L2 with optional nonnegativity. The prior suggestion that simplex is Liao-faithful is not supported by this code audit and should be treated as a diagnostic ablation only.

### 1.3 Basis source and transform direction

- The runner basis source is the corrupted/moving target, gross prealigned to a mean reference through `build_basis_from_corrupted` (`Code/mcica/synthetic.py:491`-`Code/mcica/synthetic.py:496`).
- The historical baseline also applies chosen transforms directly to the corrupted target at `Code/mcica/methods/baseline_mcica.py:473`.
- Exact simulator inverse parameters are generated for oracle by `Code/mcica/synthetic.py:441` and by Step 2 activation simulation around `Code/run_benchmark_v2.py:3042`-`Code/run_benchmark_v2.py:3070`; practical methods receive corrupted/reference volumes and candidate transforms, not clean truth.
- `Code/run_benchmark_v2.py:3490` applies stored inverse parameters only in the `oracle_motion` branch.
- Historical baseline has a `use_inverse_basis_params` option (`Code/mcica/methods/baseline_mcica.py:68`) but the default is `False`; when enabled it uses small-angle inversion at `Code/mcica/methods/baseline_mcica.py:464`-`Code/mcica/methods/baseline_mcica.py:471`.
- Voxel translation and degree rotation conventions are centralized in `Code/mcica/transforms.py:64`-`Code/mcica/transforms.py:116` and applied by `Code/mcica/transforms.py:189`.

### 1.4 Voxel budget and convergence

- Historical baseline uses the runner objective voxel sample at `Code/run_benchmark_v2.py:3473`; current config sets `objective_voxel_mode=full_brain_mask` and `objective_voxels=0`, but the baseline optimizer has `joint_batch_voxels=8192` in the current resolved config.
- Default historical config in code has `joint_batch_voxels=2200` and `joint_steps=220` (`Code/mcica/methods/baseline_mcica.py:52`-`Code/mcica/methods/baseline_mcica.py:57`), but the current report config uses only `joint_steps=80`.
- Objective traces are recorded in `joint_meta` at `Code/mcica/methods/baseline_mcica.py:502`-`Code/mcica/methods/baseline_mcica.py:510`, but the main case CSV does not currently expose all trace diagnostics as dedicated columns.

### 1.5 Rescaling and activation preservation

- Historical baseline defaults to `apply_post_linear_rescale=True` and `rescale_mode="global_mean_std"` at `Code/mcica/methods/baseline_mcica.py:40`-`Code/mcica/methods/baseline_mcica.py:44`.
- The global mean/std remap is applied at `Code/mcica/methods/baseline_mcica.py:535`-`Code/mcica/methods/baseline_mcica.py:544`.
- This global remap can change activation amplitude because it rescales the whole corrected image to the corrupted distribution, so the Liao-faithful repair defaults to `rescale_mode="off"` and logs optional rescaling ablations.
- Activation preservation metrics are computed after all corrected outputs are stacked at `Code/run_benchmark_v2.py:3617`-`Code/run_benchmark_v2.py:3623`, using corrected-vs-clean trajectories and the synthetic activation cluster.

## 2. Extended transformed-copy method audit

| Method | Code | Basis form | Basis source | Transform direction | Weight constraint | Pool relation to Liao repair |
|---|---|---|---|---|---|---|
| Adaptive Basis MCICA static | `Code/mcica/methods/adaptive_basis_mcica.py:42`-`Code/mcica/methods/adaptive_basis_mcica.py:111` | Raw transformed copies | Corrupted target through `build_adaptive_basis` | Direct correction candidate applied to corrupted target | CEM simplex-like weights, then top-k normalized by `_sparsify_weights` | Own coarse-to-local pool, not dense PCA |
| Adaptive Iterative | `Code/mcica/methods/adaptive_iterative_mcica.py:41`-`Code/mcica/methods/adaptive_iterative_mcica.py:145` | Raw transformed copies per round | Corrupted target | Direct correction candidate applied to corrupted target | CEM simplex-like weights, top-k normalized | Own iterative sampled pool, not dense PCA |
| Adaptive Hybrid | `Code/mcica/methods/adaptive_iterative_mcica.py:148`-`Code/mcica/methods/adaptive_iterative_mcica.py:180` | Iterative raw basis only as seed, then direct continuous refine | Corrupted target/reference mean | Direct refine transform applied to corrupted target | Inherits iterative weights only for seed diagnostics; final is single transform | Not a PCA basis method |
| Flow MCICA | `Code/mcica/methods/flow_mcica.py:97`-`Code/mcica/methods/flow_mcica.py:188` | Uses runner-provided raw transformed-copy `basis_matrix` | Runner `build_basis_from_corrupted` | Usually param-transform reconstruction from weighted transform parameters | Softmax logits, top-k normalized | Shares legacy runner pool, not dense PCA |
| Amortized MCICA current/expanded | `Code/mcica/methods/amortized_mcica.py:45`-`Code/mcica/methods/amortized_mcica.py:217` | Uses runner-provided raw transformed-copy `basis_matrix` | Runner `build_basis_from_corrupted` | Usually param-transform reconstruction from weighted transform parameters | Neural softmax logits, top-k normalized | Shares legacy runner pool, not dense PCA; expanded features may use richer image features but not PCA eigenimage basis |
| Dynamic Recomputed-Basis MCICA / DRB | `Code/mcica/methods/dynamic_recomputed_basis.py:85`-`Code/mcica/methods/dynamic_recomputed_basis.py:220` | Local raw transformed cloud | Corrupted target around seed transform | Candidate transforms applied to corrupted target | Projected simplex / nonnegative normalized weights | Local dense recomputed raw pool, not PCA eigenimages |

## 3. Required repair implications

1. Add a new method `baseline_mcica_liao`; do not rewrite the historical `baseline_mcica` rows.
2. Use a dense Liao-style transformed-copy pool, then reduce it to PCA/eigenimages before the MCICA objective.
3. Treat `p_constraint="unit_l2"` as the paper-faithful default; keep `simplex`, `softmax`, and `unit_l2_nonnegative` as ablations.
4. Default basis source should remain the gross-aligned corrupted/moving target because both current code and local report descriptions use target-volume transformed copies rather than clean truth.
5. Default transform direction should be correction-direction transforms applied to the corrupted volume. Add forward/inverse direction ablations and an oracle-inclusion diagnostic to catch sign mistakes.
6. Extended methods should gain explicit `basis_mode` diagnostics rather than being silently replaced. Legacy behavior remains the default; `liao_dense_pca` and `oracle_included_diagnostic` are ablation modes only until validated.
