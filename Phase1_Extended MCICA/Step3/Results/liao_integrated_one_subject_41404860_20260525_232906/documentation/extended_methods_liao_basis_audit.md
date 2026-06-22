# Step3 Extended-Method Liao PCA/Eigenbasis Audit

Step3 separates the Rui Liao dense PCA/eigenimage basis from the older Step2 raw transformed-copy basis. A method is marked as using the Liao basis only when its code consumes PCA/eigenimage rows generated from the dense rotated/shifted pool. Seed-only methods do not themselves use the PCA basis; they only start from a parameter estimate derived from a Liao-basis method.

| Method | Uses discrete basis? | Current basis source | Raw transformed copies or PCA/eigenbasis? | Can use Liao basis? | Step3 variant implemented? |
|---|---|---|---|---|---|
| Baseline MCICA legacy | Yes | `build_basis_from_corrupted` Step2 movement candidates | Raw transformed copies | Yes, but kept as historical comparator | `baseline_mcica_legacy` |
| Baseline MCICA Liao PCA | Yes | `mcica.liao_basis` dense shifted/rotated pool | PCA/eigenbasis | Yes | `baseline_mcica_liao_pca` |
| Flow MCICA | Yes | Caller-provided basis matrix | Legacy raw or Liao PCA/eigenbasis | Yes, with weighted-sum reconstruction for PCA rows | `flow_mcica_legacy`, `flow_mcica_liao_pca` |
| Amortized MCICA current | Yes | Training-time fixed legacy basis and current features | Raw transformed copies | Requires retraining for a Liao basis dimension/distribution | `amortized_current_legacy` documented; Liao PCA requires retraining |
| Amortized MCICA expanded | Yes | Training-time fixed legacy basis and expanded features | Raw transformed copies | Requires retraining for a Liao basis dimension/distribution | `amortized_expanded_legacy` documented; Liao PCA requires retraining |
| Adaptive Basis MCICA static | Yes | Adaptive candidate cloud | Legacy raw or Liao PCA/eigenbasis | Yes | `adaptive_static_legacy`, `adaptive_static_liao_pca` |
| Adaptive Basis MCICA iterative | Yes | Iteratively sampled transform cloud | Raw transformed copies | Not directly without redesign; can accept Liao-derived seed only | Documented as seed-only/not direct PCA |
| Adaptive Direct Refine | No weighted image basis | Continuous transform optimization initialized by a seed | Direct transform refine | Liao can only provide seed | `adaptive_direct_refine_legacy_seed`, `adaptive_direct_refine_liao_seed` |
| Adaptive Hybrid | Yes for seed stage, then direct refine | Iterative transform cloud plus direct refine | Raw transformed copies plus direct transform | Liao can provide seed; not PCA inside direct refine | `adaptive_hybrid_legacy`, `adaptive_hybrid_liao_seed` |
| Dynamic Recomputed-Basis MCICA / DRB | Yes | Local transform cloud around seed | Raw transformed copies | Liao can provide seed; direct PCA replacement deferred | `drb_legacy`, `drb_liao_seed` when `--run-drb` is enabled |
| FSL MCFLIRT | No | FSL continuous registration/resampling | Not applicable | No; comparator only | `fsl_mcflirt_default` if FSL is available |

Important report rule: “Liao seed” means a method was initialized from the Liao PCA baseline’s diagnostic parameter estimate. It does not mean the downstream direct optimizer or DRB local cloud is itself using the PCA/eigenimage basis.
