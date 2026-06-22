
## Liao diagnostics runtime reductions
- MCICA/PCA sweep mode was `all`; LMS/PCA Fig. 10-style diagnostics were run for every displacement.
- MCICA/PCA joint steps were `600`; paper-faithful default target is 600 when runtime permits.
- Component-sweep MCICA was not enabled; LMS/PCA component sweep was run for all configured k values.

## DRB variants
- `drb_legacy` and `drb_liao_seed` were deferred in the default one-subject run. Enable `--run-drb` for the slower diagnostic.
