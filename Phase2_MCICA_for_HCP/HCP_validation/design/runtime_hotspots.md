# Dynamic Method B Runtime Hotspots

Updated: `2026-06-19`

The pipeline must profile these stages independently:

1. NIfTI frame loading.
2. Gate H principal-axes initialization.
3. Adaptive Direct Refine.
4. Local quadratic construction.
5. Confidence-adaptive lambda calculation.
6. Sparse IRLS trajectory solve.
7. Gate G matrix conversion/export.
8. Gate I transform composition and one final resampling.
9. Gate J metrics and QC.

Expected dominant costs are Adaptive Direct Refine, local finite-difference
quadratics, and final resampling. Gate H avoids a full per-frame Liao PCA
optimization, which would otherwise require hundreds of candidate
interpolations plus a joint optimization for every frame.

No optimization may alter frozen scientific settings without a dated
amendment and renewed synthetic validation.

