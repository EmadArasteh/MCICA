# MCICA Report Revision Changelog

## Sections rewritten
- Added notation-and-symbols section with explicit definitions, shapes, and role types.
- Reorganized methodology for Baseline/Amortized/Flow/Adaptive methods into intuition -> IO -> math -> pipeline -> optimization -> reconstruction -> tradeoffs.
- Expanded synthetic-evaluation section with implementation-exact corruption and metric details.
- Added hyperparameter appendix extracted from method configs.

## Figures added/replaced
- Added new main methodology multi-panel figure (A-G) with slice thumbnails and explicit data flow.
- Added synthetic motion intuition figure (translation/rotation/combined with mismatch overlays).
- Added motion-severity figure with amplitude/power/affected-voxel summaries from the exact rigid displacement field.
- Added method-vs-motion-strength figure showing how quality changes across low/medium/high synthetic motion.
- Added representative 6-DoF basis-resolution figure and table for baseline versus adaptive candidate pools.
- Added metric interpretation figure (formulas, better-directions, implementation notes).
- Upgraded training figures with start/final/delta context and aggregate interpretation.

## Symbol definitions added
- Added explicit definitions for vt, vclean, vcorr, R, B, p, p_theta, W, f_theta, f_psi, x_t, delta, delta^{-1}, mu, sigma, I_max, H(.), J_MCICA, c1/c2, t_run, N_v/K/M.

## Hyperparameter details added
- BaselineMCICAConfig defaults and joint Eq.11-13 optimizer controls.
- AmortizedConfig architecture/training controls and feature dimensionality.
- FlowConfig architecture/training controls.
- AdaptiveBasisConfig coarse/top-k/local refinement settings.
- CEMConfig optimization settings for adaptive search.
