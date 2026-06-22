# MCICA Step 2 Liao-Faithful Baseline Repair (20260521_162556)

## Abstract / overview

This timestamped branch adds `baseline_mcica_liao` beside the historical `baseline_mcica`. The purpose is not to make MCICA beat the oracle inverse-motion control; it is to test whether the old baseline was underpowered as a reproduction of the dense PCA/eigenimage MCICA recipe and whether Adaptive Direct Refine / Hybrid remain the strongest practical methods once a more paper-faithful baseline is present.

## What changed

- Historical `baseline_mcica` is preserved unchanged as a legacy comparator.
- New `baseline_mcica_liao` builds a dense transformed-copy pool from the gross-aligned corrupted target, PCA-reduces the pool to eigenimages, reconstructs `mean_pool + p^T basis`, uses `p_constraint=unit_l2` by default, and disables global intensity rescaling by default.
- Diagnostic ablations cover PCA component count, objective voxel budget, optimization steps, weight constraints, basis sources, transform direction, reference contamination, oracle-candidate inclusion, and oracle-LMS representability.
- Extended method basis diagnostics document whether Liao dense PCA basis helps adaptive static, flow, amortized, and DRB-style families in a synthetic smoke setting.

## Code audit conclusion

The audit at `/scratch/earasteh/MCICA/Step 2/Results/integrated_final/documentation/liao_baseline_code_audit.md` found that the current historical baseline discards the runner-provided basis matrix, builds a smaller raw transformed-copy basis internally, uses unit-L2/nonnegative projection rather than simplex, and applies optional global mean/std rescaling. It does not use PCA/eigenimage basis for final reconstruction. Therefore the new `baseline_mcica_liao` row is required for an honest paper-faithful diagnostic; the old row should be labelled legacy in interpretation.

## Diagnostic tables

### Synthetic controls
|setting|SSIM|MAE|MSE|
|---|---|---|---|
|corrupted|0.9602269530296326|0.026369988918304443|0.0011950902407988906|
|oracle_inverse|0.9577625393867493|0.007949655875563622|0.0005033633788116276|


### Oracle-LMS sanity
|method|SSIM|MAE|MSE|n_pool|n_pca_components|
|---|---|---|---|---|---|
|corrupted|0.9735509753227234|0.015780700370669365|0.0004521968076005578|250|40|
|oracle_inverse|0.9686930179595947|0.004082562401890755|0.00017545971786603332|250|40|
|liao_lms_without_oracle_candidate|0.9755080938339233|0.005013598594814539|0.0001411271223332733|250|40|
|liao_lms_with_oracle_candidate|0.9754279851913452|0.004776921588927507|0.00014021503739058971|250|40|
|liao_mcica|0.9752663969993591|0.0051197474822402|0.00014325144002214074|250|40|


### PCA component sweep
|setting|SSIM|MAE|n_pool|n_pca_components|pca_variance_explained|
|---|---|---|---|---|---|
|k8|0.9694889783859253|0.009743185713887215|54|8|0.9689019093738764|
|k16|0.9674279093742371|0.009883648715913296|54|16|0.9865302775481795|
|k32|0.9668879508972168|0.010039134882390499|54|32|0.9976264780538855|
|k64|0.9644708037376404|0.011207886040210724|54|54|1.0000000000000002|


### Weight constraint ablation
|setting|SSIM|MAE|p_constraint|p_l2_norm|p_sum|
|---|---|---|---|---|---|
|unit_l2|0.9666430950164795|0.012413164600729942|unit_l2|0.9999999403953552|0.3295411169528961|
|unit_l2_nonnegative|0.9655731916427612|0.010489460080862045|unit_l2_nonnegative|1.0|3.353888750076294|
|simplex|0.9698489904403687|0.010493478737771511|simplex|0.9877492785453796|1.0|
|softmax|0.9648647904396057|0.01064295694231987|softmax|0.18257419764995575|1.000000238418579|


### Basis source and transform-direction ablations
|setting|SSIM|MAE|basis_source|
|---|---|---|---|
|gross_aligned_target|0.96816086769104|0.010860825888812542|gross_aligned_target|
|corrupted_target|0.9577444195747375|0.02602546662092209|corrupted_target|
|reference_mean|0.9910163879394531|0.004435504321008921|reference_mean|

|setting|SSIM|MAE|basis_transform_direction|
|---|---|---|---|
|correction|0.9668030738830566|0.011294770054519176|correction|
|forward|0.9231728911399841|0.04338176175951958|forward|
|inverse|0.9237447381019592|0.043106552213430405|inverse|


### Reference contamination ablation
|setting|SSIM|MAE|objective_best|
|---|---|---|---|
|same_run_medoid_like|0.9673826098442078|0.01101476326584816|-5.395019353462786|
|low_activation_frames|0.9666552543640137|0.010385042056441307|-5.39488828025835|
|task_contaminated_refs|0.9686205387115479|0.009810999035835266|-5.436181782941893|


### Smoke/full benchmark summary if available
|method|n|SSIM_mean|PSNR_mean|MSE_mean|ParamL2_mean|rhoC_mean|AttenC_mean|FNm_mean|
|---|---|---|---|---|---|---|---|---|
|adaptive_direct_refine|2|0.8771|27.8080|9279.4712|0.6216|NA|-2.4199|NA|
|baseline_mcica|2|0.7331|23.4810|24754.6172|2.3668|NA|2.3982|NA|
|baseline_mcica_liao|2|0.8512|26.8478|11121.7539|0.6121|NA|-3.8264|NA|
|corrupted|2|0.7331|23.4810|24754.6172|2.3668|NA|2.3982|NA|
|oracle_motion|2|0.9649|33.2678|2468.8970|0.0000|NA|0.8291|NA|


## Does the Liao-faithful basis help only Baseline MCICA, or also the extended methods?

|method|method_family|basis_mode|SSIM|MAE|runtime_sec|n_basis|
|---|---|---|---|---|---|---|
|corrupted|control|none|0.9592546224594116|0.025307271629571915|0.0||
|oracle_motion|control|stored_inverse|0.9414054751396179|0.010941831395030022|0.0||
|adaptive_static_legacy|adaptive_static|legacy|0.9634469151496887|0.012775189243257046|0.3931868076324463|7|
|adaptive_static_liao_dense_pca|adaptive_static|liao_dense_pca|0.950791597366333|0.014677121303975582|1.7161712646484375|16|
|flow_legacy|flow|legacy|0.9460340142250061|0.02115464210510254|8.373173713684082|16|
|flow_liao_dense_pca|flow|liao_dense_pca|0.9502754211425781|0.014547177590429783|2.4972031116485596|24|
|amortized_current_legacy|amortized_current|legacy|0.9569645524024963|0.015761448070406914|0.5112934112548828|16|
|amortized_current_liao_dense_pca|amortized_current|liao_dense_pca|0.950343132019043|0.014524462632834911|0.2898523807525635|24|
|drb_legacy|dynamic_recomputed_basis|legacy|0.9553265571594238|0.021777581423521042|0.2509431838989258|24|
|drb_liao_seed_diagnostic|dynamic_recomputed_basis|liao_dense_pca_seed_diagnostic|0.949910581111908|0.013417132198810577|0.07944250106811523|24|


This extended-method table is a smoke diagnostic rather than a final benchmark. It makes basis-mode behavior explicit: legacy transformed-copy methods remain the continuity baseline, while `liao_dense_pca` and `oracle_included_diagnostic` are ablation modes. PCA eigenimage rows are not always physical transform candidates, so transform-parameter errors from those rows should be interpreted cautiously.

## Interpretation to preserve

Oracle inverse motion remains a simulator-specific upper bound because it uses stored true inverse rigid parameters. If Liao-LMS can approach the oracle while MCICA weights do not, the basis can represent the answer and the remaining gap points toward objective/optimizer/reference issues. If Liao-LMS also fails, the gap points toward basis coverage/PCA/reconstruction scaling. A method that beats oracle in voxelwise error should not be described as physically superior motion recovery; it may reflect interpolation smoothing or basis averaging.

## Figures generated

- `figures/oracle_lms_sanity.png`
- `figures/pca_component_sweep.png`
- `figures/voxel_budget_sweep.png`
- `figures/optimization_step_sweep.png`
- `figures/constraint_ablation.png`
- `figures/basis_source_ablation.png`
- `figures/transform_direction_ablation.png`
- `figures/reference_contamination_ablation.png`
- `extended_method_basis_ablation/figures/extended_method_basis_ablation.png`

## Next step

After the local smoke benchmark validates `baseline_mcica_liao`, submit the full 10-subject low-motion run with current methods plus `baseline_mcica_liao`. Figure 75 high-motion stress should be rerun later only if the low-motion Liao baseline is stable and the report should keep low-motion and high-motion rankings separate.
