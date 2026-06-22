# Step5 Combined MCICA — Inspection Notes

Generated: 2026-06-11. Read-only inspection of Step3 and Step4 before Step5 implementation.

---

## 1. Report summaries (from PDF text extraction)

### Step3 — Real fMRI MCICA (`latest_step3_liao_final_report.pdf`)

- **Scope:** One-subject (sub-xp101) long-form report on ds002336 motor-localizer BOLD with synthetic rigid-motion corruption and activation overlay.
- **Methods:** Baseline MCICA (legacy raw + Liao PCA/eigenbasis), Flow MCICA, Adaptive Static, Adaptive Direct Refine, Adaptive Hybrid, oracle inverse, FSL MCFLIRT; LMS/PCA diagnostics labeled non-deployable.
- **Metrics:** SSIM/PSNR/MAE vs clean reference, activation preservation (estimated), MI (64-bin, mask, fixed reference TP), Fig.10/11 motion/PCA sweeps, FC distribution (Wasserstein to truth), variance scatter, robustness (multi-timepoint, reference corruption).
- **Key conclusions (from saved metrics, one subject):** Adaptive Direct Refine and Adaptive Hybrid (Liao seed) achieve highest SSIM (~0.95) and lowest deployable FC Wasserstein (~0.032) vs baseline Liao PCA (SSIM ~0.85, Wasserstein ~0.072). Flow and legacy baseline underperform on image fidelity and FC preservation.
- **Limitations stated:** One-subject exploratory FC; activation metrics on real data use estimated (not known) activation.

### Step4 — Synthetic BrainWeb MCICA (`latest_step4_synthetic_liao_final_report.pdf`)

- **Scope:** One-subject (sub-bw01 ↔ sub-xp101) BrainWeb anatomical synthetic motorloc BOLD.
- **Ground truth:** Known clean volume, known injected activation, known motion parameters.
- **Methods:** Same family as Step3; BrainWeb-specific data loading via `synthetic_dataset_utils.py`.
- **Additional metrics:** Voxel-intensity error vs known clean volume; activation preservation vs known injected activation (GLM β-map correlation, cluster metrics).
- **§6.6 PCA sweep:** LMS/oracle floor vs PCA component count; oracle-candidate inclusion control.
- **Key conclusions:** On sub-bw01 (6 timepoints in saved run), adaptive methods show mixed FC ranking; image metrics favor adaptive direct refine (legacy seed) on this short series. Full-series FC recommended for stable FC conclusions.

---

## 2. Script → outputs map

| Script | Computes | Outputs (files + figure refs) |
|--------|----------|-------------------------------|
| `run_liao_fig10_fig11_diagnostics.py` | Fig.10 translation/rotation sweeps; PCA component sweep; Fig.11 voxel errors; oracle inclusion | `liao_fig10_*_sweep.csv`, `liao_pca_component_sweep.csv`, `pca_sweep_rank_audit.csv`, `oracle_candidate_inclusion.csv`, figures L1–L7 |
| `run_step3_one_subject_benchmark.py` | Core method benchmark, FC, activation, variance | `one_subject_case_metrics.csv`, `one_subject_method_summary.csv`, `fc_distribution_summary.csv`, `activation_preservation_summary.csv`, figures M1–M6 |
| `run_liao_fig11_fig15_validation.py` | Fig.11 frame×motion validation; Fig.15 MI; robustness panels | `liao_fig11_frame_motion_method_summary.csv`, `liao_fig15_*_mi.csv`, `multi_timepoint_motion_summary.csv`, `reference_corruption_robustness.csv` |
| `generate_visual_overlay_figures.py` | Residual overlays | `figure2_motion_intuition.png`, `figure13_residual_examples.png` |
| `generate_step3_longform_final_report.py` / Step4 analog | Final PDF assembly | `Report/latest_*_final_report.pdf` |
| `run_benchmark_v2.py` (legacy, not Liao pipeline) | Full v2 incl. amortized | Subject-level v2 metrics |

Step3 scripts live under `/scratch/earasteh/MCICA/Step3/Code/scripts/`. Step4 duplicates them plus `synthetic_dataset_utils.py` and Step4 report generators.

---

## 3. Empirical selection of best adaptive/refinement method

Ranking deployable adaptive variants using **saved Step3 metrics** (sub-xp101, 163 timepoints, full FC):

### FC preservation (priority 1 — lower Wasserstein = better)

| Method | Wasserstein ↓ | FC std | mean_abs_fc | SSIM | PSNR | MAE |
|--------|---------------|--------|-------------|------|------|-----|
| **adaptive_direct_refine_liao_seed** | **0.03218** | 0.1586 | 0.1323 | 0.9496 | 29.83 | 26.92 |
| adaptive_hybrid_liao_seed | 0.03235 | 0.1583 | 0.1320 | 0.9497 | 29.83 | 26.89 |
| adaptive_direct_refine_legacy_seed | 0.03251 | 0.1581 | 0.1320 | **0.9497** | **29.85** | 26.94 |
| adaptive_hybrid_legacy | 0.03241 | 0.1582 | 0.1320 | 0.9497 | 29.85 | 26.95 |
| baseline_mcica_liao_pca | 0.07203 | 0.2552 | 0.2252 | 0.8544 | 26.31 | 51.19 |
| oracle_inverse_motion (non-deployable) | 0.01213 | 0.1881 | 0.1521 | 0.9533 | 29.78 | 23.63 |

**Step4 saved metrics** (sub-bw01, 6 timepoints — unstable FC sample):

| Method | Wasserstein | SSIM | MAE |
|--------|-------------|------|-----|
| adaptive_direct_refine_legacy_seed | 0.3420 | 0.9096 | 56.57 |
| adaptive_hybrid_liao_seed | 0.3431 | 0.9055 | 58.38 |
| adaptive_direct_refine_liao_seed | 0.3859 | 0.8813 | 65.37 |

FC and image metrics **disagree slightly** between legacy and Liao seeds on Step4 short series; on Step3 full series they are nearly tied.

### **Selected representative for Step5: `adaptive_direct_refine_liao_seed`**

**Justification:** Lowest FC Wasserstein on real data (primary criterion); uses Liao-PCA baseline seed (aligned with primary baseline); SSIM/PSNR within 0.0001 of legacy seed. Hybrid adds runtime (~4×) with negligible FC/image gain on Step3 numbers.

---

## 4. Method locations and amortized status

| Method | Implementation | Deployable? |
|--------|----------------|-------------|
| Baseline MCICA (Liao PCA) | `mcica/methods/baseline_mcica_liao.py` → `run_baseline_mcica_liao()` | Yes |
| Flow MCICA (Liao PCA) | `mcica/methods/flow_mcica.py` → `run_flow_mcica()` | Yes |
| Adaptive Direct Refine | `mcica/methods/direct_theta_refine.py` → `run_direct_theta_refine()` | Yes |
| Oracle inverse / LMS-PCA | `liao_basis.py`, diagnostics scripts | **No** (uses truth) |
| **Amortized MCICA** | `mcica/methods/amortized_mcica.py`, `run_benchmark_v2.py` | Yes (after training) |

### Amortized method status: **NOT in Liao Step3/Step4 pipeline**

- Code exists (`amortized_current`, `amortized_expanded`) in shared `mcica` library and `run_benchmark_v2.py`.
- Documented in `extended_methods_liao_basis_audit.*` as **legacy-basis only; requires retraining** for Liao PCA.
- **Not run** in `run_step3_one_subject_benchmark.py` or Step3/Step4 shell launchers.
- **Step5 action:** Excluded from default four-method set; flagged for user clarification. No placeholder numbers will be produced.

---

## 5. Figure 30 (FC distribution) identification

| Report | Figure # | Caption / content |
|--------|----------|-------------------|
| **Step3** (latest) | **Figure 30** | "Exploratory FC distribution across method outputs." Source: `M6_fc_distribution_exploratory.png` |
| **Step4** (latest) | **Figure 22** | Same caption: "Exploratory FC distribution across method outputs." Same source figure name. |

**Robustness figures (separate):**
- Step3: Figure 36 — "Reference corruption robustness for Baseline MCICA (Liao PCA/eigenbasis)"; multi-timepoint panels in §12.
- Step4: §15 "Robustness and Harshness Panels" — analogous content, different numbering.

Step5 will reproduce FC distribution (M6 analog) and robustness panels for **both datasets**, including robustness for the **adaptive method** (gap in prior reports).

---

## 6. Available subjects and runs

### Real data — `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs`

| Subject | Runs |
|---------|------|
| sub-xp101 … sub-xp110 | 1 task-motorloc BOLD run each (`*_task-motorloc_bold.nii.gz`) |

**Count: 10 subjects, 10 runs.**

### Synthetic BrainWeb — `/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs`

| Subject | Maps to real ID |
|---------|-----------------|
| sub-bw01 … sub-bw10 | sub-xp101 … sub-xp110 |

**Count: 10 subjects, 10 runs.**

---

## 7. Verified input paths

| Path | Status |
|------|--------|
| `/scratch/earasteh/MCICA/Step3` | exists |
| `/scratch/earasteh/MCICA/Step4_Syntehtic` | exists (note spelling) |
| `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs` | exists, 10 subjects |
| `/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs` | exists, 10 subjects |
