# Cursor task — build the Step5 combined MCICA analysis (real + synthetic)

You are implementing a new, clean, reproducible analysis pipeline that **combines and extends** two existing MCICA studies. You are an autonomous coding agent: plan, write code, run smoke tests, then launch the full job. Do **not** fabricate results, do **not** present old outputs as new, and ask before doing anything destructive.

---

## 0. Non‑negotiable guardrails (read first)

- **No hallucinated results.** Every number, table, and figure in the Step5 report and paper must be produced by Step5 code in this run, from data on disk. If you cannot compute something, write "not computed" — never invent a value.
- **Do not copy Step3/Step4 reports or saved outputs and present them as new Step5 findings.** Step5 must regenerate its own results. If you reuse a figure or file for reference, label it explicitly as "reproduced from Step3/Step4" with the source path; it does not count as a Step5 result.
- **Provenance everywhere.** Every results file and figure must record: which dataset, which subject(s), which method, which config, the git commit / script version, the input file path(s), and a content hash or timestamp. Add a check that fails loudly if a "Step5 result" file is actually a symlink/copy of a Step3/Step4 file.
- **Honesty over narrative.** If a metric is weak, noisy, inconsistent across subjects, or only defined for synthetic data, say so plainly in the report. Do not smooth over null or mixed results.
- **Synthetic‑only metrics must be labeled.** Some metrics require ground truth that only the synthetic dataset has. State clearly, per metric, whether it is available for (a) both datasets, or (b) synthetic only.
- **Reproducible + modular + logged.** Deterministic seeds, a single config object/file, small composable modules, and a full log per run under `logs/`.
- **Paths are literal.** Use the exact paths below, including the existing folder spelling `Step4_Syntehtic` (note: not "Synthetic"). Verify each path exists before using it; if a path is missing, stop and report it rather than guessing.

---

## 1. Inputs and context

Two existing analyses (do not modify them — read‑only):

- **Real fMRI MCICA** — `/scratch/earasteh/MCICA/Step3`
  - Report: `/scratch/earasteh/MCICA/Step3/Report/latest_step3_liao_final_report.pdf`
  - Real data root referenced by that report: `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs` (verify on disk).
- **Synthetic BrainWeb MCICA** — `/scratch/earasteh/MCICA/Step4_Syntehtic`
  - Report: `/scratch/earasteh/MCICA/Step4_Syntehtic/Report/latest_step4_synthetic_liao_final_report.pdf`
  - Synthetic data root referenced by that report: `/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs` (verify on disk). Note the BrainWeb subjects map onto real subject IDs (e.g. `sub-bw01` ↔ `sub-xp101`).

New analysis to create: **`/scratch/earasteh/MCICA/Step5_Combined`**

Both studies inject **synthetic rigid motion** onto frames and compare the corrected frame to a **clean pre‑motion reference**, so SSIM/PSNR/MAE‑vs‑clean and the known‑transform cubic‑inverse comparator exist for *both* datasets. The synthetic dataset additionally has a **known ground‑truth activation map and anatomy**, which the real dataset does not. Keep this distinction central.

---

## 2. Phase 1 — Inspect before writing any pipeline code

Before scaffolding Step5, produce `/scratch/earasteh/MCICA/Step5_Combined/INSPECTION_NOTES.md` containing:

1. A reading of both PDF reports (summarize methods, metrics, figures, and the stated conclusions). Read the PDFs (e.g. `pdftotext`/`pdfplumber`); do not rely on memory.
2. A map of the Step3 and Step4 code: for each script, what it computes and **which results/figures it produces**. Build a table: `script → outputs (files + figure numbers)`.
3. **Identify the best adaptive/refinement method empirically.** From the saved Step3 and Step4 metrics (not from prose), rank the adaptive/hybrid/refinement variants. Selection priority:
   1. **Functional‑connectivity distribution preservation** — primarily the Wasserstein distance between the corrected FC distribution and the truth/reference FC distribution (lower = better), plus FC std and mean‑abs FC closeness to truth.
   2. Then aggregate SSIM / PSNR / MAE‑vs‑clean.
   Report the ranking with the actual numbers. In the reports I have seen, `adaptive_direct_refine` and `adaptive_hybrid` (Liao‑seed and legacy‑seed) are the top performers on SSIM/PSNR/MAE and have the lowest FC dispersion among deployable methods — **but you must confirm this from the data and pick exactly one representative adaptive method.** If FC preservation and image‑quality disagree on the winner, say so and justify the choice.
4. **Locate each required method in the existing code** (see §4). For the **amortized method**: search the Step3/Step4 codebase for an amortized / amortised estimator (e.g. a learned model that predicts motion parameters or weights in a forward pass). **If no such method exists by that name, do not invent results** — record this in `INSPECTION_NOTES.md`, mark the amortized method as "not found in existing code," and either (a) flag it for the user to clarify, or (b) implement it only if a precise, documented definition is available, clearly labeling it as newly implemented.
5. **Identify "Figure 30" by content, not number.** Open the Step3 report and read the caption of Figure 30. In the version I reviewed it is the **exploratory functional‑connectivity distribution across method outputs**; its analog in the Step4 report is a different figure number with the same content. Record the exact caption/content and the matching figure in Step4. Also note the **subject‑level robustness** figures (multi‑timepoint / reference‑corruption panels) separately, since the paper references a robustness figure too.
6. Enumerate **all available subjects/runs** in both data roots (real subjects from Step3; synthetic subjects/runs from Step4), with counts.

Do not proceed to Phase 2 until this file is written.

---

## 3. Phase 2 — Scaffold the Step5 folder

Create:

```
/scratch/earasteh/MCICA/Step5_Combined/
├── Codes/                     # all Step5 source, modular
│   ├── config/                # one config (yaml/py) controlling everything
│   ├── io/                    # data loading, subject discovery, masks
│   ├── methods/               # baseline_mcica, flow, adaptive(best), amortized
│   ├── metrics/               # shared + synthetic-only metrics
│   ├── sweeps/                # basis/PCA sweep driver
│   ├── figures/               # figure generators (paired real/synthetic)
│   ├── report/                # report assembly (LaTeX/Markdown -> PDF)
│   └── paper/                 # 4-page paper assembly
├── Data/                      # symlinks/manifests to the two data roots (no copies of raw data)
├── Results/                   # Step5-generated metrics (csv/json), per dataset/subject/method
├── Figures/                   # Step5-generated figures
├── Report/                    # combined Step5 report (PDF + source)
├── Paper/                     # 4-page LaTeX paper (PDF + source)
├── logs/                      # one timestamped log per run
├── run_step5_combined.sh      # local/full runner
├── submit_step5_combined.sbatch  # SLURM runner (array over subjects/sweep settings)
├── INSPECTION_NOTES.md
└── README.md
```

Rules:
- `Data/` holds **symlinks and manifests**, never copies of raw imaging data.
- Reuse Step3/Step4 code by importing or adapting it into `Codes/`, but make Step5 self‑contained and runnable on its own. Refactor copied code into clean modules; remove smoke‑only shortcuts from the default path.
- A single config controls dataset roots, subject lists, method list, sweep grid, profile (`smoke` vs `full`), seeds, and output dirs.

---

## 4. Phase 3 — Methods to include (only these four)

Include **only the scientifically important methods**:

1. **Baseline MCICA** — the Liao PCA/eigenbasis Infomax estimator (the core benchmark; config like `liao_full_375_pca100`). Keep the legacy raw‑basis variant available but treat Liao‑PCA as the primary baseline.
2. **Flow‑based MCICA** — the normalizing‑flow objective variant. Handle its known failure modes gracefully (e.g. singular‑matrix errors seen in Step4): catch, log, mark "failed" for that subject/setting, and continue — never silently drop it or fake a value.
3. **Best adaptive/refinement method (exactly one)** — the single representative chosen in Phase 1 §3 (expected to be `adaptive_direct_refine` or `adaptive_hybrid`, but decided by FC‑preservation + image quality on the actual data). This is the method the whole study compares against the baseline.
4. **Amortized method** — include if found in the existing code (Phase 1 §4). If absent, follow the honesty rule there; do not produce placeholder numbers.

For each method, record whether it is deployable (uses only reference frames + objective) or a non‑deployable diagnostic/oracle (uses truth). Keep the **known‑transform cubic inverse** and an **oracle/LMS truth‑fitted** path available as comparators/ceilings, clearly labeled non‑deployable.

---

## 5. Phase 4 — Datasets and full‑subject execution

- Run on **all available real subjects** (Step3) and **all available synthetic subjects/runs** (Step4) discovered in Phase 1.
- The pipeline must be **built for full‑subject runs**, not a smoke subset. Provide a `--profile {smoke,full}` switch:
  - `smoke`: 1 real subject + 1 synthetic subject + 1 small sweep setting (for validation only).
  - `full`: every subject, full method set, full sweep grid.
- Default config must target `full`; smoke is opt‑in and clearly marked in outputs so smoke results are never mistaken for full results.

---

## 6. Phase 5 — Metrics

Implement the **same metrics already used in Step3/Step4** (reuse their definitions and estimators so results are comparable). Split into two clearly labeled groups.

**Available for BOTH datasets** (clean pre‑motion reference exists in both):
- SSIM, PSNR, MAE vs the clean reference.
- Mutual information before/after correction (Fig.15‑style: fixed reference frame, fixed‑bin histogram MI, brain mask — match the existing 64‑bin / clipping settings).
- Better‑than‑cubic voxelwise comparisons vs the known‑transform cubic inverse (global MAE win count and percent‑voxels‑better).
- Liao Fig.10 / Fig.11‑style motion and PCA sweeps and voxel‑index error tests.
- **Functional‑connectivity distribution preservation**: FC mean/std/mean‑abs, and Wasserstein distance of the corrected FC distribution to the truth/reference FC distribution (the headline FC metric).

**Synthetic ONLY** (requires known ground truth):
- Voxel‑intensity error against the known clean synthetic volume at full fidelity, and any anatomy‑level checks.
- Activation‑preservation against the **known injected activation** (GLM β‑map correlation, cluster correlation, percent activation retained, false outside‑cluster activation, β attenuation). On real data these can only be computed against an estimated (not known) activation — document that this is weaker and label it accordingly.

For every metric, the report must state which group it belongs to.

---

## 7. Phase 6 — Combined figures (paired real vs synthetic)

- For each major results section, show **one panel for synthetic and the corresponding panel for real**, side by side or clearly paired.
- **Reproduce the "Figure 30" analog (the exploratory FC distribution across method outputs)** separately for:
  - real fMRI data, and
  - synthetic BrainWeb data.
  Identify it by content (caption) per Phase 1 §5, not by number. If numbering differs between reports, match by content.
- Also reproduce, for both datasets: the overall method‑comparison summary (SSIM/PSNR/MAE), the MI summary, and a **subject‑level robustness** panel (multi‑timepoint and reference‑corruption), since the paper references robustness. **Run robustness for the adaptive method too**, not only the baseline (the prior reports only ran it for baseline MCICA — fix that gap).
- Keep figures legible and minimal; do not dump every appendix figure. Use consistent colors/labels across the real and synthetic panels.

---

## 8. Phase 7 — NEW analysis: basis‑function / PCA‑component sweep for baseline MCICA

**Goal:** demonstrate, on both datasets, that **enlarging baseline MCICA's basis pool or PCA‑component count does not let it catch up to the adaptive/refinement method.** This is a central new contribution — implement it carefully and report it honestly (including any setting where the baseline *does* approach the adaptive line).

Implement a systematic sweep:
- **Basis‑function (pool) sizes:** 75, 150, 300, 375, 500, 750, 1000.
- **PCA components:** sweep a consistent subset such as {20, 50, 100, 150, 200}, each capped at `min(pool_size, computationally_feasible)`. Keep consistent with the existing Step3/Step4 PCA settings (the existing default is pool ≈ 375, PCA = 100). Document the cap logic.

Two evaluation tracks per (pool, PCA) setting per dataset — **report both, and keep them distinct**:
1. **Deployable baseline MCICA (Infomax weight selection).** This is the real test: does the *deployable* estimator improve toward the adaptive method as the basis grows? Compute the full shared metric set (and synthetic‑only metrics on synthetic data) for each setting.
2. **Truth‑fitted oracle floor (LMS/PCA, uses ground truth).** This is the *representational ceiling* of the basis at each setting — the best any weight vector in that span could achieve. The existing Step4 §6.6 sweep already reports this LMS/oracle floor vs PCA count; extend it to the full grid and both datasets. Label it clearly as non‑deployable.

Also include the **oracle‑candidate‑inclusion control** (as in Step4 §6.6): add the exact known correcting transform to the pool and show how little the oracle floor moves — this isolates whether the basis *content* (not just size) is the limitation.

Plots (real and synthetic shown separately or side by side):
- x‑axis = pool size (one figure) and PCA‑component count (a second figure); y‑axis = each key metric (MAE‑vs‑clean, MI gain, FC‑Wasserstein‑to‑truth).
- Curve(s): deployable baseline MCICA vs basis/PC count; optionally the oracle floor as a second curve.
- **Horizontal reference line** = the best adaptive/refinement method's value for that metric/dataset.
- Annotate the gap between the baseline curve and the adaptive line.

Interpretation to write (only if the data support it — verify): adaptive refinement is **not** equivalent to "more MCICA basis functions." Increasing basis size adds flexibility with diminishing returns and does not target subject‑specific residual motion artifacts; the adaptive/refinement step changes the correction mechanism (it refines residual structure left after baseline MCICA), which is what preserves FC distributions. Frame this as **approximation/model‑class** difference, not mere capacity: report the deployable‑vs‑oracle gap and the diminishing‑returns plateau as evidence. If any sweep setting closes the gap, report it.

**Compute cost:** large pools (750, 1000) × all subjects × both datasets × deployable optimization is expensive. Make the sweep checkpointed and resumable, parallelize over (subject × setting) via the SLURM array, and run the heaviest settings only in the `full` job (smoke uses one small setting).

---

## 9. Phase 8 — Smoke tests (acceptance gate before the full run)

Add a smoke‑test entry point that:
- Runs **one real subject** and **one synthetic subject** through every included method.
- Runs **one small basis/PCA sweep setting** on each dataset.
- Verifies: outputs are written to the correct dirs; figures render; the report compiles to PDF; the paper compiles to PDF; all configured paths resolve.
- **Verifies Step5 is not falsely reusing Step3/Step4 outputs** — assert that each produced result file was generated this run (provenance/hash/timestamp check) and is not a copy/symlink of a Step3/Step4 file.
- Exits non‑zero on any failure and writes a clear smoke log to `logs/`.

Do not launch the full job until smoke passes.

---

## 10. Phase 9 — Full run

After smoke passes, run the full analysis via:

```bash
bash /scratch/earasteh/MCICA/Step5_Combined/run_step5_combined.sh
```

or, if SLURM is needed:

```bash
sbatch /scratch/earasteh/MCICA/Step5_Combined/submit_step5_combined.sbatch
```

The SLURM script should array over subjects and sweep settings, request appropriate resources (GPU for the flow method when available), checkpoint, and aggregate per‑task outputs into the final `Results/`, `Figures/`, `Report/`, and `Paper/`. Keep a full log per task in `logs/`.

---

## 11. Phase 10 — Combined Step5 report

Save to `/scratch/earasteh/MCICA/Step5_Combined/Report/` (PDF + source). Follow the **style** of the Step3/Step4 reports but make it a **new combined report**. Required sections:

- Introduction
- Dataset descriptions (real vs synthetic; explicitly: what ground truth each has)
- Method descriptions (the four methods + comparators; deployable vs non‑deployable)
- Evaluation metrics (with the both‑datasets vs synthetic‑only split stated explicitly)
- Results on synthetic data
- Results on real data
- Paired synthetic‑vs‑real comparison sections (each major result shown for both)
- Functional‑connectivity distribution results (including the Figure‑30 analog for both datasets)
- Basis‑function / PCA sweep analysis (deployable curve, oracle floor, adaptive reference line, oracle‑inclusion control)
- Discussion
- Limitations (single‑subject vs multi‑subject coverage, smoke vs full, any failed methods, metric weaknesses, the registration‑vs‑basis interpretation)
- Conclusion

State clearly which metrics are available for both datasets and which are synthetic‑only (because synthetic data has ground truth).

---

## 12. Phase 11 — 4‑page LaTeX paper

Save to `/scratch/earasteh/MCICA/Step5_Combined/Paper/` (LaTeX + compiled PDF, ~4 pages). Sections: Title, Abstract, Introduction, Methods, Results, Discussion, Conclusion, References.

**Central message:** *Adaptive refinement improves over baseline MCICA on both synthetic BrainWeb fMRI and real fMRI data, and this improvement cannot be explained simply by increasing the number of MCICA basis functions or PCA components.*

**Required subsection** clearly distinguishing:
- baseline MCICA,
- adaptive MCICA / refinement,
- adaptive hybrid / refined correction,

and explaining intuitively **why adaptive refinement is better**:
- baseline MCICA is limited by a fixed decomposition/correction basis (a flat linear span of pre‑transformed copies);
- adding more basis functions increases flexibility but does not specifically target subject‑specific residual motion artifacts, and shows diminishing returns;
- adaptive refinement corrects residual structure remaining after baseline MCICA (it searches the continuous rigid‑motion family directly and optimizes alignment fidelity, rather than re‑weighting a fixed basis);
- this matters most for preserving functional‑connectivity distributions.

Frame the "more basis functions won't help" point as a **model‑class / approximation** argument supported by the sweep (deployable‑vs‑oracle gap + plateau), not as an assumption.

Include only a few persuasive figures, e.g.:
- method comparison on real and synthetic data,
- functional‑connectivity distribution preservation (the Figure‑30 analog, both datasets),
- the basis/PCA sweep showing baseline MCICA does not reach the adaptive reference line,
- optional subject‑level robustness figure.

Every figure needs a caption stating what it shows and what it supports. Use only results generated by Step5.

---

## 13. README.md

Create/update `/scratch/earasteh/MCICA/Step5_Combined/README.md` explaining:
- purpose of Step5,
- input folders (Step3, Step4, data roots),
- methods included (and the amortized‑method status),
- how to run smoke tests,
- how to run the full analysis (bash and sbatch),
- where results, figures, report, and paper are saved,
- the main scientific conclusion (stated conditionally, matching what the data actually show).

---

## 14. Definition of done (acceptance checklist)

- [ ] `INSPECTION_NOTES.md` written, with script→output map, empirical selection of the best adaptive method (with FC numbers), Figure‑30 content identified, amortized‑method status, and subject counts.
- [ ] Step5 folder scaffolded; `Data/` uses symlinks/manifests only.
- [ ] Exactly the four methods implemented/included; comparators labeled deployable vs non‑deployable; flow failures handled gracefully.
- [ ] Metrics implemented and split into both‑datasets vs synthetic‑only, matching Step3/Step4 definitions.
- [ ] Paired real/synthetic figures, including the Figure‑30 (FC distribution) analog for both datasets and robustness panels for the adaptive method.
- [ ] Basis/PCA sweep implemented with deployable + oracle tracks, oracle‑inclusion control, adaptive reference lines, and honest interpretation.
- [ ] Smoke tests pass, including the "not reusing Step3/Step4 outputs" provenance check.
- [ ] Full run launched via `run_step5_combined.sh` or `submit_step5_combined.sbatch`; logs in `logs/`.
- [ ] Combined report PDF and 4‑page paper PDF compile from Step5‑generated results.
- [ ] README complete.
- [ ] No hallucinated numbers; weak/synthetic‑only metrics flagged; claims match the data.

---

## 15. Working style

Work in this order: **inspect → scaffold → implement methods/metrics → wire figures → implement sweep → smoke test → fix → full run → report → paper → README**. Commit at each phase with clear messages. Keep modules small and readable. Seed all randomness. Log every run. When something is ambiguous or a path/method is missing, **stop and report it** instead of guessing or fabricating.