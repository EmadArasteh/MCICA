#!/usr/bin/env python3
"""
Generate a DOCX report with exact same structure and content
as the LaTeX/PDF report (mcica_multisubject_extended_report.tex).

Mirrors every section, table, figure, and equation description
from the PDF/LaTeX source.
"""

import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_MULTI = os.path.join(BASE, "figures_multisub")
FIG_PRES = os.path.join(BASE, "figures_presentation")
OUT_DOCX = os.path.join(BASE, "mcica_multisubject_extended_report.docx")


def set_cell_shading(cell, color_hex):
    """Set background color of a table cell."""
    shading_elm = cell._element.get_or_add_tcPr()
    shd = shading_elm.makeelement(qn("w:shd"), {
        qn("w:val"): "clear",
        qn("w:color"): "auto",
        qn("w:fill"): color_hex
    })
    shading_elm.append(shd)


def add_image_safe(doc, path, width=Inches(6.0)):
    """Add image if it exists."""
    if os.path.isfile(path):
        doc.add_picture(path, width=width)
        return True
    return False


def add_styled_table(doc, headers, rows, col_widths=None,
                     best_row=None, font_size=Pt(9)):
    """Add a table with styling."""
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.font.size = font_size
                run.font.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(cell, "005B96")

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                if c_idx == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = font_size
            bg = "F0F4F8" if r_idx % 2 == 0 else "FFFFFF"
            if best_row is not None and r_idx == best_row:
                bg = "C8E6C9"
            set_cell_shading(cell, bg)

    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = w

    return table


doc = Document()

style = doc.styles["Normal"]
font = style.font
font.name = "Calibri"
font.size = Pt(11)

for lvl in range(1, 5):
    hs = doc.styles[f"Heading {lvl}"]
    hs.font.color.rgb = RGBColor(0x00, 0x3D, 0x6B)

# ────────────────────────────────────────
# TITLE
# ────────────────────────────────────────
title = doc.add_heading(
    "Extended Multi-Subject MCICA Benchmark Report "
    "(Methodology-Focused Revision)", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph("")  # spacer

# ════════════════════════════════════════
# 1. SCOPE AND EXECUTIVE SUMMARY
# ════════════════════════════════════════
doc.add_heading("1. Scope and Executive Summary", level=1)

doc.add_paragraph(
    "This revised report aggregates subject-level runs under "
    "/scratch/earasteh/MCICA/Results/full_multisub_20260409_173743 "
    "and emphasizes methodological clarity, notation transparency, "
    "and explanatory figures while preserving benchmark outcomes."
)

p = doc.add_paragraph("")
r = p.add_run("Central conclusion. ")
r.bold = True
p.add_run(
    "Across this benchmark, Adaptive Basis MCICA remains the most reliable "
    "method for image-fidelity and parameter-recovery metrics (SSIM/PSNR "
    "and parameter L2 error), while Baseline MCICA remains the classical "
    "iterative reference point; Amortized MCICA trades quality for speed; "
    "and Flow MCICA introduces nonlinear flexibility with an objective "
    "family that is not numerically comparable to baseline objective magnitudes."
)

# ════════════════════════════════════════
# 2. ORIGINAL MCICA PAPER BASELINE AND DATA MODALITY
# ════════════════════════════════════════
doc.add_heading("2. Original MCICA Paper Baseline and Data Modality", level=1)
doc.add_heading("2.1 What the 2005 MCICA paper contributes", level=2)

doc.add_paragraph(
    "The baseline in this benchmark is grounded in the MCICA formulation "
    "of Liao, Krolik, and McKeown, \"An Information-Theoretic Criterion for "
    "Intrasubject Alignment of FMRI Time Series: Motion Corrected Independent "
    "Component Analysis,\" IEEE Transactions on Medical Imaging, 2005. The "
    "paper is important here for three reasons. First, it frames fMRI motion "
    "as a statistical problem rather than only a rigid registration problem: "
    "head motion changes which anatomy contributes to a voxel time course, "
    "especially at tissue boundaries and brain edges. Second, it argues that "
    "motion tends to increase the joint entropy of the observed fMRI ensemble "
    "X while decreasing the entropy of the nonlinear ICA outputs Y=\u03c3(WX). "
    "Third, it proposes correcting one motion-corrupted BOLD volume by "
    "optimizing a basis-weight vector p over transformed versions of that "
    "same volume, rather than simply resampling once to a single arbitrary "
    "reference volume."
)

doc.add_paragraph(
    "The original paper's figures motivate the checks used in this report. "
    "Its schematic displacement figure motivates the boundary-error "
    "visualizations; its objective-versus-displacement result motivates "
    "plotting objective behavior against displacement/parameter error; its "
    "basis-weight result motivates inspecting whether p behaves like a "
    "candidate-correction selector; its transform-coverage figure motivates "
    "evaluating whether a finite basis can approximate small translations "
    "and rotations; and its real motor-fMRI figures motivate validating "
    "whether correction helps recover plausible motor-task structure rather "
    "than simply producing visually smooth images."
)

add_image_safe(doc, os.path.join(FIG_MULTI, "figure0_paper_baseline_context.png"))
p = doc.add_paragraph(
    "Figure: Paper-derived baseline context. The original MCICA paper argues "
    "that motion changes the statistical structure of a BOLD time series, "
    "that the MCICA entropy-difference objective should be maximized near "
    "correct alignment, and that a corrected target can be reconstructed "
    "from a weighted combination of transformed basis images."
)
p.italic = True
p.style.font.size = Pt(9)

doc.add_heading("2.2 What data are used in this benchmark?", level=2)

doc.add_paragraph(
    "This benchmark uses task fMRI BOLD/EPI volumes, not anatomical T1 scans "
    "and not precomputed activation maps. Each subject contributes a 4-D "
    "NIfTI file of the form sub-xp*/func/*_task-motorloc_bold.nii.gz. A "
    "single 3-D frame from that 4-D BOLD time series is treated as the clean "
    "synthetic target v^clean; synthetic rigid motion is then applied to "
    "generate v^corr. The event file and motor-rest design are retained for "
    "dataset provenance and future task validation, but the benchmark target "
    "itself is image-space recovery of BOLD intensity volumes under known "
    "synthetic motion."
)

add_image_safe(doc, os.path.join(FIG_MULTI, "figure0_dataset_context.png"))
p = doc.add_paragraph(
    "Figure: Dataset context used by the benchmark. The inputs are 4-D "
    "motor-localizer BOLD/EPI time series from the copied clean "
    "ds002336-derived dataset."
)
p.italic = True

# ════════════════════════════════════════
# 3. DATA STRUCTURE
# ════════════════════════════════════════
doc.add_heading("3. Data Structure Used", level=1)

headers = ["Field", "Value used in this benchmark"]
rows = [
    ["Dataset root", "/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs"],
    ["Subjects", "sub-xp101 through sub-xp110"],
    ["Primary files", "sub-xp*/func/sub-xp*_task-motorloc_bold.nii.gz"],
    ["Data modality", "4-D task fMRI BOLD/EPI, original image-space intensity volumes"],
    ["Not used as model input", "structural T1, anatomical segmentation, or precomputed activation maps"],
    ["Task metadata", "motor localizer, Rest/Task-ME alternating events"],
    ["Example run length", "163 time points for sub-xp101; 166 for sub-xp102\u2013sub-xp110"],
    ["Voxel grid", "106\u00d7106\u00d732 voxels"],
    ["Voxel size", "approximately 1.981\u00d71.981\u00d74.0 mm"],
    ["TR", "2.0 s"],
    ["Scanner metadata", "3T Siemens Verio, EP/BOLD sequence, TE=0.023 s, flip angle=90\u00b0"],
    ["Events check", "16 events, 8 Rest and 8 Task-ME, within run duration"],
]
add_styled_table(doc, headers, rows)
p = doc.add_paragraph(
    "Table: Dataset and modality summary. The benchmark is a synthetic "
    "motion-correction evaluation on BOLD fMRI frames."
)
p.italic = True

# ════════════════════════════════════════
# 4. NOTATION AND SYMBOLS
# ════════════════════════════════════════
doc.add_heading("4. Notation and Symbols", level=1)

headers_n = ["Symbol", "Meaning", "Shape / Units", "Type"]
rows_n = [
    ["v_t", "Corrupted target volume at timepoint t", "N_x\u00d7N_y\u00d7N_z", "observed"],
    ["v^clean", "Clean synthetic ground-truth volume before corruption", "N_x\u00d7N_y\u00d7N_z", "observed (synthetic setup)"],
    ["v^corr", "Corrupted volume after synthetic rigid transform", "N_x\u00d7N_y\u00d7N_z", "derived"],
    ["R", "Reference ensemble of low-motion volumes", "K \u00d7 N_v", "observed/selected"],
    ["B", "Basis matrix; each row is one candidate corrected volume", "M \u00d7 N_v", "derived"],
    ["p", "Basis-combination weights (mixture over basis candidates)", "M", "optimized"],
    ["p_\u03b8", "Predicted basis weights from amortized network", "M", "predicted"],
    ["W", "Linear ICA/unmixing matrix in baseline objective", "(K+1)\u00d7(K+1)", "optimized"],
    ["f_\u03b8", "Amortized encoder (MLP) mapping x_t \u2192 p_\u03b8", "\u2014", "learned"],
    ["f_\u03c8", "Invertible flow map in Flow MCICA", "\u2014", "learned"],
    ["x_t", "Amortized feature vector [down(v_t), \u03bc_R, \u03c3_R]", "17496 (5832 per channel)", "derived"],
    ["\u03b4", "Forward synthetic rigid parameters [t_x,t_y,t_z,r_x,r_y,r_z]", "6", "sampled"],
    ["\u03b4\u207b\u00b9", "Ground-truth inverse transform parameters", "6", "derived"],
    ["\u03bc, \u03c3", "Local Gaussian-window means/stds in SSIM map", "voxel-wise fields", "derived"],
    ["I_max", "Intensity dynamic range used in PSNR (max\u2212min)", "scalar", "derived"],
    ["H(\u00b7)", "Entropy surrogate used by MCICA objectives", "scalar", "derived"],
    ["J_MCICA", "MCICA objective (H(Y)\u2212H(X)-style)", "scalar", "optimized"],
    ["c_1, c_2", "SSIM constants: (0.01\u00d7range)\u00b2, (0.03\u00d7range)\u00b2", "scalars", "fixed"],
    ["t_run", "Runtime per method per synthetic case", "seconds", "measured"],
    ["N_v, K, M", "#voxels, #references, #basis candidates", "scalars", "configured/derived"],
]
add_styled_table(doc, headers_n, rows_n, font_size=Pt(8))

# ════════════════════════════════════════
# 5. END-TO-END BENCHMARK PIPELINE
# ════════════════════════════════════════
doc.add_heading("5. End-to-End Benchmark Pipeline", level=1)

doc.add_paragraph("Pipeline narrative:", style="Heading 3")

steps = [
    "Select a clean target frame v^clean from low-discrepancy timepoints.",
    "Sample synthetic rigid motion \u03b4=[t_x,t_y,t_z,r_x,r_y,r_z] and generate v^corr = T(\u03b4)v^clean.",
    "Select references R by medoid-based discrepancy ranking (medoid + nearest neighbors).",
    "Construct basis B from candidate inverse rigid transforms around coarse prealignment.",
    "Run each correction method (Baseline / Amortized / Flow / Adaptive Basis) to produce corrected volume.",
    "Evaluate SSIM, PSNR, parameter L2 error, runtime, and method objective values.",
]
for i, s in enumerate(steps, 1):
    doc.add_paragraph(f"{i}. {s}")

add_image_safe(doc, os.path.join(FIG_MULTI, "figure1_methodology_main.png"))
p = doc.add_paragraph(
    "Figure: Main methodology figure with seven panels. (A) synthetic corruption "
    "from clean volume, (B) medoid-based reference selection, (C) basis-volume "
    "construction, (D) baseline iterative MCICA, (E) amortized one-pass weight "
    "prediction, (F) flow-based nonlinear unmixing, and (G) adaptive "
    "coarse-to-fine basis refinement."
)
p.italic = True

add_image_safe(doc, os.path.join(FIG_MULTI, "figure1_pipeline_legacy.png"),
               width=Inches(5.0))
p = doc.add_paragraph(
    "Figure: Legacy compact pipeline block diagram retained for backward "
    "compatibility with earlier report versions."
)
p.italic = True

# ════════════════════════════════════════
# 6. METHODOLOGY
# ════════════════════════════════════════
doc.add_heading("6. Methodology", level=1)
doc.add_paragraph(
    "We now present each method in a fixed structure: intuition, "
    "inputs/outputs, math, algorithmic steps, optimization target, "
    "reconstruction, and trade-offs."
)

# --- 6.1 Baseline MCICA ---
doc.add_heading("6.1 Baseline MCICA", level=2)

doc.add_heading("A) Intuition", level=3)
doc.add_paragraph(
    "Baseline MCICA treats motion correction as a source-separation problem: "
    "if we combine basis candidates with appropriate weights, the corrected "
    "target should become more statistically independent relative to the "
    "reference ensemble under an Infomax-style criterion."
)

doc.add_heading("B) Inputs and outputs", level=3)
doc.add_paragraph(
    "Input: corrupted target v_t, reference ensemble R, basis matrix B. "
    "Output: optimized basis weights p, unmixing matrix W, corrected volume "
    "v\u0302_t = p\u1d40B, and estimated inverse parameters via weighted basis transforms."
)

doc.add_heading("C) Mathematical formulation", level=3)
doc.add_paragraph(
    "v\u0302_t = p\u1d40B, X = [v\u0302_t; R], Y = \u03c3(WX)\n\n"
    "J_MCICA(p, W) \u2248 H(Y) \u2212 H(X) \u2248 log|det(W)| + E[\u2211_i log(\u03c3(u_i)(1\u2212\u03c3(u_i)))]\n\n"
    "The implemented baseline uses strict joint Eq.(11)\u2013(13)-style updates:\n"
    "W \u2190 W + \u03b7_W \u2207_W L\n"
    "p \u2190 p + \u03b7_p (\u2207_p J \u2212 2\u03bbp)\n"
    "\u03bb \u2190 \u03bb + \u03b7_\u03bb(||p||_2\u00b2 \u2212 1)"
)

doc.add_heading("D) Step-by-step algorithmic pipeline", level=3)
for step in [
    "Coarse prealignment on downsampled volume.",
    "Build transform pool around coarse estimate.",
    "Build movement-IC projection space from transformed mean volume.",
    "Rank candidate transforms in this space and keep top subset.",
    "Jointly optimize (W, p, \u03bb) on selected basis."
]:
    doc.add_paragraph(step, style="List Number")

doc.add_heading("E) What is optimized", level=3)
doc.add_paragraph("W, p, and \u03bb are optimized jointly per case (iterative optimization).")

doc.add_heading("F) Final reconstruction", level=3)
doc.add_paragraph(
    "Use p to combine basis candidates, then apply optional post-correction "
    "intensity rescaling (global mean/std mode in this benchmark)."
)

doc.add_heading("G) Tradeoff profile", level=3)
doc.add_paragraph(
    "Strong classical reference and faithful MCICA objective, but "
    "computationally expensive and potentially sensitive to optimization stability."
)

# --- 6.2 Amortized MCICA ---
doc.add_heading("6.2 Amortized MCICA", level=2)

doc.add_heading("A) Intuition", level=3)
doc.add_paragraph(
    "Replace per-case iterative search with a learned one-pass predictor for basis weights."
)

doc.add_heading("B) Inputs and outputs", level=3)
doc.add_paragraph(
    "Input: v_t, R, and basis descriptors from B. "
    "Output: p_\u03b8 in one forward pass, followed by corrected volume reconstruction."
)

doc.add_heading("C) Mathematical formulation", level=3)
doc.add_paragraph(
    "x_t = [down(v_t); \u03bc_R; \u03c3_R]\n"
    "p_\u03b8 = softmax(f_\u03b8(x_t)/\u03c4)\n"
    "L_amort = \u2212J_MCICA(p_\u03b8, W_\u03c6) + \u03bb_p||p_\u03b8||_2\u00b2 + \u03bb_w||W_\u03c6||_F\u00b2\n\n"
    "Here \u03bc_R, \u03c3_R are voxelwise mean/std over references after downsampling; "
    "x_t is therefore an explicit summary-statistic-space feature vector, "
    "not an unspecified latent feature."
)

doc.add_heading("D) Step-by-step algorithmic pipeline", level=3)
for step in [
    "Build x_t from downsampled target and reference statistics.",
    "MLP encoder predicts logits over basis indices.",
    "Softmax converts logits to weight vector p_\u03b8.",
    "Optional top-k sparsification keeps only strongest basis candidates.",
    "Convert sparsified weights to a rigid-transform estimate for sharp synthesis.",
]:
    doc.add_paragraph(step, style="List Number")

doc.add_heading("E) What is optimized", level=3)
doc.add_paragraph("Encoder parameters \u03b8 and unmixing proxy W_\u03c6 are trained offline; inference is amortized.")

doc.add_heading("F) Final reconstruction", level=3)
doc.add_paragraph(
    "This benchmark uses top-k sparse weights and transform-space synthesis "
    "(param_transform) to avoid blur from dense averaging."
)

doc.add_heading("G) Tradeoff profile", level=3)
doc.add_paragraph(
    "Very fast inference; quality depends on how informative/complete x_t "
    "is and on training coverage."
)

# --- 6.3 Flow MCICA ---
doc.add_heading("6.3 Flow MCICA", level=2)

doc.add_heading("A) Intuition", level=3)
doc.add_paragraph(
    "Replace linear unmixing with an invertible nonlinear map to capture "
    "more complex dependency structure."
)

doc.add_heading("B) Inputs and outputs", level=3)
doc.add_paragraph(
    "Input: basis-combined candidate and references, stacked as [v\u0302_t; R]. "
    "Output: optimized basis weights and corrected volume."
)

doc.add_heading("C) Mathematical formulation", level=3)
doc.add_paragraph(
    "u = f_\u03c8([v\u0302_t; R])\n"
    "J_flow = H(u) + E[log|det(\u2202f_\u03c8/\u2202x)|] \u2212 H([v\u0302_t; R])\n\n"
    "The log-determinant term is specific to the flow objective family."
)

doc.add_heading("D) Step-by-step algorithmic pipeline", level=3)
for step in [
    "Optimize basis logits and flow parameters jointly.",
    "Convert logits to p with temperature-scaled softmax.",
    "Compute objective with flow transform and log-det Jacobian term.",
    "Keep best p across iterations and apply top-k sparsification.",
]:
    doc.add_paragraph(step, style="List Number")

doc.add_heading("E) What is optimized", level=3)
doc.add_paragraph("Flow parameters \u03c8 plus case-specific basis logits are optimized per case.")

doc.add_heading("F) Final reconstruction", level=3)
doc.add_paragraph(
    "As with Amortized MCICA, sparsified weights are mapped to "
    "rigid-transform synthesis to avoid dense-mixture blur."
)

doc.add_heading("G) Tradeoff profile", level=3)
doc.add_paragraph(
    "More flexible than linear ICA but with heavier optimization and "
    "objective values that are not directly comparable to baseline magnitudes."
)

# --- 6.4 Adaptive Basis MCICA ---
doc.add_heading("6.4 Adaptive Basis MCICA", level=2)

doc.add_heading("A) Intuition", level=3)
doc.add_paragraph(
    "Do not spend optimization budget on a fixed dense grid everywhere; "
    "first find promising transform regions, then refine locally."
)

doc.add_heading("B) Inputs and outputs", level=3)
doc.add_paragraph(
    "Input: v_t, references R, and adaptive basis-generation settings. "
    "Output: refined basis B_refined, optimized weights, and corrected volume."
)

doc.add_heading("C) Mathematical formulation", level=3)
doc.add_paragraph(
    "T_coarse \u2192 score against R \u2192 T_top-k\n"
    "T_top-k \u2192 local refinement \u2192 T_refined\n"
    "v\u0302_t = p\u1d40 B_refined, p = argmax J_MCICA(p)"
)

doc.add_heading("D) Step-by-step algorithmic pipeline", level=3)
for step in [
    "Build coarse candidate set (n_coarse).",
    "Score candidates by reference similarity.",
    "Keep top-k coarse centers.",
    "Sample local neighbors around each center using Gaussian perturbations.",
    "Run MCICA optimization only on refined basis.",
]:
    doc.add_paragraph(step, style="List Number")

doc.add_heading("E) What is optimized", level=3)
doc.add_paragraph(
    "Basis weights p over a refined candidate set; candidate set itself "
    "is adapted before optimization."
)

doc.add_heading("F) Final reconstruction", level=3)
doc.add_paragraph(
    "Top-k sparsified weights are converted to a single rigid transform for final synthesis."
)

doc.add_heading("G) Tradeoff profile", level=3)
doc.add_paragraph(
    "Best compromise in this benchmark: higher-quality candidate basis "
    "with manageable compute, often outperforming fixed-basis alternatives "
    "in fidelity and parameter recovery."
)

# ════════════════════════════════════════
# 7. SYNTHETIC EVALUATION SETUP
# ════════════════════════════════════════
doc.add_heading("7. Synthetic Evaluation Setup", level=1)

doc.add_heading("Corruption protocol (implementation-exact)", level=2)
doc.add_paragraph(
    "Synthetic corruption follows paper-style motion scale:"
)
for item in [
    "Rotations are sampled from {\u22122, \u22121, 0, 1, 2} degrees per axis for corruption generation.",
    "Translations are small random values (bounded by config and capped near 0.25 voxel range).",
    "Rigid transforms are applied around volume center in voxel coordinates.",
    "Interpolation order for synthesis/correction uses cubic interpolation (order=3).",
    "Padding/background handling uses constant fill value 0.",
]:
    doc.add_paragraph(item, style="List Bullet")

doc.add_heading("Metrics", level=2)
doc.add_paragraph(
    "MSE(v^clean, v\u0302) = (1/N_v) \u2211(v_i^clean \u2212 v\u0302_i)\u00b2\n\n"
    "PSNR(v^clean, v\u0302) = 10 log_10(I_max\u00b2 / MSE)\n\n"
    "SSIM(v^clean, v\u0302) = [(2\u03bc_c\u03bc_v\u0302 + c_1)(2\u03c3_cv\u0302 + c_2)] / "
    "[(\u03bc_c\u00b2 + \u03bc_v\u0302\u00b2 + c_1)(\u03c3_c\u00b2 + \u03c3_v\u0302\u00b2 + c_2)]\n\n"
    "e_param = ||\u03b4\u0302\u207b\u00b9 \u2212 \u03b4\u207b\u00b9||_2\n\n"
    "t_run = t_end \u2212 t_start"
)
for item in [
    "I_max is the compared-volume dynamic range (max\u2212min) used by implementation.",
    "SSIM uses local Gaussian-window statistics (\u03c3=1.2 voxels), so \u03bc,\u03c3 are local fields.",
    "c_1 = (0.01\u00d7range)\u00b2, c_2 = (0.03\u00d7range)\u00b2.",
    "e_param measures transform-parameter-space error directly.",
]:
    doc.add_paragraph(item, style="List Bullet")

add_image_safe(doc, os.path.join(FIG_MULTI, "figure2_motion_intuition.png"))
p = doc.add_paragraph(
    "Figure: Synthetic motion intuition: translation, rotation, and combined "
    "motion examples. Difference maps and overlays highlight where anatomical "
    "mismatch concentrates."
)
p.italic = True

add_image_safe(doc, os.path.join(FIG_MULTI, "figure3_metric_explainer.png"))
p = doc.add_paragraph(
    "Figure: Metric interpretation figure: formulas, optimization directions, "
    "synthetic sensitivity examples, and implementation-specific details."
)
p.italic = True

# ════════════════════════════════════════
# 8. MODEL AND TRAINING HYPERPARAMETERS
# ════════════════════════════════════════
doc.add_heading("8. Model and Training Hyperparameters", level=1)
doc.add_paragraph(
    "The following values are extracted from code-defined configurations "
    "used in this benchmark run."
)

# Baseline HP
doc.add_heading("Baseline MCICA (joint Eq.11-13 optimizer)", level=3)
hp_baseline = [
    ["apply_post_linear_rescale", "True"],
    ["coarse_grid_points", "3"],
    ["downsample_stride", "4"],
    ["extra_range", "0.1"],
    ["interpolation_order", "3"],
    ["joint_batch_voxels", "2200"],
    ["joint_eval_every", "4"],
    ["joint_lr_lambda", "0.01"],
    ["joint_lr_p", "0.01"],
    ["joint_lr_w", "0.001"],
    ["joint_project_p_each_step", "True"],
    ["joint_project_p_nonnegative", "True"],
    ["joint_steps", "220"],
    ["joint_w_singular_max", "1000"],
    ["joint_w_singular_min", "0.001"],
    ["min_range", "0.05"],
    ["min_transform_pool", "32"],
    ["movement_voxels", "2500"],
    ["nesting", "4"],
    ["no_basis", "50"],
    ["no_comps", "10"],
    ["optimizer", "joint_eq1113"],
    ["rescale_gain_max", "2"],
    ["rescale_gain_min", "0.5"],
    ["rescale_mode", "global_mean_std"],
    ["use_inverse_basis_params", "False"],
    ["use_mahal", "True"],
]
add_styled_table(doc, ["Parameter", "Value"], hp_baseline, font_size=Pt(8))

# Amortized HP
doc.add_heading("Amortized MCICA", level=3)
hp_amort = [
    ["downsample_stride", "4"],
    ["epochs", "20"],
    ["hidden_dim", "384"],
    ["hybrid_alpha", "0.15"],
    ["lr", "0.001"],
    ["orth_lambda", "0.002"],
    ["p_entropy_lambda", "0.005"],
    ["reconstruction_mode", "param_transform"],
    ["reconstruction_order", "3"],
    ["softmax_temperature", "0.45"],
    ["topk_sparsify", "4"],
    ["weight_decay", "1e-05"],
]
add_styled_table(doc, ["Parameter", "Value"], hp_amort, font_size=Pt(8))

# Flow HP
doc.add_heading("Flow MCICA", level=3)
hp_flow = [
    ["hidden_dim", "128"],
    ["hybrid_alpha", "0.15"],
    ["lr", "0.005"],
    ["p_entropy_lambda", "0.005"],
    ["reconstruction_mode", "param_transform"],
    ["reconstruction_order", "3"],
    ["softmax_temperature", "0.45"],
    ["steps", "60"],
    ["topk_sparsify", "4"],
]
add_styled_table(doc, ["Parameter", "Value"], hp_flow, font_size=Pt(8))

# Adaptive HP
doc.add_heading("Adaptive Basis MCICA", level=3)
hp_adaptive = [
    ["coarse_r_range", "[-3, 3]"],
    ["coarse_t_range", "[-3, 3]"],
    ["hybrid_alpha", "0.15"],
    ["local_per_center", "4"],
    ["local_r_sigma", "0.5"],
    ["local_t_sigma", "0.5"],
    ["n_coarse", "20"],
    ["reconstruction_mode", "param_transform"],
    ["reconstruction_order", "3"],
    ["top_k", "4"],
    ["topk_sparsify", "4"],
]
add_styled_table(doc, ["Parameter", "Value"], hp_adaptive, font_size=Pt(8))

# CEM HP
doc.add_heading("CEM Optimizer (used in adaptive search)", level=3)
hp_cem = [
    ["init_sigma", "1"],
    ["min_sigma", "0.04"],
    ["n_elite", "4"],
    ["n_steps", "6"],
    ["pop_size", "12"],
]
add_styled_table(doc, ["Parameter", "Value"], hp_cem, font_size=Pt(8))

# ════════════════════════════════════════
# 9. REFERENCE SELECTION DETAILS
# ════════════════════════════════════════
doc.add_heading("9. Reference Selection Details", level=1)

doc.add_paragraph(
    "For each pair of time points (i, j), discrepancy is the mean coordinate "
    "displacement over brain voxels after principal-axes prealignment:\n\n"
    "D_ij = (1/N_b) \u2211_n ||x_n^(i) \u2212 x_n^(j)||_2\n\n"
    "Medoid index: t* = argmin_t \u2211_j D_tj\n\n"
    "Reference set: R = {t*} \u222a argmin_topk_{t\u2260t*}(D_{t*t}), |R| = k_ref"
)

add_image_safe(doc, os.path.join(FIG_MULTI, "figure10_reference_selection.png"),
               width=Inches(5.5))
p = doc.add_paragraph(
    "Figure: Reference-frame selection diagnostics on a representative subject. "
    "Green points are selected low-motion references; red diamonds are "
    "synthetic target frames."
)
p.italic = True

doc.add_heading("Representative reference indices", level=3)
ref_headers = ["Rank", "Timepoint Index", "Score"]
ref_rows = [
    ["1", "73", "0.000"], ["2", "75", "0.008"], ["3", "74", "0.010"],
    ["4", "72", "0.011"], ["5", "58", "0.012"], ["6", "120", "0.013"],
    ["7", "81", "0.014"], ["8", "71", "0.015"], ["9", "94", "0.015"],
    ["10", "63", "0.016"],
]
add_styled_table(doc, ref_headers, ref_rows, font_size=Pt(9))

# ════════════════════════════════════════
# 10. PRIMARY QUANTITATIVE RESULTS
# ════════════════════════════════════════
doc.add_heading("10. Primary Quantitative Results", level=1)
doc.add_heading("10.1 Global summary", level=2)

g_headers = ["Method", "SSIM \u2191", "PSNR \u2191", "Objective \u2191", "Param L2 Err \u2193", "Runtime (s) \u2193"]
g_rows = [
    ["Corrupted", "0.818\u00b10.045", "26.706\u00b11.686", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["Baseline MCICA", "0.822\u00b10.054", "27.041\u00b12.204", "-14.652\u00b10.020", "2.042\u00b10.659", "206.845\u00b1107.196"],
    ["Amortized MCICA", "0.812\u00b10.052", "27.057\u00b12.037", "-5.25e8\u00b14.99e8", "2.143\u00b10.703", "0.222\u00b10.610"],
    ["Flow MCICA", "0.775\u00b10.035", "25.432\u00b11.195", "40.997\u00b15.893", "2.550\u00b10.457", "0.584\u00b11.245"],
    ["Adaptive Basis MCICA", "0.912\u00b10.018", "31.381\u00b11.368", "-57.385\u00b10.717", "0.704\u00b10.269", "58.169\u00b18.119"],
]
add_styled_table(doc, g_headers, g_rows, font_size=Pt(8), best_row=4)
p = doc.add_paragraph(
    "Table: Mean \u00b1 std across all subject/case rows. Best values by metric "
    "are highlighted in the Adaptive Basis row."
)
p.italic = True

doc.add_heading("10.2 Gain relative to corrupted input", level=2)
gain_headers = ["Method", "\u0394SSIM \u2191", "\u0394PSNR \u2191", "Param-L2 Reduction \u2191"]
gain_rows = [
    ["Baseline MCICA", "0.004", "0.335", "0.095"],
    ["Amortized MCICA", "\u22120.006", "0.351", "\u22120.006"],
    ["Flow MCICA", "\u22120.043", "\u22121.274", "\u22120.413"],
    ["Adaptive Basis MCICA", "0.094", "4.675", "1.433"],
]
add_styled_table(doc, gain_headers, gain_rows, font_size=Pt(9), best_row=3)

doc.add_heading("10.3 Method-leader summaries", level=2)
leader_headers = ["Metric", "Subject", "Method", "Best Value"]
leader_rows = [
    ["SSIM", "sub-xp106", "Adaptive Basis MCICA", "0.924"],
    ["PSNR", "sub-xp106", "Adaptive Basis MCICA", "33.259"],
    ["Objective", "sub-xp107", "Flow MCICA", "44.063"],
    ["Param L2 Error", "sub-xp105", "Adaptive Basis MCICA", "0.608"],
    ["Runtime (s)", "sub-xp101", "Corrupted", "0.000"],
]
add_styled_table(doc, leader_headers, leader_rows, font_size=Pt(9))

doc.add_heading("10.4 Per-subject leaderboard", level=2)
ps_headers = ["Subject", "Best SSIM", "Best PSNR", "Best Objective", "Best Param L2 Err"]
ps_data = [
    ["sub-xp101", "Adaptive Basis (0.906)", "Adaptive Basis (30.654)", "Flow (43.909)", "Adaptive Basis (0.679)"],
    ["sub-xp102", "Adaptive Basis (0.916)", "Adaptive Basis (32.276)", "Flow (42.562)", "Adaptive Basis (0.722)"],
    ["sub-xp103", "Adaptive Basis (0.902)", "Adaptive Basis (30.340)", "Flow (42.792)", "Adaptive Basis (0.722)"],
    ["sub-xp104", "Adaptive Basis (0.912)", "Adaptive Basis (31.268)", "Flow (40.145)", "Adaptive Basis (0.810)"],
    ["sub-xp105", "Adaptive Basis (0.922)", "Adaptive Basis (32.848)", "Flow (41.500)", "Adaptive Basis (0.608)"],
    ["sub-xp106", "Adaptive Basis (0.924)", "Adaptive Basis (33.259)", "Flow (38.023)", "Adaptive Basis (0.626)"],
    ["sub-xp107", "Adaptive Basis (0.917)", "Adaptive Basis (30.858)", "Flow (44.063)", "Adaptive Basis (0.656)"],
    ["sub-xp108", "Adaptive Basis (0.915)", "Adaptive Basis (31.044)", "Flow (39.306)", "Adaptive Basis (0.686)"],
    ["sub-xp109", "Adaptive Basis (0.908)", "Adaptive Basis (30.905)", "Flow (41.873)", "Adaptive Basis (0.708)"],
    ["sub-xp110", "Adaptive Basis (0.902)", "Adaptive Basis (30.359)", "Flow (35.801)", "Adaptive Basis (0.823)"],
]
add_styled_table(doc, ps_headers, ps_data, font_size=Pt(8))

# ════════════════════════════════════════
# 11. VISUAL BENCHMARK FIGURES
# ════════════════════════════════════════
doc.add_heading("11. Visual Benchmark Figures", level=1)

fig_items = [
    ("figure2_ssim_heatmap.png",
     "Subject \u00d7 method SSIM heatmap. White borders mark per-subject best method."),
    ("figure3_psnr_heatmap.png",
     "Subject \u00d7 method PSNR heatmap with per-subject winners highlighted."),
    ("figure4_objective_vs_dispnorm.png",
     "Objective versus parameter L2 error. Objective values are useful within each method family."),
    ("figure5_runtime_vs_ssim.png",
     "Runtime-quality tradeoff. Amortized is fastest; adaptive basis occupies the best fidelity region."),
    ("figure6_best_method_counts.png",
     "Count of subjects where each method is best by key metrics."),
    ("figure7_method_block_diagrams.png",
     "Compact method block diagrams as supplementary quick reference."),
]
for fname, caption in fig_items:
    add_image_safe(doc, os.path.join(FIG_MULTI, fname))
    p = doc.add_paragraph(f"Figure: {caption}")
    p.italic = True

# ════════════════════════════════════════
# 12. TRAINING AND OPTIMIZATION DIAGNOSTICS
# ════════════════════════════════════════
doc.add_heading("12. Training and Optimization Diagnostics", level=1)

train_headers = ["Statistic", "Mean \u00b1 std"]
train_rows = [
    ["Amortized epochs", "20.000 \u00b1 0.000"],
    ["Amortized initial loss", "87.667 \u00b1 0.864"],
    ["Amortized final loss", "49.325 \u00b1 1.908"],
    ["Amortized loss delta", "\u221238.342 \u00b1 1.383"],
    ["Amortized loss change (%)", "\u221243.747 \u00b1 1.786"],
    ["Baseline objective delta", "3.158 \u00b1 0.014"],
    ["Flow objective delta", "39.791 \u00b1 10.672"],
    ["Adaptive objective delta", "0.085 \u00b1 0.035"],
]
add_styled_table(doc, train_headers, train_rows, font_size=Pt(9))

add_image_safe(doc, os.path.join(FIG_MULTI, "figure8_training_histories.png"))
p = doc.add_paragraph(
    "Figure: Neural training/optimization histories for representative subject "
    "sub-xp101. Left: amortized network loss by epoch. Right: objective traces "
    "for iterative optimization methods."
)
p.italic = True

add_image_safe(doc, os.path.join(FIG_MULTI, "figure9_training_aggregate.png"))
p = doc.add_paragraph(
    "Figure: Aggregate neural-training diagnostics across all available "
    "subjects (mean\u00b1std curves)."
)
p.italic = True

# Per-subject training diagnostics
doc.add_heading("12.1 Per-subject amortized training diagnostics", level=2)

amort_headers = ["Subject", "Epochs", "Init Loss", "Final Loss", "Loss Delta", "Loss Change (%)"]
amort_data = [
    ["sub-xp101", "20", "88.040", "48.842", "\u221239.198", "\u221244.523"],
    ["sub-xp102", "20", "87.000", "48.411", "\u221238.588", "\u221244.354"],
    ["sub-xp103", "20", "88.678", "49.268", "\u221239.410", "\u221244.442"],
    ["sub-xp104", "20", "87.606", "48.158", "\u221239.448", "\u221245.029"],
    ["sub-xp105", "20", "87.850", "48.564", "\u221239.286", "\u221244.719"],
    ["sub-xp106", "20", "85.741", "46.947", "\u221238.794", "\u221245.246"],
    ["sub-xp107", "20", "88.534", "52.921", "\u221235.613", "\u221240.225"],
    ["sub-xp108", "20", "87.319", "48.567", "\u221238.752", "\u221244.380"],
    ["sub-xp109", "20", "88.685", "53.018", "\u221235.666", "\u221240.217"],
    ["sub-xp110", "20", "87.215", "48.549", "\u221238.666", "\u221244.334"],
]
add_styled_table(doc, amort_headers, amort_data, font_size=Pt(8))

doc.add_heading("12.2 Per-subject iterative optimization diagnostics", level=2)

iter_headers = ["Subject", "B-Iters", "B-Start", "B-Final", "B-\u0394",
                "F-Iters", "F-Start", "F-Final", "F-\u0394",
                "A-Iters", "A-Start", "A-Final", "A-\u0394"]
iter_data = [
    ["sub-xp101", "57", "-17.825", "-14.681", "3.144", "60", "27.173", "46.441", "19.267", "7", "-57.716", "-57.651", "0.065"],
    ["sub-xp102", "57", "-17.817", "-14.668", "3.148", "60", "10.291", "43.094", "32.803", "6", "-57.386", "-57.343", "0.043"],
    ["sub-xp103", "57", "-17.824", "-14.667", "3.157", "60", "-9.430", "44.395", "53.825", "7", "-58.162", "-58.092", "0.070"],
    ["sub-xp104", "57", "-17.821", "-14.655", "3.166", "60", "-1.077", "45.989", "47.066", "7", "-57.142", "-57.005", "0.137"],
    ["sub-xp105", "57", "-17.824", "-14.659", "3.165", "60", "4.141", "41.829", "37.688", "6", "-57.627", "-57.595", "0.032"],
    ["sub-xp106", "57", "-17.824", "-14.649", "3.175", "60", "7.129", "35.727", "28.598", "7", "-55.870", "-55.726", "0.144"],
    ["sub-xp107", "57", "-17.818", "-14.683", "3.135", "60", "4.024", "45.157", "41.133", "6", "-58.113", "-58.030", "0.084"],
    ["sub-xp108", "57", "-17.828", "-14.658", "3.170", "60", "-5.590", "48.707", "54.297", "6", "-57.387", "-57.307", "0.081"],
    ["sub-xp109", "57", "-17.848", "-14.671", "3.177", "60", "0.401", "47.950", "47.549", "6", "-58.084", "-57.975", "0.109"],
    ["sub-xp110", "57", "-17.830", "-14.683", "3.147", "60", "6.757", "42.442", "35.685", "7", "-57.427", "-57.344", "0.082"],
]
add_styled_table(doc, iter_headers, iter_data, font_size=Pt(7))

# ════════════════════════════════════════
# 13. REPRESENTATIVE SLICE-LEVEL COMPARISON
# ════════════════════════════════════════
doc.add_heading("13. Representative Slice-Level Comparison", level=1)

doc.add_paragraph(
    "For each subject, displayed slices come from the representative "
    "synthetic case (case_000) and from the target timepoint recorded in "
    "summary metadata. This target may differ from the selected reference "
    "indices. Axial planes are shown near 35%, 50%, and 65% of the z-extent. "
    "Yellow circles indicate high-error hotspots where |I_method \u2212 I_clean| "
    "exceeds the P98.5 threshold over displayed errors."
)

subjects = [f"sub-xp{i}" for i in range(101, 111)]
ref_info = {
    "sub-xp101": ("73", "[75, 74, 72, 58, 120, 81, 71, 94, 63, 116]"),
    "sub-xp102": ("57", "[50, 56, 68, 81, 64, 48, 106, 39, 55, 100]"),
    "sub-xp103": ("78", "[74, 95, 92, 79, 56, 52, 104, 61, 107, 109]"),
    "sub-xp104": ("93", "[48, 50, 107, 104, 120, 103, 84, 80, 65, 70]"),
    "sub-xp105": ("92", "[91, 108, 84, 93, 81, 95, 86, 103, 87, 83]"),
    "sub-xp106": ("65", "[60, 83, 58, 82, 69, 105, 64, 76, 117, 132]"),
    "sub-xp107": ("72", "[74, 71, 94, 86, 83, 66, 93, 62, 89, 104]"),
    "sub-xp108": ("73", "[74, 84, 88, 77, 83, 91, 129, 110, 48, 97]"),
    "sub-xp109": ("91", "[70, 99, 60, 86, 50, 68, 67, 102, 101, 103]"),
    "sub-xp110": ("74", "[102, 68, 76, 143, 90, 88, 85, 70, 93, 101]"),
}

for subj in subjects:
    tp, refs = ref_info.get(subj, ("?", "[]"))
    comp = os.path.join(BASE, subj, "figures", "slice_comparison_case_000.png")
    err = os.path.join(BASE, subj, "figures", "slice_error_case_000.png")

    if os.path.isfile(comp):
        add_image_safe(doc, comp, width=Inches(6.2))
        p = doc.add_paragraph(
            f"Figure: Representative slice comparison for {subj} "
            f"(case=case_000; target timepoint={tp}; reference indices={refs})."
        )
        p.italic = True

    if os.path.isfile(err):
        add_image_safe(doc, err, width=Inches(6.2))
        p = doc.add_paragraph(
            f"Figure: Absolute error maps vs clean target for {subj}."
        )
        p.italic = True

# ════════════════════════════════════════
# 14. APPENDIX: SUBJECT-BY-METHOD DETAILED SUMMARY
# ════════════════════════════════════════
doc.add_heading("14. Appendix: Subject-by-Method Detailed Summary", level=1)

app_headers = ["Subject", "Method", "SSIM", "PSNR", "Objective", "Param L2 Err", "Runtime (s)"]
app_data = [
    ["sub-xp101", "Corrupted", "0.809\u00b10.047", "26.135\u00b11.679", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp101", "Baseline MCICA", "0.826\u00b10.072", "27.216\u00b13.179", "-14.657\u00b10.025", "1.826\u00b10.859", "163.924\u00b1101.220"],
    ["sub-xp101", "Amortized MCICA", "0.830\u00b10.047", "27.274\u00b12.091", "-2.50e8\u00b14.33e8", "1.836\u00b10.646", "0.088\u00b10.011"],
    ["sub-xp101", "Flow MCICA", "0.756\u00b10.018", "24.574\u00b10.571", "43.909\u00b12.770", "2.618\u00b10.226", "0.454\u00b10.529"],
    ["sub-xp101", "Adaptive Basis", "0.906\u00b10.022", "30.654\u00b11.044", "-57.548\u00b10.138", "0.679\u00b10.292", "57.332\u00b12.922"],
    ["sub-xp102", "Corrupted", "0.823\u00b10.043", "27.150\u00b11.606", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp102", "Baseline MCICA", "0.829\u00b10.051", "27.480\u00b11.860", "-14.649\u00b10.016", "2.010\u00b10.652", "182.906\u00b1107.418"],
    ["sub-xp102", "Amortized MCICA", "0.822\u00b10.066", "27.837\u00b12.877", "-6.25e8\u00b14.84e8", "2.055\u00b10.937", "0.082\u00b10.001"],
    ["sub-xp102", "Flow MCICA", "0.769\u00b10.031", "25.383\u00b10.797", "42.562\u00b14.354", "2.695\u00b10.583", "0.252\u00b10.004"],
    ["sub-xp102", "Adaptive Basis", "0.916\u00b10.013", "32.276\u00b10.796", "-57.177\u00b10.135", "0.722\u00b10.245", "63.036\u00b19.169"],
    ["sub-xp103", "Corrupted", "0.807\u00b10.047", "26.205\u00b11.400", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp103", "Baseline MCICA", "0.805\u00b10.047", "26.250\u00b11.360", "-14.664\u00b10.018", "2.128\u00b10.541", "247.245\u00b188.828"],
    ["sub-xp103", "Amortized MCICA", "0.784\u00b10.034", "26.025\u00b11.151", "-3.75e8\u00b14.84e8", "2.283\u00b10.505", "0.082\u00b10.001"],
    ["sub-xp103", "Flow MCICA", "0.762\u00b10.050", "25.307\u00b11.748", "42.792\u00b14.580", "2.667\u00b10.580", "0.253\u00b10.006"],
    ["sub-xp103", "Adaptive Basis", "0.902\u00b10.020", "30.340\u00b11.038", "-58.172\u00b10.171", "0.722\u00b10.216", "69.087\u00b118.284"],
    ["sub-xp104", "Corrupted", "0.818\u00b10.045", "26.634\u00b11.547", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp104", "Baseline MCICA", "0.815\u00b10.042", "26.597\u00b11.496", "-14.647\u00b10.014", "2.134\u00b10.539", "254.902\u00b1114.818"],
    ["sub-xp104", "Amortized MCICA", "0.825\u00b10.036", "27.248\u00b11.494", "-8.75e8\u00b13.31e8", "2.039\u00b10.479", "0.082\u00b10.001"],
    ["sub-xp104", "Flow MCICA", "0.787\u00b10.055", "25.834\u00b11.908", "40.145\u00b16.603", "2.319\u00b10.643", "0.256\u00b10.004"],
    ["sub-xp104", "Adaptive Basis", "0.912\u00b10.021", "31.268\u00b10.910", "-57.088\u00b10.110", "0.810\u00b10.379", "59.742\u00b12.325"],
    ["sub-xp105", "Corrupted", "0.824\u00b10.042", "27.726\u00b11.658", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp105", "Baseline MCICA", "0.843\u00b10.063", "28.962\u00b13.175", "-14.643\u00b10.020", "1.811\u00b10.852", "156.248\u00b194.271"],
    ["sub-xp105", "Amortized MCICA", "0.796\u00b10.060", "27.215\u00b12.226", "-5.00e8\u00b15.00e8", "2.392\u00b10.871", "0.083\u00b10.002"],
    ["sub-xp105", "Flow MCICA", "0.782\u00b10.037", "26.336\u00b11.007", "41.500\u00b11.653", "2.540\u00b10.561", "0.254\u00b10.006"],
    ["sub-xp105", "Adaptive Basis", "0.922\u00b10.010", "32.848\u00b10.745", "-57.594\u00b10.177", "0.608\u00b10.135", "55.189\u00b11.839"],
    ["sub-xp106", "Corrupted", "0.832\u00b10.042", "27.481\u00b11.722", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp106", "Baseline MCICA", "0.827\u00b10.044", "27.468\u00b11.754", "-14.640\u00b10.014", "2.149\u00b10.531", "231.960\u00b1101.160"],
    ["sub-xp106", "Amortized MCICA", "0.826\u00b10.039", "27.801\u00b11.658", "-6.25e8\u00b14.84e8", "2.065\u00b10.638", "0.449\u00b10.540"],
    ["sub-xp106", "Flow MCICA", "0.778\u00b10.022", "25.687\u00b10.715", "38.023\u00b16.379", "2.668\u00b10.261", "0.925\u00b11.051"],
    ["sub-xp106", "Adaptive Basis", "0.924\u00b10.011", "33.259\u00b11.074", "-55.609\u00b10.125", "0.626\u00b10.184", "54.036\u00b13.315"],
    ["sub-xp107", "Corrupted", "0.818\u00b10.047", "26.285\u00b11.645", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp107", "Baseline MCICA", "0.826\u00b10.054", "26.640\u00b11.928", "-14.660\u00b10.017", "2.000\u00b10.625", "204.693\u00b1106.088"],
    ["sub-xp107", "Amortized MCICA", "0.784\u00b10.038", "25.716\u00b11.326", "-5.00e8\u00b15.00e8", "2.547\u00b10.373", "0.276\u00b10.515"],
    ["sub-xp107", "Flow MCICA", "0.770\u00b10.027", "24.937\u00b10.795", "44.063\u00b14.317", "2.664\u00b10.276", "0.726\u00b11.240"],
    ["sub-xp107", "Adaptive Basis", "0.917\u00b10.014", "30.858\u00b11.190", "-57.996\u00b10.217", "0.656\u00b10.308", "57.286\u00b12.745"],
    ["sub-xp108", "Corrupted", "0.831\u00b10.040", "27.048\u00b11.431", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp108", "Baseline MCICA", "0.830\u00b10.041", "26.993\u00b11.478", "-14.647\u00b10.013", "2.152\u00b10.537", "258.361\u00b191.012"],
    ["sub-xp108", "Amortized MCICA", "0.841\u00b10.052", "27.935\u00b11.935", "-5.00e8\u00b15.00e8", "1.875\u00b10.710", "0.695\u00b11.618"],
    ["sub-xp108", "Flow MCICA", "0.790\u00b10.020", "25.711\u00b10.627", "39.306\u00b15.661", "2.482\u00b10.314", "1.477\u00b13.145"],
    ["sub-xp108", "Adaptive Basis", "0.915\u00b10.014", "31.044\u00b10.904", "-57.263\u00b10.166", "0.686\u00b10.322", "55.050\u00b11.750"],
    ["sub-xp109", "Corrupted", "0.808\u00b10.045", "26.326\u00b11.583", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp109", "Baseline MCICA", "0.805\u00b10.047", "26.334\u00b11.564", "-14.654\u00b10.017", "2.163\u00b10.545", "206.003\u00b1105.877"],
    ["sub-xp109", "Amortized MCICA", "0.812\u00b10.038", "26.976\u00b11.768", "-2.50e8\u00b14.33e8", "2.111\u00b10.511", "0.304\u00b10.385"],
    ["sub-xp109", "Flow MCICA", "0.787\u00b10.029", "25.742\u00b10.890", "41.873\u00b17.846", "2.292\u00b10.343", "0.889\u00b11.043"],
    ["sub-xp109", "Adaptive Basis", "0.908\u00b10.019", "30.905\u00b10.964", "-58.121\u00b10.100", "0.708\u00b10.232", "54.934\u00b11.121"],
    ["sub-xp110", "Corrupted", "0.810\u00b10.046", "26.071\u00b11.566", "\u2014", "2.137\u00b10.526", "0.000\u00b10.000"],
    ["sub-xp110", "Baseline MCICA", "0.815\u00b10.055", "26.472\u00b11.879", "-14.662\u00b10.022", "2.042\u00b10.673", "162.212\u00b189.354"],
    ["sub-xp110", "Amortized MCICA", "0.802\u00b10.063", "26.541\u00b11.940", "-7.50e8\u00b14.33e8", "2.226\u00b10.808", "0.083\u00b10.001"],
    ["sub-xp110", "Flow MCICA", "0.765\u00b10.023", "24.814\u00b10.821", "35.801\u00b16.037", "2.550\u00b10.287", "0.351\u00b10.261"],
    ["sub-xp110", "Adaptive Basis", "0.902\u00b10.014", "30.359\u00b10.675", "-57.286\u00b10.135", "0.823\u00b10.189", "55.995\u00b11.717"],
]
add_styled_table(doc, app_headers, app_data, font_size=Pt(7))

# ════════════════════════════════════════
# 15. CONCLUSIONS
# ════════════════════════════════════════
doc.add_heading("15. Conclusions", level=1)

conclusions = [
    "Adaptive Basis MCICA is the most robust method in this benchmark for "
    "image fidelity and parameter recovery.",
    "Baseline MCICA remains an important classical reference but is slower "
    "and optimization-sensitive.",
    "Amortized MCICA offers major speed gains; interpretation should consider "
    "feature compression and top-k reconstruction.",
    "Flow MCICA introduces nonlinear source-separation flexibility; objective "
    "values should be interpreted within flow objective family.",
]
for c in conclusions:
    doc.add_paragraph(c, style="List Bullet")

# ── Save ──
doc.save(OUT_DOCX)
print(f"Saved DOCX report: {OUT_DOCX}")
