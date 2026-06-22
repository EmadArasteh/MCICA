#!/usr/bin/env python3
"""
Generate a professionally styled MCICA Benchmark Presentation (PPTX).

Features:
- Dark gradient-style backgrounds with high contrast text
- Proper title/subtitle hierarchy with readable fonts
- Descriptive content matching the PDF report's depth
- All figures from both figures_multisub/ and figures_presentation/
- Per-subject slice comparisons
- Professional color palette and consistent layout
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_MULTI = os.path.join(BASE, "figures_multisub")
FIG_PRES = os.path.join(BASE, "figures_presentation")
OUT_PPTX = os.path.join(BASE, "mcica_multisubject_extended_report.pptx")

# ── Color palette ──
BG_DARK = RGBColor(0x1B, 0x1F, 0x3B)       # deep navy
BG_MID  = RGBColor(0x27, 0x2D, 0x5A)        # medium navy
ACCENT1 = RGBColor(0x00, 0xB4, 0xD8)        # bright cyan
ACCENT2 = RGBColor(0x90, 0xE0, 0xEF)        # light cyan
ACCENT3 = RGBColor(0xFF, 0xC1, 0x07)        # gold/amber
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
LGRAY   = RGBColor(0xCC, 0xCC, 0xCC)
TITLE_C = RGBColor(0xFF, 0xFF, 0xFF)
BODY_C  = RGBColor(0xE0, 0xE0, 0xE0)
TABLE_HDR_BG = RGBColor(0x00, 0x7B, 0xBB)
TABLE_ROW_BG1 = RGBColor(0x1E, 0x23, 0x4A)
TABLE_ROW_BG2 = RGBColor(0x28, 0x2E, 0x5C)
TABLE_BEST_BG = RGBColor(0x00, 0x6D, 0x32)  # green highlight for best


prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
W = prs.slide_width
H = prs.slide_height


def _add_gradient_bg(slide, top_color=BG_DARK, bot_color=BG_MID):
    """Add a two-stop linear gradient background."""
    bg = slide.background
    fill = bg.fill
    fill.gradient()
    fill.gradient_stops[0].color.rgb = top_color
    fill.gradient_stops[0].position = 0.0
    fill.gradient_stops[1].color.rgb = bot_color
    fill.gradient_stops[1].position = 1.0


def _add_accent_bar(slide, y=Inches(0), height=Inches(0.06),
                    color=ACCENT1, width=None):
    """Thin horizontal accent bar."""
    w = width or W
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, y, w, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def _add_footer(slide, text="MCICA Multi-Subject Benchmark  |  April 2026"):
    """Small footer at the bottom."""
    left = Inches(0.4)
    top = H - Inches(0.35)
    txBox = slide.shapes.add_textbox(left, top, W - Inches(0.8), Inches(0.3))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(9)
    p.font.color.rgb = LGRAY
    p.alignment = PP_ALIGN.CENTER


def _add_slide_number(slide, num):
    """Slide number in bottom-right corner."""
    txBox = slide.shapes.add_textbox(W - Inches(0.8), H - Inches(0.35),
                                      Inches(0.5), Inches(0.3))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = str(num)
    p.font.size = Pt(9)
    p.font.color.rgb = LGRAY
    p.alignment = PP_ALIGN.RIGHT


def _title_text(slide, text, left=Inches(0.6), top=Inches(0.3),
                width=None, font_size=Pt(32), color=TITLE_C, bold=True):
    """Add a title text box."""
    w = width or (W - Inches(1.2))
    txBox = slide.shapes.add_textbox(left, top, w, Inches(0.7))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = font_size
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = PP_ALIGN.LEFT
    return txBox


def _body_text(slide, text, left=Inches(0.6), top=Inches(1.2),
               width=None, height=None, font_size=Pt(16), color=BODY_C,
               bold=False, alignment=PP_ALIGN.LEFT, spacing=1.2):
    """Add a body text box with paragraph text."""
    w = width or (W - Inches(1.2))
    h = height or (H - top - Inches(0.6))
    txBox = slide.shapes.add_textbox(left, top, w, h)
    tf = txBox.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = font_size
        p.font.color.rgb = color
        p.font.bold = bold
        p.alignment = alignment
        p.space_after = Pt(spacing * 4)
    return txBox


def _bullet_text(slide, bullets, left=Inches(0.6), top=Inches(1.3),
                 width=None, height=None, font_size=Pt(15), color=BODY_C,
                 bullet_color=ACCENT1, spacing=1.15):
    """Add bulleted list."""
    w = width or (W - Inches(1.2))
    h = height or (H - top - Inches(0.6))
    txBox = slide.shapes.add_textbox(left, top, w, h)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = b
        p.font.size = font_size
        p.font.color.rgb = color
        p.level = 0
        p.space_after = Pt(spacing * 6)
        pPr = p._pPr
        if pPr is None:
            pPr = p._p.get_or_add_pPr()
        buClr = pPr.makeelement(qn("a:buClr"), {})
        srgb = buClr.makeelement(qn("a:srgbClr"), {"val": "%02X%02X%02X" % (bullet_color[0], bullet_color[1], bullet_color[2])})
        buClr.append(srgb)
        pPr.append(buClr)
        buChar = pPr.makeelement(qn("a:buChar"), {"char": "\u25CF"})
        pPr.append(buChar)
    return txBox


def _add_image_safe(slide, img_path, left, top, width=None, height=None):
    """Add image if file exists, return shape or None."""
    if not os.path.isfile(img_path):
        return None
    kwargs = {"image_file": img_path, "left": left, "top": top}
    if width:
        kwargs["width"] = width
    if height:
        kwargs["height"] = height
    return slide.shapes.add_picture(**kwargs)


def new_slide(prs):
    """Create blank slide."""
    layout = prs.slide_layouts[6]  # blank
    return prs.slides.add_slide(layout)


def make_standard_slide(title, bullets_list=None, body=None, img_path=None,
                        img_left=None, img_top=None, img_width=None,
                        img_height=None, text_width=None, text_left=None):
    """Create a standard slide with title, optional bullets/body, optional image."""
    slide = new_slide(prs)
    _add_gradient_bg(slide)
    _add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
    sn = len(prs.slides)
    _add_slide_number(slide, sn)
    _add_footer(slide)
    _title_text(slide, title)

    t_left = text_left or Inches(0.6)
    t_width = text_width or (W - Inches(1.2))

    if img_path and os.path.isfile(img_path):
        t_width = text_width or Inches(4.8)
        il = img_left or (W - Inches(8.0))
        it = img_top or Inches(1.2)
        iw = img_width or Inches(7.5)
        ih = img_height or Inches(5.5)
        _add_image_safe(slide, img_path, il, it, iw, ih)

    if bullets_list:
        _bullet_text(slide, bullets_list, left=t_left, top=Inches(1.2),
                     width=t_width)
    elif body:
        _body_text(slide, body, left=t_left, top=Inches(1.2), width=t_width)
    return slide


def make_two_col_img_slide(title, img_path, bullets_list,
                           img_frac=0.6, img_top=Inches(1.4)):
    """Image on the left, bullets on the right."""
    slide = new_slide(prs)
    _add_gradient_bg(slide)
    _add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
    sn = len(prs.slides)
    _add_slide_number(slide, sn)
    _add_footer(slide)
    _title_text(slide, title)

    img_w = W * img_frac - Inches(0.4)
    il = Inches(0.4)
    ih = H - img_top - Inches(0.6)
    _add_image_safe(slide, img_path, il, img_top, img_w, ih)

    txt_left = W * img_frac + Inches(0.2)
    txt_w = W * (1 - img_frac) - Inches(0.6)
    _bullet_text(slide, bullets_list, left=txt_left, top=Inches(1.4),
                 width=txt_w, font_size=Pt(14))
    return slide


def make_full_img_slide(title, img_path, caption=None):
    """Full-width image slide with optional caption."""
    slide = new_slide(prs)
    _add_gradient_bg(slide)
    _add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
    sn = len(prs.slides)
    _add_slide_number(slide, sn)
    _add_footer(slide)
    _title_text(slide, title)

    it = Inches(1.1)
    ih = H - it - Inches(0.7)
    iw = W - Inches(1.0)
    _add_image_safe(slide, img_path, Inches(0.5), it, iw, ih)

    if caption:
        _body_text(slide, caption, top=H - Inches(0.65),
                   font_size=Pt(10), color=LGRAY,
                   alignment=PP_ALIGN.CENTER, height=Inches(0.3))
    return slide


def _add_table(slide, headers, rows, left=Inches(0.5), top=Inches(1.3),
               col_widths=None, font_size=Pt(11), best_col=None, best_row=None):
    """Add a styled table."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    width = W - Inches(1.0)
    height = Inches(0.3) * n_rows
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = tbl_shape.table

    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = cw

    for i, h in enumerate(headers):
        cell = tbl.cell(0, i)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            p.font.size = font_size
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.CENTER
        cell.fill.solid()
        cell.fill.fore_color.rgb = TABLE_HDR_BG

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = font_size
                p.font.color.rgb = WHITE
                if c_idx == 0:
                    p.alignment = PP_ALIGN.LEFT
                else:
                    p.alignment = PP_ALIGN.CENTER
            bg = TABLE_ROW_BG1 if r_idx % 2 == 0 else TABLE_ROW_BG2
            if best_row is not None and r_idx == best_row:
                bg = TABLE_BEST_BG
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg

    return tbl_shape


# ====================================================================
# BUILD SLIDES
# ====================================================================

# ── SLIDE 1: Title ──
slide = new_slide(prs)
_add_gradient_bg(slide, top_color=RGBColor(0x0D, 0x11, 0x2B),
                 bot_color=RGBColor(0x1B, 0x1F, 0x3B))
_add_accent_bar(slide, y=Inches(0), height=Inches(0.08), color=ACCENT1)
_add_accent_bar(slide, y=H - Inches(0.08), height=Inches(0.08), color=ACCENT3)
_title_text(slide,
    "MCICA Multi-Subject Benchmark Report",
    top=Inches(2.0), font_size=Pt(44), color=WHITE)
_body_text(slide,
    "Methodology-Focused Revision  \u2014  Comprehensive Evaluation\nof Four Motion-Correction Approaches on fMRI BOLD Data",
    top=Inches(3.2), font_size=Pt(22), color=ACCENT2,
    alignment=PP_ALIGN.LEFT)
_body_text(slide,
    "Subjects: sub-xp101 \u2013 sub-xp110  |  Dataset: ds002336 Motor-Localizer\nBenchmark Run: full_multisub_20260409_173743  |  April 2026",
    top=Inches(4.6), font_size=Pt(16), color=LGRAY,
    alignment=PP_ALIGN.LEFT)
shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(4.3),
                                Inches(5.0), Inches(0.04))
shape.fill.solid()
shape.fill.fore_color.rgb = ACCENT1
shape.line.fill.background()

# ── SLIDE 2: Executive Summary ──
make_standard_slide(
    "Executive Summary",
    bullets_list=[
        "Adaptive Basis MCICA is the most reliable method: best SSIM (0.912), "
        "best PSNR (31.4 dB), and lowest parameter recovery error (0.70) "
        "across all 10 subjects.",
        "Baseline MCICA serves as the classical iterative reference; it produces "
        "modest gains but at the highest computational cost (~207 s per case).",
        "Amortized MCICA trades fidelity for speed: sub-second inference "
        "makes it the latency-optimal choice for real-time or large-scale pipelines.",
        "Flow MCICA introduces a nonlinear invertible objective family; its "
        "objective values are not directly comparable to baseline magnitudes, and "
        "image-space quality lags in this configuration.",
        "All methods are evaluated under identical synthetic corruption, "
        "reference selection, and metric protocols to ensure fair comparison."
    ]
)

# ── SLIDE 3: Agenda ──
make_standard_slide(
    "Agenda",
    bullets_list=[
        "1.  Original MCICA Paper Baseline and Data Modality",
        "2.  Problem Framing: Why Motion Correction Still Matters",
        "3.  End-to-End Benchmark Pipeline",
        "4.  Method Variants: Baseline, Amortized, Flow, Adaptive Basis",
        "5.  Synthetic Evaluation Setup and Metrics",
        "6.  Quantitative Results: Global and Per-Subject Tables",
        "7.  Visual Evidence: Heatmaps, Scorecards, Slice Comparisons",
        "8.  Training and Optimization Diagnostics",
        "9.  Conclusions and Recommendations"
    ]
)

# ── SLIDE 4: What Data Are We Correcting? ──
make_two_col_img_slide(
    "What Data Are We Correcting?",
    os.path.join(FIG_MULTI, "figure0_dataset_context.png"),
    [
        "Input: 4-D task fMRI BOLD/EPI volumes (NOT T1 anatomical, "
        "NOT precomputed activation maps).",
        "Dataset: Motor-localizer paradigm from ds002336 (10 subjects, "
        "sub-xp101 through sub-xp110).",
        "Clean target: An observed BOLD frame before any synthetic corruption "
        "is applied.",
        "Corruption: Known synthetic rigid motion (translations + rotations) "
        "applied to the clean frame.",
        "Goal: Recover the original BOLD intensity volume from the "
        "motion-corrupted observation.",
        "Voxel grid: 106\u00d7106\u00d732 voxels at ~2.0\u00d72.0\u00d74.0 mm, "
        "TR = 2.0 s, 3T Siemens Verio scanner."
    ]
)

# ── SLIDE 5: Paper Baseline Context ──
make_two_col_img_slide(
    "Baseline from the Original MCICA Paper (Liao, Krolik, McKeown 2005)",
    os.path.join(FIG_MULTI, "figure0_paper_baseline_context.png"),
    [
        "The original MCICA formulation (IEEE TMI 2005) frames fMRI motion "
        "as a statistical problem, not just a registration problem.",
        "Key insight: Head motion changes which anatomy contributes to "
        "each voxel time course, especially at tissue boundaries.",
        "Motion increases joint entropy of the observed fMRI ensemble X "
        "while decreasing entropy of the ICA outputs Y = \u03c3(WX).",
        "Correction strategy: Optimize basis-weight vector p over transformed "
        "versions of the target volume, rather than resampling to a single "
        "arbitrary reference.",
        "The paper's schematic figures motivate the checks and visualizations "
        "used throughout this benchmark."
    ]
)

# ── SLIDE 6: Paper Figures Guide ──
make_standard_slide(
    "How the Original Paper Figures Guide This Benchmark",
    bullets_list=[
        "Schematic displacement figure \u2192 motivates our boundary-error "
        "visualizations and edge-mismatch analysis.",
        "Objective-vs-displacement result \u2192 motivates plotting objective "
        "behavior against displacement norm / parameter error.",
        "Basis-weight result \u2192 motivates inspecting whether the weight "
        "vector p behaves as a candidate-correction selector.",
        "Transform-coverage figure \u2192 motivates evaluating whether a "
        "finite basis can approximate small translations and rotations.",
        "Real motor-fMRI figures \u2192 motivate validating whether correction "
        "helps recover plausible motor-task structure (not just smooth images)."
    ]
)

# ── SLIDE 7: Data Structure ──
make_standard_slide(
    "Dataset and Data Structure",
    bullets_list=[
        "Dataset root: /scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs",
        "Subjects: sub-xp101 through sub-xp110, each with "
        "func/sub-xp*_task-motorloc_bold.nii.gz",
        "Data modality: 4-D task fMRI BOLD/EPI in original image-space "
        "intensity volumes.",
        "Task metadata: Motor localizer with 16 events (8 Rest, 8 Task-ME) "
        "within run duration.",
        "Example run length: 163 timepoints (sub-xp101), 166 (sub-xp102\u2013xp110). "
        "Voxel grid: 106\u00d7106\u00d732, voxel size ~1.98\u00d71.98\u00d74.0 mm.",
        "Scanner: 3T Siemens Verio, EP/BOLD sequence, TE = 0.023 s, "
        "flip angle = 90\u00b0, TR = 2.0 s."
    ]
)

# ── SLIDE 8: Notation ──
make_standard_slide(
    "Notation and Key Symbols",
    bullets_list=[
        "v_t : Corrupted target volume at timepoint t  |  v^clean : Ground-truth volume before corruption",
        "R : Reference ensemble of low-motion volumes (K \u00d7 N_v)",
        "B : Basis matrix; each row is one candidate corrected volume (M \u00d7 N_v)",
        "p : Basis-combination weights (length M, optimized)  |  p_\u03b8 : Predicted weights from amortized network",
        "W : Linear ICA/unmixing matrix  |  f_\u03b8 : Amortized MLP encoder  |  f_\u03c8 : Invertible flow map",
        "\u03b4 : Synthetic rigid parameters [t_x, t_y, t_z, r_x, r_y, r_z]  |  e_param = ||\u03b4\u0302\u207b\u00b9 \u2212 \u03b4\u207b\u00b9||_2",
        "J_MCICA : MCICA objective \u2248 H(Y) \u2212 H(X)  |  SSIM, PSNR : Image fidelity metrics",
        "I_max : Intensity dynamic range (max \u2212 min)  |  t_run : Runtime per method per case"
    ]
)

# ── SLIDE 9: Why Motion Correction Matters ──
make_standard_slide(
    "Why Motion Correction Still Matters",
    bullets_list=[
        "fMRI signals contain both neural activity and motion-induced variation "
        "that can confound downstream analyses.",
        "Pure rigid registration cannot disentangle all motion-related sources: "
        "motion changes which tissue contributes to each voxel, not just voxel "
        "position.",
        "Slice-boundary effects, interpolation artifacts, and spin-history "
        "effects all contribute to motion-induced signal changes.",
        "The MCICA framework addresses this by jointly optimizing source "
        "separation and motion correction in a principled information-theoretic "
        "framework.",
        "This benchmark provides a fair comparison platform: same data, same "
        "corruption, same evaluation, different correction strategies."
    ]
)

# ── SLIDE 10: Pipeline Overview ──
make_two_col_img_slide(
    "End-to-End Benchmark Pipeline",
    os.path.join(FIG_MULTI, "figure1_methodology_main.png"),
    [
        "Step 1: Select a clean target frame from low-discrepancy timepoints.",
        "Step 2: Apply synthetic rigid motion \u03b4 to generate corrupted volume.",
        "Step 3: Select references R via medoid-based discrepancy ranking.",
        "Step 4: Construct basis B from candidate inverse transforms.",
        "Step 5: Run each method (Baseline / Amortized / Flow / Adaptive) "
        "to produce corrected volume.",
        "Step 6: Evaluate SSIM, PSNR, parameter L2 error, runtime, and "
        "method objective values.",
        "All panels (A\u2013G) show the data flow from input to corrected output."
    ],
    img_frac=0.55
)

# ── SLIDE 11: Synthetic Motion Intuition ──
make_two_col_img_slide(
    "Synthetic Motion: Intuition and Error Patterns",
    os.path.join(FIG_MULTI, "figure2_motion_intuition.png"),
    [
        "Translation and rotation create characteristic boundary mismatch "
        "patterns in the corrupted volume.",
        "Error concentrates at cortical edges and tissue boundaries where "
        "small displacements cause large intensity differences.",
        "Combined motion (translation + rotation) produces complex error "
        "patterns that challenge simple registration approaches.",
        "The difference maps validate why basis-aware correction is needed: "
        "point-wise correction near boundaries requires multiple candidate "
        "transforms.",
        "Rotations sampled from {\u22122, \u22121, 0, 1, 2}\u00b0 per axis; "
        "translations bounded near 0.25 voxels."
    ]
)

# ── SLIDE 12: Metric Explainer ──
make_two_col_img_slide(
    "Metric Interpretation: What \u201cBetter\u201d Means",
    os.path.join(FIG_MULTI, "figure3_metric_explainer.png"),
    [
        "SSIM (higher is better): Structural similarity using local "
        "Gaussian windows (\u03c3 = 1.2 voxels). Captures luminance, contrast, "
        "and structural fidelity.",
        "PSNR (higher is better): Peak signal-to-noise ratio using "
        "dynamic range I_max = max \u2212 min.",
        "Parameter L2 Error (lower is better): Euclidean distance between "
        "estimated and true inverse transform parameters.",
        "Runtime (lower is better): Wall-clock time per correction case.",
        "Objective (higher within family): The MCICA entropy-difference "
        "objective; values are comparable only within the same method "
        "family (baseline vs flow).",
        "Constants: c_1 = (0.01 \u00d7 range)\u00b2, c_2 = (0.03 \u00d7 range)\u00b2."
    ]
)

# ── SLIDE 13: Baseline MCICA ──
make_two_col_img_slide(
    "Baseline MCICA: Classical Iterative Reference",
    os.path.join(FIG_PRES, "baseline_panel.png"),
    [
        "Intuition: Treat motion correction as source separation\u2014combine "
        "basis candidates with weights that maximize statistical independence "
        "under an Infomax-style criterion.",
        "Input: corrupted target v_t, reference ensemble R, basis matrix B.\n"
        "Output: optimized weights p, unmixing matrix W, corrected volume.",
        "Optimization: Joint updates for W (unmixing), p (basis weights), "
        "and \u03bb (Lagrange multiplier) via Eq. 11\u201313-style gradient steps.",
        "Pipeline: Coarse prealignment \u2192 transform pool \u2192 movement-IC "
        "projection \u2192 candidate ranking \u2192 joint (W, p, \u03bb) optimization.",
        "Reconstruction: p\u1d40B with optional global mean/std rescaling.",
        "Tradeoff: Faithful to original MCICA objective but computationally "
        "expensive (~207 s) and potentially sensitive to optimization stability."
    ],
    img_frac=0.42
)

# ── SLIDE 14: Amortized MCICA ──
make_two_col_img_slide(
    "Amortized MCICA: Fastest Inference Path",
    os.path.join(FIG_PRES, "amortized_panel.png"),
    [
        "Intuition: Replace per-case iterative optimization with a learned "
        "one-pass predictor for basis weights.",
        "Feature vector: x_t = [downsample(v_t); \u03bc_R; \u03c3_R] \u2014 explicit "
        "summary statistics, not opaque latent features.",
        "Architecture: MLP encoder predicts logits over basis indices, then "
        "temperature-scaled softmax converts to weights p_\u03b8.",
        "Training loss: \u2212J_MCICA(p_\u03b8, W_\u03c6) + \u03bb_p||p_\u03b8||_2\u00b2 + "
        "\u03bb_w||W_\u03c6||_F\u00b2. Trained offline for 20 epochs.",
        "Reconstruction: Top-k sparsification (k=4) + rigid-transform "
        "synthesis to avoid dense-mixture blur.",
        "Tradeoff: Sub-second inference (~0.22 s); quality depends on "
        "feature compression and training coverage."
    ],
    img_frac=0.42
)

# ── SLIDE 15: Flow MCICA ──
make_two_col_img_slide(
    "Flow MCICA: Nonlinear Objective Family",
    os.path.join(FIG_PRES, "flow_panel.png"),
    [
        "Intuition: Replace linear unmixing with an invertible nonlinear "
        "map to capture complex dependency structures.",
        "Formulation: u = f_\u03c8([\u0076\u0302_t; R]), with objective including "
        "H(u) + E[log|det(\u2202f_\u03c8/\u2202x)|] \u2212 H([\u0076\u0302_t; R]).",
        "The log-determinant term is specific to the flow architecture "
        "and makes objective values non-comparable to baseline magnitudes.",
        "Optimization: Joint basis-logit + flow-parameter optimization "
        "with temperature-scaled softmax and top-k sparsification.",
        "Reconstruction: Sparsified weights mapped to rigid-transform "
        "synthesis (same as Amortized).",
        "Tradeoff: More flexible than linear ICA, but heavier optimization "
        "and calibration-sensitive. Image-space quality lags in this "
        "benchmark configuration."
    ],
    img_frac=0.42
)

# ── SLIDE 16: Adaptive Basis MCICA ──
make_two_col_img_slide(
    "Adaptive Basis MCICA: Candidate Refinement First",
    os.path.join(FIG_PRES, "adaptive_panel.png"),
    [
        "Intuition: Do not spend optimization budget on a fixed dense grid "
        "everywhere\u2014first find promising transform regions, then refine locally.",
        "Step 1: Build coarse candidate set (n_coarse = 20 transforms).",
        "Step 2: Score candidates against reference ensemble by similarity.",
        "Step 3: Keep top-k (k=4) coarse centers.",
        "Step 4: Sample local neighbors around each center using Gaussian "
        "perturbations (\u03c3_t = 0.5, \u03c3_r = 0.5).",
        "Step 5: Run MCICA optimization only on the refined basis.",
        "Reconstruction: Top-k sparse weights \u2192 single rigid transform.",
        "Tradeoff: Best fidelity/recovery compromise in this benchmark "
        "(SSIM 0.912, PSNR 31.4 dB, param L2 0.70) at moderate runtime (~58 s)."
    ],
    img_frac=0.42
)

# ── SLIDE 17: Method Block Diagrams ──
make_full_img_slide(
    "Method Differences at a Glance",
    os.path.join(FIG_MULTI, "figure7_method_block_diagrams.png"),
    "Block diagrams comparing all four MCICA variants: Baseline (iterative joint optimization), "
    "Amortized (learned one-pass), Flow (nonlinear invertible), and Adaptive Basis (refined basis + MCICA)."
)

# ── SLIDE 18: Reference Selection ──
make_two_col_img_slide(
    "Reference-Frame Selection Diagnostics",
    os.path.join(FIG_MULTI, "figure10_reference_selection.png"),
    [
        "For each pair of timepoints (i, j), discrepancy is the mean "
        "coordinate displacement over brain voxels after principal-axes "
        "prealignment.",
        "Medoid index: t* = argmin_t \u2211_j D_tj (the timepoint with minimum "
        "total discrepancy to all others).",
        "Reference set: R = {t*} \u222a top-k nearest neighbors of t*.",
        "This ensures a low-motion anchor ensemble for correction.",
        "Green points: selected low-motion references. Red diamonds: "
        "synthetic target frames.",
        "Representative medoid: timepoint 73 with discrepancy score 0.000."
    ]
)

# ── SLIDE 19: Hyperparameters Overview ──
slide = new_slide(prs)
_add_gradient_bg(slide)
_add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
_add_slide_number(slide, len(prs.slides))
_add_footer(slide)
_title_text(slide, "Model and Training Hyperparameters")

headers_hp = ["Parameter", "Baseline", "Amortized", "Flow", "Adaptive"]
rows_hp = [
    ["Optimizer", "joint_eq1113", "Adam (offline)", "SGD (per-case)", "CEM + MCICA"],
    ["Basis size / candidates", "50", "50", "50", "20 coarse \u2192 refined"],
    ["Steps / epochs", "220 joint steps", "20 epochs", "60 steps", "6 CEM steps"],
    ["Learning rate(s)", "p:0.01, W:0.001", "0.001", "0.005", "\u2014"],
    ["Reconstruction mode", "p\u1d40B + rescale", "param_transform", "param_transform", "param_transform"],
    ["Top-k sparsification", "\u2014", "4", "4", "4"],
    ["Temperature", "\u2014", "0.45", "0.45", "\u2014"],
    ["Interp. order", "3 (cubic)", "3 (cubic)", "3 (cubic)", "3 (cubic)"],
]
_add_table(slide, headers_hp, rows_hp, top=Inches(1.2), font_size=Pt(11))

# ── SLIDE 20: Global Summary Table ──
slide = new_slide(prs)
_add_gradient_bg(slide)
_add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
_add_slide_number(slide, len(prs.slides))
_add_footer(slide)
_title_text(slide, "Global Quantitative Results: Mean \u00b1 Std Across All Subjects")

headers_g = ["Method", "SSIM \u2191", "PSNR \u2191", "Objective \u2191", "Param L2 Err \u2193", "Runtime (s) \u2193"]
rows_g = [
    ["Corrupted",       "0.818 \u00b1 0.045", "26.71 \u00b1 1.69", "\u2014", "2.137 \u00b1 0.526", "0.000"],
    ["Baseline MCICA",  "0.822 \u00b1 0.054", "27.04 \u00b1 2.20", "-14.65 \u00b1 0.02", "2.042 \u00b1 0.659", "206.8 \u00b1 107.2"],
    ["Amortized MCICA", "0.812 \u00b1 0.052", "27.06 \u00b1 2.04", "-5.25e8 \u00b1 4.99e8", "2.143 \u00b1 0.703", "0.22 \u00b1 0.61"],
    ["Flow MCICA",      "0.775 \u00b1 0.035", "25.43 \u00b1 1.20", "41.00 \u00b1 5.89", "2.550 \u00b1 0.457", "0.58 \u00b1 1.25"],
    ["Adaptive Basis",  "0.912 \u00b1 0.018", "31.38 \u00b1 1.37", "-57.39 \u00b1 0.72", "0.704 \u00b1 0.269", "58.2 \u00b1 8.1"],
]
_add_table(slide, headers_g, rows_g, top=Inches(1.2), font_size=Pt(12),
           best_row=4)

_body_text(slide,
    "Adaptive Basis MCICA achieves the best SSIM (0.912), PSNR (31.4 dB), and parameter recovery error (0.70). "
    "Highlighted row indicates the overall best-performing method across image-fidelity metrics.",
    top=Inches(4.8), font_size=Pt(12), color=ACCENT2, height=Inches(0.8))

# ── SLIDE 21: Gain Table ──
slide = new_slide(prs)
_add_gradient_bg(slide)
_add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
_add_slide_number(slide, len(prs.slides))
_add_footer(slide)
_title_text(slide, "Improvement Over Corrupted Input (Average Gain)")

headers_gain = ["Method", "\u0394SSIM \u2191", "\u0394PSNR \u2191", "Param-L2 Reduction \u2191"]
rows_gain = [
    ["Baseline MCICA",  "+0.004", "+0.335 dB", "+0.095"],
    ["Amortized MCICA", "\u22120.006", "+0.351 dB", "\u22120.006"],
    ["Flow MCICA",      "\u22120.043", "\u22121.274 dB", "\u22120.413"],
    ["Adaptive Basis",  "+0.094", "+4.675 dB", "+1.433"],
]
_add_table(slide, headers_gain, rows_gain, top=Inches(1.2), font_size=Pt(13),
           best_row=3)

_bullet_text(slide, [
    "Adaptive Basis provides the largest gain across all three metrics: "
    "+0.094 SSIM, +4.7 dB PSNR, and 1.43 units of parameter-L2 reduction.",
    "Baseline shows modest positive gains; Amortized is near-neutral; "
    "Flow actually degrades image-space quality in this configuration.",
], left=Inches(0.6), top=Inches(3.8), font_size=Pt(13))

# ── SLIDE 22: Scorecard ──
make_two_col_img_slide(
    "Aggregate Scorecard: Visual Comparison",
    os.path.join(FIG_PRES, "global_comparison_scorecard.png"),
    [
        "The scorecard provides a radar-style aggregate view across "
        "all key metrics for each method.",
        "Adaptive Basis dominates SSIM, PSNR, and parameter recovery.",
        "Amortized is the clear winner for runtime efficiency.",
        "Baseline remains the classical reference with moderate "
        "quality and high compute cost.",
        "Flow shows highest raw objective but poorest image-space fidelity."
    ]
)

# ── SLIDE 23: Key Numbers Callout ──
make_full_img_slide(
    "Key Numbers at a Glance",
    os.path.join(FIG_PRES, "key_numbers_callout.png"),
    "Summary callout highlighting the most important quantitative findings across the benchmark."
)

# ── SLIDE 24: SSIM Heatmap ──
make_two_col_img_slide(
    "SSIM Heatmap: Subject-Level Consistency",
    os.path.join(FIG_MULTI, "figure2_ssim_heatmap.png"),
    [
        "Each cell shows mean SSIM for one subject \u00d7 one method combination.",
        "White borders mark the per-subject best method.",
        "Adaptive Basis wins every subject for SSIM (consistent 0.90\u20130.92 range).",
        "Baseline and Amortized cluster near the corrupted baseline (~0.80\u20130.84).",
        "Flow MCICA is consistently the weakest for SSIM in this benchmark.",
        "The heatmap demonstrates that Adaptive Basis is not just best on average "
        "but robust across subjects."
    ]
)

# ── SLIDE 25: PSNR Heatmap ──
make_two_col_img_slide(
    "PSNR Heatmap: Same Ranking Trend",
    os.path.join(FIG_MULTI, "figure3_psnr_heatmap.png"),
    [
        "PSNR heatmap mirrors the SSIM ranking: Adaptive Basis leads all subjects.",
        "Adaptive Basis achieves 30\u201333 dB consistently, while others hover at 25\u201328 dB.",
        "The 4\u20135 dB gap between Adaptive Basis and the next-best method is "
        "substantial and consistent.",
        "Per-subject winners are highlighted with borders.",
        "This confirms that the quality advantage is not driven by a few "
        "outlier subjects."
    ]
)

# ── SLIDE 26: Objective vs Param Error ──
make_two_col_img_slide(
    "Objective vs. Parameter L2 Error",
    os.path.join(FIG_MULTI, "figure4_objective_vs_dispnorm.png"),
    [
        "Scatter plot of MCICA objective value against parameter recovery error.",
        "Objective values are informative within each method family but not "
        "comparable across families (different objective formulations).",
        "Lower parameter error generally correlates with better image quality.",
        "Adaptive Basis clusters in the low-error region (param L2 < 1.0).",
        "Flow has the highest raw objective but also the highest parameter "
        "error, illustrating the non-comparability of objectives."
    ]
)

# ── SLIDE 27: Runtime vs SSIM ──
make_two_col_img_slide(
    "Runtime\u2013Quality Frontier",
    os.path.join(FIG_MULTI, "figure5_runtime_vs_ssim.png"),
    [
        "The Pareto frontier of runtime vs. SSIM reveals three operating regimes:",
        "Latency-optimal: Amortized MCICA (~0.2 s, SSIM ~0.81).",
        "Quality-optimal: Adaptive Basis (~58 s, SSIM ~0.91).",
        "Classical reference: Baseline (~207 s, SSIM ~0.82) \u2014 expensive "
        "for only marginal quality gain.",
        "Flow occupies a non-competitive position: neither fast enough "
        "nor high-quality enough to form a useful operating point.",
        "For practical deployment, Adaptive Basis offers the best "
        "quality-per-second ratio."
    ]
)

# ── SLIDE 28: Best Method Counts ──
make_two_col_img_slide(
    "Best-Method Counts Across Subjects",
    os.path.join(FIG_MULTI, "figure6_best_method_counts.png"),
    [
        "Count of subjects where each method achieves the best score "
        "for each metric.",
        "Adaptive Basis wins 10/10 subjects for SSIM, PSNR, and "
        "parameter L2 error.",
        "Flow wins 10/10 subjects for the raw objective (but this "
        "reflects objective family, not image quality).",
        "This visualization confirms the robustness of the Adaptive "
        "Basis strategy across the full subject pool."
    ]
)

# ── SLIDE 29: Per-Subject Leaderboard ──
slide = new_slide(prs)
_add_gradient_bg(slide)
_add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
_add_slide_number(slide, len(prs.slides))
_add_footer(slide)
_title_text(slide, "Per-Subject Leaderboard")

headers_ps = ["Subject", "Best SSIM", "Best PSNR", "Best Param L2 Err"]
rows_ps = [
    ["sub-xp101", "Adaptive (0.906)", "Adaptive (30.65)", "Adaptive (0.679)"],
    ["sub-xp102", "Adaptive (0.916)", "Adaptive (32.28)", "Adaptive (0.722)"],
    ["sub-xp103", "Adaptive (0.902)", "Adaptive (30.34)", "Adaptive (0.722)"],
    ["sub-xp104", "Adaptive (0.912)", "Adaptive (31.27)", "Adaptive (0.810)"],
    ["sub-xp105", "Adaptive (0.922)", "Adaptive (32.85)", "Adaptive (0.608)"],
    ["sub-xp106", "Adaptive (0.924)", "Adaptive (33.26)", "Adaptive (0.626)"],
    ["sub-xp107", "Adaptive (0.917)", "Adaptive (30.86)", "Adaptive (0.656)"],
    ["sub-xp108", "Adaptive (0.915)", "Adaptive (31.04)", "Adaptive (0.686)"],
    ["sub-xp109", "Adaptive (0.908)", "Adaptive (30.91)", "Adaptive (0.708)"],
    ["sub-xp110", "Adaptive (0.902)", "Adaptive (30.36)", "Adaptive (0.823)"],
]
_add_table(slide, headers_ps, rows_ps, top=Inches(1.2), font_size=Pt(11))

# ── SLIDE 30: Training Diagnostics ──
slide = new_slide(prs)
_add_gradient_bg(slide)
_add_accent_bar(slide, y=Inches(0.0), height=Inches(0.05))
_add_slide_number(slide, len(prs.slides))
_add_footer(slide)
_title_text(slide, "Training and Optimization Diagnostics")

il = Inches(0.3)
it = Inches(1.3)
iw = Inches(6.2)
ih = Inches(5.0)
_add_image_safe(slide, os.path.join(FIG_MULTI, "figure8_training_histories.png"),
                il, it, iw, ih)
_add_image_safe(slide, os.path.join(FIG_MULTI, "figure9_training_aggregate.png"),
                Inches(6.8), it, iw, ih)

# ── SLIDE 31: Training Summary ──
make_standard_slide(
    "Training Diagnostics Summary",
    bullets_list=[
        "Amortized MCICA: Mean loss reduction of 43.7% over 20 epochs "
        "(initial ~87.7 \u2192 final ~49.3). Consistent across all subjects.",
        "Baseline MCICA: Mean objective delta +3.16 over 57 iterations. "
        "Stable convergence pattern.",
        "Flow MCICA: Mean objective delta +39.8 over 60 steps. Large "
        "objective gains do not translate to image-quality gains.",
        "Adaptive Basis: Mean objective delta +0.085 over 6\u20137 CEM steps. "
        "Small objective movement but large image-quality improvement, "
        "because the basis refinement does most of the work before "
        "optimization begins.",
        "Key insight: The adaptive basis pre-selection step is what "
        "drives quality; the subsequent MCICA optimization provides "
        "fine-tuning."
    ]
)

# ── SLIDES 32+: Per-subject slice comparisons ──
subjects = [f"sub-xp{i}" for i in range(101, 111)]
target_tps = {
    "sub-xp101": 73, "sub-xp102": 57, "sub-xp103": 78,
    "sub-xp104": 93, "sub-xp105": 92, "sub-xp106": 65,
    "sub-xp107": 72, "sub-xp108": 73, "sub-xp109": 91,
    "sub-xp110": 74
}

for subj in subjects:
    comp_path = os.path.join(BASE, subj, "figures", "slice_comparison_case_000.png")
    err_path = os.path.join(BASE, subj, "figures", "slice_error_case_000.png")
    tp = target_tps.get(subj, "?")

    if os.path.isfile(comp_path):
        make_full_img_slide(
            f"Slice Comparison: {subj} (target timepoint {tp})",
            comp_path,
            f"Representative axial slices at 35%, 50%, 65% z-extent for {subj}. "
            f"Columns: Clean, Corrupted, and each correction method. "
            f"Yellow circles highlight high-error hotspots (>P98.5 threshold)."
        )

    if os.path.isfile(err_path):
        make_full_img_slide(
            f"Absolute Error Maps: {subj}",
            err_path,
            f"Absolute error |I_method \u2212 I_clean| for {subj}. Darker = lower error. "
            f"Adaptive Basis consistently shows the least residual error across slices."
        )

# ── SLIDE: Conclusions ──
make_standard_slide(
    "Conclusions",
    bullets_list=[
        "Adaptive Basis MCICA is the most robust method in this benchmark: "
        "best image fidelity (SSIM 0.912, PSNR 31.4 dB) and best parameter "
        "recovery (L2 error 0.70) across all 10 subjects.",
        "Baseline MCICA remains an important classical reference, providing "
        "a principled Infomax-based objective, but is 3.5\u00d7 slower than "
        "Adaptive Basis for only marginal quality improvement.",
        "Amortized MCICA offers major speed gains (sub-second inference) "
        "and is the recommended choice when latency is the primary constraint.",
        "Flow MCICA introduces powerful nonlinear source-separation "
        "flexibility, but its objective family is calibration-sensitive and "
        "image-space quality does not match the other methods in this "
        "benchmark configuration.",
        "All methods benefit from the structured evaluation protocol: "
        "same synthetic corruption, same references, same metrics."
    ]
)

# ── SLIDE: Recommendations ──
make_standard_slide(
    "Recommendations and Next Steps",
    bullets_list=[
        "Quality-first default: Use Adaptive Basis MCICA for applications "
        "where image fidelity and parameter accuracy are paramount.",
        "Latency-first default: Use Amortized MCICA for real-time or "
        "large-scale preprocessing pipelines where speed matters most.",
        "Classical reference: Keep Baseline MCICA as a reference line "
        "for methodological comparisons and ablation studies.",
        "Flow MCICA: Treat as promising but calibration-sensitive; "
        "further tuning of the flow architecture and training procedure "
        "may unlock its potential.",
        "Next phase: Broader task validation with real (non-synthetic) "
        "motion, uncertainty estimation for corrected volumes, and "
        "integration with downstream activation analysis pipelines."
    ]
)

# ── SLIDE: Thank You ──
slide = new_slide(prs)
_add_gradient_bg(slide, top_color=RGBColor(0x0D, 0x11, 0x2B),
                 bot_color=RGBColor(0x1B, 0x1F, 0x3B))
_add_accent_bar(slide, y=Inches(0), height=Inches(0.08), color=ACCENT1)
_add_accent_bar(slide, y=H - Inches(0.08), height=Inches(0.08), color=ACCENT3)
_title_text(slide, "Thank You", top=Inches(2.5), font_size=Pt(48), color=WHITE)
_body_text(slide,
    "MCICA Multi-Subject Benchmark Report\n"
    "Methodology-Focused Revision  \u2014  April 2026\n\n"
    "Questions and feedback are welcome.",
    top=Inches(3.8), font_size=Pt(20), color=ACCENT2,
    alignment=PP_ALIGN.CENTER)

# ── Save ──
prs.save(OUT_PPTX)
print(f"Saved improved PPTX: {OUT_PPTX}")
print(f"Total slides: {len(prs.slides)}")
