#!/usr/bin/env python3
"""Redraw the MCICA dataset-context figure with readable labels and real BOLD slices.

This script intentionally avoids nibabel so it can run in lightweight plotting
environments. It parses the NIfTI-1 header directly, reads a representative
frame, and creates a publication-style schematic for the report/deck.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


DTYPE_MAP = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    512: "u2",
    768: "u4",
}


def read_nifti_gz(path: Path) -> tuple[np.ndarray, dict]:
    with gzip.open(path, "rb") as f:
        hdr = f.read(352)
        sizeof_hdr = struct.unpack("<i", hdr[:4])[0]
        endian = "<" if sizeof_hdr == 348 else ">"
        if struct.unpack(endian + "i", hdr[:4])[0] != 348:
            raise ValueError(f"{path} does not look like a NIfTI-1 file")
        dims = struct.unpack(endian + "8h", hdr[40:56])
        datatype = struct.unpack(endian + "h", hdr[70:72])[0]
        bitpix = struct.unpack(endian + "h", hdr[72:74])[0]
        pixdim = struct.unpack(endian + "8f", hdr[76:108])
        vox_offset = struct.unpack(endian + "f", hdr[108:112])[0]
        scl_slope = struct.unpack(endian + "f", hdr[112:116])[0]
        scl_inter = struct.unpack(endian + "f", hdr[116:120])[0]
        dtype_code = DTYPE_MAP.get(datatype)
        if dtype_code is None:
            raise ValueError(f"Unsupported NIfTI datatype code {datatype}")
        f.seek(int(vox_offset))
        buf = f.read()

    shape = tuple(int(v) for v in dims[1 : 1 + dims[0]])
    arr = np.frombuffer(buf, dtype=np.dtype(endian + dtype_code))
    n_expected = int(np.prod(shape))
    arr = arr[:n_expected].reshape(shape, order="F").astype(np.float32)
    if scl_slope and not np.isnan(scl_slope) and float(scl_slope) != 0.0:
        arr = arr * float(scl_slope) + float(scl_inter)
    meta = {
        "shape": shape,
        "pixdim": pixdim,
        "datatype": datatype,
        "bitpix": bitpix,
    }
    return arr, meta


def load_events(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    base = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
    return ImageFont.truetype(base, size)


def wrap(text: str, width: int) -> str:
    out: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(paragraph, width=width, break_long_words=False))
    return "\n".join(out)


def draw_wrapped(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, width: int, spacing: int = 7) -> None:
    draw.multiline_text(xy, wrap(text, width), font=fnt, fill=fill, spacing=spacing)


def rounded(draw: ImageDraw.ImageDraw, box, radius: int, fill, outline=None, width: int = 3) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw: ImageDraw.ImageDraw, x1, y1, x2, y2, fill, width=6) -> None:
    draw.line((x1, y1, x2, y2), fill=fill, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    size = 24
    pts = [
        (x2, y2),
        (x2 + size * math.cos(ang + 2.55), y2 + size * math.sin(ang + 2.55)),
        (x2 + size * math.cos(ang - 2.55), y2 + size * math.sin(ang - 2.55)),
    ]
    draw.polygon(pts, fill=fill)


def normalize_slice(sl: np.ndarray) -> Image.Image:
    vals = sl[np.isfinite(sl)]
    lo, hi = np.percentile(vals, [2, 99.5])
    x = np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1)
    img = Image.fromarray(np.uint8(x * 255), mode="L")
    img = ImageOps.autocontrast(img)
    img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return img.convert("RGB")


def paste_slice(canvas: Image.Image, img: Image.Image, box, label: str, draw: ImageDraw.ImageDraw, navy, dark) -> None:
    x0, y0, x1, y1 = box
    side = min(x1 - x0, y1 - y0 - 34)
    thumb = img.resize((side, side), Image.Resampling.BICUBIC)
    rounded(draw, (x0, y0, x0 + side, y0 + side), 14, (10, 17, 30), outline=(205, 215, 232), width=3)
    canvas.paste(thumb, (x0, y0))
    draw.text((x0, y0 + side + 10), label, font=font(24, True), fill=navy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bold", type=Path, required=True)
    ap.add_argument("--bold-json", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    data, meta = read_nifti_gz(args.bold)
    bold_meta = load_json(args.bold_json)
    events = load_events(args.events)
    summary = load_json(args.summary_json) if args.summary_json and args.summary_json.exists() else {}
    ref_diag = summary.get("reference_selection_diagnostics", {})
    if not ref_diag:
        viz = summary.get("visualization", {})
        ref_diag = {
            "reference_indices": [viz.get("slice_target_timepoint_index", 73)]
            + list(viz.get("slice_reference_indices", [])),
            "target_indices": [viz.get("slice_target_timepoint_index", 73)],
        }
    ref_idx = [int(x) for x in ref_diag.get("reference_indices", [])]
    target_idx = [int(x) for x in ref_diag.get("target_indices", [])]
    medoid = ref_idx[0] if ref_idx else min(73, data.shape[3] - 1)

    shape = meta["shape"]
    tr = float(bold_meta.get("RepetitionTime", meta["pixdim"][4] if len(meta["pixdim"]) > 4 else 2.0))
    duration = shape[3] * tr
    vox = meta["pixdim"][1:4]
    counts: dict[str, int] = {}
    for row in events:
        counts[row.get("trial_type", "")] = counts.get(row.get("trial_type", ""), 0) + 1

    z_values = [max(0, shape[2] // 4), shape[2] // 2, min(shape[2] - 1, 3 * shape[2] // 4)]
    slices = [normalize_slice(data[:, :, z, medoid]) for z in z_values]
    clean = normalize_slice(data[:, :, shape[2] // 2, medoid])
    corr = clean.rotate(5.0, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0))
    corr = ImageOps.expand(corr, border=0)
    corr = Image.fromarray(np.roll(np.asarray(corr), shift=(5, -4), axis=(0, 1)))

    W, H = 3200, 1900
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    navy = (13, 31, 59)
    dark = (29, 38, 55)
    muted = (93, 111, 139)
    teal = (32, 179, 166)
    orange = (235, 132, 46)
    green = (69, 165, 104)
    red = (210, 77, 72)
    gray_bg = (247, 249, 253)
    border = (211, 221, 235)

    draw.rectangle((0, 0, W, 150), fill=navy)
    draw.text((70, 42), "Benchmark input data: 4D motor-localizer BOLD fMRI", font=font(52, True), fill="white")
    draw.text((70, 103), "The benchmark corrects BOLD intensity volumes, not structural T1 scans and not activation maps.", font=font(28), fill=(204, 214, 230))

    # Panel A: actual BOLD volume thumbnails and modality facts.
    left = (80, 220, 1450, 1330)
    rounded(draw, left, 28, gray_bg, outline=border, width=4)
    draw.text((left[0] + 45, left[1] + 38), "A. What is one data point?", font=font(38, True), fill=navy)
    draw_wrapped(
        draw,
        (left[0] + 45, left[1] + 92),
        "One time point is one 3D BOLD/EPI volume acquired during the motor-localizer run. The figure below uses actual slices from sub-xp101.",
        font(27),
        dark,
        width=61,
        spacing=8,
    )
    sx = left[0] + 65
    for i, (sl, z) in enumerate(zip(slices, z_values)):
        paste_slice(img, sl, (sx + i * 300, 430, sx + i * 300 + 245, 720), f"axial z={z}, t={medoid}", draw, navy, dark)

    info_x = left[0] + 45
    y = 785
    facts = [
        ("File pattern", "sub-xp*/func/*_task-motorloc_bold.nii.gz"),
        ("Array shape", f"{shape[0]} x {shape[1]} x {shape[2]} x {shape[3]}"),
        ("Voxel size", f"{vox[0]:.2f} x {vox[1]:.2f} x {vox[2]:.1f} mm"),
        ("Timing", f"TR = {tr:.1f}s; run = {duration:.0f}s"),
        ("Task events", f"{len(events)} events: {counts.get('Rest', 0)} Rest, {counts.get('Task-ME', 0)} Task-ME"),
    ]
    for label, value in facts:
        draw.text((info_x, y), label, font=font(25, True), fill=navy)
        draw.text((info_x + 245, y), value, font=font(25), fill=dark)
        y += 58
    rounded(draw, (info_x, 1138, left[2] - 55, 1278), 22, (255, 244, 242), outline=red, width=3)
    draw.text((info_x + 28, 1160), "Not used as model input", font=font(28, True), fill=red)
    draw.text((info_x + 28, 1205), "T1 anatomy, segmentation masks, or GLM activation maps", font=font(28, True), fill=dark)

    # Panel B: temporal/event/reference timeline.
    right = (1530, 220, 3120, 1330)
    rounded(draw, right, 28, gray_bg, outline=border, width=4)
    draw.text((right[0] + 45, right[1] + 38), "B. Where references and targets come from", font=font(38, True), fill=navy)
    draw_wrapped(
        draw,
        (right[0] + 45, right[1] + 92),
        "The full BOLD run is a time series. Reference frames are low-motion frames selected by discrepancy; synthetic target frames are held-out BOLD frames corrupted by known rigid motion.",
        font(27),
        dark,
        width=75,
        spacing=8,
    )
    tx0, tx1 = right[0] + 80, right[2] - 80
    ty = 585
    draw.line((tx0, ty, tx1, ty), fill=dark, width=4)
    # Event bars.
    for row in events:
        onset = float(row["onset"])
        dur = float(row["duration"])
        tt = row.get("trial_type", "")
        x0 = tx0 + (onset / duration) * (tx1 - tx0)
        x1 = tx0 + ((onset + dur) / duration) * (tx1 - tx0)
        color = (186, 197, 214) if tt == "Rest" else teal
        draw.rounded_rectangle((x0, ty - 72, x1, ty - 26), radius=8, fill=color)
    # Frame ticks and labels.
    for sec in range(0, int(duration) + 1, 40):
        x = tx0 + (sec / duration) * (tx1 - tx0)
        draw.line((x, ty - 8, x, ty + 8), fill=muted, width=2)
        draw.text((x - 24, ty + 18), f"{sec}s", font=font(19), fill=muted)
    # References and targets.
    for idx in ref_idx:
        x = tx0 + ((idx * tr) / duration) * (tx1 - tx0)
        draw.ellipse((x - 9, ty + 78, x + 9, ty + 96), fill=green)
    for idx in target_idx:
        x = tx0 + ((idx * tr) / duration) * (tx1 - tx0)
        draw.polygon([(x, ty + 122), (x + 12, ty + 134), (x, ty + 146), (x - 12, ty + 134)], fill=red)
    mx = tx0 + ((medoid * tr) / duration) * (tx1 - tx0)
    draw.line((mx, ty - 95, mx, ty + 170), fill=green, width=4)
    draw.text((mx + 15, ty + 154), f"medoid ref t={medoid}", font=font(23, True), fill=green)
    draw.text((tx0, ty - 130), "Event blocks: Rest (gray) and Task-ME (teal)", font=font(24, True), fill=navy)
    draw.text((tx0, ty + 78), "selected reference frames", font=font(24), fill=green)
    draw.text((tx0, ty + 124), "synthetic evaluation targets", font=font(24), fill=red)

    # Small legend / explanation cards.
    card_y = 835
    cards = [
        ("Observed run", "all frames are real BOLD/EPI volumes"),
        ("References R", "low-motion frames used as statistical anchor"),
        ("Targets", "clean frames later corrupted synthetically"),
    ]
    for i, (title, txt) in enumerate(cards):
        x = right[0] + 70 + i * 485
        rounded(draw, (x, card_y, x + 430, card_y + 170), 22, "white", outline=border, width=3)
        draw.text((x + 25, card_y + 28), title, font=font(28, True), fill=navy)
        draw_wrapped(draw, (x + 25, card_y + 72), txt, font(24), dark, width=27, spacing=6)
    rounded(draw, (right[0] + 70, 1038, right[2] - 70, 1228), 22, (236, 250, 247), outline=teal, width=4)
    draw_wrapped(
        draw,
        (right[0] + 105, 1078),
        "Important interpretation: motor-task events give context and future validation targets. The supervised target for this benchmark is not an activation label; it is the original clean BOLD intensity frame.",
        font(28, True),
        dark,
        width=82,
        spacing=9,
    )

    # Panel C: benchmark unit.
    bottom = (80, 1405, 3120, 1815)
    rounded(draw, bottom, 28, (250, 252, 255), outline=border, width=4)
    draw.text((bottom[0] + 45, bottom[1] + 34), "C. Synthetic correction unit used for every method", font=font(38, True), fill=navy)
    bx = bottom[0] + 80
    by = bottom[1] + 118
    # thumbnails
    clean_thumb = clean.resize((190, 190), Image.Resampling.BICUBIC)
    corr_thumb = corr.resize((190, 190), Image.Resampling.BICUBIC)
    img.paste(clean_thumb, (bx, by))
    draw.rectangle((bx, by, bx + 190, by + 190), outline=border, width=3)
    draw.text((bx, by + 205), "clean BOLD frame", font=font(24, True), fill=navy)
    arrow(draw, bx + 230, by + 95, bx + 390, by + 95, orange, 7)
    rounded(draw, (bx + 405, by + 25, bx + 705, by + 165), 20, (255, 245, 235), outline=orange, width=4)
    draw.text((bx + 432, by + 58), "known rigid\nmotion applied", font=font(25, True), fill=dark, spacing=6)
    arrow(draw, bx + 725, by + 95, bx + 870, by + 95, orange, 7)
    img.paste(corr_thumb, (bx + 895, by))
    draw.rectangle((bx + 895, by, bx + 1085, by + 190), outline=border, width=3)
    draw.text((bx + 888, by + 205), "corrupted BOLD", font=font(24, True), fill=navy)
    arrow(draw, bx + 1125, by + 95, bx + 1290, by + 95, teal, 7)
    rounded(draw, (bx + 1310, by + 8, bx + 1800, by + 182), 22, (235, 250, 247), outline=teal, width=4)
    draw.text((bx + 1340, by + 35), "MCICA-family\ncorrection", font=font(28, True), fill=navy, spacing=8)
    draw.text((bx + 1600, by + 45), "Baseline\nAmortized\nFlow\nAdaptive", font=font(23), fill=dark, spacing=7)
    arrow(draw, bx + 1825, by + 95, bx + 1985, by + 95, green, 7)
    rounded(draw, (bx + 2010, by + 8, bx + 2530, by + 182), 22, (235, 248, 239), outline=green, width=4)
    draw.text((bx + 2040, by + 38), "metrics vs clean frame", font=font(28, True), fill=navy)
    draw.text((bx + 2040, by + 90), "SSIM, PSNR, parameter error, runtime", font=font(25), fill=dark)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.output)


if __name__ == "__main__":
    main()
