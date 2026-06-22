#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw


P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

ET.register_namespace("p", P_NS)
ET.register_namespace("a", A_NS)
ET.register_namespace("r", R_NS)

EMU = 914400
SLIDE_W = 9144000
SLIDE_H = 5143500

BG = "081427"
BG2 = "18264A"
TITLE = "F4F7FF"
TEXT = "DDE8F8"
MUTED = "9DB1D1"
TEAL = "27D6C6"
ORANGE = "FF9F45"
GREEN = "55D187"
RED = "FF6B6B"
PANEL = "0E1B33"


def q(ns: str, name: str) -> str:
    return f"{{{ns}}}{name}"


def emu(inches: float) -> str:
    return str(int(round(inches * EMU)))


def ensure_theme_background(path: Path) -> None:
    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), f"#{BG}")
    pix = img.load()
    for y in range(h):
        for x in range(w):
            t = 0.72 * (x / w) + 0.28 * (y / h)
            r0, g0, b0 = (8, 20, 39)
            r1, g1, b1 = (24, 38, 74)
            r = int(r0 * (1 - t) + r1 * t)
            g = int(g0 * (1 - t) + g1 * t)
            b = int(b0 * (1 - t) + b1 * t)
            pix[x, y] = (r, g, b)

    d = ImageDraw.Draw(img, "RGBA")
    for i in range(0, w, 160):
        d.line((i, 0, i + 520, h), fill=(39, 214, 198, 13), width=3)
    d.rectangle((0, 0, w, 78), fill=(5, 13, 28, 180))
    d.rectangle((0, 78, w, 84), fill=(39, 214, 198, 210))
    d.rectangle((w - 360, 84, w, h), fill=(255, 159, 69, 18))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def read_xml(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def write_xml(path: Path, root: ET.Element) -> None:
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def next_shape_id(root: ET.Element) -> int:
    ids = []
    for el in root.iter():
        val = el.attrib.get("id")
        if val and val.isdigit():
            ids.append(int(val))
    return max(ids or [100]) + 1


def set_xfrm(el: ET.Element, x: int, y: int, cx: int, cy: int) -> None:
    sp_pr = el.find(q(P_NS, "spPr")) or el.find(q(P_NS, "spPr"))
    if sp_pr is None:
        sp_pr = ET.SubElement(el, q(P_NS, "spPr"))
    xfrm = sp_pr.find(q(A_NS, "xfrm"))
    if xfrm is None:
        xfrm = ET.SubElement(sp_pr, q(A_NS, "xfrm"))
    off = xfrm.find(q(A_NS, "off"))
    if off is None:
        off = ET.SubElement(xfrm, q(A_NS, "off"))
    ext = xfrm.find(q(A_NS, "ext"))
    if ext is None:
        ext = ET.SubElement(xfrm, q(A_NS, "ext"))
    off.attrib.update({"x": str(x), "y": str(y)})
    ext.attrib.update({"cx": str(cx), "cy": str(cy)})


def set_pic_xfrm(pic: ET.Element, x: float, y: float, w: float, h: float) -> None:
    set_xfrm(pic, int(x * EMU), int(y * EMU), int(w * EMU), int(h * EMU))


def replace_text(sp: ET.Element, text: str) -> None:
    tx = sp.find(q(P_NS, "txBody"))
    if tx is None:
        return
    paras = tx.findall(q(A_NS, "p"))
    if not paras:
        return
    first_run = None
    for run in paras[0].findall(q(A_NS, "r")):
        if first_run is None:
            first_run = run
        else:
            paras[0].remove(run)
    if first_run is None:
        first_run = ET.SubElement(paras[0], q(A_NS, "r"))
        ET.SubElement(first_run, q(A_NS, "rPr"))
        ET.SubElement(first_run, q(A_NS, "t"))
    t = first_run.find(q(A_NS, "t"))
    if t is None:
        t = ET.SubElement(first_run, q(A_NS, "t"))
    t.text = text
    for p in paras[1:]:
        tx.remove(p)


def text_of(sp: ET.Element) -> str:
    return " ".join(t.text or "" for t in sp.findall(f".//{q(A_NS, 't')}")).strip()


def set_run_style(run: ET.Element, size_pt: int, color: str, bold: bool = False) -> None:
    rpr = run.find(q(A_NS, "rPr"))
    if rpr is None:
        rpr = ET.SubElement(run, q(A_NS, "rPr"))
    rpr.attrib["sz"] = str(size_pt * 100)
    if bold:
        rpr.attrib["b"] = "1"
    solid = rpr.find(q(A_NS, "solidFill"))
    if solid is None:
        solid = ET.SubElement(rpr, q(A_NS, "solidFill"))
    for child in list(solid):
        solid.remove(child)
    ET.SubElement(solid, q(A_NS, "srgbClr"), {"val": color})
    latin = rpr.find(q(A_NS, "latin"))
    if latin is None:
        latin = ET.SubElement(rpr, q(A_NS, "latin"))
    latin.attrib["typeface"] = "Aptos"


def set_text_style(sp: ET.Element, size_pt: int, color: str = TEXT, bold: bool = False) -> None:
    for run in sp.findall(f".//{q(A_NS, 'r')}"):
        set_run_style(run, size_pt, color, bold=bold)
    for end in sp.findall(f".//{q(A_NS, 'endParaRPr')}"):
        end.attrib["sz"] = str(size_pt * 100)
        solid = end.find(q(A_NS, "solidFill"))
        if solid is None:
            solid = ET.SubElement(end, q(A_NS, "solidFill"))
        for child in list(solid):
            solid.remove(child)
        ET.SubElement(solid, q(A_NS, "srgbClr"), {"val": color})


def shape_text(
    shape_id: int,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font_pt: int,
    color: str = TEXT,
    fill: str | None = None,
    line: str | None = None,
    bold: bool = False,
    radius: str = "roundRect",
) -> ET.Element:
    sp = ET.Element(q(P_NS, "sp"))
    nv = ET.SubElement(sp, q(P_NS, "nvSpPr"))
    ET.SubElement(nv, q(P_NS, "cNvPr"), {"id": str(shape_id), "name": name})
    ET.SubElement(nv, q(P_NS, "cNvSpPr"))
    ET.SubElement(nv, q(P_NS, "nvPr"))
    sp_pr = ET.SubElement(sp, q(P_NS, "spPr"))
    xfrm = ET.SubElement(sp_pr, q(A_NS, "xfrm"))
    ET.SubElement(xfrm, q(A_NS, "off"), {"x": emu(x), "y": emu(y)})
    ET.SubElement(xfrm, q(A_NS, "ext"), {"cx": emu(w), "cy": emu(h)})
    geom = ET.SubElement(sp_pr, q(A_NS, "prstGeom"), {"prst": radius})
    ET.SubElement(geom, q(A_NS, "avLst"))
    if fill:
        sf = ET.SubElement(sp_pr, q(A_NS, "solidFill"))
        ET.SubElement(sf, q(A_NS, "srgbClr"), {"val": fill})
    else:
        ET.SubElement(sp_pr, q(A_NS, "noFill"))
    if line:
        ln = ET.SubElement(sp_pr, q(A_NS, "ln"), {"w": "19050"})
        sf = ET.SubElement(ln, q(A_NS, "solidFill"))
        ET.SubElement(sf, q(A_NS, "srgbClr"), {"val": line})
    else:
        ET.SubElement(sp_pr, q(A_NS, "ln"), {"w": "0"})
    tx = ET.SubElement(sp, q(P_NS, "txBody"))
    ET.SubElement(tx, q(A_NS, "bodyPr"), {"wrap": "square", "anchor": "mid"})
    ET.SubElement(tx, q(A_NS, "lstStyle"))
    for i, line_txt in enumerate(text.split("\n")):
        p = ET.SubElement(tx, q(A_NS, "p"))
        if i > 0:
            ppr = ET.SubElement(p, q(A_NS, "pPr"), {"lvl": "0"})
            ET.SubElement(ppr, q(A_NS, "buChar"), {"char": "•"})
        r = ET.SubElement(p, q(A_NS, "r"))
        ET.SubElement(r, q(A_NS, "rPr"), {"lang": "en-US"})
        t = ET.SubElement(r, q(A_NS, "t"))
        t.text = line_txt
    set_text_style(sp, font_pt, color=color, bold=bold)
    return sp


def shape_rect(shape_id: int, name: str, x: float, y: float, w: float, h: float, fill: str, line: str | None = None) -> ET.Element:
    return shape_text(shape_id, name, x, y, w, h, "", 1, fill=fill, line=line, radius="rect")


def add_background(sp_tree: ET.Element, rid: str, slide_idx: int) -> None:
    pic = ET.Element(q(P_NS, "pic"))
    nv = ET.SubElement(pic, q(P_NS, "nvPicPr"))
    ET.SubElement(nv, q(P_NS, "cNvPr"), {"id": "900", "name": f"Scientific dark background {slide_idx}"})
    ET.SubElement(nv, q(P_NS, "cNvPicPr"))
    ET.SubElement(nv, q(P_NS, "nvPr"))
    bf = ET.SubElement(pic, q(P_NS, "blipFill"))
    ET.SubElement(bf, q(A_NS, "blip"), {q(R_NS, "embed"): rid})
    stretch = ET.SubElement(bf, q(A_NS, "stretch"))
    ET.SubElement(stretch, q(A_NS, "fillRect"))
    sp_pr = ET.SubElement(pic, q(P_NS, "spPr"))
    xfrm = ET.SubElement(sp_pr, q(A_NS, "xfrm"))
    ET.SubElement(xfrm, q(A_NS, "off"), {"x": "0", "y": "0"})
    ET.SubElement(xfrm, q(A_NS, "ext"), {"cx": str(SLIDE_W), "cy": str(SLIDE_H)})
    geom = ET.SubElement(sp_pr, q(A_NS, "prstGeom"), {"prst": "rect"})
    ET.SubElement(geom, q(A_NS, "avLst"))
    sp_tree.insert(2, pic)


def ensure_bg_relationship(rels_path: Path) -> str:
    root = read_xml(rels_path)
    existing = []
    max_id = 0
    for rel in root.findall(q(REL_NS, "Relationship")):
        rid = rel.attrib.get("Id", "")
        existing.append(rel)
        m = re.match(r"rId(\d+)$", rid)
        if m:
            max_id = max(max_id, int(m.group(1)))
        if rel.attrib.get("Target") == "../media/bg_scientific_dark.png":
            write_xml(rels_path, root)
            return rid
    rid = f"rId{max_id + 1}"
    ET.SubElement(
        root,
        q(REL_NS, "Relationship"),
        {
            "Id": rid,
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "Target": "../media/bg_scientific_dark.png",
        },
    )
    write_xml(rels_path, root)
    return rid


def text_shapes(root: ET.Element) -> list[ET.Element]:
    out = []
    for sp in root.findall(f".//{q(P_NS, 'sp')}"):
        if sp.find(q(P_NS, "txBody")) is not None and text_of(sp):
            out.append(sp)
    return out


def remove_redundant_captions(sp_tree: ET.Element, root: ET.Element) -> None:
    captions = {
        "Main Methodology Figure",
        "Baseline",
        "Amortized",
        "Flow",
        "Adaptive",
        "Method Blocks",
        "Motion Intuition",
        "Metric Explainer",
        "Reference Selection",
        "Global Scorecard",
        "SSIM Heatmap",
        "PSNR Heatmap",
        "Runtime vs SSIM",
        "Best Method Counts",
        "Training Histories",
        "Training Aggregate",
        "Slice Comparison",
        "Slice Error Map",
        "Dataset Context",
        "Paper Baseline Context",
    }
    for sp in list(root.findall(f".//{q(P_NS, 'sp')}")):
        if text_of(sp) in captions:
            sp_tree.remove(sp)


def slide_title(root: ET.Element) -> str:
    shapes = text_shapes(root)
    return text_of(shapes[0]) if shapes else ""


def is_method_slide(title: str) -> bool:
    return title.startswith((
        "Baseline MCICA:",
        "Amortized MCICA:",
        "Flow MCICA:",
        "Adaptive Basis MCICA:",
    ))


def is_large_figure_slide(title: str) -> bool:
    return any(
        key in title
        for key in (
            "What data are we correcting?",
            "Baseline comes from the original MCICA paper",
            "End-to-end pipeline",
            "Method differences",
            "Synthetic corruption intuition",
            "Metric interpretation",
            "Reference selection diagnostics",
            "Scorecard:",
            "SSIM heatmap",
            "PSNR heatmap",
            "Runtime-quality frontier",
            "Best-method counts",
        )
    )


def set_picture_layout(root: ET.Element, slide_idx: int, title: str) -> None:
    pics = root.findall(f".//{q(P_NS, 'pic')}")
    if not pics:
        return
    if is_method_slide(title):
        set_pic_xfrm(pics[0], 0.45, 1.18, 5.55, 3.62)
    elif is_large_figure_slide(title):
        set_pic_xfrm(pics[0], 0.38, 1.03, 6.65, 3.72)
    elif title.startswith("Training diagnostics") and len(pics) >= 2:
        set_pic_xfrm(pics[0], 0.35, 1.18, 4.45, 3.28)
        set_pic_xfrm(pics[1], 4.95, 1.18, 4.45, 3.28)
    elif title.startswith("Qualitative evidence") and len(pics) >= 2:
        set_pic_xfrm(pics[0], 0.30, 1.10, 4.50, 3.55)
        set_pic_xfrm(pics[1], 4.90, 1.10, 4.60, 3.55)


def apply_text_layout(root: ET.Element, slide_idx: int, title: str) -> None:
    shapes = text_shapes(root)
    if not shapes:
        return
    title_sp = shapes[0]
    set_xfrm(title_sp, int(0.42 * EMU), int(0.22 * EMU), int(8.85 * EMU), int(0.62 * EMU))
    set_text_style(title_sp, 34 if slide_idx != 1 else 42, TITLE, bold=True)

    for sp in shapes[1:]:
        set_text_style(sp, 22, TEXT)

    # Put explanatory bullets on the right for figure/method slides.
    remaining = [sp for sp in text_shapes(root)[1:] if text_of(sp)]
    if (is_large_figure_slide(title) or is_method_slide(title)) and remaining:
        bullet = remaining[-1]
        set_xfrm(bullet, int(7.16 * EMU), int(1.22 * EMU), int(2.35 * EMU), int(2.95 * EMU))
        set_text_style(bullet, 22, TEXT)
    elif remaining:
        for i, sp in enumerate(remaining):
            set_xfrm(sp, int(0.75 * EMU), int((1.35 + 0.52 * i) * EMU), int(8.0 * EMU), int(0.44 * EMU))
            set_text_style(sp, 25 if slide_idx != 16 else 14, TEXT)


def append_footer_and_accents(sp_tree: ET.Element, root: ET.Element, slide_idx: int) -> None:
    sid = next_shape_id(root)
    sp_tree.append(shape_rect(sid, "teal accent line", 0.0, 0.81, 10.0, 0.035, TEAL))
    sid += 1
    sp_tree.append(shape_rect(sid, "orange micro accent", 8.38, 0.81, 1.10, 0.035, ORANGE))
    sid += 1
    footer = "MCICA benchmark | synthetic fMRI motion correction | full_multisub_20260409_173743"
    sp_tree.append(shape_text(sid, "footer", 0.45, 5.28, 8.7, 0.20, footer, 8, MUTED))


def append_card(sp_tree: ET.Element, root: ET.Element, x: float, y: float, w: float, h: float, text: str, color: str, font: int = 18) -> None:
    sp_tree.append(shape_text(next_shape_id(root), "callout", x, y, w, h, text, font, TITLE, fill=color, line=TEAL, bold=True))


def add_slide_specific_graphics(sp_tree: ET.Element, root: ET.Element, slide_idx: int, title: str) -> None:
    if title.startswith("End-to-end pipeline"):
        labels = ["Clean", "Corrupt", "References", "Basis", "Method", "Metrics"]
        x0, y = 0.55, 4.58
        for i, lab in enumerate(labels):
            append_card(sp_tree, root, x0 + i * 1.55, y, 1.08, 0.36, lab, PANEL, font=12)
            if i < len(labels) - 1:
                sp_tree.append(shape_text(next_shape_id(root), "arrow", x0 + i * 1.55 + 1.08, y + 0.04, 0.35, 0.22, "->", 15, TEAL, bold=True))
    elif title.startswith("SSIM heatmap") or title.startswith("PSNR heatmap"):
        append_card(sp_tree, root, 7.05, 4.25, 2.25, 0.48, "Adaptive Basis wins majority", GREEN, font=14)
    elif title.startswith("Runtime-quality frontier"):
        append_card(sp_tree, root, 7.05, 3.95, 1.05, 0.44, "Fastest\nAmortized", TEAL, font=12)
        append_card(sp_tree, root, 8.20, 3.95, 1.20, 0.44, "Best quality\nAdaptive", GREEN, font=12)
    elif title.startswith("Metric interpretation"):
        cards = [("SSIM\nstructure", TEAL), ("PSNR\nsignal", ORANGE), ("Error\ndistance", RED), ("Runtime\nspeed", GREEN)]
        for i, (txt, col) in enumerate(cards):
            append_card(sp_tree, root, 7.12, 1.18 + i * 0.78, 2.08, 0.55, txt, col, font=14)
    elif title.startswith("Training traces give optimization context"):
        # Replace the text-only spillover slide with three clear metric cards.
        for sp in list(root.findall(f".//{q(P_NS, 'sp')}")):
            if text_of(sp):
                sp_tree.remove(sp)
        sp_tree.append(shape_text(next_shape_id(root), "title", 0.42, 0.22, 8.85, 0.62, "Training traces give optimization context", 34, TITLE, bold=True))
        append_card(sp_tree, root, 0.70, 1.38, 2.55, 1.45, "Amortized loss\n-43.747%", TEAL, font=20)
        append_card(sp_tree, root, 3.70, 1.38, 2.55, 1.45, "Flow objective\n+39.791", ORANGE, font=20)
        append_card(sp_tree, root, 6.70, 1.38, 2.55, 1.45, "Adaptive objective\n+0.085", GREEN, font=20)
        sp_tree.append(shape_text(next_shape_id(root), "note", 0.95, 3.30, 8.0, 0.65, "Use objectives within each method family; image fidelity is judged by SSIM/PSNR and parameter recovery.", 20, TEXT, fill=PANEL, line=TEAL))
    elif title.startswith("Final recommendations"):
        for sp in list(root.findall(f".//{q(P_NS, 'sp')}")):
            if text_of(sp):
                sp_tree.remove(sp)
        sp_tree.append(shape_text(next_shape_id(root), "title", 0.42, 0.22, 8.85, 0.62, "Final recommendations", 38, TITLE, bold=True))
        cards = [
            ("Adaptive Basis MCICA\nbest overall", GREEN),
            ("Amortized MCICA\nfastest", TEAL),
            ("Baseline MCICA\nclassical reference", ORANGE),
            ("Flow MCICA\nflexible but tuning-sensitive", RED),
        ]
        for i, (txt, col) in enumerate(cards):
            append_card(sp_tree, root, 0.72 + (i % 2) * 4.45, 1.28 + (i // 2) * 1.55, 3.95, 1.05, txt, col, font=22)
        sp_tree.append(shape_text(next_shape_id(root), "next phase", 0.95, 4.52, 8.0, 0.42, "Next phase: broader task validation + uncertainty estimates", 18, TEXT, fill=PANEL, line=TEAL))


def update_slide(slide_path: Path, rels_path: Path, slide_idx: int) -> None:
    root = read_xml(slide_path)
    sp_tree = root.find(f".//{q(P_NS, 'spTree')}")
    if sp_tree is None:
        return
    title = slide_title(root)

    rid = ensure_bg_relationship(rels_path)
    add_background(sp_tree, rid, slide_idx)
    remove_redundant_captions(sp_tree, root)
    set_picture_layout(root, slide_idx, title)
    apply_text_layout(root, slide_idx, title)
    append_footer_and_accents(sp_tree, root, slide_idx)
    add_slide_specific_graphics(sp_tree, root, slide_idx, title)
    write_xml(slide_path, root)


def improve_pptx(input_pptx: Path, output_pptx: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="mcica_pptx_") as tmp_s:
        tmp = Path(tmp_s)
        with zipfile.ZipFile(input_pptx) as z:
            z.extractall(tmp)

        bg_path = tmp / "ppt" / "media" / "bg_scientific_dark.png"
        ensure_theme_background(bg_path)

        slides = sorted(
            (tmp / "ppt" / "slides").glob("slide*.xml"),
            key=lambda p: int(re.search(r"(\d+)", p.name).group(1)),
        )
        for slide in slides:
            idx = int(re.search(r"(\d+)", slide.name).group(1))
            rels = tmp / "ppt" / "slides" / "_rels" / f"{slide.name}.rels"
            update_slide(slide, rels, idx)

        output_pptx.parent.mkdir(parents=True, exist_ok=True)
        if output_pptx.exists() or output_pptx.is_symlink():
            output_pptx.unlink()
        with zipfile.ZipFile(output_pptx, "w", zipfile.ZIP_DEFLATED) as out:
            for path in tmp.rglob("*"):
                if path.is_file():
                    out.write(path, path.relative_to(tmp).as_posix())


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply a conference-style scientific design to the unified MCICA PPTX.")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    improve_pptx(args.input, args.output)


if __name__ == "__main__":
    main()
