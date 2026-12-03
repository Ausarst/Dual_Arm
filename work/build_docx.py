#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把中文译文 Markdown 构建为排版良好的 DOCX。"""
import os, re, sys, hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(ROOT, "DAGDiff_中文全文翻译.md")
OUT = os.path.join(ROOT, "DAGDiff_中文全文翻译.docx")
EQDIR = os.path.join(ROOT, "work", "eq")
os.makedirs(EQDIR, exist_ok=True)

PAGE_W, MARGIN = 21.0, 2.4
USABLE = PAGE_W - 2 * MARGIN  # cm

BODY_EA, BODY_ASCII = "宋体", "Times New Roman"
HEAD_EA, HEAD_ASCII = "黑体", "Arial"

# ---------------------------------------------------------------- markdown ---
def parse_blocks(text):
    lines = text.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1; continue
        if s == "---":
            i += 1; continue
        if s.startswith("### "):
            blocks.append(("h2", s[4:].strip())); i += 1; continue
        if s.startswith("## "):
            blocks.append(("h1", s[3:].strip())); i += 1; continue
        if s.startswith("# "):
            blocks.append(("title", s[2:].strip())); i += 1; continue
        if s.startswith("$$"):
            j, buf = i + 1, []
            while j < len(lines) and not lines[j].strip().startswith("$$"):
                buf.append(lines[j]); j += 1
            blocks.append(("eq", "\n".join(buf).strip())); i = j + 1; continue
        if s.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            blocks.append(("img", (m.group(1), m.group(2)))); i += 1; continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.fullmatch(r":?-{2,}:?", cells[0].replace(" ", "")):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows)); continue
        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip()); i += 1
            blocks.append(("quote", buf)); continue
        if re.match(r"^\d+\.\s", s):
            blocks.append(("li", s)); i += 1; continue
        buf = [s]; i += 1
        while i < len(lines):
            t = lines[i].strip()
            if not t or t.startswith(("#", "$$", "![", "|", ">", "---")):
                break
            buf.append(t); i += 1
        blocks.append(("p", " ".join(buf)))
    return blocks

# ------------------------------------------------------------------- fonts ---
def style_run(run, size=None, bold=None, italic=None, ea=BODY_EA, asc=BODY_ASCII, color=None):
    run.font.name = asc
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), asc)
    rFonts.set(qn("w:hAnsi"), asc)
    rFonts.set(qn("w:eastAsia"), ea)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)

def add_inline(p, text, size=10.5, ea=BODY_EA, asc=BODY_ASCII, color=None, base_bold=False):
    parts = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = p.add_run(part[2:-2]); style_run(r, size, True, False, ea, asc, color)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1]); style_run(r, size, base_bold, True, ea, asc, color)
        else:
            r = p.add_run(part); style_run(r, size, base_bold, False, ea, asc, color)

# --------------------------------------------------------------- equations ---
def render_math(tex, path, fontsize=12.5):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=fontsize, color="black")
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    return path

def render_brace(path, h):
    tmp = path + ".raw.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, "{", fontsize=90, color="black", family="STIXGeneral")
    fig.savefig(tmp, dpi=600, bbox_inches="tight", pad_inches=0.0, transparent=True)
    plt.close(fig)
    im = Image.open(tmp).convert("RGBA")
    w = max(10, int(h * 0.30))
    im = im.resize((w, h), Image.LANCZOS)
    im.save(path)
    return path

def compose_cases(lines_main, cases, tag, out_path):
    """把主式 + 分段条件 + 大括号拼成一张图。"""
    gap = 26
    ims = []
    for k, t in enumerate([lines_main] + cases):
        p = os.path.join(EQDIR, f"tmp_{tag}_{k}.png")
        render_math(t, p)
        ims.append(Image.open(p).convert("RGBA"))
    main, c1, c2 = ims
    cases_h = c1.height + gap + c2.height
    brace = Image.open(render_brace(os.path.join(EQDIR, f"brace_{tag}.png"), cases_h)).convert("RGBA")
    top_cases = main.height + int(gap * 0.8)
    x_brace = main.width + 14
    x_cases = x_brace + brace.width + 14
    W = max(main.width, x_cases + max(c1.width, c2.width))
    H = max(top_cases + cases_h, main.height)
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    canvas.alpha_composite(main, (0, 0))
    canvas.alpha_composite(brace, (x_brace, top_cases))
    canvas.alpha_composite(c1, (x_cases, top_cases))
    canvas.alpha_composite(c2, (x_cases, top_cases + c1.height + gap))
    canvas.save(out_path)
    return out_path

def prepare_equation(tex, idx):
    """返回 (png_path, number_or_None)。"""
    m = re.search(r"\\tag\{(\d+)\}", tex)
    num = m.group(1) if m else None
    body = re.sub(r"\\tag\{\d+\}", "", tex).strip()
    key = hashlib.md5(body.encode("utf-8")).hexdigest()[:10]
    png = os.path.join(EQDIR, f"eq{idx}_{key}.png")
    if os.path.exists(png):
        return png, num
    if "\\begin{cases}" in body:
        main = r"\tilde{s}(H,P,t) = s_\alpha(H,P,t) + \nabla_H \log C_\beta^{\mathrm{FC}}(H,P) +"
        c1 = r"0, \quad \mathrm{if}\ t < t_c,"
        c2 = r"\nabla_H \log\left(1 - C_\gamma^{\mathrm{Col}}(H,P)\right), \quad \mathrm{if}\ t \geq t_c"
        return compose_cases(main, [c1, c2], key, png), num
    body = re.sub(r"\s*\n\s*", " ", body)
    body = re.sub(r"\\text\{([^{}]*)\}", r"\\mathrm{\1}", body)
    body = body.replace(r"\mathcal{L}", r"\mathcal{L}")
    return render_math(body, png), num

# --------------------------------------------------------------- docx bits ---
def set_col_width(cell, cm):
    cell.width = Cm(cm)
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW"); tcPr.append(tcW)
    tcW.set(qn("w:type"), "dxa")
    tcW.set(qn("w:w"), str(int(cm * 567)))

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)

def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    style_run(run, 9, False, False, BODY_EA, BODY_ASCII, (0x66, 0x66, 0x66))

# -------------------------------------------------------------------- main ---
def main():
    md = open(MD, encoding="utf-8").read()
    blocks = parse_blocks(md)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(MARGIN)
    sec.top_margin = Cm(2.5); sec.bottom_margin = Cm(2.4)
    add_page_number(sec)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_ASCII
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_EA)
    normal.paragraph_format.line_spacing = 1.5

    eq_idx = 0
    first_h1 = True
    for kind, val in blocks:
        if kind == "title":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(10)
            add_inline(p, val, 17, HEAD_EA, HEAD_ASCII)
            for r in p.runs:
                r.font.bold = True
        elif kind == "h1":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(4 if first_h1 else 18)
            pf.space_after = Pt(8)
            pf.keep_with_next = True
            first_h1 = False
            add_inline(p, val, 14, HEAD_EA, HEAD_ASCII)
            for r in p.runs:
                r.font.bold = True
        elif kind == "h2":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = Pt(10); pf.space_after = Pt(4)
            pf.keep_with_next = True
            add_inline(p, val, 11.5, HEAD_EA, HEAD_ASCII)
            for r in p.runs:
                r.font.bold = True
        elif kind == "quote":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.6); pf.space_before = Pt(4); pf.space_after = Pt(2)
            pf.line_spacing = 1.25
            for k, line in enumerate(val):
                if k:
                    p.add_run().add_break()
                add_inline(p, line, 9, BODY_EA, BODY_ASCII, (0x44, 0x44, 0x44))
        elif kind == "p":
            caption = val.startswith("**图 ") or val.startswith("**表 ") or val.startswith("†")
            p = doc.add_paragraph()
            pf = p.paragraph_format
            if caption:
                pf.first_line_indent = Pt(0)
                pf.space_before = Pt(3); pf.space_after = Pt(10)
                pf.line_spacing = 1.25
                add_inline(p, val, 9, BODY_EA, BODY_ASCII, (0x33, 0x33, 0x33))
            elif re.match(r"^\[\d+\]", val):
                pf.left_indent = Cm(0.75); pf.first_line_indent = Cm(-0.75)
                pf.space_before = Pt(0); pf.space_after = Pt(3)
                pf.line_spacing = 1.3
                add_inline(p, val, 9.5)
            else:
                pf.first_line_indent = Pt(21)
                pf.space_before = Pt(0); pf.space_after = Pt(2)
                add_inline(p, val)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "li":
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.85); pf.first_line_indent = Cm(-0.85)
            pf.space_before = Pt(2); pf.space_after = Pt(2)
            add_inline(p, val)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "img":
            alt, path = val
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            run = p.add_run()
            im = Image.open(os.path.join(ROOT, path))
            natural = im.width / 200.0 * 2.54
            cap = {"fig1.png": 9.0, "fig2.png": 16.0, "fig3.png": 15.0}.get(os.path.basename(path), USABLE)
            width = min(cap, natural)
            run.add_picture(os.path.join(ROOT, path), width=Cm(width))
        elif kind == "eq":
            eq_idx += 1
            png, num = prepare_equation(val, eq_idx)
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.space_before = Pt(6); pf.space_after = Pt(6)
            pf.tab_stops.add_tab_stop(Cm(USABLE / 2), WD_TAB_ALIGNMENT.CENTER)
            pf.tab_stops.add_tab_stop(Cm(USABLE), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            im = Image.open(png)
            width_cm = im.width / 600.0 * 2.54
            if width_cm > USABLE - 2.5:
                width_cm = USABLE - 2.5
            p.add_run().add_picture(png, width=Cm(width_cm))
            if num:
                r = p.add_run(f"\t({num})")
                style_run(r, 10.5)
        elif kind == "table":
            rows = val
            ncol = max(len(r) for r in rows)
            rows = [r + [""] * (ncol - len(r)) for r in rows]
            table = doc.add_table(rows=len(rows), cols=ncol)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False
            first_w = 6.0 if ncol == 4 else 3.4
            rest_w = (USABLE - first_w) / (ncol - 1)
            widths = [first_w] + [rest_w] * (ncol - 1)
            for tr in table.rows:
                trPr = tr._tr.get_or_add_trPr()
                cant = OxmlElement("w:cantSplit"); trPr.append(cant)
            for ri, row in enumerate(rows):
                for ci, cell_text in enumerate(row):
                    cell = table.cell(ri, ci)
                    set_col_width(cell, widths[ci])
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if ci == 0
                                   else WD_ALIGN_PARAGRAPH.CENTER)
                    add_inline(p, cell_text, 9.0, base_bold=(ri == 0))
                    if ri < len(rows) - 1:
                        p.paragraph_format.keep_with_next = True
                    if ri == 0:
                        shade(cell, "EDEDED")
            doc.add_paragraph().paragraph_format.space_after = Pt(0)

    doc.save(OUT)
    print("saved", OUT)

if __name__ == "__main__":
    main()
