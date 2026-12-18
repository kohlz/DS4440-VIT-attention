"""Build docs/report/DS4440_report.docx from report.md with pandoc, then tidy it with python-docx.

    python docs/report/build_report.py

Needs pandoc on the PATH. The .docx is meant to be imported into Google Docs and exported as PDF,
so the styling is kept simple: Times New Roman throughout, thin table rules, centred figures.
"""
import pathlib
import subprocess

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FONT = "Times New Roman"
INK, INK_2 = RGBColor(0x19, 0x19, 0x19), RGBColor(0x55, 0x55, 0x55)


def small_copy(src, dst, width=1600):
    """The examples figure is a 3 MB, 2300-pixel PNG; a smaller copy keeps the document light."""
    image = Image.open(src).convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    dst.parent.mkdir(exist_ok=True)
    image.save(dst, quality=90)


def set_font(style, size=None, bold=None, italic=None, color=None, before=None, after=None, keep_next=None):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), FONT)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(theme_attr), None)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    fmt = style.paragraph_format
    if before is not None:
        fmt.space_before = Pt(before)
    if after is not None:
        fmt.space_after = Pt(after)
    if keep_next is not None:
        fmt.keep_with_next = keep_next


def reference_doc(path):
    """pandoc's default reference.docx with Arial styles."""
    subprocess.run(["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    doc = Document(path)
    styles = {s.name: s for s in doc.styles}
    set_font(styles["Normal"], size=11, color=INK, after=6)
    for name in ("Body Text", "First Paragraph", "Compact"):
        if name in styles:
            set_font(styles[name], size=11, color=INK, before=0, after=6)
    set_font(styles["Title"], size=22, bold=True, color=INK, before=0, after=4)
    set_font(styles["Subtitle"], size=12, italic=False, color=INK_2, before=0, after=14)
    set_font(styles["Heading 1"], size=15, bold=True, color=INK, before=16, after=6, keep_next=True)
    set_font(styles["Heading 2"], size=12, bold=True, color=INK, before=12, after=4, keep_next=True)
    for name in ("Image Caption", "Table Caption", "Caption"):
        if name in styles:
            set_font(styles[name], size=9.5, italic=False, color=INK_2, before=2, after=12)
    for name in ("Captioned Figure", "Figure"):
        if name in styles:
            set_font(styles[name], before=6, after=0, keep_next=True)
    if "Bibliography" in styles:
        set_font(styles["Bibliography"], size=10)
    doc.save(path)


def rule(cell, edge, size=4):
    borders = cell._tc.get_or_add_tcPr().find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        cell._tc.get_or_add_tcPr().append(borders)
    line = OxmlElement(f"w:{edge}")
    line.set(qn("w:val"), "single")
    line.set(qn("w:sz"), str(size))
    line.set(qn("w:color"), "999999")
    borders.append(line)


def tidy(path):
    doc = Document(path)
    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        rows = table.rows
        for r, row in enumerate(rows):
            for cell in row.cells:
                if r == 0:
                    rule(cell, "top", 8)
                    rule(cell, "bottom", 4)
                if r == len(rows) - 1:
                    rule(cell, "bottom", 8)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(1)
                    paragraph.paragraph_format.space_before = Pt(1)
                    for run in paragraph.runs:
                        run.font.size = Pt(9.5)
                        run.font.name = FONT
                        if r == 0:
                            run.font.bold = True
    for paragraph in doc.paragraphs:
        if paragraph.style.name in ("Captioned Figure", "Figure") or paragraph._p.xpath(".//pic:pic"):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # "Figure 1." and "Table 1." at the start of a caption in bold
        if paragraph.style.name in ("Image Caption", "Table Caption") and paragraph.runs:
            first = paragraph.runs[0]
            text = first.text
            for prefix in ("Figure", "Table"):
                if text.startswith(prefix):
                    head, _, rest = text.partition(". ")
                    if rest or text.endswith("."):
                        first.text = rest
                        label = paragraph.runs[0]._r.addprevious(OxmlElement("w:r"))
                        new = paragraph.runs[0]
                        new.text = head + ". "
                        new.font.bold = True
                        new.font.color.rgb = INK
                    break
    doc.save(path)


def main():
    small_copy(ROOT / "figures" / "examples_pretrained_test.png", HERE / "figures" / "examples.jpg")
    reference = HERE / "reference.docx"
    reference_doc(reference)
    out = HERE / "DS4440_report.docx"
    subprocess.run(["pandoc", "report.md", "-o", out.name, "--reference-doc", reference.name,
                    "--resource-path", "."], cwd=HERE, check=True)
    tidy(out)
    reference.unlink()
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
