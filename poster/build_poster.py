# AI-assisted (Claude): builds the B1 course poster on the course's own PowerPoint template. 23 Dec 2026.
"""Writes poster/poster.pptx and poster/poster.pdf. Rules of the course (Details of the poster requirements): B1 stays, header table stays,
project name 74-78 pt, names and section titles 52-56, course and year 38-42, all other text 32-38; sections in fixed order:
Introduction, one or two of our own, Conclusions, Discussions.

Usage (seconds; after make_figures.py; needs LibreOffice for the PDF):
    uv run --no-project --with python-pptx --with segno python poster/build_poster.py
    ... add  --video https://youtu.be/XXXX  when the video is online: the empty box becomes its QR code
"""
import argparse
import copy
import re
import subprocess
import tempfile
from pathlib import Path

import segno
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Cm, Emu, Pt

from layout import SIZE

HERE = Path(__file__).parent
IMG = HERE / "img"
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
CODE = "https://github.com/AdirBuskila/exoplanet-hunter"
NIGHT, INK, SOFT, OURS, WARM, PALE, TINT, MID = "0B1224", "121A2E", "4D586E", "D9480F", "FF9D5C", "D5DEEF", "EEF2F8", "3566B0"
TITLE, NAME, COURSE, HEAD, BODY, SMALL = 76, 54, 40, 38, 34, 32
X0, W = 2.27, 65.3                                            # left edge and width of the template's body, cm
rgb = RGBColor.from_string


def text(slide, x, y, w, h, paras, size=BODY, color=INK, align="l", anchor="t", gap=0, spacing=0.95):
    """paras: strings; **bold**, and {RRGGBB|coloured} parts."""
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    fill(box.text_frame, paras, size, color, align, anchor, gap, spacing)
    return box


def fill(tf, paras, size, color, align="l", anchor="t", gap=0, spacing=0.95):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        p.line_spacing = spacing
        p.space_after = Pt(gap)
        for part in re.findall(r"\*\*.+?\*\*|\{[0-9A-F]{6}\|.+?\}|[^*{]+", para):
            bold, c = part.startswith("**"), color
            part = part.strip("*") if bold else part
            if part.startswith("{"):
                c, part, bold = part[1:7], part[8:-1], True
            r = p.add_run()
            r.text, r.font.size, r.font.bold, r.font.color.rgb, r.font.name = part, Pt(size), bold, rgb(c), "Calibri"


def title(slide, x, y, w, words, color=INK):
    text(slide, x, y, w, 2.3, f"**{words}**", 54, color)


def rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, radius=None, line=None):
    s = slide.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    if radius is not None:
        s.adjustments[0] = radius / min(w, h)
    s.shadow.inherit = False
    if color:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(color)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb, s.line.width = rgb(line), Pt(4)
    else:
        s.line.fill.background()
    return s


def picture(slide, name, x, y, size, alt):
    p = slide.shapes.add_picture(str(IMG / name), Cm(x), Cm(y), Cm(size[0]), Cm(size[1]))
    p._element.nvPicPr.cNvPr.set("descr", alt)
    return p


def line(slide, x1, y1, x2, y2, color, pt, arrow=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    c.line.color.rgb, c.line.width = rgb(color), Pt(pt)
    if arrow:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle", "w": "med", "len": "med"}))


# ---------------------------------------------------------------- header: the template's own table, only new words and colours
HEAD_TEXT = {(0, 0): [("Deep Learning (60311)", COURSE)], (1, 0): [("Idan Tobis", NAME)],
             (0, 1): [("Single-Transit Exoplanet Hunter", TITLE), ("Adir Buskila", NAME),
                      ("Third year, winter 2026–27  |  שנה ג׳, סמסטר א׳ תשפ״ז", COURSE)], (0, 2): []}


def header(slide, as_shapes):
    frame = next(s for s in slide.shapes if s.has_table)
    table = frame.table
    if as_shapes:      # only for making the PDF: LibreOffice draws a row under a merged cell too tall, PowerPoint does not
        xs = [frame.left]
        for c in table.columns:
            xs.append(xs[-1] + c.width)
        r = table.rows[0].height
        white = 25400
        for (row, col), words in HEAD_TEXT.items():
            top, tall = frame.top + row * r, r if col == 0 else 2 * r
            s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, xs[col], top, Emu(table.columns[col].width - (white if col < 2 else 0)), Emu(tall - (white if (row, col) == (0, 0) else 0)))
            s.fill.solid(), s.line.fill.background()
            s.fill.fore_color.rgb = rgb(NIGHT)
            s.shadow.inherit = False
            fill_header(s.text_frame, words)
            s.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        frame._element.getparent().remove(frame._element)
        logo = next(s for s in slide.shapes if s.shape_type == 13)
        logo._element.getparent().append(logo._element)
        return
    for (row, col), words in HEAD_TEXT.items():
        cell = table.cell(row, col)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NIGHT)
        if words:
            fill_header(cell.text_frame, words)


def fill_header(tf, words):
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    for r in list(tf.paragraphs[0].runs):
        r._r.getparent().remove(r._r)
    for i, (w, size) in enumerate(words):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.name = w, Pt(size), True, "Calibri"
        r.font.color.rgb = rgb("FFFFFF" if size != COURSE else PALE)


# ---------------------------------------------------------------- the network, drawn with real shapes so it stays sharp and editable
def network(slide, x, y, w, h):
    n, bw, gap = 4, 1.15, 0.35
    heights = [h * k for k in (1.0, 0.82, 0.64, 0.46)]
    base = y + h
    for k, hh in enumerate(heights):
        left, right = x + k * (bw + gap), x + w - bw - k * (bw + gap)
        rect(slide, left, base - hh, bw, hh, MID, MSO_SHAPE.ROUNDED_RECTANGLE, 0.2)
        rect(slide, right, base - hh, bw, hh, OURS, MSO_SHAPE.ROUNDED_RECTANGLE, 0.2)
        line(slide, left + bw + 0.1, base - hh + 0.45, right - 0.1, base - hh + 0.45, "9AA6BA", 4, arrow=True)
    a = x + n * (bw + gap)
    t = rect(slide, a, base - h * 0.34, w - 2 * n * (bw + gap), h * 0.34, INK, MSO_SHAPE.ROUNDED_RECTANGLE, 0.3)
    fill(t.text_frame, "**Transformer**", SMALL, "FFFFFF", "c", "m")


def qr(slide, url, x, y, size, name):
    f = Path(tempfile.gettempdir()) / f"poster_qr_{name}.png"
    segno.make(url, error="m", micro=False).save(str(f), scale=30, border=2, dark="#" + NIGHT, light="#ffffff")
    p = slide.shapes.add_picture(str(f), Cm(x), Cm(y), Cm(size), Cm(size))
    p._element.nvPicPr.cNvPr.set("descr", f"QR code: {url}")


def body(slide, video):
    # 1. Introduction
    y = 12.75
    hw, hh = SIZE["hero"]
    picture(slide, "hero.png", X0, y, (hw, hh), "Painted picture: a planet crossing a small red star")
    x = X0 + 1.7
    title(slide, x, y + 0.9, 30, "Introduction", "FFFFFF")
    text(slide, x, y + 3.5, 37.5, 10.5, [
        "A planet that crosses its star dims it for a few hours: a **transit**. NASA’s TESS telescope watches each patch of sky for about 27 days, "
        "and standard searches need dips that repeat. A planet on a long orbit shows {FF9D5C|one dip, no repeat}, and is mostly missed.",
        "**Our goal:** teach a deep network to find a planet from one dip, around small red stars (M dwarfs), where a planet hides more of the light."],
        BODY, "FFFFFF", gap=12)
    sw, sh = SIZE["strip"]
    for k, (name, head, sub) in enumerate((("strip_repeating.png", "Short orbit: dips repeat and can be stacked", "Real planet TOI-672 b, 3.6-day orbit"),
                                           ("strip_single.png", "Long orbit: one dip, nothing to stack", "Artificial planet in real starlight, 60-day orbit"))):
        xx = X0 + 1.3 + k * (sw + 1.5)
        text(slide, xx + 0.4, y + hh - 9.3, sw, 3, [f"**{head}**", "{%s|%s}" % ("B9C7E0", sub)], SMALL, "FFFFFF")
        picture(slide, name, xx, y + hh - sh - 0.4, (sw, sh), head)

    # 2. Data and Network
    y += hh + 0.9
    title(slide, X0, y, W, "Data and Network")
    ww, wh = SIZE["window"]
    step = (W - 3 * ww) / 2 + ww
    y += 2.6
    cols = [("1. Real light, artificial planets",
             "17,284 light curves of 10,743 M dwarfs. We add planets with a physical transit model, sized to each star, so the answer is always known. "
             "No star is in both training and test."),
            ("2. TransitUNet, our network",
             "{3566B0|Convolutions} learn the shape of a dip. The **transformer** compares it with the rest of the week. "
             "The {D9480F|decoder} finds its place in time. 1.6 million parameters."),
            ("3. Three answers",
             "Is there a transit? At which points (plot)? How big is the planet? A physics head answers the last one and redraws the dip with a formula.")]
    for k, (head, words) in enumerate(cols):
        xx = X0 + k * step
        text(slide, xx, y, ww + 1, 1.7, f"**{head}**", 36)
        if k == 1:
            network(slide, xx + 0.4, y + 2.1, ww - 0.8, wh - 0.9)
        else:
            picture(slide, "net_input.png" if k == 0 else "net_output.png", xx, y + 1.8, (ww, wh), head)
        text(slide, xx, y + 1.8 + wh + 0.3, ww + (1.2 if k < 2 else 0), 8, words, SMALL)

    # 3. Results
    y += 1.8 + wh + 0.3 + 6.7
    title(slide, X0, y, W, "Results")
    y += 2.6
    rw, rh = SIZE["recovery"]
    text(slide, X0, y, rw, 1.7, "**The lead is in the faint dips**", 36)
    picture(slide, "recovery.png", X0, y + 1.7, (rw, rh), "Share of artificial transits found by strength of the dip, three methods")
    bw, b3 = SIZE["bars3"]
    b2 = SIZE["bars2"][1]
    xr = X0 + W - bw
    text(slide, xr, y, bw, 1.7, "**217 real single transits: share found**", 36)
    picture(slide, "real.png", xr, y + 1.7, (bw, b3), "Real transits found: TransitUNet 79.5%, AstroNet 83.3%, box search 36.4%")
    text(slide, xr, y + 1.8 + b3, bw, 3, "Up to 9 hours long, mostly Sun-like stars: no measurable lead over AstroNet. Longer ones are mostly missed.", SMALL, SOFT)
    y2 = y + 1.8 + b3 + 3.3
    text(slide, xr, y2, bw, 1.7, "**False alarms on upside-down light**", 36)
    picture(slide, "alarms.png", xr, y2 + 1.7, (bw, b2), "Strong alarms on upside-down light curves: 3,230 before, 314 after")
    text(slide, xr, y2 + 1.8 + b2, bw, 3, "A planet cannot make a bump, so all are false. Training with such noise removed 90%.", SMALL, SOFT)
    y += 1.7 + rh + 0.2
    text(slide, X0, y, rw, 3, "Baselines: AstroNet (a known deep network) and the box search. Clear dips (signal-to-noise 7+) found at 1% false alarms on new stars: {D9480F|93.2%}, AstroNet 91.8%, box search 67.3%. Lead: 0.6 to 2.1 points.", SMALL, SOFT)

    # 4 and 5. Conclusions, Discussions
    y += 4.9
    bottom = 96.9
    cw = 38.2
    title(slide, X0, y, cw, "Conclusions")
    rows = [("Goal in the proposal", "Result"),
            ("Beat both baselines", "{D9480F|Partly.} Yes for M dwarfs with artificial planets; on real ones no lead over AstroNet, twice the box search"),
            ("Search new sectors", "{D9480F|Met.} 25–36 and 73–109: 76,791 light curves"),
            ("Control false alarms", "{D9480F|Met.} 10 times fewer after the new training"),
            ("Estimate the planet", "{D9480F|Met.} On artificial planets: size error 6%, duration error 7%"),
            ("New candidates", "{D9480F|Open.} 2 good dips, 12 unclear, none confirmed yet")]
    yy = yy0 = y + 2.5
    for i, (goal, res) in enumerate(rows):
        tall = 1.5 if i == 0 else (bottom - yy0 - 1.5) / 5
        if i % 2:
            rect(slide, X0, yy, cw, tall, TINT)
        text(slide, X0 + 0.5, yy, 12.2, tall, f"**{goal}**" if i else goal, SMALL, INK if i else SOFT, anchor="m", spacing=0.9)
        text(slide, X0 + 13.2, yy, cw - 13.6, tall, res, SMALL, INK if i else SOFT, anchor="m", spacing=0.9)
        yy += tall
    xd = X0 + cw + 1.2
    dw = W - cw - 1.2
    rect(slide, xd, y - 0.3, dw, bottom - y + 0.3, NIGHT)
    title(slide, xd + 1.2, y, dw - 2, "Discussions", "FFFFFF")
    text(slide, xd + 1.2, y + 2.6, dw - 2.2, 10, [
        "**Search older sectors again** with the new training: a second dip nearby cut detection from 61% to 39%.",
        "**Add pixel images,** to see when a neighbour star causes the dip.",
        "**Confirm the candidates** with other telescopes."], SMALL, "FFFFFF", gap=8, spacing=0.9)
    q = 5.6
    yq = bottom - q - 0.9
    qr(slide, CODE, xd + 1.2, yq, q, "code")
    text(slide, xd + 1.2 + q + 0.4, yq, 4, q, ["**Code**"], SMALL, "FFFFFF", anchor="m")
    xv = xd + 13
    if video:
        qr(slide, video, xv, yq, q, "video")
    else:
        b = rect(slide, xv, yq, q, q, None, line="7C8BA8")
        b.name = "VIDEO QR PLACEHOLDER"
        fill(b.text_frame, "QR comes here", SMALL, PALE, "c", "m")
    text(slide, xv + q + 0.4, yq, 5, q, ["**Video**"], SMALL, "FFFFFF", anchor="m")
    text(slide, X0, bottom + 0.35, W, 1.4, "Made with AI help: Claude (Anthropic) wrote code, ran experiments, drafted this poster and drew the star. Full log in the repository.", SMALL, SOFT, align="c")


def build(path, video, as_shapes=False):
    prs = Presentation(str(HERE / "template.pptx"))
    slide = prs.slides[0]
    for s in list(slide.shapes):                      # the template's green body and its list of rules
        if s.name.startswith(("Rectangle", "TextBox")):
            s._element.getparent().remove(s._element)
    header(slide, as_shapes)
    body(slide, video)
    prs.core_properties.title, prs.core_properties.author = "Single-Transit Exoplanet Hunter", "Adir Buskila"
    prs.save(str(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="address of the video on YouTube")
    a = ap.parse_args()
    build(HERE / "poster.pptx", a.video)
    with tempfile.TemporaryDirectory() as d:
        build(Path(d) / "poster.pptx", a.video, as_shapes=True)
        flt = 'pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},"ReduceImageResolution":{"type":"boolean","value":"false"}}'
        subprocess.run([SOFFICE, "--headless", "--convert-to", flt, "--outdir", str(HERE), str(Path(d) / "poster.pptx")], check=True, capture_output=True, timeout=180)
    print("wrote poster/poster.pptx and poster/poster.pdf" + ("" if a.video else "  (video QR still empty: use --video)"))
