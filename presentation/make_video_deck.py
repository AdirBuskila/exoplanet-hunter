# AI-assisted (Claude): builds the DRAFT slide deck for the final video. 16 Dec 2026.
"""Usage:  PYTHONPATH=src python presentation/make_video_deck.py   ->  presentation/video_DRAFT.html

Edit THIS file or docs/VIDEO_SCRIPT_DRAFT.md, never the HTML. Serve the folder with present.cmd and open /video_DRAFT.html
(?shot shows all steps at once). The look, the hero animation, the folding picture and the injection picture come from the
proposal deck (index.html), the chart numbers from transit_hunter.demo, and the speaker notes are the paragraphs of the script draft.
No star names: the candidates are not public.
"""
import json
import re
from html import escape
from pathlib import Path

import numpy as np

from transit_hunter.demo import ABLATIONS, RECOVERY_BY_SNR

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "docs" / "VIDEO_SCRIPT_DRAFT.md"
OUT = HERE / "video_DRAFT.html"
OURS, ASTRO, BOX = "#3f9fe0", "#c97f22", "#8fa6c4"      # checked for colour-blind readers; grey = the classical reference


def proposal_slide(number: int) -> str:
    """The body of one slide of the proposal deck, without its (Hebrew) notes."""
    html = (HERE / "index.html").read_text(encoding="utf-8")
    m = re.search(rf"<!-- {number} · .*?-->\s*<section>(.*?)</section>", html, re.S)
    return re.sub(r"<aside.*?</aside>", "", m.group(1), flags=re.S).strip()


def script_notes(section: int, first: int = 0, last: int | None = None) -> str:
    """Paragraphs first..last of a section of the script draft, as speaker notes."""
    text = SCRIPT.read_text(encoding="utf-8")
    body = re.search(rf"^## {section}\. .*?\n(.*?)(?=^## )", text, re.S | re.M).group(1)
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]
    paras = [p for p in paras if not p.startswith("Source:")][first:last]
    return "".join(f"<p>{escape(p).replace('**', '')}</p>" for p in paras)


def bars(groups, series, values, width=1680, height=520, label="{:.0f}%", title="") -> str:
    """Grouped bars: values[group][series] in percent. Every bar carries its number and a hover text."""
    left, base, top = 70, height - 70, 70
    slot = (width - left) / len(groups)
    bw = min(84, 0.75 * slot / len(series))
    y = lambda v: base - (base - top) * v / 100
    o = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(title)}">']
    for v in (0, 25, 50, 75, 100):
        o.append(f'<line class="grid" x1="{left}" x2="{width}" y1="{y(v):.0f}" y2="{y(v):.0f}"/>'
                 f'<text class="tick" x="{left - 12}" y="{y(v) + 6:.0f}" text-anchor="end">{v}%</text>')
    for i, g in enumerate(groups):
        x0 = left + slot * (i + 0.5) - (bw + 6) * len(series) / 2
        for j, (name, color) in enumerate(series):
            v, x = values[i][j], x0 + j * (bw + 6)
            h = max(base - y(v), 2)
            r = min(4, h)
            o.append(f'<path fill="{color}" d="M{x:.1f},{base} v{-(h - r):.1f} q0,{-r:.1f} {r:.1f},{-r:.1f} h{bw - 2 * r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} v{h - r:.1f} z">'
                     f'<title>{escape(name)}, {escape(g)}: {v:.1f}%</title></path>'
                     f'<text class="val" x="{x + bw / 2:.1f}" y="{y(v) - 12:.0f}" text-anchor="middle">{label.format(v)}</text>')
        o.append(f'<text class="lbl" x="{left + slot * (i + 0.5):.1f}" y="{base + 42}" text-anchor="middle">{escape(g)}</text>')
    return "".join(o) + "</svg>"


def lines(x_labels, series, width=1680, height=560, title="") -> str:
    """Line chart in percent. series: (name, color, values, dy of the end label)."""
    left, right, base, top = 70, width - 250, height - 80, 30
    xs = np.linspace(left + 50, right - 30, len(x_labels))
    y = lambda v: base - (base - top) * v / 100
    o = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(title)}">']
    for v in (0, 25, 50, 75, 100):
        o.append(f'<line class="grid" x1="{left}" x2="{right}" y1="{y(v):.0f}" y2="{y(v):.0f}"/>'
                 f'<text class="tick" x="{left - 12}" y="{y(v) + 6:.0f}" text-anchor="end">{v}%</text>')
    for x, t in zip(xs, x_labels):
        o.append(f'<text class="tick" x="{x:.0f}" y="{base + 32}" text-anchor="middle">{escape(t)}</text>')
    o.append(f'<text class="sub" x="{(left + right) / 2:.0f}" y="{base + 66}" text-anchor="middle">strength of the dip (signal-to-noise ratio)</text>')
    for name, color, vals, at, dx, dy in series:
        o.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(f"{a:.0f},{y(v):.1f}" for a, v in zip(xs, vals))}"/>')
        for a, t, v in zip(xs, x_labels, vals):
            o.append(f'<circle cx="{a:.0f}" cy="{y(v):.1f}" r="7" fill="{color}" stroke="#05070b" stroke-width="2"><title>{escape(name)}, strength {escape(t)}: {v:.0f}%</title></circle>')
        o.append(f'<text class="lbl" x="{xs[at] + dx:.0f}" y="{y(vals[at]) + dy:.0f}">{escape(name)}</text>')
    return "".join(o) + "</svg>"


def legend(series) -> str:
    return '<div class="legend">' + "".join(f'<span style="--c:{c}">{escape(n)}</span>' for n, c in series) + "</div>"


def frame(kicker: str, title: str, body: str, top: int = 300, foot: str = "") -> str:
    foot = f'<p class="foot">{foot}</p>' if foot else ""
    return (f'<div class="frame"><div class="kicker">{kicker}</div><h2>{title}</h2>'
            f'<div class="body" style="top:{top}px">{body}{foot}</div></div>')


def card(title: str, text: str, cls: str = "") -> str:
    return f'<div class="card {cls}"><h3>{title}</h3><p>{text}</p></div>'


def stat(value: str, text: str, cls: str = "") -> str:
    return f'<div><div class="stat {cls}">{value}</div><div class="stat-l">{text}</div></div>'


def fresh_result() -> tuple[float, ...]:
    """(ours, AstroNet, lead, low, high) in percent, from the page of the one-time test on never-used stars."""
    text = (HERE.parent / "results" / "fresh_stars_2026-12-26.md").read_text(encoding="utf-8")
    row = next(ln for ln in text.splitlines() if ln.startswith("| **Main:**"))
    return tuple(100 * float(v) for v in re.findall(r"[+-]?\d\.\d+", row))


def slides() -> list[tuple[str, str]]:
    """(slide HTML, speaker notes) in order."""
    ours, best, lead, low, high = fresh_result()      # 26 Dec: on stars that were never used before
    planets = json.loads((HERE.parent / "results" / "figures_data.json").read_text(encoding="utf-8"))["yield"]      # 22 Dec: all six searches
    expected, known, new = (sum(r[k] for r in planets) for k in ("expected", "known", "new"))
    title = proposal_slide(1).replace("Final project proposal", "DRAFT <span class=\"n\">·</span> Final project")
    title = re.sub(r'<p class="lede">.*?</p>', '<p class="lede">Can a neural network find a planet from a single dip in the light of a star?</p>', title, flags=re.S)
    fold = re.sub(r'<span class="n">\d+</span>', "", proposal_slide(3))
    inject = re.sub(r'<span class="n">\d+</span>', "", proposal_slide(8))
    three = [("TransitUNet (ours)", OURS), ("AstroNet", ASTRO), ("Box search", BOX)]
    r = RECOVERY_BY_SNR
    abl = ABLATIONS.set_index("removed")
    ab = lambda k: f'{100 * abl.loc[k, "findable_recall_at_1pct"]:.1f}%</td><td>{abl.loc[k, "dice"]:.3f}'
    out = [(title, script_notes(1)), (fold, script_notes(2)), (inject, script_notes(3))]
    out.append((frame("The network", "TransitUNet: local shapes, the <span class='x'>whole window</span>, and a little <span class='hl'>physics</span>.", """
      <div class="stage">
        <div class="blk" style="flex:.8"><div class="t">Window</div><div class="s">1,024 points<br>7.1 days</div></div><div class="arrow">→</div>
        <div class="blk" style="flex:1"><div class="t">Encoder</div><div class="s">1D convolutions<br>1,024 → 64 tokens</div></div><div class="arrow">→</div>
        <div class="blk on" style="flex:1.1"><div class="t x">Transformer</div><div class="s">4 layers: every part of the window looks at every other part</div></div><div class="arrow">→</div>
        <div style="flex:2.1;display:flex;flex-direction:column;gap:18px">
          <div class="blk"><div class="t">Is there a transit?</div><div class="s">one score per window</div></div>
          <div class="blk"><div class="t">Where?</div><div class="s">decoder: one score per point</div></div>
          <div class="blk hot"><div class="t hl">Physics head</div><div class="s">length and time of the dip, size of the planet; a transit formula draws the dip again</div></div>
        </div>
      </div>
      <p class="lede">One dip has no second dip to compare with, so the network compares it with the rest of the star's light.</p>""", foot="1.6 million parameters."), script_notes(4)))
    out.append((frame("Results · artificial planets", f"The lead is real, but small: <span class='x'>{ours:.1f}%</span> against {best:.1f}%.", f"""
      <div class="cols c3" style="align-items:start">{stat(f"{ours:.1f}%", "of the clear dips found by TransitUNet", "x")}{stat(f"{best:.1f}%", "by the strongest of three AstroNet versions")}
      {stat(f"{lead:+.1f}", f"points; 95% range {low:.1f} to {high:.1f}", "hl")}</div>
      <p class="lede" style="margin-top:70px !important">Clear = at least 7 times stronger than the noise. Found = scored above the level that only 1 in 100 empty windows passes.</p>""", top=340,
                      foot="About 7,000 stars that no training, tuning or comparison ever used. 5 trainings per network, same training data. Source: results/fresh_stars_2026-12-26.md"), script_notes(5, 0, 2)))
    out.append((frame("Results · where the lead comes from", "The difference is in the <span class='hl'>faint</span> dips.", '<figure class="chart" style="margin:0">' + lines(
        list(r["snr"]), [("TransitUNet (ours)", OURS, 100 * r["transit_unet"], 2, -235, -18), ("AstroNet", ASTRO, 100 * r["astronet_best"], 2, 16, 34),
                         ("Box search", BOX, 100 * r["box_search"], 4, 16, 30)], title="Share of artificial transits found, by strength of the dip") + "</figure>", top=230,
                      foot="First test stars, where the lead looked bigger (3.6 points) than on new stars. Share found at 1% false alarms. Source: results/model_results_2026-11-29.md, results/baseline_mdwarf.json"), script_notes(5, 2, 3)))
    out.append((frame("Results · real planets", "On real transits found by other teams: <span class='hl'>no measurable lead</span>.", '<figure class="chart" style="margin:0">' + bars(
        ["up to 9.2 hours (217 transits)", "longer (55 transits)"], three, [[79.5, 83.3, 36.4], [17.1, 28.4, 45.5]], height=490, title="Share of real single transits found") + "</figure>" + legend(three),
                      foot="272 clear single transits, mostly of Sun-like stars. Threshold: 1% of upside-down windows. 95% range of our lead, short ones: -11 to +6 points. Source: results/known_single_transits_2026-12-16.md"), script_notes(5, 3, 4)))
    out.append((frame("Take one part out, train again", "The <span class='x'>transformer</span> places dips better. More dips found? Not proven.", f"""
      <table class="tbl"><tr><th>Without</th><th>Clear dips found</th><th>Overlap with the true dip</th><th>Reading</th></tr>
      <tr><td>nothing (chosen network)</td><td>{ab("nothing (chosen detector)")}</td><td></td></tr>
      <tr><td>transformer</td><td>{ab("transformer")}</td><td class="hl">places the dip less exactly; on new stars only 0.6 points fewer found (not proven)</td></tr>
      <tr><td>transformer, other layers made wider</td><td>{ab("transformer (network widened to the same size)")}</td><td class="hl">size does not repair it</td></tr>
      <tr><td>loss for drawing the dip again</td><td>{ab("redraw-the-dip loss")}</td><td>no benefit measured</td></tr>
      <tr><td>artificial flares, spots, time reversal</td><td>{ab("synthetic flares, spots, time reversal")}</td><td>no benefit measured</td></tr></table>""", top=230,
                      foot="Overlap = Dice score (1 = perfect). Table: first test stars, trained without upside-down noise; new stars: results/fresh_stars_2026-12-26.md. Source: results/model_results_2026-11-29.md"), script_notes(5, 4)))
    out.append((frame("What went wrong · 1", "The physics head made detection <span class='hl'>worse</span>.", '<div class="cols c55-45" style="align-items:start"><figure class="chart" style="margin:0">' + bars(
        ["no physics head", "trained together", "one path cut"], [("TransitUNet", OURS)], [[90.8], [86.7], [90.6]], width=900, height=480, label="{:.1f}%", title="Clear dips found") + """</figure><ul class="bul">
        <li>Both tasks trained together: <b>4 points lost</b>.</li><li>Cause: its gradients changed the point-by-point output.</li>
        <li>Fix: stop the gradient <b>only there</b>.</li><li>The length of the dip got more exact too: error 9.3% → <b>6.9%</b>.</li><li>Second fault: it never knew the star's noise, so real dips came out <b>5.5 times too deep</b>. Told the noise: typical error 12%.</li></ul></div>""",
                      foot="Clear dips found at 1% false alarms, 5 trainings each. Source: results/model_results_2026-11-29.md (2 Dec), results/physics_head_2026-12-17.md, results/physics_head_noise_2026-12-20.md"), script_notes(6, 0, 1)))
    out.append((frame("What went wrong · 2", "Upside down, no planet is possible. The network still <span class='hl'>raised alarms</span>.", """
      <div class="cols c2" style="gap:80px;align-items:start"><div class="card"><h3>First search</h3><div class="stat hl" style="margin:24px 0 10px">3,230</div>
      <p>strong alarms on upside-down light curves of clean stars, against 174 on the real ones</p></div>
      <div class="card on"><h3>After training with upside-down noise</h3><div class="stat x" style="margin:24px 0 10px">314</div><p>strong alarms, against 130 on the real ones. Clear dips found: about one point fewer.</p></div></div>
      <p class="lede">The score on the test set did not show this problem. Only the whole search did.</p>""", top=330,
                      foot="Score of at least 0.9; 14,437 light curves. Source: results/search_2026-12-09.md, results/search_2026-12-15.md"), script_notes(6, 1, 2)))
    out.append((frame("What went wrong · 3", "Our rival did not always <span class='hl'>start to learn</span>.", f"""
      <div class="cols c3" style="align-items:stretch">{card("Problem", "In small trainings AstroNet often stayed at chance level.")}{card("Cause", "The difference between two light curves shrank to about 0.00001 on its way through the untrained network.")}
      {card("Fix", "Other starting weights (“He”), or batch normalization: it learned every time.", "on")}</div>
      <p class="lede">A lead over a broken baseline means nothing, so the report uses the strongest AstroNet.</p>""", foot="Source: docs/AUTO_DECISIONS.md (16 Dec)"), script_notes(6, 2)))
    fun = lambda w, n, t, c="": f'<div class="fun"><div class="bar {c}" style="width:{w}px">{n}</div><div class="lab">{t}</div></div>'
    out.append((frame("The real search", "From 17,284 light curves to <span class='hl'>one promising star</span>.", '<div class="funnel">' +
                      fun(1000, "173 dips", "above the score limit, on 97 stars") + fun(750, "105", "after removing known planets and known binary stars") +
                      fun(330, "11", "pass every automatic check, on 10 stars") + fun(230, "1 + 4", "stars by eye: one looks good, four are unclear", "last") +
                      '</div><p class="lede">Candidates, not discoveries. Another telescope has to confirm them.</p>',
                      foot="Bars are not to scale. Fifteen networks; no star was scored by a network that had trained on it. Source: results/candidates_search_2026-12-15_2026-12-15.md"), script_notes(7, 0, 1) + script_notes(7, 2, 3)))
    out.append((frame("The real search", "Passing <span class='hl'>asteroids</span> look like planets.", f"""
      <div class="cols c3" style="align-items:stretch">{card("What happens", "An asteroid lights up the sky near the star. The software subtracts too much light, and the star seems to dim for hours.")}
      {card("The check", "Is the same light also missing in the empty pixels around the star?")}{card("The evidence", "19 of the 29 rejected stars lie close to the plane of the planets, against 5 of 40 others.", "on")}</div>
      <div class="cols c3" style="margin-top:60px;align-items:start">{stat("0 of 1,191", "dips of confirmed planets rejected", "ok")}{stat("7 of 40", "dips rejected in sectors 99-108")}{stat("22 of 35", "dips rejected in sectors 89-98", "hl")}</div>""", top=250,
                      foot="Source: results/background_known_2026-12-16.md, results/background_ecliptic_2026-12-16.md"), script_notes(7, 1, 2)))
    out.append((frame("How many should there be?", "Fewer planets than the <span class='x'>statistics</span> promise.", f"""
      <div class="cols c3" style="align-items:start">{stat(f"~{expected:.0f}", "planets with one or two transits expected in all searches (sectors 25-36 and 73-109)", "x")}{stat(f"{known}", "known ones found (two of them in two searches)")}{stat(f"{new}", "good new dips; more may wait among the unclear ones", "hl")}</div>
      <p class="lede" style="margin-top:60px !important">Our estimate may be too high: it promises 19 already known planets, we found 13. One reason: a second dip in the same week lowers detection from 61% to 39%.</p>
      <p class="lede">In a blind test the look by eye threw out no planet, but called 11 of 20 “unclear”.</p>""", foot="Planets of 0.5-4 Earth radii. Source: results/expected_yield_2026-12-17_all_checks_*.md, results/expected_yield_2026-12-20_all_checks_s79_84.md, results/sectors_25_30_2026-12-23.md, results/sectors_31_36_2026-12-26.md, results/known_planet_yield_2026-12-26.md, results/full_chain_2026-12-17.md, results/blind_look_2026-12-20.md"), script_notes(7, 3)))
    out.append((frame("Limits, next steps, use of AI", "What I would do next.", f"""
      <div class="cols c3" style="align-items:stretch">{card("Limits", "Planets with periods under three days are mostly missed. So are transits longer than nine hours, unless the network looks a second time at half the resolution (17% → 50%).")}
      {card("Next", "Give the network the pixel images as a second input: they show when a dip comes from a neighbour star.", "on")}
      {card("Use of AI", "Claude wrote the code and ran many experiments on its own. Every decision is logged in the repository. [ADIR: what you decided and checked]", "warm")}</div>
      <p class="lede">Notebook and code: github.com/AdirBuskila/exoplanet-hunter</p>"""), script_notes(8)))
    return out


def build() -> str:
    html = (HERE / "index.html").read_text(encoding="utf-8")
    head, tail = html[:html.index("<!-- 1 · TITLE")], html[html.index("</div></div>\n\n<script>"):]
    head = re.sub(r"<title>.*?</title>", "<title>DRAFT · One dip, no repeat · final video</title>", head)
    head = re.sub(r"<!-- AI-assisted.*?-->", "<!-- DRAFT by Claude (AI) for Adir to check and rewrite. Built by presentation/make_video_deck.py: do not edit here. -->", head, count=1, flags=re.S)
    tail = re.sub(r'\n\s*hero\("hero2".*?;', "", tail)
    body = "\n\n".join(f'<!-- {i} -->\n<section>\n{s}\n<aside class="notes"><p><b>DRAFT, slide {i}</b></p>{n}</aside>\n</section>' for i, (s, n) in enumerate(slides(), 1))
    return head + body + "\n\n" + tail


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8", newline="\n")
    print("wrote", OUT)
