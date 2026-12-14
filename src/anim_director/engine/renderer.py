"""PyCairo vector renderer driven by a SceneSpec.

All builders draw in a virtual 1080x1920 space; the frame is scaled to the target
resolution, so the same spec renders identically at 1080x1920 or tiny sizes.

Custom scenes (`type: "custom"`) carry LLM-written `code` defining
`def draw(ctx, t, lt, dur, p, pal, h)` — executed in a restricted namespace with
compound vector helpers exposed through the `h` namespace.
"""
import math
import random
import subprocess
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cairo
import numpy as np

INK = (0.133, 0.110, 0.133, 1)
CREAM = (0.965, 0.949, 0.906, 1)
WHITE = (1, 1, 1, 1)
TEAL = (0.02, 0.84, 0.63, 1)  # stick-figure body default (matches character())
TAU = math.pi * 2


@lru_cache(maxsize=4)
def _font_face(bold: bool = True) -> cairo.ToyFontFace:
    """Cached cross-platform display font: Arial on Windows, DejaVu/Liberation on
    Linux containers — cairo resolves the first installed family, others fall back."""
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    for family in ("Arial", "Liberation Sans", "DejaVu Sans", "Montserrat", "Nunito"):
        try:
            return cairo.ToyFontFace(family, cairo.FONT_SLANT_NORMAL, weight)
        except Exception:  # noqa: BLE001 — unknown family, try the next
            continue
    return cairo.ToyFontFace("sans-serif", cairo.FONT_SLANT_NORMAL, weight)


def C(h, a=1.0):
    h = str(h).lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


def col(c, a=1.0):
    return (c[0], c[1], c[2], c[3] * a)


def clear(ctx):
    ctx.save(); ctx.set_operator(cairo.OPERATOR_CLEAR); ctx.paint(); ctx.restore()


def rr(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def fill(ctx, c, a=1.0):
    ctx.set_source_rgba(*col(c, a)); ctx.fill()


def stroke(ctx, c, w=6, a=1.0):
    ctx.set_line_width(w); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_source_rgba(*col(c, a)); ctx.stroke()


def circle(ctx, x, y, r, fc=None, sc=None, lw=6, a=1.0):
    ctx.arc(x, y, r, 0, TAU)
    if fc:
        fill(ctx, fc, a)
    if sc:
        stroke(ctx, sc, lw, a)


def text(ctx, s, x, y, size, c=WHITE, align="center", lw=0, oc=INK, alpha=1.0):
    face = _font_face(bold=True)
    ctx.set_font_face(face); ctx.set_font_size(size)
    te = ctx.text_extents(s)
    if align == "center":
        tx = x - te.width / 2 - te.x_bearing
    elif align == "right":
        tx = x - te.width - te.x_bearing
    else:
        tx = x - te.x_bearing
    ty = y + te.height / 2
    ctx.new_path(); ctx.move_to(tx, ty)
    ctx.text_path(s)
    if lw > 0:
        ctx.set_line_width(lw); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_source_rgba(oc[0], oc[1], oc[2], alpha); ctx.stroke_preserve()
    ctx.set_source_rgba(c[0], c[1], c[2], c[3] * alpha)
    ctx.fill()
    return te.width


def glow(ctx, x, y, r, c, a=0.5):
    g = cairo.RadialGradient(x, y, 0, x, y, max(r, 1))
    g.add_color_stop_rgba(0, c[0], c[1], c[2], a)
    g.add_color_stop_rgba(0.55, c[0], c[1], c[2], a * 0.45)
    g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
    ctx.set_source(g); ctx.arc(x, y, r, 0, TAU); ctx.fill()


def shadow(ctx, x, y, rx, ry, a=0.22):
    ctx.save(); ctx.translate(x, y); ctx.scale(rx, ry)
    ctx.arc(0, 0, 1, 0, TAU); ctx.set_source_rgba(0, 0, 0, a); ctx.fill(); ctx.restore()


def chip(ctx, s, x, y, size=32, bg=None, fg=INK, pad=22, alpha=1.0, lw=5):
    bg = bg or (1, 0.82, 0.25, 1)
    face = _font_face(bold=True)
    ctx.set_font_face(face); ctx.set_font_size(size)
    te = ctx.text_extents(s)
    w = te.width + pad * 2; h = size + pad * 1.1
    rr(ctx, x - w / 2, y - h / 2, w, h, h / 2)
    ctx.set_source_rgba(bg[0], bg[1], bg[2], bg[3] * alpha); ctx.fill_preserve()
    if lw:
        stroke(ctx, INK, lw, alpha)
    text(ctx, s, x, y, size, fg, lw=0, alpha=alpha)


def arrow(ctx, x0, y0, x1, y1, w=8, c=INK, head=26, alpha=1.0):
    ang = math.atan2(y1 - y0, x1 - x0)
    ctx.move_to(x0, y0); ctx.line_to(x1 - math.cos(ang) * head * 0.7, y1 - math.sin(ang) * head * 0.7)
    stroke(ctx, c, w, alpha)
    ctx.move_to(x1, y1)
    ctx.line_to(x1 - math.cos(ang - 0.5) * head, y1 - math.sin(ang - 0.5) * head)
    ctx.line_to(x1 - math.cos(ang + 0.5) * head, y1 - math.sin(ang + 0.5) * head)
    ctx.close_path(); fill(ctx, c, alpha)


def cloud(ctx, cx, cy, s, c=WHITE, a=1.0):
    for dx, dy, r in [(-70, 10, 46), (-20, -18, 60), (38, -6, 52), (82, 12, 38), (0, 20, 55)]:
        ctx.arc(cx + dx * s, cy + dy * s, r * s, 0, TAU)
    fill(ctx, c, a)


def bolt_pts(x0, y0, x1, y1, seed=1, n=10, jitter=42):
    r = random.Random(seed)
    pts = [(x0, y0)]
    for i in range(1, n):
        p = i / n
        pts.append((x0 + (x1 - x0) * p + r.uniform(-jitter, jitter) * (1 - abs(0.5 - p) * 0.5),
                    y0 + (y1 - y0) * p + r.uniform(-7, 7)))
    pts.append((x1, y1))
    return pts


def draw_bolt(ctx, pts, w=6, c=WHITE, g=None, alpha=1.0):
    g = g or (1, 0.82, 0.25, 1)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for mul, ga in [(9, 0.10), (5, 0.16), (2.4, 0.30)]:
        ctx.new_path(); ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)
        ctx.set_line_width(w * mul); ctx.set_source_rgba(g[0], g[1], g[2], ga * alpha); ctx.stroke()
    ctx.new_path(); ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.set_line_width(w); ctx.set_source_rgba(c[0], c[1], c[2], alpha); ctx.stroke()


def branch(ctx, x, y, ang, ln, seed, w=3, c=WHITE, g=None, alpha=0.9):
    r = random.Random(seed)
    pts = [(x, y)]
    for _ in range(4):
        ang += r.uniform(-0.5, 0.5)
        x += math.cos(ang) * ln / 4; y += math.sin(ang) * ln / 4
        pts.append((x, y))
    draw_bolt(ctx, pts, w=w, c=c, g=g, alpha=alpha)


def ease_out(x):
    x = min(1, max(0, x)); return 1 - (1 - x) ** 3


def ease_io(x):
    x = min(1, max(0, x)); return 3 * x ** 2 - 2 * x ** 3


def backout(x):
    x = min(1, max(0, x)); c1 = 1.70158
    return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2


# ---------------- stick figure ----------------
def limb(ctx, ox, oy, a1, l1, a2, l2, w=13, c=INK, sleeve=None):
    jx = ox + math.sin(a1) * l1; jy = oy + math.cos(a1) * l1
    ex = jx + math.sin(a1 + a2) * l2; ey = jy + math.cos(a1 + a2) * l2
    if sleeve:
        ctx.move_to(ox, oy); ctx.line_to(jx, jy); stroke(ctx, sleeve, w + 8)
    ctx.move_to(ox, oy); ctx.line_to(jx, jy); ctx.line_to(ex, ey); stroke(ctx, c, w)
    return ex, ey


def character(ctx, x, yf, s=1.0, pose=None, face=None, body=None, alpha=1.0):
    body = body or (0.02, 0.84, 0.63, 1)
    pose = pose or {}
    face = face or {}
    p = {"la1": -0.30, "la2": -0.18, "ra1": 0.30, "ra2": 0.18,
         "ll1": -0.13, "ll2": 0.05, "rl1": 0.13, "rl2": -0.05}
    p.update(pose)
    eyes = face.get("eyes", "normal"); mouth = face.get("mouth", "smile")
    hr = 36 * s
    head_y = yf - 266 * s
    hip_y = yf - 148 * s
    sh_y = yf - 232 * s
    shadow(ctx, x, yf + 4, 62 * s, 14 * s, 0.20 * alpha)
    limb(ctx, x - 16 * s, hip_y, p["ll1"], 80 * s, p["ll2"], 74 * s, 14 * s, INK)
    limb(ctx, x + 16 * s, hip_y, p["rl1"], 80 * s, p["rl2"], 74 * s, 14 * s, INK)
    limb(ctx, x - 34 * s, sh_y, p["la1"], 56 * s, p["la2"], 52 * s, 13 * s, INK, sleeve=body)
    limb(ctx, x + 34 * s, sh_y, p["ra1"], 56 * s, p["ra2"], 52 * s, 13 * s, INK, sleeve=body)
    rr(ctx, x - 40 * s, sh_y - 10 * s, 80 * s, hip_y - sh_y + 22 * s, 38 * s)
    fill(ctx, body, alpha); stroke(ctx, INK, 9 * s, alpha)
    ctx.save(); rr(ctx, x - 40 * s, sh_y - 10 * s, 80 * s, hip_y - sh_y + 22 * s, 38 * s); ctx.clip()
    for k in range(3):
        ctx.rectangle(x - 40 * s, sh_y + 12 * s + k * 26 * s, 80 * s, 8 * s)
    fill(ctx, CREAM, 0.55 * alpha); ctx.restore()
    circle(ctx, x, head_y, hr, CREAM, INK, 8 * s, alpha)
    ex = 13 * s; ey = head_y - 4 * s
    if eyes == "wide":
        for sx in (-1, 1):
            circle(ctx, x + sx * ex, ey, 7.5 * s, WHITE, INK, 4 * s, alpha)
            circle(ctx, x + sx * ex, ey + 1 * s, 3.4 * s, INK, None, 0, alpha)
    else:
        for sx in (-1, 1):
            circle(ctx, x + sx * ex, ey, 5.2 * s, INK, None, 0, alpha)
    if face.get("brows", True):
        for sx in (-1, 1):
            ctx.move_to(x + sx * 22 * s, head_y - 24 * s)
            ctx.line_to(x + sx * 8 * s, head_y - 20 * s)
        stroke(ctx, INK, 4.5 * s, alpha)
    my = head_y + 17 * s
    if mouth == "o":
        circle(ctx, x, my, 8 * s, INK, None, 0, alpha)
    elif mouth == "flat":
        ctx.move_to(x - 14 * s, my); ctx.line_to(x + 14 * s, my); stroke(ctx, INK, 4.5 * s, alpha)
    elif mouth == "grin":
        ctx.arc(x, my - 2 * s, 16 * s, 0.15, math.pi - 0.15); fill(ctx, INK, alpha)
    else:
        ctx.arc(x, my - 6 * s, 14 * s, 0.35, math.pi - 0.35); stroke(ctx, INK, 4.5 * s, alpha)


def reactor_icon(ctx, x, y, s=1.0, a=1.0, t=0):
    ctx.save(); ctx.translate(x, y); ctx.scale(s, s)
    ctx.move_to(-26, 0); ctx.curve_to(-20, -22, -14, -44, -12, -62)
    ctx.line_to(12, -62); ctx.curve_to(14, -44, 20, -22, 26, 0); ctx.close_path()
    fill(ctx, C("#d8d2c4"), a); stroke(ctx, INK, 4, a)
    for k in range(3):
        py = -70 - k * 14 - (t * 22 % 14)
        pa = max(0, 0.55 - k * 0.13) * a
        cloud(ctx, math.sin(t * 2 + k) * 5, py, 0.2, WHITE, pa)
    ctx.restore()


# ================= builders =================
def b_earth_globe(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1920)
    g.add_color_stop_rgb(0, *C(pal["night"])[:3]); g.add_color_stop_rgb(0.65, *C("#12224a")[:3])
    g.add_color_stop_rgb(1, 0.02, 0.03, 0.09)
    ctx.set_source(g); ctx.paint()
    r = random.Random(11)
    for i in range(120):
        tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.2 + i * 1.7))
        circle(ctx, r.uniform(0, 1080), r.uniform(0, 1920), r.uniform(0.8, 2.2), WHITE, None, 0, 0.7 * tw)
    cx, cy, er = 540, 770, 292
    glow(ctx, cx, cy, 480, C(pal["cool"]), 0.30)
    circle(ctx, cx, cy, er + 12, None, C("#6fd3ff"), 10, 0.55)
    ctx.arc(cx, cy, er, 0, TAU); ctx.set_source_rgb(0.07, 0.32, 0.55); ctx.fill()
    ctx.save(); ctx.arc(cx, cy, er, 0, TAU); ctx.clip()
    for dx, dy, rw, rh, ang in [(-90, -80, 120, 74, 0.5), (60, 10, 135, 100, -0.25),
                                (-30, 130, 95, 58, 0.2), (120, -120, 78, 44, 0.8), (-150, 60, 70, 52, -0.5)]:
        ctx.save(); ctx.translate(cx + dx, cy + dy); ctx.rotate(ang); ctx.scale(rw, rh)
        ctx.arc(0, 0, 1, 0, TAU); ctx.restore()
        ctx.set_source_rgb(0.25, 0.66, 0.44); ctx.fill()
    for dx, dy, sw, sh, a in [(-70, -30, 150, 34, 0.30), (50, 80, 190, 26, 0.24), (10, -150, 120, 22, 0.2)]:
        ctx.save(); ctx.translate(cx + dx, cy + dy); ctx.scale(sw, sh); ctx.arc(0, 0, 1, 0, TAU); ctx.restore()
        ctx.set_source_rgba(1, 1, 1, a); ctx.fill()
    ctx.restore()
    sr = random.Random(5)
    n_bolts = int(sc["params"].get("num_bolts", 44))
    for i in range(n_bolts):
        a = sr.uniform(0, TAU); rr_ = er * math.sqrt(sr.random()) * 0.92
        x = cx + math.cos(a) * rr_; y = cy + math.sin(a) * rr_ * 0.95
        ph = sr.uniform(0, TAU); j = sr.uniform(30, 74)
        if math.sin(t * 9 + ph) > 0.35:
            draw_bolt(ctx, [(x, y - j), (x + 7, y - j * 0.6), (x - 5, y - j * 0.3), (x, y)],
                      2.2, WHITE, C(pal["cool"]), 0.8)
    tx, ty = 646, 690
    ring = 18 + 10 * (0.5 + 0.5 * math.sin(t * 4))
    circle(ctx, tx, ty, ring + 16, None, C(pal["danger"]), 4, 0.55)
    circle(ctx, tx, ty, 7, WHITE, C(pal["danger"]), 3)
    glow(ctx, tx, ty, 70, C(pal["danger"]), 0.35)
    text(ctx, sc["params"].get("header", "EARTH · RIGHT NOW"), 540, 268, 32, C("#8fd0ff"))
    text(ctx, sc["params"].get("subhead", "44 strikes every second"), 540, 322, 44, C(pal["accent"]), lw=10)
    arrow(ctx, 780, 560, 690, 655, 6, C("#8fd0ff"), 22, 0.8)
    text(ctx, sc["params"].get("point_label", "one spot"), 850, 548, 34, C("#bfe6ff"))


def b_target_strike(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1200)
    g.add_color_stop_rgb(0, 0.09, 0.05, 0.17); g.add_color_stop_rgb(0.7, 0.23, 0.10, 0.32)
    g.add_color_stop_rgb(1, 0.36, 0.14, 0.40)
    ctx.set_source(g); ctx.paint()
    r = random.Random(21)
    for _ in range(60):
        circle(ctx, r.uniform(0, 1080), r.uniform(0, 900), r.uniform(0.7, 1.8), WHITE, None, 0, 0.5)
    cloud(ctx, 250, 330, 1.5, C("#4a2a60"), 0.9)
    cloud(ctx, 850, 290, 1.2, C("#4a2a60"), 0.85)
    ctx.rectangle(0, 1120, 1080, 800); fill(ctx, C("#211426"))
    ctx.rectangle(0, 1120, 1080, 10); fill(ctx, C("#6b3b72"))
    for bx, bw, bh, hue in [(120, 120, 230, "#2b1735"), (260, 90, 160, "#311a3d"),
                            (820, 110, 260, "#2b1735"), (940, 120, 180, "#311a3d")]:
        ctx.rectangle(bx, 1120 - bh, bw, bh); fill(ctx, C(hue))
        for wy in range(int(1120 - bh + 24), 1100, 40):
            for wx in range(bx + 16, bx + bw - 10, 34):
                if (wx + wy) % 3:
                    ctx.rectangle(wx, wy, 12, 16); fill(ctx, C(pal["accent"]), 0.55)
    tx, ty = 540, 1108
    for i, rr_ in enumerate([150, 112, 74, 40]):
        ctx.save(); ctx.translate(tx, ty); ctx.scale(1, 0.40)
        circle(ctx, 0, 0, rr_, CREAM if i % 2 == 0 else C(pal["danger"]), INK, 6 / 0.4)
        ctx.restore()
    glow(ctx, tx, ty - 10, 150, C(pal["accent"]), 0.35)
    period = float(sc["params"].get("strike_period", 0.44))
    if (lt % period) < period * 0.45:
        pts = bolt_pts(540, 250, tx, ty, seed=4, n=12, jitter=55)
        draw_bolt(ctx, pts, 7, WHITE, C(pal["accent"]), 1)
        for k, side in enumerate((-1, 1)):
            branch(ctx, pts[4][0], pts[4][1], math.pi / 2 + side * 0.8, 130, k + 3, 3, WHITE, C(pal["accent"]))
        glow(ctx, tx, ty, 180, C(pal["accent"]), 0.5)
        for k in range(10):
            ang = random.Random(int(lt * 20) + k).uniform(-math.pi, 0)
            d = random.Random(700 + k).uniform(60, 220)
            ctx.move_to(tx, ty - 20); ctx.line_to(tx + math.cos(ang) * d, ty + math.sin(ang) * d * 0.35)
            stroke(ctx, C(pal["accent"]), 4, 0.8)
    text(ctx, sc["params"].get("label", "SAME SPOT"), 320, 560, 54, C(pal["accent"]), lw=12)
    text(ctx, sc["params"].get("sublabel", "× 44 every second"), 320, 628, 32, WHITE)
    chip(ctx, sc["params"].get("chip", "NOT SPREAD OUT"), 790, 620, 26, C(pal["danger"]), WHITE, alpha=0.9)
    for i in range(8):
        y = 900 + i * 22
        ctx.move_to(tx - 120 + math.sin(lt * 3 + i) * 12, y)
        ctx.curve_to(tx - 40, y - 8, tx + 40, y + 8, tx + 120 + math.sin(lt * 3 + i) * 12, y)
        stroke(ctx, C(pal["accent"]), 2, 0.14)


def b_expectation(ctx, t, lt, sc, R):
    pal = R.pal
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C("#f6e3b4"))
    circle(ctx, 900, 330, 90, C("#ffd76e"), None, 0, 0.9)
    cloud(ctx, 160, 420, 0.7, WHITE, 0.75)
    ctx.rectangle(0, 1080, 1080, 840); fill(ctx, C("#d9a441"))
    ctx.rectangle(0, 1080, 1080, 14); fill(ctx, C("#b57d2c"))
    rr(ctx, 120, 360, 370, 500, 30); fill(ctx, C("#fff6de")); stroke(ctx, INK, 8)
    text(ctx, sc["params"].get("card_title", "WHAT YOU'D EXPECT"), 305, 418, 28, C("#7a5a2a"))
    pts = bolt_pts(305, 470, 305, 640, seed=9, n=8, jitter=26)
    draw_bolt(ctx, pts, 6, WHITE, C(pal["accent"]), 1)
    glow(ctx, 305, 665, 90, C(pal["accent"]), 0.35)
    ctx.save(); ctx.translate(305, 690); ctx.scale(95, 28)
    ctx.arc(0, 0, 1, 0, TAU); ctx.restore(); fill(ctx, C("#7a4a22")); stroke(ctx, INK, 7)
    lines = sc["params"].get("lines", ["one flash", "one crater"])
    for i, ln in enumerate(lines[:2]):
        text(ctx, ln, 305, 760 + i * 45, 34, INK if i == 0 else C("#a3532e"))
    bubble_x, bubble_y = 805, 520
    circle(ctx, bubble_x, bubble_y, 95, WHITE, INK, 6)
    for bx, by, br in [(725, 640, 16), (755, 690, 10)]:
        circle(ctx, bx, by, br, WHITE, INK, 5)
    ctx.save(); ctx.translate(bubble_x, bubble_y + 6); ctx.scale(55, 18)
    ctx.arc(0, 0, 1, 0, TAU); ctx.restore(); fill(ctx, C("#7a4a22")); stroke(ctx, INK, 5)
    if lt > 1.1:
        pose = {"la1": -1.25, "la2": -0.5, "ra1": 1.25, "ra2": 0.5}
        character(ctx, 780, 1080, 0.86, pose, {"eyes": "wide", "mouth": "o"})
    else:
        pose = {"ra1": 1.9, "ra2": 1.5, "la1": -0.35, "la2": -0.2}
        character(ctx, 780, 1080, 0.86, pose, {"eyes": "normal", "mouth": "flat"})
    note = sc["params"].get("note", "then a crater")
    text(ctx, note, 700, 940, 36, INK, lw=0, alpha=min(1, max(0, (lt - 0.9) * 2)))


def b_never_stops(ctx, t, lt, sc, R):
    pal = R.pal
    strobe = 0.5 + 0.5 * math.sin(lt * TAU / 0.14)
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C("#240a18"))
    glow(ctx, 540, 900, 780, C(pal["accent2"]), 0.10 + 0.10 * strobe)
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C(pal["accent2"]), 0.10 * strobe)
    for i in range(26):
        ang = i / 26 * TAU + lt * 0.4
        ctx.move_to(540 + math.cos(ang) * 430, 900 + math.sin(ang) * 430)
        ctx.line_to(540 + math.cos(ang) * 720, 900 + math.sin(ang) * 720)
        stroke(ctx, C(pal["accent"]), 3, 0.13)
    ccx, ccy, cr = 245, 520, 96
    circle(ctx, ccx, ccy, cr, CREAM, INK, 8)
    for k in range(12):
        a = k / 12 * TAU
        ctx.move_to(ccx + math.cos(a) * (cr - 18), ccy + math.sin(a) * (cr - 18))
        ctx.line_to(ccx + math.cos(a) * (cr - 8), ccy + math.sin(a) * (cr - 8))
        stroke(ctx, INK, 4)
    a1 = lt * 8; a2 = lt * 2
    ctx.move_to(ccx, ccy); ctx.line_to(ccx + math.cos(a1) * 70, ccy + math.sin(a1) * 70); stroke(ctx, C(pal["danger"]), 7)
    ctx.move_to(ccx, ccy); ctx.line_to(ccx + math.cos(a2) * 48, ccy + math.sin(a2) * 48); stroke(ctx, INK, 9)
    circle(ctx, ccx, ccy, 7, INK)
    if sc["params"].get("chip", "STILL 44 / SEC"):
        chip(ctx, sc["params"].get("chip", "STILL 44 / SEC"), 800, 520, 30, C(pal["danger"]), WHITE)
    if (lt % 0.22) < 0.11:
        pts = bolt_pts(540, 220, 540, 1110, seed=int(lt * 20) % 9 + 2, n=11, jitter=44)
        draw_bolt(ctx, pts, 7, WHITE, C(pal["accent"]), 1)
        glow(ctx, 540, 1100, 200, C(pal["accent"]), 0.55)
    shake = math.sin(lt * 47) * 5
    character(ctx, 540 + shake, 1110, 1.0,
              {"la1": -2.45, "la2": -0.95, "ra1": 2.45, "ra2": 0.95},
              {"eyes": "wide", "mouth": "o"})
    text(ctx, sc["params"].get("label", "IT NEVER STOPS"), 540, 300, 54, C(pal["accent"]), lw=12)


def b_battery_gj(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1920)
    g.add_color_stop_rgb(0, *C("#0a1826")[:3]); g.add_color_stop_rgb(1, *C("#12314d")[:3])
    ctx.set_source(g); ctx.paint()
    for i in range(9):
        ctx.move_to(0, 260 + i * 170); ctx.line_to(1080, 260 + i * 170)
        stroke(ctx, C("#2a557a"), 1.5, 0.35)
    bx, by, bw, bh = 370, 500, 340, 400
    rr(ctx, 455, 462, 170, 48, 12); fill(ctx, C("#5b6b7a")); stroke(ctx, INK, 7)
    rr(ctx, bx, by, bw, bh, 36); fill(ctx, C("#0d2436")); stroke(ctx, CREAM, 8)
    level = ease_out(lt / 1.7)
    ctx.save()
    rr(ctx, bx + 8, by + 8, bw - 16, bh - 16, 30); ctx.clip()
    fh = (bh - 16) * level
    g2 = cairo.LinearGradient(0, by + bh - fh, 0, by + bh)
    g2.add_color_stop_rgb(0, *C(pal["accent"])[:3]); g2.add_color_stop_rgb(1, *C(pal["accent2"])[:3])
    ctx.rectangle(bx + 8, by + bh - 8 - fh, bw - 16, fh); ctx.set_source(g2); ctx.fill()
    for k in range(6):
        y = by + bh - (k + 0.5) * (bh - 16) / 6
        ctx.move_to(bx + 20, y); ctx.line_to(bx + bw - 20, y); stroke(ctx, WHITE, 2, 0.15)
    ctx.restore()
    text(ctx, sc["params"].get("unit", "1 GJ"), 540, 700, 92, WHITE, lw=14, alpha=0.95)
    text(ctx, sc["params"].get("label", "ONE STRIKE"), 540, 330, 46, CREAM, lw=10)
    if (lt % 0.3) < 0.16:
        pts = bolt_pts(540, 180, 540, 465, seed=7, n=7, jitter=22)
        draw_bolt(ctx, pts, 6, WHITE, C(pal["accent"]), 1)
        glow(ctx, 540, 470, 120, C(pal["accent"]), 0.4)
    goal = float(sc["params"].get("goal", 1_000_000_000))
    j = goal * min(1, lt / 1.6)
    txt = f"{int(j):,}".replace(",", " ")
    text(ctx, txt + " " + sc["params"].get("counter_suffix", "JOULES"), 540, 1050, 58, C(pal["accent"]), lw=10)
    text(ctx, sc["params"].get("sublabel", "about one gigajoule"), 540, 1112, 30, C("#9fc4dd"))
    if sc["params"].get("chip", "1,000,000,000 J"):
        chip(ctx, sc["params"].get("chip", "1,000,000,000 J"), 540, 1180, 34, C(pal["cool"]), INK, alpha=0.95)


def b_reactors_gauge(ctx, t, lt, sc, R):
    pal = R.pal
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C("#f2e6c9"))
    for gx in range(0, 1081, 60):
        ctx.move_to(gx, 0); ctx.line_to(gx, 1920); stroke(ctx, C("#d9c69a"), 1, 0.5)
    for gy in range(0, 1921, 60):
        ctx.move_to(0, gy); ctx.line_to(1080, gy); stroke(ctx, C("#d9c69a"), 1, 0.5)
    text(ctx, sc["params"].get("header", "POWER PER SECOND"), 540, 268, 34, C("#7a5a2a"))
    ccx, ccy, cr = 292, 610, 158
    circle(ctx, ccx, ccy, cr, C("#fff8e6"), INK, 9)
    a0, a1 = math.pi * 0.75, math.pi * 2.25
    ctx.arc(ccx, ccy, cr - 22, a0, a1); stroke(ctx, C("#d9c69a"), 16)
    val = ease_io(min(1, lt / 3.0))
    ctx.arc(ccx, ccy, cr - 22, a0, a0 + (a1 - a0) * val); stroke(ctx, C(pal["accent2"]), 16)
    for k in range(9):
        a = a0 + (a1 - a0) * k / 8
        ctx.move_to(ccx + math.cos(a) * (cr - 44), ccy + math.sin(a) * (cr - 44))
        ctx.line_to(ccx + math.cos(a) * (cr - 30), ccy + math.sin(a) * (cr - 30))
        stroke(ctx, INK, 4)
    na = a0 + (a1 - a0) * val
    ctx.move_to(ccx, ccy); ctx.line_to(ccx + math.cos(na) * (cr - 60), ccy + math.sin(na) * (cr - 60))
    stroke(ctx, C(pal["danger"]), 9)
    circle(ctx, ccx, ccy, 12, INK)
    text(ctx, sc["params"].get("gauge_label", "44 GW"), ccx, 850, 66, INK)
    text(ctx, sc["params"].get("gauge_sub", "continuous"), ccx, 905, 28, C("#7a5a2a"))
    x0, y0, dx, dy = 612, 352, 78, 96
    n = min(30, int(sc["params"].get("reactors", 30)))
    for i in range(n):
        local = (lt - 1.1 - i * 0.055)
        if local < 0:
            continue
        p = backout(min(1, local / 0.28))
        rx = x0 + (i % 5) * dx; ry = y0 + (i // 5) * dy
        ctx.save(); ctx.translate(rx, ry); ctx.scale(p, p); ctx.translate(-rx, -ry)
        reactor_icon(ctx, rx, ry, 0.62, 1, t)
        ctx.restore()
    text(ctx, sc["params"].get("grid_label", "= 30 nuclear reactors"), 760, 960, 40, INK)
    text(ctx, sc["params"].get("grid_sub", "aimed at one point"), 760, 1008, 30, C("#7a5a2a"))
    tx, ty = 320, 1090
    for i, rr_ in enumerate([74, 50, 26]):
        circle(ctx, tx, ty, rr_, None, C(pal["danger"]) if i % 2 == 0 else INK, 5)
    circle(ctx, tx, ty, 9, C(pal["danger"]), INK, 3)
    arrow(ctx, 560, 1090, 405, 1090, 7, INK, 22)
    text(ctx, sc["params"].get("point_label", "ONE POINT"), 320, 1188, 30, INK)


def b_fulgurite(ctx, t, lt, sc, R):
    pal = R.pal
    ctx.rectangle(0, 0, 1080, 770); fill(ctx, C(pal["sky"]))
    cloud(ctx, 210, 350, 1.0, WHITE, 0.85)
    cloud(ctx, 860, 300, 0.85, WHITE, 0.8)
    ctx.rectangle(0, 770, 1080, 300); fill(ctx, C("#e8c26a"))
    ctx.rectangle(0, 1070, 1080, 850); fill(ctx, C("#8a5a3b"))
    for i in range(7):
        y = 800 + i * 38
        ctx.move_to(0, y + math.sin(i * 3) * 6); ctx.line_to(1080, y + math.sin(i * 5) * 6)
        stroke(ctx, C("#c99a45"), 2, 0.4)
    pts = bolt_pts(540, 210, 540, 1015, seed=13, n=12, jitter=34)
    draw_bolt(ctx, pts, 7, WHITE, C(pal["accent"]), 1)
    glow(ctx, 540, 1005, 170 + 20 * math.sin(lt * 9), C(pal["accent"]), 0.5)
    p = min(1, lt / 3.0)
    if p > 0.28:
        g = min(1, (p - 0.28) / 0.4)
        ctx.save(); ctx.translate(540, 1000); ctx.scale(95 * g, 34 * g)
        ctx.arc(0, 0, 1, 0, TAU); ctx.restore()
        fill(ctx, C(pal["accent2"]), 0.9); stroke(ctx, C("#b5451f"), 4)
    if p > 0.55:
        g = min(1, (p - 0.55) / 0.4)
        ctx.move_to(520, 790)
        ctx.curve_to(508, 880, 560, 940, 528, 1010)
        ctx.line_to(552, 1010)
        ctx.curve_to(584, 940, 532, 880, 544, 790)
        ctx.close_path()
        ctx.set_source_rgba(0.55, 0.35, 0.16, 0.55 * g); ctx.fill_preserve()
        stroke(ctx, C("#ffd9a0"), 5, g)
        ctx.move_to(528, 810); ctx.curve_to(520, 880, 554, 930, 534, 990)
        stroke(ctx, WHITE, 4, 0.8 * g)
        for k, side in enumerate((-1, 1)):
            r2 = random.Random(41 + k)
            x, y = 540, 1000
            for _ in range(4):
                nx = x + side * r2.uniform(18, 40); ny = y + r2.uniform(18, 42)
                ctx.move_to(x, y); ctx.line_to(nx, ny); stroke(ctx, C("#ffc47a"), 8, 0.75 * g)
                x, y = nx, ny
        glow(ctx, 540, 980, 130, C(pal["accent"]), 0.35 * g)
    text(ctx, sc["params"].get("header", "sand melts, then boils"), 540, 300, 36, C("#1e4d63"))
    chip(ctx, sc["params"].get("chip", "FULGURITE"), 800, 850, 34, C(pal["accent"]), INK, alpha=0.95)
    arrow(ctx, 800, 890, 600, 940, 6, INK, 20)
    chip(ctx, sc["params"].get("temp_chip", "1,700 °C"), 240, 880, 34, C(pal["accent2"]), WHITE, alpha=0.95)
    text(ctx, sc["params"].get("note", "glowing glass"), 800, 980, 32, C("#7a3a12"))


def b_plasma_column(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1920)
    g.add_color_stop_rgb(0, 0.04, 0.02, 0.06); g.add_color_stop_rgb(0.55, 0.10, 0.04, 0.08)
    g.add_color_stop_rgb(1, 0.16, 0.04, 0.09)
    ctx.set_source(g); ctx.paint()
    ctx.rectangle(0, 760, 1080, 1160); fill(ctx, C("#2a1520"))
    ctx.rectangle(0, 760, 1080, 8); fill(ctx, C("#6b3b3a"))
    for i in range(8):
        ctx.move_to(0, 810 + i * 44); ctx.line_to(1080, 810 + i * 44)
        stroke(ctx, C("#40202c"), 3, 0.8)
    pts = bolt_pts(540, 190, 540, 1180, seed=int(t * 12) % 5 + 2, n=14, jitter=40)
    draw_bolt(ctx, pts, 11, C("#f3e9ff"), C("#8a5cff"), 1)
    glow(ctx, 540, 980, 330, C("#8a5cff"), 0.34)
    glow(ctx, 540, 1150, 210, C("#ff5ce1"), 0.28)
    r = random.Random(51)
    for i in range(70):
        x = r.uniform(300, 780); sp = r.uniform(60, 190); ph = r.uniform(0, 900); rad = r.uniform(1.5, 4)
        y = 1160 - ((ph + lt * sp) % 1000)
        if 220 < y < 1180:
            circle(ctx, x + math.sin(lt * 3 + i) * 12, y, rad, C("#ffb0f5"), None, 0, 0.8)
    gases = sc["params"].get("gases", ["O3", "NOx", "O3", "NOx"])
    spots = [(300, 640), (760, 580), (250, 500), (820, 720)]
    for i, (lab, (lx, ly)) in enumerate(zip(gases, spots)):
        yy = ly - (lt * 26) % 40
        c = C(pal["cool"]) if lab.startswith("O") else C(pal["accent"])
        circle(ctx, lx, yy, 34, c, INK, 5, 0.92)
        text(ctx, lab, lx, yy, 26, INK)
    chip(ctx, sc["params"].get("chip", "30,000 °C"), 240, 940, 40, C("#ff5ce1"), WHITE, alpha=0.96)
    text(ctx, sc["params"].get("label", "PLASMA COLUMN"), 760, 940, 34, C("#d9b8ff"))
    text(ctx, sc["params"].get("header", "air turns to ozone and nitrogen smoke"), 540, 300, 30, C("#c9a0d8"))


def b_drill_depth(ctx, t, lt, sc, R):
    pal = R.pal
    ctx.rectangle(0, 0, 1080, 520); fill(ctx, C("#3a1d2e"))
    ctx.rectangle(0, 520, 1080, 260); fill(ctx, C("#e8c26a"))
    ctx.rectangle(0, 780, 1080, 620); fill(ctx, C("#8a5a3b"))
    ctx.rectangle(0, 1400, 1080, 520); fill(ctx, C("#3a2230"))
    for i in range(12):
        ctx.move_to(0, 800 + i * 50); ctx.line_to(1080, 800 + i * 50)
        stroke(ctx, C("#5e3a26"), 2, 0.6)
    for i in range(6):
        ctx.move_to(0, 560 + i * 34); ctx.line_to(1080, 560 + i * 34)
        stroke(ctx, C("#c08f3e"), 2, 0.35)
    p = ease_io(min(1, lt / 3.4))
    tip = 760 + 380 * p
    ctx.move_to(540, 520); ctx.line_to(540, tip)
    ctx.set_line_width(26); ctx.set_source_rgba(1, 0.82, 0.25, 0.16); ctx.stroke()
    pts = bolt_pts(540, 500, 540, tip, seed=int(lt * 8) % 4 + 1, n=10, jitter=13)
    draw_bolt(ctx, pts, 6, WHITE, C(pal["accent"]), 0.95)
    glow(ctx, 540, tip, 130, C(pal["accent"]), 0.45)
    ctx.move_to(506, tip - 40); ctx.line_to(574, tip - 40); ctx.line_to(540, tip + 34); ctx.close_path()
    fill(ctx, C("#ffe9a8")); stroke(ctx, INK, 5)
    for k in range(8):
        r2 = random.Random(int(lt * 30) + k)
        ang = r2.uniform(0, TAU); d = r2.uniform(50, 110)
        circle(ctx, 540 + math.cos(ang) * d, tip + math.sin(ang) * d, r2.uniform(1.5, 4),
               C(pal["accent"]), None, 0, 0.8)
    ctx.arc(540, tip, 46, 0, TAU); stroke(ctx, C(pal["accent2"]), 3, 0.55)
    side = sc["params"].get("side_label", "heat can't spread")
    text(ctx, side, 255, 900, 30, C("#ffcf9e"))
    arrow(ctx, 370, 950, 470, tip + 10, 5, C(pal["accent"]), 18, 0.9)
    text(ctx, side, 750, 900, 30, C("#ffcf9e"))
    arrow(ctx, 690, 950, 610, tip + 10, 5, C(pal["accent"]), 18, 0.9)
    mx, my0, my1 = 900, 560, 1180
    rr(ctx, mx - 18, my0 - 20, 36, my1 - my0 + 40, 18); fill(ctx, C("#1c1016")); stroke(ctx, CREAM, 4)
    my = my0 + (my1 - my0) * p
    ctx.rectangle(mx - 26, my - 9, 52, 18); fill(ctx, C(pal["accent"])); stroke(ctx, INK, 4)
    for k in range(5):
        yy = my0 + (my1 - my0) * k / 4
        ctx.move_to(mx + 24, yy); ctx.line_to(mx + 38, yy); stroke(ctx, CREAM, 3, 0.7)
    text(ctx, sc["params"].get("meter_label", "DEPTH"), mx, 500, 28, CREAM)
    text(ctx, f"{int(float(sc['params'].get('max_depth', 80)) * p)} m", mx, 1220, 34, C(pal["accent"]))
    text(ctx, sc["params"].get("header", "the same few meters"), 540, 280, 38, C("#ffcf9e"))


def b_eruption(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1200)
    g.add_color_stop_rgb(0, *C("#1a0f30")[:3]); g.add_color_stop_rgb(0.55, *C("#5e2350")[:3])
    g.add_color_stop_rgb(1, *C("#c24a63")[:3])
    ctx.set_source(g); ctx.paint()
    r = random.Random(61)
    for _ in range(55):
        circle(ctx, r.uniform(0, 1080), r.uniform(0, 800), r.uniform(0.8, 2.0), WHITE, None, 0, 0.55)
    cloud(ctx, 220, 330, 1.5, C("#5c2a5e"), 0.95)
    cloud(ctx, 850, 360, 1.4, C("#5c2a5e"), 0.9)
    ctx.rectangle(0, 1180, 1080, 740); fill(ctx, C("#160d18"))
    grow = ease_out(min(1, lt / 2.0))
    hgt = 120 + 400 * grow
    top = 1180 - hgt
    ctx.move_to(180, 1180)
    ctx.line_to(410, top + 60); ctx.line_to(470, top + 10); ctx.line_to(540, top)
    ctx.line_to(610, top + 20); ctx.line_to(680, top + 70); ctx.line_to(900, 1180)
    ctx.close_path()
    cg = cairo.LinearGradient(0, top, 0, 1180)
    cg.add_color_stop_rgb(0, 0.22, 0.10, 0.18); cg.add_color_stop_rgb(1, 0.10, 0.05, 0.09)
    ctx.set_source(cg); ctx.fill_preserve(); stroke(ctx, INK, 8)
    for k in range(6):
        r2 = random.Random(71 + k)
        x = 540 + r2.uniform(-60, 60); y = top + 30
        ctx.move_to(x, y)
        for _ in range(5):
            x += r2.uniform(-70, 70); y += hgt / 5.6
            ctx.line_to(x, y)
        stroke(ctx, C(pal["accent2"]), 4 + k % 2 * 2, 0.85)
    glow(ctx, 540, top + 10, 190, C("#ff9a4d"), 0.8 * (0.7 + 0.3 * math.sin(lt * 8)))
    for k in range(3):
        if math.sin(lt * 11 + k * 2) > 0.1:
            sx = [340, 540, 740][k]
            pts = bolt_pts(sx, 340, 540 + (k - 1) * 26, top + 12, seed=k + int(lt * 10), n=9, jitter=38)
            draw_bolt(ctx, pts, 5, WHITE, C(pal["accent"]), 0.85)
    for i in range(26):
        r2 = random.Random(81 + i)
        ang = r2.uniform(-2.7, -0.4); sp = r2.uniform(120, 420)
        tt = max(0, lt - 0.7 - r2.uniform(0, 0.8))
        x = 540 + math.cos(ang) * sp * tt
        y = top + 20 + math.sin(ang) * sp * tt + 190 * tt * tt
        a = max(0, 1 - tt / 2.6)
        sz = r2.uniform(9, 22)
        ctx.save(); ctx.translate(x, y); ctx.rotate(tt * r2.uniform(3, 9) + i)
        ctx.move_to(-sz, -sz * 0.4); ctx.line_to(sz, -sz * 0.6); ctx.line_to(0, sz)
        ctx.close_path(); fill(ctx, C("#bfe9ff"), 0.85 * a); stroke(ctx, INK, 2.5, a)
        ctx.restore()
    for k in range(4):
        sx = 540 + (k - 1.5) * 60; sy = top - 10 - (lt * 70 + k * 30) % 160
        cloud(ctx, sx, sy, 0.55 + k * 0.04, WHITE, max(0, 0.4 - k * 0.08))
    chip(ctx, sc["params"].get("glass_chip", "GLASS"), 800, top + 140, 30, C("#bfe9ff"), INK)
    chip(ctx, sc["params"].get("steam_chip", "STEAM"), 300, top - 40, 30, WHITE, INK)
    text(ctx, sc["params"].get("note", "the ground can't absorb it"), 540, 960, 34, C("#ffd7c9"))
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, WHITE, 0.05 + 0.05 * max(0, math.sin(lt * 9)))


def b_finale_title(ctx, t, lt, sc, R):
    pal = R.pal
    g = cairo.LinearGradient(0, 0, 0, 1920)
    g.add_color_stop_rgb(0, 0.02, 0.03, 0.09); g.add_color_stop_rgb(0.6, 0.06, 0.05, 0.18)
    g.add_color_stop_rgb(1, 0.10, 0.04, 0.12)
    ctx.set_source(g); ctx.paint()
    r = random.Random(91)
    for i in range(100):
        tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(t * 1.8 + i))
        circle(ctx, r.uniform(0, 1080), r.uniform(0, 1200), r.uniform(0.7, 2.0), WHITE, None, 0, 0.65 * tw)
    glow(ctx, 540, 1250, 760, C(pal["accent2"]), 0.20)
    top = 820
    ctx.move_to(150, 1320)
    ctx.line_to(400, top + 150); ctx.line_to(470, top + 30); ctx.line_to(540, top)
    ctx.line_to(610, top + 26); ctx.line_to(680, top + 150); ctx.line_to(930, 1320)
    ctx.close_path()
    vg = cairo.LinearGradient(0, top, 0, 1320)
    vg.add_color_stop_rgb(0, 0.24, 0.10, 0.17); vg.add_color_stop_rgb(1, 0.07, 0.03, 0.07)
    ctx.set_source(vg); ctx.fill_preserve(); stroke(ctx, INK, 9)
    for k in range(8):
        r2 = random.Random(101 + k)
        x = 540 + r2.uniform(-80, 80); y = top + 30
        ctx.move_to(x, y)
        for _ in range(6):
            x += r2.uniform(-80, 80); y += 82
            ctx.line_to(x, y)
        stroke(ctx, C("#ffb347"), 4 + (k % 3), 0.85)
    glow(ctx, 540, top + 6, 220, C("#ffcf6e"), 0.85)
    if math.sin(lt * 12) > -0.3:
        pts = bolt_pts(540, 250, 540, top + 8, seed=int(lt * 15) % 6 + 1, n=12, jitter=42)
        draw_bolt(ctx, pts, 7, WHITE, C(pal["accent"]), 1)
        branch(ctx, pts[4][0], pts[4][1], 0.9, 150, 3, 3, WHITE, C(pal["accent"]))
        branch(ctx, pts[6][0], pts[6][1], 2.3, 130, 5, 3, WHITE, C(pal["accent"]))
    text(ctx, sc["params"].get("kicker", "WHAT IF?"), 540, 360, 38, C(pal["accent"]))
    lines = sc["params"].get("title_lines", ["LIGHTNING", "VOLCANO"])
    for i, ln in enumerate(lines[:2]):
        text(ctx, ln, 540, 490 + i * 120, 100, WHITE if i == 0 else C(pal["accent"]), lw=18)
    text(ctx, sc["params"].get("tag", ""), 540, 700, 32, C("#ffe6b0"))


def b_label_card(ctx, t, lt, sc, R):
    pal = R.pal
    bg = str(sc["params"].get("bg", "cream"))
    colors = {"cream": "#f6e3b4", "night": "#0b1330", "sky": "#8ed3f0", "dark": "#241428"}
    ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C(colors.get(bg, colors["cream"])))
    fg = INK if bg in ("cream", "sky") else WHITE
    title = sc["params"].get("title", "TITLE")
    text(ctx, title, 540, 640, 84, fg, lw=14)
    for i, ln in enumerate(sc["params"].get("lines", [])[:3]):
        text(ctx, ln, 540, 780 + i * 62, 44, fg, lw=8, alpha=min(1, max(0, lt - 0.3 - i * 0.4)))
    icon = sc["params"].get("icon", "none")
    if icon == "bolt":
        pts = bolt_pts(540, 320, 540, 520, seed=3, n=8, jitter=30)
        draw_bolt(ctx, pts, 8, WHITE, C(pal["accent"]), 1)


# ================= generic scene interpreter =================
def _resolve_color(R, token):
    if token == "ink":
        return INK
    if token == "paper":
        return CREAM
    if token == "white":
        return WHITE
    return C(R.pal.get(token, R.pal["accent"]))


def draw_bg(ctx, sc, R, t):
    bg = sc.get("bg", "flat")
    if bg == "flat":
        ctx.rectangle(0, 0, 1080, 1920); fill(ctx, CREAM)
    elif bg == "gradient":
        g = cairo.LinearGradient(0, 0, 0, 1920)
        g.add_color_stop_rgb(0, *C("#050818")[:3]); g.add_color_stop_rgb(1, *C("#12314d")[:3])
        ctx.set_source(g); ctx.paint()
    elif bg == "sky":
        ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C("#8ed3f0"))
        circle(ctx, 900, 330, 90, C("#ffd76e"), None, 0, 0.9)
        cloud(ctx, 180, 430, 0.75, WHITE, 0.8)
    elif bg == "ground":
        ctx.rectangle(0, 0, 1080, 1100); fill(ctx, C("#8ed3f0"))
        ctx.rectangle(0, 1100, 1080, 820); fill(ctx, C("#d9a441"))
        ctx.rectangle(0, 1100, 1080, 14); fill(ctx, C("#b57d2c"))
        cloud(ctx, 220, 360, 0.9, WHITE, 0.85)
    elif bg in ("space", "night"):
        g = cairo.LinearGradient(0, 0, 0, 1920)
        g.add_color_stop_rgb(0, *C("#050818")[:3]); g.add_color_stop_rgb(0.65, *C("#0b1330")[:3])
        g.add_color_stop_rgb(1, 0.02, 0.03, 0.09)
        ctx.set_source(g); ctx.paint()
        rr = random.Random(int(sc.get("start", 0) * 10) + 11)
        for i in range(110):
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.0 + i * 1.7))
            circle(ctx, rr.uniform(0, 1080), rr.uniform(0, 1920), rr.uniform(0.8, 2.1), WHITE, None, 0, 0.65 * tw)
    elif bg == "dusk":
        g = cairo.LinearGradient(0, 0, 0, 1400)
        g.add_color_stop_rgb(0, *C("#1a0f30")[:3]); g.add_color_stop_rgb(0.6, *C("#5e2350")[:3])
        g.add_color_stop_rgb(1, *C("#c24a63")[:3])
        ctx.set_source(g); ctx.paint()
        rr = random.Random(int(sc.get("start", 0) * 10) + 61)
        for _ in range(45):
            circle(ctx, rr.uniform(0, 1080), rr.uniform(0, 900), rr.uniform(0.8, 1.9), WHITE, None, 0, 0.5)
    elif bg == "lab":
        ctx.rectangle(0, 0, 1080, 1920); fill(ctx, C("#f2e6c9"))
        for gx in range(0, 1081, 60):
            ctx.move_to(gx, 0); ctx.line_to(gx, 1920); stroke(ctx, C("#d9c69a"), 1, 0.5)
        for gy in range(0, 1921, 60):
            ctx.move_to(0, gy); ctx.line_to(1080, gy); stroke(ctx, C("#d9c69a"), 1, 0.5)


def _motion_transform(ctx, el, t, lt):
    """Apply motion transform; caller must ctx.restore(). Returns alpha multiplier."""
    m = el.get("motion", "static"); ph = float(el.get("phase", 0)); s = float(el.get("size", 300))
    ctx.translate(el["x"], el["y"])
    a = 1.0
    if m == "pulse":
        k = 1 + 0.08 * math.sin(t * 5 + ph); ctx.scale(k, k)
    elif m == "grow":
        k = max(0.05, ease_out(lt / 2.0)); ctx.scale(k, k)
    elif m == "spin":
        ctx.rotate(t * 0.9 + ph)
    elif m == "drift":
        ctx.translate(math.sin(t * 0.8 + ph) * 12, 0)
    elif m == "shake":
        ctx.translate(math.sin(t * 47) * 4, 0)
    elif m == "rise":
        ctx.translate(0, -((lt * 40 + ph * 100) % s))
    elif m == "flicker":
        a = 1.0 if math.sin(t * 11 + ph) > -0.25 else 0.2
    return a


def _draw_element(ctx, t, lt, el, R):
    pal = R.pal
    col = _resolve_color(R, el.get("color", "accent"))
    s = float(el.get("size", 300)); typ = el["type"]; params = el.get("params", {}) or {}
    ctx.save()
    a = _motion_transform(ctx, el, t, lt)
    if typ == "bolt":
        pts = bolt_pts(0, -s / 2, 0, s / 2, seed=int(el.get("phase", 1) * 7) + 3, n=9, jitter=s * 0.08)
        draw_bolt(ctx, pts, max(3, s * 0.015), WHITE, col, a)
        glow(ctx, 0, s * 0.45, s * 0.25, col, 0.4 * a)
    elif typ == "stick_figure":
        # the storyboard LLM sometimes sends pose/face as strings despite the dict
        # contract — coerce instead of crashing character()
        pose = params.get("pose")
        if not isinstance(pose, dict):
            pose = {}
        face = params.get("face")
        if isinstance(face, str):
            face = {"smile": {"mouth": "smile"}, "grin": {"mouth": "grin"},
                    "flat": {"mouth": "flat"}, "meh": {"mouth": "flat"},
                    "shock": {"eyes": "wide", "mouth": "o"},
                    "surprised": {"eyes": "wide", "mouth": "o"}}.get(face.lower(), {})
        elif not isinstance(face, dict):
            face = {}
        character(ctx, 0, 0, s / 300.0, pose or None, face or None,
                  body=col if el.get("color") != "ink" else TEAL, alpha=a)
    elif typ == "orb":
        glow(ctx, 0, 0, s * 0.6, col, 0.5 * a)
        circle(ctx, 0, 0, s * 0.3, col, None, 0, 0.95 * a)
        circle(ctx, 0, 0, s * 0.3, None, INK, 8, a)
        circle(ctx, -s * 0.09, -s * 0.09, s * 0.07, WHITE, None, 0, 0.5 * a)
    elif typ == "rings":
        for i, rr_ in enumerate([0.5, 0.36, 0.22]):
            circle(ctx, 0, 0, s * rr_, None, col if i % 2 == 0 else INK, 6, a)
        circle(ctx, 0, 0, s * 0.07, col, INK, 3, a)
    elif typ == "bar":
        w, h = s, s * 0.2
        rr(ctx, -w / 2, -h / 2, w, h, h / 2); fill(ctx, C("#0d2436"), a); stroke(ctx, INK, 6, a)
        level = ease_out(lt / 2.2)
        if level > 0.02:
            rr(ctx, -w / 2 + 8, -h / 2 + 8, (w - 16) * level, h - 16, (h - 16) / 2)
            fill(ctx, col, a)
    elif typ == "battery":
        bw, bh = s * 0.8, s * 0.5
        rr(ctx, -bw * 0.15, -bh / 2 - 18, bw * 0.3, 22, 8); fill(ctx, C("#5b6b7a"), a); stroke(ctx, INK, 5, a)
        rr(ctx, -bw / 2, -bh / 2, bw, bh, 24); fill(ctx, C("#0d2436"), a); stroke(ctx, CREAM, 7, a)
        level = ease_out(lt / 2.0)
        if level > 0.02:
            rr(ctx, -bw / 2 + 8, -bh / 2 + 8, (bw - 16) * level, bh - 16, 16)
            fill(ctx, col, a)
    elif typ == "gauge":
        cr = s * 0.5
        circle(ctx, 0, 0, cr, C("#fff8e6"), INK, 8, a)
        a0, a1 = math.pi * 0.75, math.pi * 2.25
        ctx.arc(0, 0, cr - 20, a0, a1); stroke(ctx, C("#d9c69a"), 14, a)
        val = ease_io(min(1, lt / 3.0))
        ctx.arc(0, 0, cr - 20, a0, a0 + (a1 - a0) * val); stroke(ctx, col, 14, a)
        na = a0 + (a1 - a0) * val
        ctx.move_to(0, 0); ctx.line_to(math.cos(na) * (cr - 45), math.sin(na) * (cr - 45))
        stroke(ctx, C(pal["danger"]), 8, a)
        circle(ctx, 0, 0, 11, INK, None, 0, a)
    elif typ == "grid":
        n = int(params.get("count", 12)); cols = max(1, int(math.ceil(math.sqrt(n * 1.4))))
        cell = s / max(1, cols)
        for i in range(n):
            local = lt - 0.4 - i * 0.06
            if local < 0:
                continue
            p = backout(min(1, local / 0.3))
            gx = (i % cols) * cell - s / 2; gy = (i // cols) * cell - s / 2
            rr(ctx, gx, gy, cell * 0.72, cell * 0.72, cell * 0.18)
            fill(ctx, col, 0.92 * a * p); stroke(ctx, INK, 4, a * p)
    elif typ == "blob":
        ctx.save(); ctx.rotate(params.get("rot", 0.3))
        ctx.scale(s * 0.5, s * 0.33); ctx.arc(0, 0, 1, 0, TAU); ctx.restore()
        fill(ctx, col, 0.9 * a); stroke(ctx, INK, 7, a)
    elif typ == "cloud":
        cloud(ctx, 0, 0, s / 160.0, WHITE if el.get("color") == "white" else col, 0.9 * a)
        stroke(ctx, INK, 5, a)
    elif typ == "cross_section":
        # full-width ground layers; y is the surface line
        ctx.rectangle(-el["x"], 0, 1080, s * 0.45); fill(ctx, C("#e8c26a"), a)
        ctx.rectangle(-el["x"], s * 0.45, 1080, s); fill(ctx, C("#8a5a3b"), a)
        ctx.rectangle(-el["x"], 0, 1080, 10); fill(ctx, C("#b57d2c"), a)
        for i in range(6):
            yy = s * 0.45 + i * s * 0.09
            ctx.move_to(-el["x"], yy); ctx.line_to(-el["x"] + 1080, yy)
            stroke(ctx, C("#5e3a26"), 2, 0.5 * a)
    elif typ == "column":
        beam = s
        grad = cairo.LinearGradient(0, -beam / 2, 0, beam / 2)
        grad.add_color_stop_rgba(0, col[0], col[1], col[2], 0.1 * a)
        grad.add_color_stop_rgba(0.5, col[0], col[1], col[2], 0.55 * a)
        grad.add_color_stop_rgba(1, col[0], col[1], col[2], 0.15 * a)
        ctx.rectangle(-s * 0.07, -beam / 2, s * 0.14, beam); ctx.set_source(grad); ctx.fill()
        glow(ctx, 0, beam * 0.32, s * 0.3, col, 0.5 * a)
        rr2 = random.Random(77)
        for i in range(18):
            px = rr2.uniform(-s * 0.08, s * 0.08); py = ((rr2.uniform(0, beam) - lt * 90) % beam) - beam / 2
            circle(ctx, px, py, rr2.uniform(1.5, 4), WHITE, None, 0, 0.8 * a)
    elif typ == "particles":
        n = int(params.get("count", 24))
        rr2 = random.Random(int(el.get("phase", 0) * 100) + 5)
        for i in range(n):
            px = rr2.uniform(-s * 0.6, s * 0.6); spd = rr2.uniform(30, 120); ph = rr2.uniform(0, 400)
            py = ((ph - lt * spd) % (s * 0.9)) - s * 0.45
            circle(ctx, px + math.sin(t * 2 + i) * 8, py, rr2.uniform(2, 5), col, None, 0, 0.85 * a)
    elif typ == "cone":
        hw, hh = s * 0.8, s
        ctx.move_to(-hw, 0); ctx.line_to(-hw * 0.22, -hh); ctx.line_to(hw * 0.22, -hh)
        ctx.line_to(hw, 0); ctx.close_path()
        fill(ctx, C("#2b1a2a"), a); stroke(ctx, INK, 8, a)
        glow(ctx, 0, -hh, s * 0.35, C(pal["accent2"]), 0.7 * a)
        for k in range(4):
            r2 = random.Random(91 + k)
            x = r2.uniform(-hw * 0.3, hw * 0.3); y = -hh
            ctx.move_to(x, y)
            for _ in range(4):
                x += r2.uniform(-40, 40); y += hh / 5
                ctx.line_to(x, y)
            stroke(ctx, col, 4, 0.8 * a)
    elif typ == "card":
        w, h = s * 1.3, s * 0.9
        rr(ctx, -w / 2, -h / 2, w, h, 26); fill(ctx, C("#fff6de"), a); stroke(ctx, INK, 8, a)
        for i, ln in enumerate(params.get("lines", [])[:3]):
            text(ctx, ln[:28], 0, -h / 2 + 46 + i * 52, 36, INK, lw=0, alpha=a)
    elif typ == "chart":
        n = int(params.get("count", 6)); bw_ = s / n
        vals = params.get("values") or [0.3 + 0.7 * (i / max(1, n - 1)) for i in range(n)]
        for i in range(n):
            hgt = s * 0.8 * float(vals[i % len(vals)]) * ease_out(max(0.05, lt / 2 - i * 0.12))
            rr(ctx, -s / 2 + i * bw_ + bw_ * 0.12, -hgt, bw_ * 0.76, hgt, 8)
            fill(ctx, col, 0.92 * a); stroke(ctx, INK, 4, a)
    if el.get("label"):
        text(ctx, el["label"][:34], 0, s * 0.55 + 34, 28, WHITE, lw=8)
    ctx.restore()


# ================= custom scene code-gen (LLM-written draw functions) ==========
_SAFE_BUILTIN_NAMES = ("abs", "min", "max", "round", "int", "float", "bool", "str",
                       "range", "len", "enumerate", "zip", "sum", "sorted",
                       "True", "False", "None")


def compile_scene_fn(code: str):
    """Compile custom scene code into its draw() under a restricted namespace."""
    import builtins as _builtins
    safe = {name: getattr(_builtins, name, None) for name in _SAFE_BUILTIN_NAMES
            if not name[0].isupper()}
    ns: dict = {"__builtins__": safe, "math": math, "cairo": cairo}
    exec(compile(code, "<scene-code>", "exec"), ns)  # noqa: S102 — sandboxed by validate_scene_code
    fn = ns.get("draw")
    if not callable(fn):
        raise ValueError("scene code must define def draw(ctx, t, lt, dur, p, pal, h)")
    return fn


def _skyline(ctx, x0, base_y, width, max_h, seed=0, lit=True, col=None):
    """Multi-building city silhouette: varied rooflines (spires, steps, slopes)
    and lit window grids. Never a single bare rectangle."""
    col = col or C("#1b2a44")
    rng = random.Random(int(seed) * 7919 + 11)
    n = max(3, int(width / 95))
    bw_avg = width / n
    x = float(x0)
    while x < x0 + width - 14:
        bw = min(bw_avg * rng.uniform(0.72, 1.28), x0 + width - x)
        bh = max(50.0, max_h * rng.uniform(0.30, 1.0))
        top = base_y - bh
        ctx.rectangle(x, top, bw, bh)
        fill(ctx, col, 1.0)
        stroke(ctx, INK, 4, 0.85)
        cxm = x + bw / 2
        kind = rng.random()
        if kind < 0.28:                              # antenna spire + beacon
            spire = rng.uniform(0.15, 0.4) * bh + 22
            ctx.move_to(cxm, top); ctx.line_to(cxm, top - spire)
            stroke(ctx, col, 4.5, 1.0)
            circle(ctx, cxm, top - spire, 5.5, C("#ff6b57"), None, 0, 0.9)
        elif kind < 0.50:                            # stepped setback roof
            st = bw * 0.18
            ctx.rectangle(x + st, top - bh * 0.13, bw - 2 * st, bh * 0.13 + 2)
            fill(ctx, col, 1.0); stroke(ctx, INK, 3, 0.85)
        elif kind < 0.68:                            # sloped roof
            ctx.move_to(x, top); ctx.line_to(cxm, top - bh * 0.15)
            ctx.line_to(x + bw, top); ctx.close_path()
            fill(ctx, col, 1.0); stroke(ctx, INK, 3, 0.85)
        if lit:
            wa, ha, gx, gy = 8.0, 12.0, 16.0, 24.0
            wy = top + 14
            while wy + ha < base_y - 16:
                wx = x + 9
                while wx + wa < x + bw - 9:
                    if rng.random() < 0.62:
                        warm = C("#ffd76e") if rng.random() < 0.78 else C("#bfe3ff")
                        ctx.rectangle(wx, wy, wa, ha)
                        fill(ctx, warm, 0.88)
                    wx += wa + gx
                wy += ha + gy
        x += bw + rng.uniform(8, 18)


def _earth_curved(ctx, cx, cy, r, rot=0.0):
    """Globe with radial atmosphere glow and curved Bezier continent coastlines.
    Never plain ovals."""
    # atmosphere: annulus fill so we never wash the existing background
    atm = cairo.RadialGradient(cx, cy, r * 0.92, cx, cy, r * 1.38)
    atm.add_color_stop_rgba(0, 0.45, 0.75, 1.0, 0.50)
    atm.add_color_stop_rgba(0.55, 0.35, 0.62, 0.95, 0.20)
    atm.add_color_stop_rgba(1, 0.30, 0.55, 0.90, 0.0)
    ctx.save()
    ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    ctx.arc(cx, cy, r * 1.38, 0, TAU)
    ctx.arc(cx, cy, r * 0.985, 0, TAU)
    ctx.set_source(atm); ctx.fill()
    ctx.restore()
    # ocean sphere with offset light
    og = cairo.RadialGradient(cx - r * 0.35, cy - r * 0.42, r * 0.08, cx, cy, r * 1.05)
    og.add_color_stop_rgb(0, 0.36, 0.66, 0.93)
    og.add_color_stop_rgb(0.65, 0.13, 0.35, 0.66)
    og.add_color_stop_rgb(1, 0.05, 0.16, 0.38)
    ctx.arc(cx, cy, r, 0, TAU); ctx.set_source(og); ctx.fill()
    # continents: smooth closed Bezier blobs, clipped to the sphere
    ctx.save()
    ctx.arc(cx, cy, r, 0, TAU); ctx.clip()
    rng = random.Random(int(abs(rot) * 1000) + 42)
    for i in range(5):
        ang = rot + TAU * (i + rng.uniform(-0.3, 0.3)) / 5
        d = r * rng.uniform(0.12, 0.60)
        bx = cx + math.cos(ang) * d
        by = cy + math.sin(ang) * d * 0.85
        size = r * rng.uniform(0.20, 0.42)
        k = 8
        pts = []
        for j in range(k):
            a2 = TAU * j / k + rng.uniform(-0.25, 0.25)
            r2 = size * rng.uniform(0.55, 1.35)
            pts.append((bx + math.cos(a2) * r2, by + math.sin(a2) * r2 * 0.72))
        ctx.move_to(*pts[0])
        for j in range(k):                           # Catmull-Rom -> cubic Beziers
            p0, p1 = pts[j], pts[(j + 1) % k]
            pm = pts[(j - 1) % k]; pn = pts[(j + 2) % k]
            c1 = (p0[0] + (p1[0] - pm[0]) / 6, p0[1] + (p1[1] - pm[1]) / 6)
            c2 = (p1[0] - (pn[0] - p0[0]) / 6, p1[1] - (pn[1] - p0[1]) / 6)
            ctx.curve_to(c1[0], c1[1], c2[0], c2[1], p1[0], p1[1])
        ctx.close_path()
        fill(ctx, C("#3e9e5f"), 1.0)
        stroke(ctx, C("#2c7043"), 3, 0.9)
    # day/night terminator + specular
    tg = cairo.RadialGradient(cx + r * 0.75, cy + r * 0.55, r * 0.1, cx + r * 0.3, cy + r * 0.2, r * 1.7)
    tg.add_color_stop_rgba(0, 0, 0, 0, 0.0)
    tg.add_color_stop_rgba(0.55, 0, 0, 0, 0.16)
    tg.add_color_stop_rgba(1, 0, 0, 0.02, 0.55)
    ctx.set_source(tg); ctx.rectangle(cx - r, cy - r, 2 * r, 2 * r); ctx.fill()
    circle(ctx, cx - r * 0.38, cy - r * 0.42, r * 0.30, C("#ffffff"), None, 0, 0.20)
    ctx.restore()
    circle(ctx, cx, cy, r, None, INK, 6, 1.0)


def _scene_h(t: float, start: float = 0.0) -> SimpleNamespace:
    """The `h` helper namespace handed to custom draw() code."""
    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    def lerp(a, b, k):
        return a + (b - a) * clamp(k, 0.0, 1.0)

    def ease_out_back(x):
        x = clamp(x, 0.0, 1.0)
        c1 = 1.70158
        return 1 + (c1 + 1) * (x - 1) ** 3 + c1 * (x - 1) ** 2

    def ease_in_out(x):
        x = clamp(x, 0.0, 1.0)
        return 4 * x ** 3 if x < 0.5 else 1 - ((-2 * x + 2) ** 3) / 2

    return SimpleNamespace(
        draw_bg=lambda ctx, bg: draw_bg(ctx, {"bg": str(bg), "start": start, "params": {}}, None, t),
        character=lambda ctx, x, yf, s=1.0, pose=None, face=None, body=None, alpha=1.0:
            character(ctx, x, yf, s, pose, face, body, alpha),
        skyline=lambda ctx, x0, base_y, width, max_h, seed=0, lit=True, col=None:
            _skyline(ctx, x0, base_y, width, max_h, seed, lit, col),
        earth_curved=lambda ctx, cx, cy, r, rot=0.0: _earth_curved(ctx, cx, cy, r, rot),
        text=text, chip=chip, C=C,
        math=math, clamp=clamp, lerp=lerp,
        ease_out_back=ease_out_back, ease_in_out=ease_in_out)


def b_custom(ctx, t, lt, sc, R, fn=None):
    """LLM-written bespoke vector scene. Drawn on an isolated scratch surface so
    broken scene code can never poison the render pipeline's context (a cairo
    error status is sticky); unexpected runtime errors fall back to the generic
    element interpreter."""
    code = sc.get("code") or ""
    if not code:
        return b_generic(ctx, t, lt, sc, R)
    if fn is None:
        fn = R._fn_cache.get(code)
        if fn is None:
            try:
                fn = compile_scene_fn(code)
            except Exception:  # noqa: BLE001 — bad code must never kill a render
                return b_generic(ctx, t, lt, sc, R)
            R._fn_cache[code] = fn
    start = float(sc.get("start", 0.0))
    dur = max(0.05, float(sc.get("end", start + 1.0)) - start)
    p = min(1.0, max(0.0, lt / dur))
    camera = ctx.get_matrix()
    sctx = cairo.Context(R.tmp_custom)   # fresh status every frame
    sctx.set_matrix(camera)
    clear(sctx)
    try:
        fn(sctx, t, lt, dur, p, R.pal, _scene_h(t, start))
    except Exception:  # noqa: BLE001 — runtime error: repaint via generic interpreter
        sctx = cairo.Context(R.tmp_custom)  # may have poisoned the previous context
        sctx.set_matrix(camera)
        clear(sctx)
        b_generic(sctx, t, lt, sc, R)
    ctx.save()
    ctx.identity_matrix()
    ctx.set_source_surface(R.tmp_custom, 0, 0)
    ctx.paint()
    ctx.restore()


def dry_run_scene(sc: dict, pal: dict | None = None) -> None:
    """Compile and execute a custom scene's draw() on a scratch surface at
    p = 0.0 / 0.5 / 1.0. Raises on any error — used by the storyboard stage to
    reject broken code before it ever reaches render_video."""
    code = sc.get("code") or ""
    if not code:
        return
    fn = compile_scene_fn(code)
    from .catalog import DEFAULT_PALETTE
    merged = dict(DEFAULT_PALETTE)
    merged.update(pal or {})
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 270, 480)
    ctx = cairo.Context(surf)
    ctx.scale(0.25, 0.25)
    start = float(sc.get("start", 0.0))
    dur = max(0.05, float(sc.get("end", start + 1.0)) - start)
    h = _scene_h(start, start)
    for p in (0.0, 0.5, 1.0):
        lt = p * dur
        fn(ctx, start + lt, lt, dur, p, merged, h)


def b_generic(ctx, t, lt, sc, R):
    pal = R.pal
    draw_bg(ctx, sc, R, t)
    for el in sc.get("elements", []):
        _draw_element(ctx, t, lt, el, R)
    dark_bg = sc.get("bg") in ("space", "dusk", "gradient", "night")
    fg = CREAM if dark_bg else INK
    fg2 = C(pal["accent"])
    header = sc.get("header", ""); subhead = sc.get("subhead", "")
    if header:
        text(ctx, header, 540, 268, 34, fg)
    if subhead:
        text(ctx, subhead, 540, 326, 42, fg2, lw=10)
    note = sc.get("note", "")
    if note:
        text(ctx, note, 540, 1120, 30, fg)
    chip_txt = sc.get("chip", "")
    if chip_txt:
        chip(ctx, chip_txt, 540, 1185, 34, C(pal["accent"]), INK, alpha=0.95)


BUILDERS = {
    "custom": b_custom,
    "generic": b_generic,
    "earth_globe": b_earth_globe, "target_strike": b_target_strike, "expectation": b_expectation,
    "never_stops": b_never_stops, "battery_gj": b_battery_gj, "reactors_gauge": b_reactors_gauge,
    "fulgurite": b_fulgurite, "plasma_column": b_plasma_column, "drill_depth": b_drill_depth,
    "eruption": b_eruption, "finale_title": b_finale_title, "label_card": b_label_card,
}

CAM = {
    "earth_globe": (8, 1.00, 1.05), "target_strike": (10, 1.02, 1.07), "expectation": (6, 1.00, 1.03),
    "never_stops": (15, 1.03, 1.07), "battery_gj": (6, 1.00, 1.05), "reactors_gauge": (6, 1.00, 1.04),
    "fulgurite": (8, 1.04, 1.09), "plasma_column": (12, 1.03, 1.08), "drill_depth": (8, 1.02, 1.07),
    "eruption": (12, 1.00, 1.05), "finale_title": (10, 1.02, 1.08), "label_card": (6, 1.00, 1.04),
    "generic": (8, 1.02, 1.06), "custom": (8, 1.02, 1.06),
}
SHAKE = {"target_strike", "never_stops", "plasma_column", "eruption"}


# ================= renderer =================
class Renderer:
    def __init__(self, spec: dict, words: list[dict], w: int, h: int, fps: int):
        self.spec = spec
        self.w, self.h, self.fps = w, h, fps
        self.scenes = spec["scenes"]
        self.total = float(spec["total"])
        self.cuts = [s["start"] for s in self.scenes] + [self.total]
        self.whips = set(spec.get("whips", []))
        from .catalog import DEFAULT_PALETTE
        merged = dict(DEFAULT_PALETTE)
        merged.update({k: v for k, v in (spec.get("palette") or {}).items()})
        self.pal = merged  # hex strings; builders wrap with C()
        self._fn_cache: dict[str, object] = {}  # compiled custom scene code, per scene code
        self.captions = self._build_captions(words) if spec.get("captions", True) else []
        self.surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.ctx = cairo.Context(self.surf)
        self.tmp_a = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.tmp_b = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.tmp_custom = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.tmp_a_ctx = cairo.Context(self.tmp_a)
        self.tmp_b_ctx = cairo.Context(self.tmp_b)
        self.stride = self.surf.get_stride()

    def _build_captions(self, words):
        caps = []
        i = 0
        while i < len(words):
            grp = words[i:i + 2]
            s = grp[0]["s"]; e = grp[-1]["e"] + 0.10
            txt = " ".join(w["w"] for w in grp)
            for ch in '.,!?;:"…':
                txt = txt.replace(ch, "")
            caps.append((s, e, txt.lower()))
            i += 2
        return caps

    # ---------- drawing ----------
    def _scene_at(self, t):
        for i, s in enumerate(self.scenes):
            if t < self.cuts[i + 1] or i == len(self.scenes) - 1:
                return i
        return len(self.scenes) - 1

    def _draw_scene(self, ctx, i, t):
        scene = self.scenes[i]
        start = self.cuts[i]; end = self.cuts[i + 1]
        lt = min(max(t - start, 0), end - start)
        amp, z0, z1 = CAM.get(scene["type"], (8, 1.0, 1.04))
        z = z0 + (z1 - z0) * min(1, lt / max(0.1, end - start))
        cx = 540 + math.sin(t * 0.8 + i * 1.3) * amp
        cy = 900 + math.cos(t * 0.63 + i) * amp * 0.6
        if scene["type"] in SHAKE:
            cx += math.sin(t * 61) * 3.2; cy += math.cos(t * 53) * 2.4
        ctx.scale(self.w / 1080, self.h / 1920)
        ctx.translate(cx, cy); ctx.scale(z, z); ctx.translate(-540, -900)
        BUILDERS[scene["type"]](ctx, t, lt, scene, self)
        ctx.identity_matrix()

    def _captions(self, ctx, t):
        for s, e, txt in self.captions:
            if s - 0.02 <= t <= e:
                k = min(1, max(0, (t - s) / 0.12))
                sc = 0.84 + 0.16 * backout(k)
                size = 76
                face = _font_face(bold=True)
                ctx.set_font_face(face); ctx.set_font_size(size)
                if ctx.text_extents(txt).width > 900:
                    size = 64
                ctx.save(); ctx.translate(540, 1350); ctx.scale(sc, sc)
                text(ctx, txt, 0, 0, size, WHITE, lw=16)
                ctx.restore()
                break

    def draw_frame(self, t):
        ctx = self.ctx
        ctx.save(); clear(ctx)
        i = self._scene_at(t)
        whip = next((c for c in self.whips if c - 0.11 <= t < c + 0.11), None)
        if whip is not None:
            p = (t - (whip - 0.11)) / 0.22
            off = ease_io(p) * 1080 * 1.08
            ci = self.cuts.index(whip)
            a, b = ci - 1, ci
            clear(self.tmp_a_ctx); clear(self.tmp_b_ctx)
            self._draw_scene(self.tmp_a_ctx, a, t)
            self._draw_scene(self.tmp_b_ctx, b, t)
            ctx.set_source_surface(self.tmp_a, -off * self.w / 1080, 0); ctx.paint()
            ctx.set_source_surface(self.tmp_b, (1080 - off) * self.w / 1080, 0); ctx.paint()
            ctx.rectangle(0, 0, 1080, 1920)
            ctx.set_source_rgba(1, 1, 1, math.sin(math.pi * p) * 0.55); ctx.fill()
        else:
            self._draw_scene(ctx, i, t)
        ctx.identity_matrix()
        if self.spec.get("captions", True):
            ctx.save(); ctx.scale(self.w / 1080, self.h / 1920)
            self._captions(ctx, t)
            ctx.restore()
        ctx.save(); ctx.scale(self.w / 1080, self.h / 1920)
        vg = cairo.RadialGradient(540, 900, 340, 540, 980, 1150)
        vg.add_color_stop_rgba(0, 0, 0, 0, 0)
        vg.add_color_stop_rgba(0.72, 0, 0, 0, 0.06)
        vg.add_color_stop_rgba(1, 0, 0, 0, 0.34)
        ctx.set_source(vg); ctx.rectangle(0, 0, 1080, 1920); ctx.fill()
        ctx.restore()
        ctx.restore()

    # ---------- outputs ----------
    def _to_rgb(self) -> np.ndarray:
        self.surf.flush()
        buf = np.frombuffer(self.surf.get_data(), np.uint8).reshape(self.h, self.stride)
        return np.ascontiguousarray(buf[:, : self.w * 4].reshape(self.h, self.w, 4)[:, :, [2, 1, 0]])

    def render_still(self, t: float, out_png: Path) -> Path:
        clear(self.ctx)
        self.draw_frame(t)
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        self.surf.write_to_png(str(out_png))
        return Path(out_png)

    def render_video(self, out_path: Path, ffmpeg: str = "ffmpeg", log_every: int = 300) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_frames = int(round(self.total * self.fps))
        cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.w}x{self.h}", "-r", str(self.fps), "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in range(n_frames):
            clear(self.ctx)
            self.draw_frame(f / self.fps)
            proc.stdin.write(self._to_rgb().tobytes())
        proc.stdin.close(); proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg render failed with code {proc.returncode}")
        return out_path


def render_still(spec: dict, words: list[dict], t: float, out_png: Path, w: int, h: int) -> Path:
    return Renderer(spec, words, w, h, 30).render_still(t, out_png)


def render_video(spec: dict, words: list[dict], out_path: Path, w: int, h: int, fps: int,
                 ffmpeg: str = "ffmpeg") -> Path:
    return Renderer(spec, words, w, h, fps).render_video(out_path, ffmpeg)
