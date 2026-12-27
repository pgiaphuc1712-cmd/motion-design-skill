"""
REGALIA L-08 — a 60-second studio film cut from the car design archive.

The archive gives two kinds of material: high-key studio renders of the car
(Beauty, Elevation, Engine-Bay) and dark technical sheets (the blueprints) plus
a dark engine macro. The cut is built on that contrast — the film moves between
the lit studio and the dark archive, with the type carrying the through-line.

    python film.py --stills 3 6 14 24 34 41 49 56
    python film.py --sheet 6,14,24,34,41,49
    python film.py --video --out regalia.mp4 --workers 2
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "video"))

from scene import (W, H, FPS, DURATION, Canvas, save_png, at, clamp, lerp,  # noqa: E402
                   ease_out_cubic, ease_in_cubic, ease_in_out_sine)

ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "out")

INK = np.array([0.014, 0.021, 0.026], np.float32)
INK2 = np.array([0.034, 0.049, 0.055], np.float32)
INK_T = np.array([0.055, 0.070, 0.078], np.float32)      # type on paper
CREAM = np.array([0.937, 0.910, 0.835], np.float32)
PAPER = np.array([213, 220, 228], np.float32) / 255.0     # exact studio backdrop
COPPER = np.array([0.760, 0.470, 0.235], np.float32)
COPPER_L = np.array([0.855, 0.580, 0.330], np.float32)
TEAL = np.array([0.098, 0.430, 0.420], np.float32)
MIST = np.array([0.52, 0.60, 0.60], np.float32)
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# shot windows (seconds)
OPEN = (0.0, 4.0)
NUM = (4.0, 10.0)
BLUE = (10.0, 20.0)
FORM = (20.0, 32.0)
ENG = (32.0, 38.0)
DET = (38.0, 46.0)
HERO = (46.0, 54.0)
END = (54.0, 60.0)

BAY_CUT = (34.62, 38.0)   # the dark engine macro inside the engine chapter


def env(t, win, fi=0.4, fo=0.4):
    a, b = win
    if t < a or t > b:
        return 0.0
    k = at(t, a, fi, "out_cubic")
    if fo > 0:
        k *= 1.0 - at(t, b - fo, fo, "in_cubic")
    return k


# ------------------------------------------------------------------ assets --
def load(name):
    return Image.open(os.path.join(ASSETS, name)).convert("RGB")


BEAUTY = load("Beauty.jpg")       # 1800 x 1150
ELEV = load("Elevation.png")      # 1800 x 900
SHEET = load("02.png")            # 1405 x 768
SHEET_FULL = load("01.png")       # 2400 x 3705
BAY = load("Engine-Bay.jpg")      # 1300 x 760
V12 = Image.fromarray((np.clip(np.asarray(load("V12.jpg"), np.float32) / 255.0 * 1.22, 0, 1) * 255).astype(np.uint8))

B_SIDE = (60, 60, 1740, 1005)     # 1680 x 945, exact 16:9 around the car
B_ELEV = (0, 24, 1800, 876)       # side elevation, full width
BAY_PLATE = (170, 128, 1300, 760)


# ---------------------------------------------------------------- overlays --
def grid(cv, alpha=0.035, spacing=120, color=None, k=1.0, cx=960, cy=540, extent=1.0):
    color = MIST if color is None else color
    for i in range(-14, 15):
        x = cx + i * spacing
        if abs(x - cx) < W * 0.55 * extent:
            fade = (1 - abs(x - cx) / (W * 0.55 * extent)) ** 1.5 * alpha * k
            cv.line(x, 0, x, H, 1.0, color, alpha=fade)
        y = cy + i * spacing
        if abs(y - cy) < H * 0.55 * extent:
            fade = (1 - abs(y - cy) / (H * 0.55 * extent)) ** 1.5 * alpha * k
            cv.line(0, y, W, y, 1.0, color, alpha=fade)


def corner_marks(cv, alpha=0.22, inset=62, size=26, color=None):
    color = CREAM if color is None else color
    for x, y, sx, sy in ((inset, inset, 1, 1), (W - inset, inset, -1, 1),
                         (inset, H - inset, 1, -1), (W - inset, H - inset, -1, -1)):
        cv.line(x, y, x + sx * size, y, 1.2, color, alpha=alpha)
        cv.line(x, y, x, y + sy * size, 1.2, color, alpha=alpha)


def mono(cv, s, x, y, size=13, color=MIST, alpha=0.6, track=0.28, align="left",
         baseline="center"):
    cv.text(s, x, y, size, color, alpha=alpha, tracking=track, align=align,
            baseline=baseline, font=MONO)


def rise(cv, s, x, y, size, color, start, t, dur=0.9, travel=70, alpha=1.0, track=0.02,
         font=None, align="left"):
    p = at(t, start, dur, "out_expo")
    if p <= 0:
        return
    kwargs = dict(tracking=track, alpha=alpha * min(1.0, p * 2.5), align=align)
    if font:
        kwargs["font"] = font
    cv.text(s, x, y + (1 - p) * travel, size, color, **kwargs)


def edge_soft(w, h, frac=0.06):
    fx = max(2, int(w * frac))
    fy = max(2, int(h * frac))
    mx = np.clip(np.minimum(np.arange(w), w - 1 - np.arange(w)) / fx, 0, 1) ** 0.8
    my = np.clip(np.minimum(np.arange(h), h - 1 - np.arange(h)) / fy, 0, 1) ** 0.8
    return (my[:, None] * mx[None, :]).astype(np.float32)


def plate_mask(w, h, soft=0.30, rx=0.94, ry=0.92):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / w - 0.5) * 2
    ny = (yy / h - 0.5) * 2
    d = np.sqrt((nx / rx) ** 2 + (ny / ry) ** 2)
    return np.clip((1.06 - d) / soft, 0, 1) ** 1.2


def scrim(cv, y0, y1, alpha, color, power=1.5, k=1.0):
    h = int(y1 - y0)
    if h <= 0:
        return
    ramp = (np.linspace(0, 1, h, dtype=np.float32) ** power * alpha * k)[:, None]
    cv._put(np.ones((h, W, 3), np.float32) * color, 0, int(y0),
            np.repeat(ramp, W, axis=1), "over")


def wipe_mask(w, h, p, feather=0.12):
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    m = np.clip((p * 1.15 - xs) / feather, 0, 1)
    return np.repeat(m, h, axis=0)


def soft_shadow(cv, cx, cy, rx, ry, strength=0.30, k=1.0):
    x0, x1 = int(cx - rx), int(cx + rx)
    y0, y1 = int(cy - ry), int(cy + ry)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    m = np.clip(1.0 - d, 0, 1) ** 1.7
    shade = 1.0 - strength * m * k
    cv._put(np.repeat(shade[:, :, None], 3, axis=2), x0, y0, np.ones_like(shade), "multiply")


def car_plate(cv, pil, crop, cx, cy, width, alpha=1.0):
    """Place the render on the paper stage; its backdrop is the same flat
    colour as the stage, so the seam never shows and the car can float."""
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    h = width * ch / cw
    cv.img_paste(pil, cx - width / 2, cy - h / 2, width, h, alpha=alpha, crop=crop)
    return cx - width / 2, cy - h / 2, width, h


def full_bleed(cv, pil, crop, zoom=1.0, dx=0.0, dy=0.0, alpha=1.0, blur=0.0):
    """Cover the frame with a crop, pushing in by `zoom`."""
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    sc = max(W / cw, H / ch) * zoom
    w, h = cw * sc, ch * sc
    cv.img_paste(pil, (W - w) / 2 + dx, (H - h) / 2 + dy, w, h, alpha=alpha,
                 crop=crop, blur=blur)
    return w, h


# ------------------------------------------------------------------ shots ---
def shot_open(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=INK, bottom=INK2,
                  glow_center=(W * 0.42, H * 0.52), glow_color=TEAL,
                  glow_strength=0.13 * k, glow_radius=1.4)
    grid(cv, alpha=0.05, spacing=140, k=k * at(t, 1.2, 1.6, "out_cubic"))

    p = at(t, 0.45, 1.35, "out_expo")
    if p > 0:
        half = 660 * p
        cv.line(W / 2 - half, H / 2, W / 2 + half, H / 2, 1.6, COPPER_L, alpha=0.85 * k)
        cv.glow_point(W / 2 + half, H / 2, 26, COPPER_L, alpha=0.5 * k * (1 - p * 0.4))
    a = at(t, 1.35, 0.9, "out_cubic")
    mono(cv, "CAR DESIGN STUDIO   ·   COLLECTION 01–11", W / 2, H / 2 + 58, 15,
         CREAM, alpha=0.62 * k * a, track=0.34, align="center")
    b = at(t, 2.1, 0.9, "out_cubic")
    mono(cv, "09  ·  REGALIA L-08", W / 2, H / 2 - 54, 15, COPPER_L,
         alpha=0.9 * k * b, track=0.36, align="center")


def shot_number(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=INK, bottom=INK2, glow_center=(W * 0.68, H * 0.30),
                  glow_color=TEAL, glow_strength=0.10 * k, glow_radius=1.5)
    grid(cv, alpha=0.045, spacing=120, k=k * 0.9)

    p0 = at(t, 4.15, 1.3, "out_expo")
    cv.text("09", 118, 318 + (1 - p0) * 130, 300, COPPER,
            alpha=0.13 * k * p0, tracking=0.0)
    rise(cv, "09", 100, 300, 300, CREAM, 4.15, t, dur=1.0, travel=110, alpha=0.97 * k,
         track=-0.01)
    rise(cv, "REGALIA", 104, 566, 128, CREAM, 4.85, t, dur=1.0, travel=80,
         alpha=0.97 * k, track=0.05)
    a = at(t, 5.55, 0.8, "out_cubic")
    if a > 0:
        lw = cv.text_width("REGALIA", 128, 0.05)
        cv.text("L-08", 104 + lw + 26, 598, 26, COPPER_L, alpha=0.95 * k * a, tracking=0.34)
        cv.line(104, 646, 104 + 520 * at(t, 5.7, 1.0, "out_cubic"), 646, 1.3,
                CREAM, alpha=0.30 * k * a)
    b = at(t, 6.1, 0.9, "out_cubic")
    mono(cv, "FOUR-DOOR GRAN TURISMO", W - 104, 430, 15, MIST,
         alpha=0.75 * k * b, track=0.30, align="right")
    mono(cv, "CAR DESIGN STUDIO  /  ARCHIVE 09", W - 104, 466, 12, MIST,
         alpha=0.45 * k * b, track=0.26, align="right")
    if b > 0:
        cv.line(W - 104, 392, W - 104, 392 - 170 * b, 1.2, COPPER_L, alpha=0.5 * k)


def shot_blueprint(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=np.array([0.012, 0.028, 0.045], np.float32),
                  bottom=np.array([0.020, 0.045, 0.065], np.float32),
                  glow_center=(W * 0.5, H * 0.45), glow_color=TEAL,
                  glow_strength=0.10 * k, glow_radius=1.5)

    p = at(t, 10.25, 1.1, "in_out_cubic")
    crop = (18, 30, 1392, 728)
    cw, chh = crop[2] - crop[0], crop[3] - crop[1]
    zoom = 1730 + 110 * at(t, 10.2, 9.4, "linear")
    h = zoom * chh / cw
    cx, cy = 960 - 16 * at(t, 10.2, 9.4, "linear"), 480
    if p > 0:
        x = cx - zoom / 2
        y = cy - h / 2
        mask = wipe_mask(int(zoom), int(h), p, 0.10) if p < 1 else None
        cv.img_paste(SHEET, x, y, zoom, h, alpha=0.99 * k, mask=mask, crop=crop)
        if 0 < p < 1:
            ex = x + zoom * min(1.0, p * 1.15)
            cv.line(ex, y + 6, ex, y + h - 6, 2.0, np.array([0.55, 0.95, 1.0], np.float32),
                    alpha=0.55 * k * (1 - p))
            cv.glow_point(ex, cy, 90, np.array([0.5, 0.9, 1.0], np.float32), alpha=0.20 * k)
        fr = at(t, 11.3, 0.8, "out_cubic")
        if fr > 0:
            cv.line(x, y - 5, x + zoom * fr, y - 5, 1.0, MIST, alpha=0.16 * k)
            cv.line(x, y + h + 5, x + zoom * fr, y + h + 5, 1.0, MIST, alpha=0.16 * k)

    mono(cv, "09 — SOURCE BLUEPRINTS", 132, 64, 14, COPPER_L,
         alpha=0.9 * k * at(t, 10.1, 0.6), track=0.30)
    mono(cv, "SIDE ELEVATION  ·  SCALE 1:1", W - 132, 64, 13, MIST,
         alpha=0.7 * k * at(t, 10.4, 0.6), track=0.26, align="right")

    specs = [("LENGTH", "5,295 MM"), ("WIDTH", "2,044 MM"),
             ("HEIGHT", "1,531 MM"), ("WHEELBASE", "3,267 MM")]
    for i, (lab, val) in enumerate(specs):
        a = at(t, 13.0 + i * 0.24, 0.7, "out_cubic")
        if a <= 0:
            continue
        x = 236 + i * 372
        cv.line(x, 986, x + 44 * a, 986, 1.6, COPPER_L, alpha=0.9 * k)
        mono(cv, lab, x, 1014, 11, MIST, alpha=0.66 * k * a, track=0.26)
        cv.text(val, x, 1044, 23, CREAM, alpha=0.94 * k * a, tracking=0.10)

    sp = at(t, 18.2, 1.1, "in_out_cubic")
    if sp > 0:
        yy = lerp(90, 1000, sp)
        cv.line(240, yy, 1680, yy, 2.0, np.array([0.6, 0.95, 1.0], np.float32),
                alpha=0.18 * k * math.sin(sp * math.pi))


def shot_form(cv, t, k):
    """High-key: the studio render on paper, editorial ink type."""
    if k <= 0:
        return
    cv.background(t=t, top=PAPER, bottom=PAPER)
    p = at(t, 20.0, 1.4, "out_cubic")
    width = 1850 + 80 * at(t, 20.0, 11.6, "in_out_sine")
    cxp = 960 - 12 + 12 * at(t, 20.0, 12.0, "linear")
    cyp = 470 + (1 - p) * 24
    soft_shadow(cv, cxp + 10, cyp + 330, 760, 130, strength=0.14, k=k)
    car_plate(cv, BEAUTY, B_SIDE, cxp, cyp, width, alpha=min(1.0, p * 1.6) * k)

    # header rail
    a = at(t, 20.6, 0.7, "out_cubic")
    if a > 0:
        cv.line(120, 128, 120 + 1680 * at(t, 20.6, 1.0, "out_cubic"), 128, 1.0, INK_T,
                alpha=0.22 * k)
        mono(cv, "FORM  /  02  —  EXTERIOR", 120, 96, 12, COPPER, alpha=0.95 * k * a,
             track=0.30)
        mono(cv, "PLATE 01  /  BEAUTY  /  STUDIO", W - 120, 96, 12, INK_T,
             alpha=0.45 * k * a, track=0.26, align="right")

    b = at(t, 21.5, 0.8, "out_cubic")
    if b > 0:
        mono(cv, "COACH-REAR DOORS   ·   THREE-POSITION AIR SUSPENSION   ·   "
                 "FOUR-SEAT SUITE", 120, 872, 12, INK_T, alpha=0.62 * k * b, track=0.20)
    rise(cv, "A four-door flagship saloon.", 116, 946, 62, INK_T, 21.7, t, dur=1.05,
         travel=36, alpha=0.97 * k, track=0.004)

    # single technical annotation on the coach door
    c = at(t, 27.0, 0.7, "out_cubic")
    if c > 0:
        px = 1513 + 26 * at(t, 27.0, 0.7, "out_cubic")
        py = 470 - 8 * at(t, 27.0, 0.7, "out_cubic")
        cv.line(px, py, px + 96, py - 92, 1.1, INK_T, alpha=0.5 * k * c)
        cv.ring(px, py, 22, 1.2, INK_T, alpha=0.6 * k * c)
        cv.circle(px, py, 3.0, COPPER, alpha=0.95 * k * c)
        cv.text("COACH DOOR", px + 102, py - 118, 15, INK_T, alpha=0.92 * k * c,
                tracking=0.12)
        mono(cv, "hinged at the C-pillar", px + 102, py - 96, 10, INK_T,
             alpha=0.55 * k * c, track=0.12)


def shot_engine(cv, t, k):
    if k <= 0:
        return
    if t < BAY_CUT[0]:
        p = at(t, 32.0, 0.5, "out_cubic")
        zoom = 1.03 - 0.03 * at(t, 32.0, 2.6, "linear")
        full_bleed(cv, BAY, BAY_PLATE, zoom=zoom, dy=-6, alpha=min(1.0, p * 1.6) * k)
        a = at(t, 32.2, 0.6, "out_cubic")
        mono(cv, "ENGINE BAY  /  BONNET OPEN", 122, 96, 12, COPPER, alpha=0.95 * k * a,
             track=0.30)
        cv.text("6.5 LITRE", 118, 164, 52, INK_T, alpha=0.97 * k * a, tracking=0.04)
        cv.text("V12", 118, 216, 52, INK_T, alpha=0.97 * k * a, tracking=0.04)
        mono(cv, "FRONT-MID MOUNTED  ·  FOUR-SEAT", 122, 274, 11, INK_T,
             alpha=0.55 * k * a, track=0.20)
        mono(cv, "PLATE 03  /  ENGINE BAY", W - 122, 96, 12, INK_T, alpha=0.45 * k * a,
             track=0.26, align="right")
        return

    # dark macro
    cv.background(t=t, top=INK, bottom=INK2, glow_center=(W * 0.46, H * 0.46),
                  glow_color=COPPER, glow_strength=0.10 * k, glow_radius=1.3)
    p = at(t, BAY_CUT[0], 0.45, "out_cubic")
    zoom = 2200 - 200 * at(t, BAY_CUT[0], 3.2, "out_cubic")
    h = zoom * 9 / 16
    cx, cy = 960 + 18 * at(t, BAY_CUT[0], 3.3, "linear"), 528
    cw, chh = V12.size
    crop_h = cw * 9 / 16
    cy0 = (chh - crop_h) / 2
    cv.img_paste(V12, cx - zoom / 2, cy - h / 2, zoom, h, alpha=0.99 * k * p,
                 crop=(0, cy0, cw, cy0 + crop_h), blur=0.8,
                 mask=plate_mask(int(zoom), int(h), 0.34, 0.98, 0.96))
    scrim(cv, 700, H, 0.92, INK, 1.5, k)
    a = at(t, BAY_CUT[0] + 0.35, 0.7, "out_cubic")
    mono(cv, "V12  /  6.5 LITRES", 120, 862, 13, COPPER_L, alpha=0.9 * k * a, track=0.32)
    cv.text("TWELVE CYLINDERS", 116, 932, 62, CREAM, alpha=0.96 * k * a, tracking=0.06)
    mono(cv, "MECHANICAL DETAIL", W - 120, 862, 12, MIST, alpha=0.5 * k * a, track=0.26,
         align="right")


DET_TIMES = [38.0, 40.55, 43.05, 45.05]
DETAILS = [
    (BEAUTY, (377, 440, 1277, 946), "SATIN COPPER", "turbine-finish wheel"),
    (BEAUTY, (760, 240, 1660, 746), "IVORY TWO-TONE", "pale roof over deep teal"),
    (BEAUTY, (120, 400, 1020, 906), "LAMP SIGNATURE", "jewelled LED detail"),
    (SHEET_FULL, (300, 2560, 2100, 3572), "PLAN VIEW", "traced from the source"),
]


def shot_details(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=INK, bottom=INK2, glow_center=(W * 0.5, H * 0.45),
                  glow_color=TEAL, glow_strength=0.08 * k, glow_radius=1.5)
    idx = -1
    for i, t0 in enumerate(DET_TIMES):
        if t >= t0:
            idx = i
    if idx < 0:
        return
    t0 = DET_TIMES[idx]
    src, crop, label, sub = DETAILS[idx]
    local = t - t0
    p = at(t, t0, 0.42, "out_expo")

    pw, ph = 1180, 664
    px = 372 + (1 - p) * 300
    py = 96
    zoom = 1.03 - 0.03 * clamp(local / 2.4)

    # mount: hairline frame + soft shadow
    sh = np.linspace(0.55, 0.0, 90, dtype=np.float32)[:, None]
    cv._put(np.zeros((90, pw + 80, 3), np.float32), px - 40, py + ph - 20,
            np.repeat(sh, pw + 80, axis=1) * 0.5 * k * p, "over")

    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    sc = max(pw / cw, ph / ch) * zoom
    w, h = cw * sc, ch * sc
    cv.img_paste(src, px + pw / 2 - w / 2, py + ph / 2 - h / 2, w, h,
                 alpha=0.99 * k * min(1.0, p * 1.4), crop=crop)
    fr = at(t, t0 + 0.15, 0.45, "out_cubic")
    if fr > 0:
        cv.line(px - 1, py - 1, px + pw * fr, py - 1, 1.2, CREAM, alpha=0.35 * k)
        cv.line(px - 1, py + ph + 1, px + pw * fr, py + ph + 1, 1.2, CREAM, alpha=0.35 * k)
        cv.line(px - 1, py, px - 1, py + ph * fr, 1.2, CREAM, alpha=0.35 * k)
        cv.line(px + pw + 1, py, px + pw + 1, py + ph * fr, 1.2, CREAM, alpha=0.35 * k)

    a = at(t, t0 + 0.22, 0.7, "out_cubic")
    mono(cv, f"DETAIL 0{idx + 1}  /  05", px, py + ph + 62, 12, COPPER_L,
         alpha=0.9 * k * a, track=0.30)
    cv.text(label, px - 2, py + ph + 116, 46, CREAM, alpha=0.96 * k * a, tracking=0.07)
    mono(cv, sub, px - 2, py + ph + 164, 12, MIST, alpha=0.6 * k * a, track=0.20)
    mono(cv, "REGALIA L-08", px + pw, py + ph + 62, 12, MIST, alpha=0.45 * k * a,
         track=0.26, align="right")

    # wipe edge on the incoming frame
    if p < 1:
        cv.line(px - 6, py - 10, px - 6, py + ph + 10, 2.0, CREAM, alpha=0.25 * k * (1 - p))


def shot_hero(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=PAPER, bottom=PAPER)
    p = at(t, 46.0, 1.2, "out_cubic")
    width = 1860 + 90 * at(t, 46.0, 7.8, "in_out_sine")
    cyp = 452 + (1 - p) * 26
    soft_shadow(cv, 960, cyp + 292, 800, 120, strength=0.13, k=k)
    car_plate(cv, ELEV, B_ELEV, 960, cyp, width, alpha=min(1.0, p * 1.6) * k)

    a = at(t, 46.5, 0.7, "out_cubic")
    if a > 0:
        cv.line(120, 120, 120 + 1680 * at(t, 46.5, 1.0, "out_cubic"), 120, 1.0, INK_T,
                alpha=0.20 * k)
        mono(cv, "GRAN TURISMO  ·  FOUR DOORS  ·  TWELVE CYLINDERS", 120, 88, 11, INK_T,
             alpha=0.55 * k * a, track=0.26)
        mono(cv, "09  /  REGALIA L-08", W - 120, 88, 11, COPPER, alpha=0.9 * k * a,
             track=0.26, align="right")

    tr = lerp(0.30, 0.14, at(t, 46.7, 1.6, "out_cubic"))
    word = "REGALIA"
    tw = cv.text_width(word, 118, tr)
    b = at(t, 46.7, 1.0, "out_expo")
    cv.text(word, W / 2 - tw / 2, 926 + (1 - b) * 30, 118, INK_T, alpha=0.97 * k * b,
            tracking=tr)
    c = at(t, 47.4, 0.8, "out_cubic")
    if c > 0:
        cv.text("L-08", W / 2 + tw / 2 + 22, 946, 27, COPPER, alpha=0.95 * k * c,
                tracking=0.30)
    r = at(t, 48.0, 0.9, "out_cubic")
    if r > 0:
        cv.line(W / 2 - 330 * r, 984, W / 2 + 330 * r, 984, 1.2, INK_T, alpha=0.22 * k)
    mono(cv, "5,295 × 2,044 × 1,531 MM   ·   WHEELBASE 3,267 MM", W / 2, 1022, 12, INK_T,
         alpha=0.62 * k * at(t, 48.3, 0.9), track=0.22, align="center")


def shot_end(cv, t, k):
    if k <= 0:
        return
    cv.background(t=t, top=np.array([0.009, 0.013, 0.016], np.float32),
                  bottom=np.array([0.019, 0.027, 0.030], np.float32),
                  glow_center=(W / 2, H * 0.42), glow_color=TEAL,
                  glow_strength=0.10 * k, glow_radius=1.3)
    cx, cy, r = W / 2, H * 0.42, 58.0
    a = at(t, 54.3, 0.9, "out_cubic")
    if a > 0:
        rot = t * 0.5
        cv.arc_ring(cx, cy, r, 2.4, rot + 0.5, rot + 0.5 + math.tau - 1.1, COPPER_L,
                    alpha=0.9 * k * a, soft=1.6)
        ox, oy = cx + r * math.cos(rot + 0.5), cy + r * math.sin(rot + 0.5)
        cv.glow_point(ox, oy, 30, COPPER_L, alpha=0.45 * k * a)
        cv.ball(ox, oy, 4.6, 4.6, COPPER_L, alpha=k * a, spec=0.6)
        cv.circle(cx, cy, 3.4, CREAM, alpha=0.55 * k * a)
        cv.glow_point(cx, cy, 140, COPPER_L, alpha=0.09 * k * a)

    b = at(t, 55.1, 0.9, "out_cubic")
    if b > 0:
        cv.text("REGALIA — L-08", cx, 592 + (1 - b) * 16, 32, CREAM,
                alpha=0.95 * k * b, tracking=0.32, align="center")
    c = at(t, 55.8, 0.9, "out_cubic")
    if c > 0:
        mono(cv, "CAR DESIGN STUDIO   ·   COLLECTION 01–11   ·   09", cx, 650, 12, MIST,
             alpha=0.6 * k * c, track=0.26, align="center")


# --------------------------------------------------------------- transitions --
FLASHES = [(19.98, PAPER, 0.10, 0.9), (32.0, PAPER, 0.09, 0.85),
           (34.62, INK, 0.07, 0.95), (38.0, PAPER, 0.09, 0.55),
           (46.0, PAPER, 0.10, 0.85), (54.0, INK, 0.10, 0.9)]


def apply_flashes(cv, t):
    for t0, col, dur, amp in FLASHES:
        d = (t - t0) / dur
        a = math.exp(-d * d * 3.2) * amp
        if a > 0.012:
            cv._put(np.ones((H, W, 3), np.float32) * col, 0, 0, a, "over")


def light_at(t):
    return (FORM[0] <= t < ENG[0]) or (ENG[0] <= t < BAY_CUT[0]) or \
           (DET[0] <= t < DET[0] + 0.34) or (HERO[0] <= t < HERO[1])


# ------------------------------------------------------------------ frame ---
def render_frame(fi):
    t = fi / FPS
    cv = Canvas()
    if t < OPEN[1]:
        shot_open(cv, t, 1.0)
    if NUM[0] <= t < NUM[1]:
        shot_number(cv, t, env(t, NUM, 0.5, 0.35))
    if BLUE[0] <= t < BLUE[1]:
        shot_blueprint(cv, t, env(t, BLUE, 0.3, 0.25))
    if FORM[0] <= t < FORM[1]:
        shot_form(cv, t, env(t, FORM, 0.15, 0.2))
    if ENG[0] <= t < ENG[1]:
        shot_engine(cv, t, env(t, ENG, 0.15, 0.2))
    if DET[0] <= t < DET[1]:
        shot_details(cv, t, env(t, DET, 0.1, 0.2))
    if HERO[0] <= t < HERO[1]:
        shot_hero(cv, t, env(t, HERO, 0.1, 0.2))
    if t >= END[0]:
        shot_end(cv, t, env(t, END, 0.2, 0.001))

    apply_flashes(cv, t)
    cv.grade(shadow_tint=(0.96, 1.01, 1.02), high_tint=(1.03, 1.00, 0.95),
             contrast=1.05, lift=0.003, saturation=1.05)
    if not light_at(t):
        cv.vignette_pass(0.55)
    corner_marks(cv, alpha=0.20 * (1.0 - at(t, 58.5, 1.2)),
                 color=(INK_T if light_at(t) else CREAM))
    cv.grain(0.006, seed=(fi // 2) % 89)

    fade = at(t, 0.0, 0.9, "out_cubic") * (1 - at(t, 58.8, 1.1, "in_out_cubic"))
    cv.rgb *= fade
    return cv.finish(exposure=1.02)


def contact_sheet(times, path, cols=3):
    frames = [render_frame(int(round(tt * FPS))) for tt in times]
    thumbs = [Image.fromarray(f).resize((640, 360), Image.LANCZOS) for f in frames]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 640, rows * 360), (8, 8, 10))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
    sheet.save(path)
    return sheet


def _worker(fi):
    return render_frame(fi).tobytes()


def render_video(path, workers=2, start=0.0, end=DURATION):
    import imageio_ffmpeg
    from multiprocessing import Pool
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    n0, n1 = int(round(start * FPS)), int(round(end * FPS))
    wav = os.path.join(OUT, "score.wav")
    os.makedirs(OUT, exist_ok=True)
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "pipe:0"]
    has_audio = os.path.exists(wav)
    if has_audio:
        cmd += ["-ss", f"{start:.3f}", "-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "20",
            "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-movflags", "+faststart", "-g", str(FPS * 2)]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with Pool(max(1, workers)) as pool:
        for i, buf in enumerate(pool.imap(_worker, range(n0, n1), chunksize=3)):
            proc.stdin.write(buf)
            if i % 45 == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                print(f"  frame {n0 + i + 1}/{n1}  {rate:4.1f} fps  "
                      f"eta {(n1 - n0 - i - 1) / max(rate, 1e-6) / 60:4.1f} min", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"encoded {path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", nargs="*", type=float)
    ap.add_argument("--sheet", type=str)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT, "regalia.mp4"))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=DURATION)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.stills:
        os.makedirs(os.path.join(OUT, "stills"), exist_ok=True)
        for tt in args.stills:
            save_png(render_frame(int(round(tt * FPS))),
                     os.path.join(OUT, "stills", f"t{tt:05.2f}.png"))
            print("still", tt)
    if args.sheet:
        contact_sheet([float(x) for x in args.sheet.split(",")],
                      os.path.join(OUT, "sheet.png"))
        print("sheet ->", os.path.join(OUT, "sheet.png"))
    if args.video:
        render_video(args.out, args.workers, args.start, args.end)
