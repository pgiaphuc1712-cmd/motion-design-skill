"""
MOTION — a 60-second code-driven motion study.

Five principles, one minute, zero keyframe editors:
    01 ANTICIPATION   02 EASING   03 RHYTHM   04 WEIGHT   05 FORM

Every frame is computed from a timeline of eased intervals; nothing is
pre-rendered artwork.  Audio is synthesised separately (audio.py) on the same
120 BPM grid, so picture and sound share one clock.

usage:
    python render.py --stills 4.0 7.0 ...     # preview frames
    python render.py --video                  # full 60s render -> out/motion.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import time

import numpy as np

from scene import (W, H, FPS, DURATION, Canvas, save_png, at, clamp, lerp, pulse,
                   EASES, ease_out_cubic, ease_in_cubic, ease_in_out_sine, INK,
                   PAPER, AMBER, CYAN, VIOLET, MUTED)

BPM = 120.0
BEAT = 60.0 / BPM          # 0.5 s
BAR = BEAT * 4.0           # 2.0 s
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# chapter windows (seconds)
INTRO = (0.0, 2.0)
CH1 = (2.0, 12.0)
CH2 = (12.0, 22.0)
CH3 = (22.0, 32.0)
CH4 = (32.0, 42.0)
CH5 = (42.0, 52.0)
END = (52.0, 60.0)


def env(t, window, fade_in=0.35, fade_out=0.35):
    a, b = window
    if t < a or t > b:
        return 0.0
    k = at(t, a, fade_in, "out_cubic")
    if fade_out > 0:
        k *= 1.0 - at(t, b - fade_out, fade_out, "in_cubic")
    return k


def ease_launch(p):
    """Accelerate hard, then travel at speed — how a thrown body actually moves."""
    p = clamp(p)
    a = 0.26
    if p < a:
        return (p * p / (2 * a)) / (1 - a / 2)
    return (a / 2 + (p - a)) / (1 - a / 2)


def lerp_color(a, b, p):
    """Interpolate in linear light so mid-tones keep their saturation."""
    p = clamp(p)
    la = np.asarray(a, np.float32) ** 2.2
    lb = np.asarray(b, np.float32) ** 2.2
    return (la * (1 - p) + lb * p) ** (1 / 2.2)


# --------------------------------------------------------------- ambience ---
_rng = np.random.default_rng(7)
_DUST = np.stack([
    _rng.uniform(0, W, 90),
    _rng.uniform(0, H, 90),
    _rng.uniform(0.8, 2.6, 90),           # radius
    _rng.uniform(2, 13, 90),              # drift px/s
    _rng.uniform(0, math.tau, 90),        # phase
    _rng.uniform(0.4, 1.6, 90),           # parallax
], axis=1)


def dust(cv, t, k=1.0, tint=PAPER, strength=1.0):
    if k <= 0:
        return
    for x, y, r, v, ph, par in _DUST:
        px = (x - v * t * 0.32) % (W + 80) - 40
        py = (y + v * t * 0.20 + math.sin(t * 0.6 + ph) * 8 * par) % (H + 80) - 40
        a = (0.035 + 0.075 * par) * strength * k
        cv.circle(px, py, r, tint, alpha=a, soft=1.0, mode="add")
    for i, (bx, by, br, sp) in enumerate([(0.14, 0.22, 210, 0.05), (0.88, 0.80, 280, -0.04)]):
        cx = (bx + math.sin(t * sp + i) * 0.02) * W
        cy = (by + math.cos(t * sp * 1.3 + i) * 0.02) * H
        cv.glow_point(cx, cy, br, AMBER if i == 0 else VIOLET, alpha=0.045 * k)


def draw_grid(cv, cx, cy, progress, spacing=148, alpha=0.07, color=None, extent=1.0, k=1.0):
    if progress <= 0 or k <= 0:
        return
    color = PAPER if color is None else color
    n = 10
    reach_x = W * 0.55 * extent
    reach_y = H * 0.55 * extent
    for i in range(-n, n + 1):
        lx = cx + i * spacing
        if abs(lx - cx) <= reach_x:
            fade = (1 - abs(lx - cx) / reach_x) ** 1.4
            ln = reach_y * progress
            cv.line(lx, cy - ln, lx, cy + ln, 1.2, color, alpha=alpha * fade * k, soft=1.0)
        ly = cy + i * spacing
        if abs(ly - cy) <= reach_y:
            fade = (1 - abs(ly - cy) / reach_y) ** 1.4
            ln = reach_x * progress
            cv.line(cx - ln, ly, cx + ln, ly, 1.2, color, alpha=alpha * fade * k, soft=1.0)


def film_overlay(cv, t):
    marker(cv, t)
    progress(cv, t)
    cv.vignette_pass(0.92)
    cv.grain(0.005, seed=(int(t * FPS) // 2) % 97)


def marker(cv, t):
    active = None
    for win, num, label in ((CH1, "01", "ANTICIPATION"), (CH2, "02", "EASING"),
                            (CH3, "03", "RHYTHM"), (CH4, "04", "WEIGHT"),
                            (CH5, "05", "FORM")):
        if win[0] <= t <= win[1]:
            active = (win, num, label)
            break
    if active is None:
        return
    (a, b), num, label = active
    k = at(t, a, 0.5, "out_cubic") * (1 - at(t, b - 0.45, 0.45))
    if k <= 0:
        return
    x, y = 120, 72
    cv.text(num, x, y, 16, AMBER, alpha=0.9 * k, tracking=0.22)
    cv.line(x + 38, y, x + 38 + 46 * k, y, 1.3, PAPER, alpha=0.42 * k)
    cv.text(label, x + 96, y, 16, PAPER, alpha=0.60 * k, tracking=0.30)


def progress(cv, t):
    x0, x1, y = 120, W - 120, H - 56
    p = clamp(t / DURATION)
    cv.line(x0, y, x1, y, 1.2, PAPER, alpha=0.08)
    if p > 0.001:
        cv.line(x0, y, x0 + (x1 - x0) * p, y, 2.0, AMBER, alpha=0.5)
        cv.glow_point(x0 + (x1 - x0) * p, y, 7, AMBER, alpha=0.32)


# ------------------------------------------------------------------ text ----
def title_block(cv, t, words, x, y, size, start, color=PAPER, tracking=0.012,
                stagger=0.10, dur=0.8, k=1.0):
    if k <= 0:
        return
    for i, word in enumerate(words):
        p = at(t, start + i * stagger, dur, "out_expo")
        if p <= 0:
            continue
        cv.text(word, x, y + (1 - p) * 52, size, color,
                alpha=k * min(1.0, p * 2.4), tracking=tracking)


def caption(cv, t, s, x, y, start, k=1.0, color=MUTED, size=26):
    p = at(t, start, 0.85, "out_cubic")
    if p <= 0 or k <= 0:
        return
    cv.text(s, x, y + (1 - p) * 16, size, color, alpha=k * 0.95 * p, tracking=0.018)


def draw_ellipse(cv, cx, cy, rx, ry, color, alpha, soft=1.3, mode="over"):
    """Flat ellipse — used for contact shadows and the light mass."""
    if rx <= 0.3 or ry <= 0.3 or alpha <= 0:
        return
    m = max(rx, ry) + soft * 3 + 2
    box = cv._slice(cx - m, cy - m, cx + m, cy + m)
    if box is None:
        return
    x0, y0, x1, y1 = box
    X = (cv.X[y0:y1, x0:x1] - cx) / rx
    Y = (cv.Y[y0:y1, x0:x1] - cy) / ry
    d = (np.sqrt(X * X + Y * Y) - 1.0) * min(rx, ry)
    a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
    cv._blend(box, a.astype(np.float32), color, mode)


# ------------------------------------------------------- 00 · opening beat ---
def scene_intro(cv, t, k):
    if k <= 0:
        return
    cx, cy = W * 0.5, H * 0.5
    pop = at(t, 0.1, 0.75, "out_back")
    breath = 1 + 0.07 * math.sin(t * 3.6)
    r = 12.0 * pop * breath
    if r > 0.1:
        cv.glow_point(cx, cy, 170 * pop, AMBER, alpha=0.26 * k)
        cv.ball(cx, cy, r, r, AMBER, alpha=k, spec=0.55, rim=0.4)
    for i, (off, scale) in enumerate(((0.0, 1.0), (0.22, 0.62))):
        rp = at(t, 0.85 + off, 1.35, "out_cubic")
        if rp > 0:
            cv.ring(cx, cy, 14 + 330 * rp * scale, 1.6 - i * 0.5, AMBER,
                    alpha=0.50 * k * (1 - rp) ** 0.7)
    draw_grid(cv, cx, cy, at(t, 0.95, 1.4, "out_cubic"), spacing=120, alpha=0.075, k=k)


# --------------------------------------------------- 01 · anticipation -------
R_ORB = 112.0
ORB_Y = 500.0
ORB_START = 960.0
ORB_WIND = 752.0
ORB_END = 1322.0
LAUNCH, IMPACT = 6.53, 6.95


def scene_anticipation(cv, t, k):
    if k <= 0:
        return
    cy = ORB_Y
    draw_grid(cv, 960, cy, at(t, 2.4, 2.0, "out_cubic"), spacing=148, alpha=0.055, k=k)

    # --- wind-up -----------------------------------------------------------
    wind = at(t, 4.55, 1.6, "out_cubic")
    charge = at(t, 6.15, 0.38, "in_cubic")
    x = lerp(ORB_START, ORB_WIND, wind) - 18 * charge
    sx = 1 + 0.17 * wind + 0.12 * charge
    sy = 1 - 0.13 * wind - 0.11 * charge

    fly = clamp((t - LAUNCH) / (IMPACT - LAUNCH))
    if fly > 0:
        x = lerp(ORB_WIND, ORB_END, ease_launch(fly))
        stretch = math.sin(fly * math.pi)
        sx, sy = 1.0 + 0.34 * stretch, 1.0 - 0.22 * stretch

    if t > IMPACT:
        q = (t - IMPACT) / 1.25
        sq = math.exp(-5.2 * q) * math.cos(q * 12.0)
        sx, sy = 1 + 0.34 * sq, 1 - 0.27 * sq
        x = ORB_END + 34 * sq

    if 3.3 < t < 4.55:
        b = math.sin((t - 3.3) * 2.6) * 0.024
        sx, sy = 1 + b, 1 - b

    pop = at(t, 2.05, 0.95, "out_back")
    if pop <= 0:
        return
    r = R_ORB * pop
    glow = 0.5 + 0.8 * wind + 1.5 * charge
    if fly > 0:
        glow = lerp(2.0, 0.35, fly)

    # charge particles converging
    if wind > 0:
        for i in range(26):
            ang = i / 26 * math.tau + 0.4
            d = lerp(360, 128, ease_in_cubic(wind * 0.8 + charge * 0.2))
            px = x + math.cos(ang) * d
            py = cy + math.sin(ang) * d * 0.70
            cv.circle(px, py, 2.4, AMBER, alpha=0.40 * k * wind, soft=1.6, mode="add")

    # speed streaks behind the launch
    if LAUNCH < t < IMPACT + 0.10:
        for i in range(5):
            yy = cy - 88 + i * 44
            a = 0.26 * k * (1 - abs(i - 2) * 0.30) * (1 - fly * 0.35)
            cv.line(x - 520 * (0.35 + fly), yy, x - 30, yy, 1.8, AMBER, alpha=a, soft=2.6)
        for i in range(14):
            q = clamp(fly - i * 0.030)
            if q <= 0:
                continue
            px = lerp(ORB_WIND, ORB_END, ease_launch(q))
            cv.circle(px, cy, R_ORB * (1 - i * 0.045) * (1 - 0.2 * math.sin(q * math.pi)),
                      AMBER, alpha=0.055 * k * (1 - i / 15) ** 1.6, soft=R_ORB * 0.55, mode="add")

    cv.glow_point(x, cy, 230 + 90 * wind + 110 * charge, AMBER, alpha=0.17 * k * glow)
    cv.ball(x, cy, r * sx, r * sy, AMBER, alpha=0.98 * k, spec=0.30, rim=0.35)

    # tension ring
    ring_r = lerp(330, 168, ease_in_cubic(wind)) * (1 - charge * 0.22)
    ring_a = (1.0 - clamp(fly * 1.5)) if fly > 0 else 1.0
    if ring_a > 0.02:
        cv.ring(x, cy, ring_r, 1.5, AMBER, alpha=0.20 * k * ring_a * (0.35 + 0.65 * wind))
        if charge > 0:
            cv.ring(x, cy, ring_r * 0.80, 2.4, PAPER, alpha=0.55 * k * charge * ring_a)
            cv.ring(x, cy, ring_r * 1.06, 1.0, AMBER, alpha=0.4 * k * charge * ring_a)

    # --- impact burst ------------------------------------------------------
    ib = clamp((t - IMPACT) / 1.6)
    if 0 < ib < 1:
        for i in range(3):
            q = clamp(ib * 1.3 - i * 0.15)
            if q > 0:
                cv.ring(ORB_END, cy, 80 + 420 * ease_out_cubic(q), 2.4 - i * 0.6, AMBER,
                        alpha=0.38 * k * (1 - q) ** 1.4)
        for i in range(30):
            ang = i / 30 * math.tau + 0.2
            sp = 130 + (i % 5) * 52
            d = sp * ease_out_cubic(clamp(ib * 1.5))
            cv.circle(ORB_END + math.cos(ang) * d * 1.6, cy + math.sin(ang) * d,
                      2.8 * (1 - ib * 0.6), AMBER,
                      alpha=0.55 * k * (1 - ib) ** 2.2, soft=2.2, mode="add")
        cv.glow_point(ORB_END + 60, cy, 300, AMBER, alpha=0.20 * k * (1 - clamp(ib * 2.2)))
        cv.shake(13 * math.exp(-7 * ib), 8 * math.exp(-7 * ib) * math.cos(ib * 40))

    # --- copy --------------------------------------------------------------
    title_block(cv, t, ["ANTICIPATION"], 120, 862, 94, 9.05, k=k)
    caption(cv, t, "Wind up before you leap.", 124, 932, 9.7, k=k)


# --------------------------------------------------------- 02 · easing ------
EASING_LANES = [
    ("LINEAR", "linear", CYAN, "constant"),
    ("EASE-OUT", "out_cubic", AMBER, "decelerate"),
    ("SPRING", "spring", VIOLET, "overshoot"),
]
LANE_X0, LANE_X1 = 340.0, 1576.0
LANE_Y = [408.0, 588.0, 768.0]
RACE_T0, RACE_DUR = 13.5, 2.0
RACE_END = RACE_T0 + RACE_DUR


def scene_easing(cv, t, k):
    if k <= 0:
        return
    appear = at(t, 12.1, 0.9, "out_cubic")

    # time cursor sweeping the whole comparison
    cur_p = clamp((t - RACE_T0) / RACE_DUR)
    if 0 < cur_p < 1:
        cx = lerp(LANE_X0, LANE_X1, cur_p)
        cv.line(cx, 352, cx, 806, 1.2, PAPER, alpha=0.14 * k * math.sin(cur_p * math.pi))

    for i, (label, ease, color, sub) in enumerate(EASING_LANES):
        y = LANE_Y[i]
        row = at(t, 12.15 + i * 0.12, 0.85, "out_cubic")
        if row <= 0:
            continue
        cv.line(LANE_X0, y, lerp(LANE_X0, LANE_X1, row), y, 1.4, PAPER, alpha=0.15 * k)
        cv.line(LANE_X0, y - 9, LANE_X0, y + 9, 1.4, color, alpha=0.55 * k * row)
        cv.line(LANE_X1, y - 9, LANE_X1, y + 9, 1.4, PAPER, alpha=0.30 * k * row)
        for kk in range(9):
            tx = lerp(LANE_X0, LANE_X1, kk / 8)
            cv.line(tx, y - 6, tx, y + 6, 1.0, PAPER, alpha=0.11 * k * row)
        cv.text(label, LANE_X0, y - 44, 17, color, alpha=0.9 * k * row, tracking=0.26)
        cv.text(sub, LANE_X1, y - 44, 13, MUTED, alpha=0.55 * k * row,
                tracking=0.22, align="right")

        p = clamp((t - RACE_T0) / RACE_DUR)
        if p <= 0:
            continue
        f = EASES[ease](p)

        # comet trail sampled from the very same curve
        for g in range(18, 0, -1):
            q = p - g * 0.032
            if q <= 0:
                continue
            gx = lerp(LANE_X0, LANE_X1, EASES[ease](q))
            cv.circle(gx, y, 12.5 - g * 0.45, color,
                      alpha=0.13 * k * (1 - g / 19) ** 1.2, soft=7.0, mode="add")

        x = lerp(LANE_X0, LANE_X1, f)
        cv.glow_point(x, y, 70 if p < 1 else 46, color, alpha=(0.22 if p < 1 else 0.14) * k)
        cv.ball(x, y, 19, 19, color, alpha=0.98 * k, spec=0.55, rim=0.3)

        if p >= 1:
            arr = at(t, RACE_END, 0.8, "out_cubic")
            cv.ring(x, y, 30 + 46 * arr, 1.2, color, alpha=0.30 * k * (1 - arr))

    # same-distance bracket on the left
    br = at(t, 12.9, 0.9, "out_cubic")
    if br > 0:
        cv.line  # noqa: keep linters calm about the empty branch guard
        cv.text("SAME DISTANCE", 120, 340, 14, PAPER, alpha=0.42 * k * br, tracking=0.24)
        cv.line(LANE_X0, 330, lerp(LANE_X0, LANE_X1, br), 330, 1.1, PAPER, alpha=0.16 * k)
        cv.text("SAME DURATION", LANE_X1, 340, 14, PAPER, alpha=0.42 * k * br,
                tracking=0.24, align="right")

    # finish-line flare
    fin = clamp((t - 15.32) / 0.9)
    if 0 < fin < 1:
        cv.line(LANE_X1, 352, LANE_X1, 806, 2.2, PAPER, alpha=0.24 * k * (1 - fin))

    title_block(cv, t, ["EASING"], 120, 862, 94, 16.55, k=k)
    caption(cv, t, "Same distance. Different feeling.", 124, 932, 17.2, k=k)


# --------------------------------------------------------- 03 · rhythm ------
GRID_COLS, GRID_ROWS = 13, 7
GRID_GAP = 106.0
GRID_CX, GRID_CY = 960.0, 462.0
ACCENT_T = 27.0
_PALETTE = [CYAN, np.array([0.53, 0.96, 0.62], np.float32), AMBER]


def palette(t):
    t = clamp(t)
    if t < 0.5:
        return lerp_color(_PALETTE[0], _PALETTE[1], t * 2)
    return lerp_color(_PALETTE[1], _PALETTE[2], (t - 0.5) * 2)


def scene_rhythm(cv, t, k):
    if k <= 0:
        return
    # bar sweep: one wide band of light per bar
    bar_ph = ((t - 22.0) / BAR) % 1.0
    sweep_x = lerp(-200, W + 200, bar_ph)
    for g in range(6, 0, -1):
        cv.line(sweep_x - g * 26, 120, sweep_x - g * 26, 800, 22, PAPER,
                alpha=0.012 * k, soft=30, mode="add")

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            i = r * GRID_COLS + c
            dx = (c - (GRID_COLS - 1) / 2) * GRID_GAP
            dy = (r - (GRID_ROWS - 1) / 2) * GRID_GAP
            dist = math.hypot(dx / 640, dy / 380)
            enter = at(t, 22.05 + dist * 0.40, 0.9, "out_back")
            if enter <= 0:
                continue
            phase = (c * 0.6 + r * 0.4) * BEAT * 0.5
            beat_p = pulse(t - phase, BEAT, sharp=8.0)
            accent = 1.0 + 0.9 * math.exp(-((t - ACCENT_T - (c + r) * 0.014) ** 2) / 0.05)
            s = enter * (0.62 + 0.50 * beat_p) * accent

            px = GRID_CX + dx
            py = GRID_CY + dy
            col = palette(c / (GRID_COLS - 1) * 0.85 + 0.15 * (r / (GRID_ROWS - 1)))
            hw = 19.0 * s
            if hw < 0.4:
                continue
            alpha = (0.62 + 0.38 * beat_p) * k * min(1.0, enter * 2)
            cv.rounded_rect(px, py, hw, hw, hw * 0.30, col, alpha=alpha,
                            angle=0.22 * math.sin(t * 0.7 + i * 0.7))
            if beat_p > 0.5:
                cv.glow_point(px, py, 46 * s, col, alpha=0.10 * k * beat_p)

    # beat rings from the centre
    for n in range(4):
        ph = ((t - 22.0) / BEAT + n * 0.25) % 1.0
        cv.ring(GRID_CX, GRID_CY, 70 + 820 * ph, 1.3, PAPER,
                alpha=0.07 * k * (1 - ph) ** 1.6)

    # four-beat metronome, top-right
    bi = at(t, 22.6, 0.6, "out_cubic")
    for i in range(4):
        on = pulse(t - i * BEAT, BEAT * 4, sharp=11.0)
        x = W - 120 - (3 - i) * 30
        cv.circle(x, 72, 5.0, AMBER, alpha=k * bi * (0.15 + 0.8 * on))
        cv.ring(x, 72, 11 + 7 * on, 1.0, AMBER, alpha=0.32 * k * bi * on)

    title_block(cv, t, ["RHYTHM"], 120, 862, 94, 28.55, k=k)
    caption(cv, t, "Everything breathes on the beat.", 124, 932, 29.2, k=k)


# --------------------------------------------------------- 04 · weight ------
HEAVY_X, LIGHT_X, GROUND_Y = 690.0, 1250.0, 806.0
HEAVY_R = 124.0
LIGHT_R = 96.0
FALL_T, LAND_T = 33.0, 34.05
SOFT_T, SOFT_LAND = 33.5, 37.0


def scene_weight(cv, t, k):
    if k <= 0:
        return
    guides = at(t, 32.1, 0.9, "out_cubic")
    for x, col in ((HEAVY_X, AMBER), (LIGHT_X, CYAN)):
        cv.dashed(x, 196, x, 196 + 610 * guides, 1.2, col, alpha=0.16 * k,
                  dash=10, gap=12, progress=1.0)
    cv.line(300, GROUND_Y, 300 + 1320 * guides, GROUND_Y, 1.6, PAPER, alpha=0.28 * k)
    cv.line(300, GROUND_Y + 2, 300 + 1320 * guides, GROUND_Y + 2, 1.0, PAPER,
            alpha=0.10 * k, soft=3)

    lab = at(t, 32.35, 0.7, "out_cubic")
    cv.text("HEAVY", HEAVY_X, 178, 17, AMBER, alpha=0.85 * k * lab, tracking=0.3, align="center")
    cv.text("LIGHT", LIGHT_X, 178, 17, CYAN, alpha=0.85 * k * lab, tracking=0.3, align="center")

    # ---- heavy mass ------------------------------------------------------
    hw = hh = HEAVY_R
    hy = HEAVY_R + 210
    rot = 0.0
    if t < FALL_T:
        drop = at(t, 32.4, 0.6, "out_cubic")
        hy = 196 + HEAVY_R + 14
        hw = hh = HEAVY_R * drop
        rot = (1 - drop) * 0.34
    elif t < LAND_T:
        hp = clamp((t - FALL_T) / (LAND_T - FALL_T))
        hy = lerp(196 + HEAVY_R + 14, GROUND_Y - HEAVY_R, ease_in_cubic(hp))
        rot = 0.05 * math.sin(hp * 3)
    else:
        q = (t - LAND_T) / 1.7
        sq = math.exp(-4.6 * q) * math.cos(q * 11.0)
        hw = HEAVY_R * (1 + 0.28 * sq)
        hh = HEAVY_R * (1 - 0.19 * sq)
        hy = GROUND_Y - hh
        rot = -0.025 * sq

    if t >= 31.9:
        near = 1 - clamp((GROUND_Y - HEAVY_R - hy) / 430)
        draw_ellipse(cv, HEAVY_X, GROUND_Y + 7, HEAVY_R * (0.9 + 0.55 * near),
                     (10 + 12 * near), INK, alpha=0.62 * k * near, soft=9)
        glow_r = 0.10 * k * (0.4 + 0.6 * near)
        cv.glow_point(HEAVY_X, hy, HEAVY_R * 1.9, AMBER, alpha=glow_r)
        cv.rounded_rect(HEAVY_X, hy, hw, hh, 14, AMBER, alpha=0.98 * k, angle=rot)
        cv.rounded_rect(HEAVY_X - hw * 0.18, hy - hh * 0.22, hw * 0.52, hh * 0.42, 10,
                        PAPER, alpha=0.12 * k, angle=rot, soft=16)

    # impact
    ib = clamp((t - LAND_T) / 1.8)
    if 0 < ib < 1:
        for i in range(3):
            q = clamp(ib * 1.45 - i * 0.16)
            if q > 0:
                rr = 90 + 520 * ease_out_cubic(q)
                cv.ellipse_ring(HEAVY_X, GROUND_Y, rr * 1.5, rr * 0.26, 3.0 - i * 0.7,
                                AMBER, alpha=0.32 * k * (1 - q) ** 1.5)
        for i in range(26):
            ang = -math.pi + (i / 25) * math.pi
            sp = 150 + (i % 5) * 60
            d = sp * ease_out_cubic(clamp(ib * 1.7))
            cv.circle(HEAVY_X + math.cos(ang) * d * 1.6, GROUND_Y - abs(math.sin(ang)) * d * 0.55,
                      3.0 * (1 - ib), AMBER, alpha=0.5 * k * (1 - ib) ** 2.4, soft=2.4, mode="add")
        cv.glow_point(HEAVY_X, GROUND_Y, 330, AMBER, alpha=0.20 * k * (1 - clamp(ib * 2.2)))
        cv.shake(19 * math.exp(-6.5 * ib) * math.cos(ib * 52),
                 12 * math.exp(-6.5 * ib) * math.sin(ib * 61))

    # ---- light mass ------------------------------------------------------
    lp = clamp((t - SOFT_T) / (SOFT_LAND - SOFT_T))
    ly = lerp(196 + LIGHT_R + 14, GROUND_Y - LIGHT_R, ease_in_out_sine(lp))
    ly -= math.sin(lp * math.pi) * 34
    lx = LIGHT_X + math.sin(t * 1.9) * 34 * (0.30 + 0.70 * lp)
    lr = LIGHT_R
    lsx = lsy = 1.0
    if t >= SOFT_LAND:
        q = (t - SOFT_LAND) / 1.3
        sq = math.exp(-5.2 * q) * math.cos(q * 9.0)
        lsx, lsy = 1 + 0.13 * sq, 1 - 0.11 * sq
    if t < SOFT_T:
        drop = at(t, 32.6, 0.65, "out_cubic")
        lr = LIGHT_R * drop
        ly = 196 + LIGHT_R + 14

    if t >= 32.0:
        near = 1 - clamp((GROUND_Y - LIGHT_R - ly) / 400)
        draw_ellipse(cv, lx, GROUND_Y + 7, LIGHT_R * (0.7 + 0.4 * near),
                     (8 + 10 * near), INK, alpha=0.45 * k * near, soft=8)
        cv.glow_point(lx, ly, LIGHT_R * 2.4, CYAN, alpha=0.13 * k)
        cv.ball(lx, ly, lr * lsx, lr * lsy, CYAN, alpha=0.97 * k, spec=0.42, rim=0.28)

    sb = clamp((t - SOFT_LAND) / 1.7)
    if 0 < sb < 1:
        for i in range(2):
            q = clamp(sb * 1.15 - i * 0.2)
            if q > 0:
                rr = 50 + 260 * ease_out_cubic(q)
                cv.ellipse_ring(lx, GROUND_Y, rr * 1.4, rr * 0.22, 1.8, CYAN,
                                alpha=0.26 * k * (1 - q) ** 1.6)
        for i in range(16):
            ang = -math.pi + (i / 15) * math.pi
            d = (70 + (i % 3) * 40) * ease_out_cubic(clamp(sb * 1.5))
            cv.circle(lx + math.cos(ang) * d, GROUND_Y - abs(math.sin(ang)) * d * 0.3,
                      2.0 * (1 - sb), CYAN, alpha=0.30 * k * (1 - sb) ** 2, soft=2, mode="add")

    ann = at(t, 34.6, 0.9, "out_cubic")
    if ann > 0:
        cv.text("FALL 1.05 s", HEAVY_X, 210, 14, MUTED, alpha=0.75 * k * ann,
                tracking=0.2, align="center")
        cv.text("DRIFT 3.50 s", LIGHT_X, 210, 14, MUTED, alpha=0.75 * k * ann,
                tracking=0.2, align="center")

    title_block(cv, t, ["WEIGHT"], 120, 862, 94, 39.4, k=k)
    caption(cv, t, "Mass is felt, not seen.", 124, 932, 40.05, k=k)


# ----------------------------------------------------------- 05 · form ------
FORM_CX, FORM_CY = 960.0, 476.0
FORM_T = 47.0
MARK_R = 208.0


class Particle:
    __slots__ = ("x0", "y0", "x1", "y1", "r", "c", "delay", "swirl", "ang0", "ang1")


_rng2 = np.random.default_rng(21)
_PARTICLES = []
for i in range(380):
    ang = _rng2.uniform(0, math.tau)
    rad = 210 + _rng2.uniform(0, 1) ** 0.55 * 760
    ta = _rng2.uniform(0, math.tau)
    p = Particle()
    p.x0 = FORM_CX + math.cos(ang) * rad
    p.y0 = FORM_CY + math.sin(ang) * rad * 0.78
    p.ang0 = ang
    p.x1 = FORM_CX + math.cos(ta) * MARK_R
    p.y1 = FORM_CY + math.sin(ta) * MARK_R
    p.ang1 = ta
    p.r = _rng2.uniform(1.1, 3.4)
    p.swirl = _rng2.uniform(-1.0, 1.0)
    p.delay = _rng2.uniform(0, 0.7)
    p.c = int(_rng2.choice(3, p=[0.55, 0.28, 0.17]))
    _PARTICLES.append(p)

_MARK_COL = [AMBER, CYAN, VIOLET]


def scene_form(cv, t, k):
    if k <= 0:
        return
    form = at(t, 42.6, 4.4, "in_out_cubic")
    cv.glow_point(FORM_CX, FORM_CY, 240 + 80 * form, AMBER, alpha=0.10 * k * form)

    # the swarm arrives as a burst of light, not a cut
    burst = clamp((t - 42.0) / 1.5)
    if 0 < burst < 1:
        cv.glow_point(FORM_CX, FORM_CY, 300 + 260 * burst, AMBER,
                      alpha=0.22 * k * (1 - burst) ** 1.6)
        cv.ring(FORM_CX, FORM_CY, 60 + 760 * ease_out_cubic(burst), 2.2, PAPER,
                alpha=0.16 * k * (1 - burst) ** 1.4)
        for i in range(40):
            ang = i / 40 * math.tau + 0.7
            d = (90 + 640 * ease_out_cubic(burst)) * (0.55 + 0.45 * ((i * 7) % 5) / 4)
            cv.circle(FORM_CX + math.cos(ang) * d, FORM_CY + math.sin(ang) * d * 0.9,
                      2.2, AMBER, alpha=0.35 * k * (1 - burst) ** 2.2, soft=2.2, mode="add")
    mk = at(t, 46.15, 1.5, "out_cubic")
    fade_p = 1.0 - 0.80 * mk

    for p in _PARTICLES:
        q = clamp((t - 42.06 - p.delay * 0.7) / (FORM_T - 42.06 - p.delay * 0.7))
        if q <= 0:
            continue
        f = ease_out_cubic(q)
        ang = lerp(p.ang0, p.ang1 + p.swirl * 2.2 * (1 - f), f)
        rad = lerp(math.hypot(p.x0 - FORM_CX, (p.y0 - FORM_CY) / 0.78),
                   math.hypot(p.x1 - FORM_CX, p.y1 - FORM_CY), f)
        wob = math.sin(t * 1.7 + p.ang0 * 3) * 9 * (1 - f)
        x = FORM_CX + math.cos(ang) * rad + wob
        y = FORM_CY + math.sin(ang) * rad
        a = k * (0.20 + 0.70 * f) * fade_p
        if 0 < q < 0.94:
            px = FORM_CX + math.cos(ang + 0.028 * p.swirl) * (rad + 20)
            py = FORM_CY + math.sin(ang + 0.028 * p.swirl) * (rad + 20)
            cv.line(px, py, x, y, p.r * 1.1, _MARK_COL[p.c], alpha=a * 0.35, soft=2.4, mode="add")
        cv.circle(x, y, p.r * (0.7 + 0.4 * f), _MARK_COL[p.c], alpha=a, soft=1.8, mode="add")

    if mk > 0:
        r = MARK_R * mk
        cv.glow_point(FORM_CX, FORM_CY, r * 0.9, AMBER, alpha=0.10 * k * mk)
        draw_mark(cv, FORM_CX, FORM_CY, r, t, k=k, alpha=mk, thick=6.4,
                  grow=clamp((t - 46.25) / 1.1))

    title_block(cv, t, ["FORM"], 120, 862, 94, 49.45, k=k)
    caption(cv, t, "Chaos finds its shape.", 124, 932, 50.1, k=k)


def draw_mark(cv, cx, cy, r, t, k=1.0, alpha=1.0, thick=6.0, speed=0.32,
              grow=1.0, orbit=True):
    """The film's mark: three arcs and a comet chasing its own tail."""
    if r <= 1 or k <= 0 or alpha <= 0:
        return
    rot = t * speed
    gap = 0.52
    for i in range(3):
        seg = clamp(grow * 1.6 - i * 0.22)
        if seg <= 0:
            continue
        a0 = rot + i * math.tau / 3 + gap / 2
        a1 = a0 + (math.tau / 3 - gap) * ease_out_cubic(seg)
        cv.arc_ring(cx, cy, r, thick, a0, a1, PAPER, alpha=0.94 * k * alpha, soft=1.6)
    if not orbit:
        return
    oa = rot * 1.85 + 1.1
    for j in range(26, 0, -1):
        ta = oa - j * 0.038
        cv.circle(cx + r * math.cos(ta), cy + r * math.sin(ta),
                  thick * 0.75, AMBER,
                  alpha=0.34 * k * alpha * (1 - j / 27) ** 1.9, soft=4.2, mode="add")
    ox, oy = cx + r * math.cos(oa), cy + r * math.sin(oa)
    cv.glow_point(ox, oy, r * 0.34, AMBER, alpha=0.34 * k * alpha)
    cv.ball(ox, oy, thick * 1.9, thick * 1.9, AMBER, alpha=k * alpha, spec=0.6)
    cv.circle(cx, cy, thick * 1.05, PAPER, alpha=0.6 * k * alpha)
    cv.ring(cx, cy, r * 0.86, 1.0, AMBER, alpha=0.10 * k * alpha)


# ---------------------------------------------------------- end / title -----
def scene_end(cv, t, k):
    if k <= 0:
        return
    cx, cy = 960.0, 372.0
    mk = at(t, 52.0, 1.0, "out_cubic")
    r = lerp(MARK_R, 150, mk)
    draw_mark(cv, cx, cy, r, t, k=k, alpha=1.0, thick=lerp(6.4, 5.4, mk),
              speed=0.26, grow=1.0)
    cv.glow_point(cx, cy, 260, AMBER, alpha=0.06 * k)

    word = "MOTION"
    size = 136
    track_open = lerp(0.36, 0.095, at(t, 52.85, 1.7, "out_cubic"))
    tw = cv.text_width(word, size, track_open)
    p_all = at(t, 52.7, 1.0, "out_expo")
    if p_all > 0:
        y = 618 + (1 - p_all) * 36
        cv.text(word, cx - tw / 2, y, size, PAPER, alpha=0.97 * k * p_all,
                tracking=track_open, baseline="center")

    rule = at(t, 54.15, 0.9, "out_cubic")
    if rule > 0:
        wdt = 520 * rule
        cv.line(cx - wdt / 2, 718, cx + wdt / 2, 718, 1.3, PAPER, alpha=0.22 * k)

    tag = at(t, 54.55, 0.9, "out_cubic")
    if tag > 0:
        cv.text("MAKE IT MOVE.  MAKE IT FEEL.", cx, 774 + (1 - tag) * 14, 21, AMBER,
                alpha=0.88 * k * tag, tracking=0.32, align="center")

    sub = at(t, 55.3, 0.9, "out_cubic")
    if sub > 0:
        cv.text("A CODE-DRIVEN STUDY IN FIVE PRINCIPLES", cx, 858, 16, MUTED,
                alpha=0.80 * k * sub, tracking=0.26, align="center")
        cv.text("1920 × 1080   ·   30 FPS   ·   60 S", cx, 892, 15, MUTED,
                alpha=0.55 * k * sub, tracking=0.26, align="center")


# ------------------------------------------------------------- timeline -----
def background_for(t, cv):
    drift = 0.5 + 0.5 * math.sin(t * 0.16)
    glow_col = lerp_color(AMBER, VIOLET, 0.20 + 0.55 * drift)
    gx = W * (0.5 + 0.22 * math.sin(t * 0.085))
    gy = H * (0.46 + 0.10 * math.cos(t * 0.11))
    strength = 0.085 + 0.035 * math.sin(t * 0.5)
    if CH1[0] <= t < CH1[1]:
        strength = 0.115
    elif CH4[0] <= t < CH4[1]:
        strength = 0.075
    # the whole room breathes with the kick
    if 2.0 <= t < 42.0:
        strength += 0.035 * pulse(t, BEAT, sharp=10.0)
    cv.background(t=t, top=np.array([0.017, 0.019, 0.030], np.float32),
                  bottom=np.array([0.040, 0.042, 0.060], np.float32),
                  glow_center=(gx, gy), glow_color=glow_col, glow_strength=strength,
                  glow_radius=1.35)


def render_frame(fi, with_overlay=True):
    t = fi / FPS
    cv = Canvas()
    background_for(t, cv)
    dust(cv, t, k=0.85)

    if t < INTRO[1] + 0.4:
        scene_intro(cv, t, env(t, (0.0, 2.6), 0.001, 0.5))
    scene_anticipation(cv, t, env(t, CH1))
    scene_easing(cv, t, env(t, CH2, 0.5, 0.45))
    scene_rhythm(cv, t, env(t, CH3, 0.5, 0.5))
    scene_weight(cv, t, env(t, CH4, 0.5, 0.45))
    scene_form(cv, t, env(t, CH5, 0.3, 0.55))
    scene_end(cv, t, env(t, END, 0.6, 0.001))

    if with_overlay:
        film_overlay(cv, t)

    fade = at(t, 0.0, 1.1, "out_cubic") * (1 - at(t, 58.9, 1.05, "in_out_cubic"))
    cv.rgb *= fade
    return cv.finish(exposure=1.04)


def contact_sheet(times, path, cols=3):
    frames = [render_frame(int(round(tt * FPS))) for tt in times]
    from PIL import Image
    thumbs = [Image.fromarray(f).resize((640, 360), Image.LANCZOS) for f in frames]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 640, rows * 360), (10, 10, 14))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
    sheet.save(path)
    return sheet


def _worker(fi):
    return render_frame(fi).tobytes()


def render_video(path, start=0.0, end=DURATION, workers=2):
    import imageio_ffmpeg
    from multiprocessing import Pool
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    n0, n1 = int(round(start * FPS)), int(round(end * FPS))
    wav = os.path.join(OUT, "score.wav")

    os.makedirs(OUT, exist_ok=True)
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "pipe:0"]
    if os.path.exists(wav):
        cmd += ["-ss", f"{start:.3f}", "-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "22",
            "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-movflags", "+faststart", "-g", str(FPS * 2)]
    if os.path.exists(wav):
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [path]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with Pool(max(1, workers)) as pool:
        for i, buf in enumerate(pool.imap(_worker, range(n0, n1), chunksize=3)):
            proc.stdin.write(buf)
            if i % 60 == 0:
                el = time.time() - t0
                rate = (i + 1) / max(el, 1e-6)
                eta = (n1 - n0 - i - 1) / max(rate, 1e-6)
                print(f"  frame {n0 + i + 1}/{n1}  {rate:5.1f} fps  eta {eta/60:4.1f} min",
                      flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"encoded {path} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", nargs="*", type=float)
    ap.add_argument("--sheet", type=str)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=DURATION)
    ap.add_argument("--out", type=str, default=os.path.join(OUT, "motion.mp4"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    if a.stills:
        os.makedirs(os.path.join(OUT, "stills"), exist_ok=True)
        for tt in a.stills:
            save_png(render_frame(int(round(tt * FPS))),
                     os.path.join(OUT, "stills", f"t{tt:05.2f}.png"))
            print("still", tt)
    if a.sheet:
        contact_sheet([float(x) for x in a.sheet.split(",")], os.path.join(OUT, "sheet.png"))
        print("sheet ->", os.path.join(OUT, "sheet.png"))
    if a.video:
        render_video(a.out, a.start, a.end, a.workers)
