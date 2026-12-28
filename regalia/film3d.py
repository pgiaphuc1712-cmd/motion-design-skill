"""REGALIA L-08 — the commercial cut.

Real camera moves through the GLB (raster.py) plus the things that separate a
viewport grab from a car film: glossy floor reflections, a real lens (depth of
field, chromatic aberration, bloom, vignetting), a 180-degree shutter, and a
grade. Twenty-four frames a second, 2.39:1.

    python film3d.py --still 6.0 12.0     # frames to out/still_*.png
    python film3d.py --all                # the whole film
    python film3d.py --range 12 20        # a slice, seconds
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scene3d as S3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

RW, RH = 1920, 804
FW, FH = 1920, 1080
OFF_Y = (FH - RH) // 2
FPS = 24
DUR = 40.0

L_HEAD = (7, 8)
L_TAIL = (9,)
L_AMBER = (10,)
L_INT = (24, 28, 29)

FRONT_DOORS = ("Door_RR", "Door_FR")
REAR_DOORS = ("Door_FL", "Door_RL")
BONNET = "Boot"      # group at the nose
BOOTLID = "Hood"     # rear deck
WHEELS = ("Wheel_FR", "Wheel_FL", "Wheel_RR", "Wheel_RL")

R = math.radians


# ------------------------------------------------------------------ easing --
def ss(a, b, t):
    if b == a:
        return 1.0 if t >= b else 0.0
    u = min(max((t - a) / (b - a), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def ease_out(u):
    u = min(max(u, 0.0), 1.0)
    return 1.0 - (1.0 - u) ** 3


def ease_io(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def vlerp(a, b, u):
    return tuple(lerp(x, y, u) for x, y in zip(a, b))


def orbit(cx, cz, r, deg, h):
    a = R(deg)
    return (cx + r * math.cos(a), h, cz + r * math.sin(a))


# ------------------------------------------------------------------- rigs --
def light_rig(sweep=None, back=1.0, warm=1.0, cool=1.0):
    """Studio rig: exponents set how soft each source reads in the paint."""
    soft = np.array([
        [0.20, 1.00, 0.40, 2.7, 2.55, 2.48, 2.38, 70.0],   # overhead strip
        [-0.95, 0.24, 0.16, 2.3 * cool, 1.30, 1.75, 2.15, 26.0],   # cool side
        [0.36, 0.14, -0.92, 2.0 * warm, 2.10, 1.50, 0.86, 44.0],   # warm kicker
        [0.06, -0.92, 0.30, 1.2, 0.32, 0.32, 0.32, 6.0],   # floor bounce
        [0.90, 0.30, 0.28, 1.5 * back, 1.65, 1.55, 1.40, 22.0],   # back-right
        [-0.20, 0.34, -0.92, 1.1 * back, 1.45, 1.30, 1.10, 30.0],  # back strip
        [0.55, 0.62, -0.55, 1.0, 0.95, 1.05, 1.25, 5.0],   # broad sky card
    ], np.float32)
    soft[:, :3] /= np.linalg.norm(soft[:, :3], axis=1, keepdims=True)
    if sweep is not None:
        az, w, amp = sweep
        d = np.array([math.sin(az) * 0.55, 0.42, math.cos(az) * 0.55], np.float32)
        d /= np.linalg.norm(d)
        row = np.array([[d[0], d[1], d[2], w, amp, amp * 0.97, amp * 0.92, 90.0]], np.float32)
        soft = np.concatenate([soft, row])
    return soft


# ------------------------------------------------------------------- shots --
# t is global; u is progress through the shot
def sh_lamp_macro(t, u):
    e = ease_io(u)
    pos = vlerp((-5.05, 0.80, -1.72), (-4.62, 0.74, -1.50), e)
    tgt = vlerp((-2.32, 0.64, -0.42), (-2.36, 0.62, -0.38), e)
    return dict(pos=pos, tgt=tgt, focal=96, focus=2.85, aperture=1.5,
                lamps=dict(head=ss(1.15, 1.55, t), tail=0.0, interior=0.0),
                exposure=1.15, refl=0.0, samples=1, sweep=None,
                state={})


def sh_whip(t, u):
    a = ease_out((t - 2.40) / 1.1)
    pos = vlerp((-5.05, 0.80, -1.72), (-2.75, 0.74, -3.40), a)
    tgt = vlerp((-2.32, 0.64, -0.42), (-1.10, 0.62, -0.25), a)
    return dict(pos=pos, tgt=tgt, focal=lerp(112, 68, a), focus=lerp(2.35, 1.9, a),
                aperture=1.2,
                lamps=dict(head=1.0, tail=1.0, interior=0.0),
                exposure=1.2, refl=0.35, samples=3, sweep=None, state={})


def sh_reveal(t, u):
    e = ease_io(u)
    pos = vlerp((-8.55, 0.50, -3.75), (-6.95, 0.82, -3.10), e)
    tgt = vlerp((-0.35, 0.58, 0.05), (0.02, 0.62, 0.0), e)
    return dict(pos=pos, tgt=tgt, focal=lerp(46, 56, e), focus=lerp(7.6, 6.6, e),
                aperture=0.55,
                lamps=dict(head=1.0, tail=1.0, interior=ss(6.6, 8.1, t)),
                exposure=lerp(1.05, 1.42, e), refl=0.5, samples=2, sweep=None,
                state={})


def sh_profile(t, u):
    x = lerp(-1.75, 1.35, ease_io(u))
    spin = ss(8.9, 9.5, t) * (t - 9.0) * 2.4
    return dict(pos=(x, 0.94, 13.6), tgt=(x - 0.30, 0.70, 0.0),
                focal=lerp(62, 58, u), focus=13.4, aperture=0.7,
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.40, refl=0.55, samples=2,
                state={w: (0, 0, spin) for w in WHEELS})


def sh_doors(t, u):
    e = ease_io(u)
    ang = 200 + 54 * e
    r = lerp(8.6, 7.1, e)
    pos = orbit(0.06, 0.0, r, ang, lerp(0.95, 1.30, e))
    tgt = (0.05, lerp(0.72, 0.80, e), 0.0)
    a = R(56) * ss(11.75, 13.55, t)
    return dict(pos=pos, tgt=tgt, focal=lerp(48, 42, e), focus=lerp(8.6, 7.0, e),
                aperture=0.9,
                lamps=dict(head=1.0, tail=1.0, interior=lerp(0.4, 1.0, ss(12.4, 14.4, t))),
                exposure=1.44, refl=0.5, samples=2,
                state={"Door_RR": (0, -a, 0), "Door_FL": (0, a, 0),
                       "Door_FR": (0, a, 0), "Door_RL": (0, -a, 0)})


def sh_interior(t, u):
    e = ease_io(u)
    pos = vlerp((-3.85, 1.54, 1.95), (-3.35, 1.46, 1.42), e)
    tgt = vlerp((0.10, 0.92, 0.05), (0.28, 0.96, 0.12), e)
    focus = lerp(2.30, 3.35, ss(16.5, 17.7, t))
    a = R(56)
    return dict(pos=pos, tgt=tgt, focal=lerp(48, 54, e), focus=focus, aperture=1.5,
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.62, refl=0.0, samples=1,
                state={"Door_RR": (0, -a, 0), "Door_FL": (0, a, 0),
                       "Door_FR": (0, a, 0), "Door_RL": (0, -a, 0)})


def sh_wheel(t, u):
    e = ease_io(u)
    spin = (t - 18.4) * 5.2
    pos = vlerp((-2.30, 0.44, -2.95), (-1.55, 0.52, -2.55), e)
    tgt = vlerp((-1.62, 0.42, -0.95), (-1.55, 0.45, -0.90), e)
    return dict(pos=pos, tgt=tgt, focal=lerp(88, 96, e), focus=2.75, aperture=1.25,
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.30, refl=0.0, samples=2,
                state={w: (0, 0, spin) for w in WHEELS})


def sh_tail(t, u):
    e = ease_io(u)
    pos = vlerp((4.80, 0.98, -3.10), (4.25, 0.92, -2.55), e)
    tgt = vlerp((2.46, 0.88, -0.78), (2.48, 0.86, -0.74), e)
    swipe = ss(21.4, 22.4, t)
    return dict(pos=pos, tgt=tgt, focal=lerp(76, 84, e), focus=2.75, aperture=1.5,
                lamps=dict(head=1.0, tail=lerp(0.25, 1.35, swipe),
                           interior=1.0),
                exposure=1.10, refl=0.45, samples=1,
                state={"Door_RR": (0, -R(56), 0), "Door_FL": (0, R(56), 0),
                       "Door_FR": (0, R(56), 0), "Door_RL": (0, -R(56), 0)})


def sh_deck(t, u):
    e = ease_io(u)
    pos = vlerp((6.6, 1.15, 6.1), (5.05, 2.15, 4.55), e)
    tgt = vlerp((1.15, 0.78, 0.0), (0.80, 0.86, 0.0), e)
    lift = R(21) * ss(25.1, 26.5, t)
    return dict(pos=pos, tgt=tgt, focal=lerp(56, 66, e), focus=lerp(8.0, 6.6, e),
                aperture=0.8,
                lamps=dict(head=1.0, tail=1.3, interior=1.0),
                exposure=1.36, refl=0.55, samples=2,
                state={BOOTLID: (0, 0, lift)})


def sh_zolly(t, u):
    e = ease_io(u)
    pos = vlerp((-4.00, 0.82, -3.00), (-7.90, 1.05, -5.60), e)
    tgt = (-0.62, 0.68, 0.0)
    d = math.sqrt(sum((p - q) ** 2 for p, q in zip(pos, tgt)))
    # hold the car at a constant size while the lens lengthens: real vertigo
    return dict(pos=pos, tgt=tgt, focal=6.9 * d, focus=d * 0.92,
                aperture=0.7,
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.36, refl=0.55, samples=2,
                state={BOOTLID: (0, 0, R(33))})


def sh_sweep(t, u):
    e = ease_io(u)
    pos = vlerp((5.4, 0.70, 6.6), (4.4, 0.62, 7.4), e)
    tgt = (0.15, 0.66, 0.0)
    az = lerp(R(-115), R(35), ss(30.9, 33.3, t))
    w = 2.3 * ss(30.7, 31.3, t) * (1 - ss(33.1, 33.6, t))
    return dict(pos=pos, tgt=tgt, focal=lerp(58, 64, e), focus=6.5, aperture=0.6,
                lamps=dict(head=1.0, tail=1.0, interior=0.8),
                exposure=1.30, refl=0.6, samples=2,
                state={},
                sweep=(az, w, 2.9))


def sh_finale(t, u):
    e = ease_io(u)
    pos = vlerp((6.4, 1.25, 7.2), (10.6, 3.05, 10.4), e)
    tgt = vlerp((0.15, 0.68, 0.0), (0.10, 0.62, 0.0), e)
    close = 1.0 - ss(34.0, 35.9, t)
    lamp = 1.0 - ss(36.0, 37.1, t)
    return dict(pos=pos, tgt=tgt, focal=lerp(56, 40, e), focus=lerp(7.2, 11.0, e),
                aperture=0.7,
                lamps=dict(head=lamp, tail=lamp, interior=lamp * 0.55),
                exposure=lerp(1.30, 0.95, ss(36.2, 38.6, t)), refl=0.6,
                samples=2,
                state={"Door_RR": (0, -R(56) * close, 0), "Door_FL": (0, R(56) * close, 0),
                       "Door_FR": (0, R(56) * close, 0), "Door_RL": (0, -R(56) * close, 0),
                       BOOTLID: (0, 0, R(21) * close)})


SHOTS = [
    (0.00, 2.40, sh_lamp_macro),
    (2.40, 4.20, sh_whip),
    (4.20, 8.20, sh_reveal),
    (8.20, 11.40, sh_profile),
    (11.40, 15.40, sh_doors),
    (15.40, 18.40, sh_interior),
    (18.40, 21.20, sh_wheel),
    (21.20, 24.40, sh_tail),
    (24.40, 27.60, sh_deck),
    (27.60, 30.60, sh_zolly),
    (30.60, 33.60, sh_sweep),
    (33.60, 40.00, sh_finale),
]
CARD_AT = 37.9          # end card takes over here
SHUTTER = 0.5 / FPS


def shot_at(t):
    for a, b, fn in SHOTS:
        if a <= t < b:
            return fn, (t - a) / (b - a)
    return None, 0.0


# ------------------------------------------------------------------- lamps --
def apply_lamps(scene, lamps):
    base = scene.emis_base
    scene.material[:, 5:8] = base
    for grp, key in ((L_HEAD, "head"), (L_TAIL, "tail"), (L_AMBER, "amber"),
                     (L_INT, "interior")):
        k = float(lamps.get(key, 1.0))
        for m in grp:
            scene.material[m, 5:8] = base[m] * k


# -------------------------------------------------------------------- lens --
def _box1(a, r, axis):
    n = a.shape[axis]
    lo = np.take(a, [0], axis=axis)
    hi = np.take(a, [n - 1], axis=axis)
    pad = np.concatenate([lo] * r + [a] + [hi] * r, axis=axis)
    cs = np.cumsum(pad, axis=axis, dtype=np.float32)
    zero = np.zeros_like(lo)
    cs = np.concatenate([zero, cs], axis=axis)
    s1 = [slice(None)] * a.ndim
    s2 = [slice(None)] * a.ndim
    s1[axis] = slice(2 * r + 1, None)
    s2[axis] = slice(0, n)
    return (cs[tuple(s1)] - cs[tuple(s2)]) * (1.0 / (2 * r + 1))


def blur(img, r):
    if r < 1:
        return img
    t = _box1(img, r, 1)
    return _box1(t, r, 0)


class Lens:
    def __init__(self, w, h):
        self.w, self.h = w, h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        x = (xx - w * 0.5) / (w * 0.5)
        y = (yy - h * 0.5) / (h * 0.5)
        r = np.sqrt(x * x * 0.72 + y * y * 0.90)
        self.vign = np.clip(1.0 - 0.46 * np.clip(r - 0.24, 0, None) ** 1.5, 0, 1)[..., None]
        # chromatic aberration maps: red pushed out, blue pulled in
        cx, cy = w * 0.5, h * 0.5
        self.ca = []
        for k in (1.0018, 0.9982):
            xs = np.clip(((xx - cx) * k + cx).astype(np.int32), 0, w - 1)
            ys = np.clip(((yy - cy) * k + cy).astype(np.int32), 0, h - 1)
            self.ca.append((ys, xs))
        self.rng = np.random.default_rng(11)

    def dof(self, img, depth, focus, aperture):
        if aperture <= 0.02:
            return img
        z = np.maximum(depth, 0.05)
        coc = np.clip(np.abs(z - focus) / z * aperture, 0.0, 1.0)[..., None]
        b3 = blur(img, 3)
        b8 = blur(img, 8)
        b16 = blur(img, 16)
        out = np.where(coc < 0.33, img * (1 - coc * 3.0) + b3 * (coc * 3.0), b3)
        m2 = np.clip((coc - 0.33) / 0.34, 0, 1)
        out = out * (1 - m2) + b8 * m2
        m3 = np.clip((coc - 0.67) / 0.33, 0, 1)
        return out * (1 - m3) + b16 * m3

    def bloom(self, img, thr=0.72, strength=0.55):
        hi = np.clip(img - thr, 0, None)
        s = hi[::4, ::4]
        tight = blur(blur(s, 4), 4)
        wide = blur(blur(blur(s, 9), 9), 9)
        up_t = np.repeat(np.repeat(tight, 4, 0), 4, 1)[: self.h, : self.w]
        up_w = np.repeat(np.repeat(wide, 4, 0), 4, 1)[: self.h, : self.w]
        # halation is warm, like light bleeding through emulsion
        warm = np.array([1.0, 0.62, 0.34], np.float32)
        return (img + up_t * strength + up_w * (up_w * 0.0 + 1.0) * warm *
                (strength * 0.30))

    def finish(self, img, exposure, fade, seed):
        c = np.maximum(img, 0.0) * exposure
        out = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
        np.clip(out, 0.0, 1.0, out=out)
        out = np.power(out, 1.0 / 2.2)
        # split tone: cool shadows, warm highlights
        lum = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        sh = np.clip(1.0 - lum * 3.0, 0, 1)[..., None] * 0.055
        hi = np.clip(lum * 1.6 - 0.55, 0, 1)[..., None] * 0.05
        out = out + np.array([-0.30, 0.02, 0.55], np.float32) * sh
        out = out + np.array([0.55, 0.28, -0.20], np.float32) * hi
        # filmic S-curve, protected blacks
        out = np.clip(out, 0, 1)
        out = out * out * (3.0 - 2.0 * out) * 0.55 + out * 0.45
        out *= self.vign
        out *= fade
        rng = np.random.default_rng(seed & 0xFFFF)
        b = out * 255.0 + rng.normal(0.0, 1.05, out.shape[:2] + (1,))
        b = np.clip(b, 0, 255).astype(np.uint8)
        r = b[..., 0].copy()
        g = b[..., 1]
        bl = b[..., 2].copy()
        outb = np.empty_like(b)
        outb[..., 0] = r
        outb[..., 1] = g
        outb[..., 2] = bl
        ys, xs = self.ca[0]
        outb[..., 0] = b[ys, xs, 0]
        ys, xs = self.ca[1]
        outb[..., 2] = b[ys, xs, 2]
        return outb


def end_card(u, w, h):
    img = Image.new("RGB", (w, h), (3, 5, 6))
    d = ImageDraw.Draw(img)
    a = ss(0.06, 0.5, u) * (1.0 - ss(0.86, 1.0, u))
    k = h / 1080.0
    fp = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    f1 = ImageFont.truetype(fp, max(11, int(78 * k)))
    f2 = ImageFont.truetype(fp, max(7, int(20 * k)))
    col = tuple(int(c * a) for c in (232, 236, 238))
    d.text((w // 2, h // 2 - 30 * k), "REGALIA  L-08", font=f1, fill=col, anchor="mm")
    d.text((w // 2, h // 2 + 52 * k), "designed  ·  modelled  ·  rendered in code",
           font=f2, fill=tuple(int(c * 0.55) for c in col), anchor="mm")
    bw = int(210 * k * a)
    if bw > 1:
        d.line([(w // 2 - bw, h // 2 + 12 * k), (w // 2 + bw, h // 2 + 12 * k)],
               fill=tuple(int(c * 0.45) for c in col), width=max(1, int(k)))
    return np.asarray(img)


# ------------------------------------------------------------------ render --
def render_frame(scene, rd, lens, t, exposure_bias=1.0):
    w, h = lens.w, lens.h
    fh = int(round(h * FH / RH / 2)) * 2
    off = (fh - h) // 2
    if t >= CARD_AT:
        out = np.zeros((fh, w, 3), np.uint8)
        out[off:off + h] = end_card((t - CARD_AT) / 2.1, w, h)
        return out
    fn, u = shot_at(t)
    if fn is None:
        return np.zeros((fh, w, 3), np.uint8)
    spec = fn(t, u)
    n = int(spec.get("samples", 2))
    acc = None
    depth = None
    for s in range(n):
        ts = t + (s + 0.5) / n * SHUTTER - SHUTTER * 0.5
        f2, u2 = shot_at(ts)
        sp = f2(ts, u2) if f2 is not None else spec
        apply_lamps(scene, sp["lamps"])
        soft = light_rig(sp.get("sweep"))
        img, dep, _ = rd.render(scene, sp["pos"], sp["tgt"], focal=sp["focal"],
                                state=sp["state"], refl=sp.get("refl", 0.5),
                                soft=soft)
        acc = img if acc is None else acc + img
        depth = dep
    img = acc / n
    img = lens.dof(img, depth, spec["focus"], spec.get("aperture", 0.6))
    img = lens.bloom(img)
    fade = min(1.0, ss(0.0, 1.1, t)) * (1.0 - ss(37.2, 37.9, t))
    rgb = lens.finish(img, spec["exposure"] * exposure_bias, fade, int(t * 1000))
    out = np.zeros((fh, w, 3), np.uint8)
    out[off:off + h] = rgb
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    step = 1
    if "--scale" in args:
        i = args.index("--scale")
        del args[i:i + 2]
    if "--step" in args:
        i = args.index("--step")
        step = int(args[i + 1])
        del args[i:i + 2]
    out_mp4 = None
    if "--out" in args:
        i = args.index("--out")
        out_mp4 = args[i + 1]
        del args[i:i + 2]
    no_audio = "--silent" in args
    if no_audio:
        args.remove("--silent")
    scale = 1.0
    if "--scale" in args:
        scale = float(args[args.index("--scale") + 1])
    w, h = int(RW * scale) // 2 * 2, int(RH * scale) // 2 * 2
    scene = S3.Scene()
    scene.emis_base = scene.material[:, 5:8].copy()
    rd = S3.Renderer(w, h)
    lens = Lens(w, h)

    if "--still" in args:
        for t in args[args.index("--still") + 1:]:
            tf = float(t)
            t0 = time.time()
            rgb = render_frame(scene, rd, lens, tf)
            p = os.path.join(OUT, f"still_{tf:05.1f}{'' if scale == 1.0 else '_sm'}.png")
            Image.fromarray(rgb).save(p)
            print(f"{p}  {time.time() - t0:.1f}s")
        return

    a, b = 0.0, DUR
    if "--range" in args:
        i = args.index("--range")
        a, b = float(args[i + 1]), float(args[i + 2])
    n0, n1 = int(round(a * FPS)), int(round(b * FPS))
    total = n1 - n0
    fh = int(round(h * FH / RH / 2)) * 2
    path = out_mp4 or os.path.join(HERE, "regalia_3d.mp4" if scale == 1.0 else "out/preview.mp4")
    if no_audio:
        wav = None

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    wav = os.path.join(OUT, "score3d.wav")
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{fh}",
           "-r", str(FPS // step), "-i", "pipe:0"]
    if os.path.exists(wav):
        cmd += ["-ss", f"{a:.3f}", "-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "18" if scale == 1.0 else "26",
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-tune", "film",
            "-movflags", "+faststart", "-g", str(FPS * 2)]
    if os.path.exists(wav):
        cmd += ["-c:a", "aac", "-b:a", "224k", "-shortest"]
    cmd += [path]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n0, n1, step):
        proc.stdin.write(render_frame(scene, rd, lens, i / FPS).tobytes())
        if (i - n0) % (24 * step) == 0:
            rate = (i - n0 + 1) / step / max(time.time() - t0, 1e-6)
            print(f"  {(i - n0) // step + 1}/{total // step}  {rate:4.2f} fps  "
                  f"eta {(n1 - i - 1) / max(rate, 1e-9) / 60:4.1f} min", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"wrote {path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
