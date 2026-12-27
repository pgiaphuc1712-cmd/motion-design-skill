"""
Tiny SDF-based 2D motion-graphics renderer.

Everything is drawn into a float32 HxWx3 sRGB-ish canvas in the 0..1 range.
Shapes are signed-distance fields evaluated only inside their bounding box,
which keeps 1080p frames cheap and edges perfectly antialiased.

The renderer intentionally has no 3D, no GPU and no browser: just numpy,
Pillow (text) and ffmpeg (encoding).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 30
DURATION = 60.0

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# ---------------------------------------------------------------- palette ---
INK = np.array([0.027, 0.027, 0.039], np.float32)      # deep near-black
INK2 = np.array([0.055, 0.063, 0.086], np.float32)
PAPER = np.array([0.949, 0.941, 0.918], np.float32)    # warm off-white
AMBER = np.array([1.000, 0.706, 0.302], np.float32)
CYAN = np.array([0.290, 0.910, 0.855], np.float32)
VIOLET = np.array([0.580, 0.500, 1.000], np.float32)
ROSE = np.array([1.000, 0.451, 0.529], np.float32)
MUTED = np.array([0.55, 0.56, 0.62], np.float32)


# ------------------------------------------------------------------ math ----
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_linear(t):
    return t


def ease_out_quad(t):
    return 1 - (1 - t) ** 2


def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def ease_out_quint(t):
    return 1 - (1 - t) ** 5


def ease_out_expo(t):
    if t >= 1.0:
        return 1.0
    return 1 - 2 ** (-10 * t)


def ease_in_cubic(t):
    return t ** 3


def ease_in_out_cubic(t):
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_in_out_sine(t):
    return -(math.cos(math.pi * t) - 1) / 2


def ease_out_back(t, s=1.70158):
    t -= 1
    return t * t * ((s + 1) * t + s) + 1


def ease_out_elastic(t, period=0.32):
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    return 2 ** (-10 * t) * math.sin((t - period / 4) * (2 * math.pi) / period) + 1


def spring(t, zeta=0.55, omega=14.0):
    """Unit step response of a damped spring (0 -> 1), normalised to settle at 1."""
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    wd = omega * math.sqrt(max(1 - zeta * zeta, 0.0))
    env = math.exp(-zeta * omega * t)
    return 1 - env * (math.cos(wd * t) + (zeta * omega / wd) * math.sin(wd * t))


EASES = {
    "linear": ease_linear,
    "out_quad": ease_out_quad,
    "out_cubic": ease_out_cubic,
    "out_quint": ease_out_quint,
    "out_expo": ease_out_expo,
    "in_cubic": ease_in_cubic,
    "in_out_cubic": ease_in_out_cubic,
    "in_out_sine": ease_in_out_sine,
    "out_back": ease_out_back,
    "out_elastic": ease_out_elastic,
    "spring": spring,
}


def at(t, start, dur, ease="out_cubic"):
    """Normalised, eased progress of an interval (clamped 0..1)."""
    if dur <= 0:
        return 1.0 if t >= start else 0.0
    p = clamp((t - start) / dur)
    return EASES[ease](p)


def pulse(t, period, sharp=6.0):
    """0..1 attack/decay pulse repeating every `period` seconds."""
    ph = (t % period) / period
    return math.exp(-sharp * ph)


# ----------------------------------------------------------------- canvas ---
class Canvas:
    def __init__(self, w=W, h=H):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.X = xx
        self.Y = yy
        # static radial vignette
        cx, cy = w * 0.5, h * 0.5
        r = np.sqrt(((xx - cx) / (w * 0.62)) ** 2 + ((yy - cy) / (h * 0.72)) ** 2)
        self.vignette = np.clip(1.02 - 0.34 * np.clip(r - 0.45, 0, None) ** 1.7, 0.35, 1.0).astype(np.float32)
        # low-res coordinate grids used by cheap background gradients
        lw, lh = 32, 18
        self.lx = (np.arange(lw, dtype=np.float32) + 0.5) / lw * w
        self.ly = (np.arange(lh, dtype=np.float32) + 0.5) / lh * h
        self.LX, self.LY = np.meshgrid(self.lx, self.ly)

    # -- filling ------------------------------------------------------------
    def fill(self, color):
        self.rgb[:] = color

    def _slice(self, x0, y0, x1, y1):
        x0 = max(int(math.floor(x0)), 0)
        y0 = max(int(math.floor(y0)), 0)
        x1 = min(int(math.ceil(x1)), self.w)
        y1 = min(int(math.ceil(y1)), self.h)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def _grid(self, box):
        x0, y0, x1, y1 = box
        return self.X[y0:y1, x0:x1], self.Y[y0:y1, x0:x1]

    def _blend(self, box, alpha, color, mode="over"):
        if alpha is None:
            return
        x0, y0, x1, y1 = box
        a = alpha[:, :, None]
        dst = self.rgb[y0:y1, x0:x1]
        if mode == "add":
            np.add(dst, a * np.asarray(color, np.float32), out=dst)
        elif mode == "screen":
            src = a * np.asarray(color, np.float32)
            np.add(dst, src * (1.0 - dst), out=dst)
        else:
            np.multiply(dst, 1.0 - a, out=dst)
            np.add(dst, a * np.asarray(color, np.float32), out=dst)

    # -- background ---------------------------------------------------------
    def background(self, t=0.0, top=None, bottom=None, glow_center=None,
                   glow_color=None, glow_strength=0.0, glow_radius=1.0):
        top = INK if top is None else np.asarray(top, np.float32)
        bottom = INK2 if bottom is None else np.asarray(bottom, np.float32)
        lw, lh = 96, 54
        gx = (np.arange(lw) + 0.5) / lw * self.w
        gy = (np.arange(lh) + 0.5) / lh * self.h
        GX, GY = np.meshgrid(gx, gy)
        g = (GY / self.h).astype(np.float32)
        low = top[None, None, :] * (1 - g[:, :, None]) + bottom[None, None, :] * g[:, :, None]
        if glow_center is not None and glow_strength > 0.001:
            cx, cy = glow_center
            d = np.sqrt((GX - cx) ** 2 + (GY - cy) ** 2) / (self.w * 0.55 * glow_radius)
            fall = np.exp(-d * d * 2.2)[:, :, None]
            low = low + fall * np.asarray(glow_color if glow_color is not None else AMBER,
                                          np.float32) * glow_strength
        img = Image.fromarray(np.clip(low * 255, 0, 255).astype(np.uint8)).resize(
            (self.w, self.h), Image.BICUBIC)
        self.rgb = np.asarray(img, np.float32) / 255.0

    # -- primitives ---------------------------------------------------------
    def circle(self, cx, cy, r, color, alpha=1.0, soft=1.2, mode="over", glow=0.0):
        if r <= 0 or alpha <= 0:
            return
        m = r + soft * 3 + glow * 4 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        d = np.sqrt(X * X + Y * Y) - r
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        if glow > 0:
            g = np.exp(np.clip(d, -40, 0) / (r * 0.5 + 18) * glow)
            g[d > 0] = np.exp(-d[d > 0] / (r * 0.32 + 14) * glow)
            a = np.clip(a + g * alpha * 0.55, 0, 1)
        self._blend(box, a.astype(np.float32), color, mode)

    def ring(self, cx, cy, r, thickness, color, alpha=1.0, soft=1.2, mode="over"):
        if r <= 0 or alpha <= 0:
            return
        m = r + thickness + soft * 3 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        d = np.abs(np.sqrt(X * X + Y * Y) - r) - thickness * 0.5
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        self._blend(box, a.astype(np.float32), color, mode)

    def rounded_rect(self, cx, cy, hw, hh, radius, color, alpha=1.0, soft=1.2,
                     mode="over", angle=0.0, glow=0.0):
        if hw <= 0 or hh <= 0 or alpha <= 0:
            return
        radius = min(radius, min(hw, hh))
        m = max(hw, hh) + soft * 3 + glow * 60 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        if angle:
            c, s = math.cos(-angle), math.sin(-angle)
            X, Y = X * c - Y * s, X * s + Y * c
        qx = np.abs(X) - (hw - radius)
        qy = np.abs(Y) - (hh - radius)
        d = (np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
             + np.minimum(np.maximum(qx, qy), 0) - radius)
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        if glow > 0:
            g = np.exp(-np.maximum(d, 0) / (glow * 46 + 6))
            a = np.clip(a + g * alpha * 0.5, 0, 1)
        self._blend(box, a.astype(np.float32), color, mode)

    def triangle(self, cx, cy, r, color, alpha=1.0, soft=1.2, mode="over", angle=0.0):
        if r <= 0 or alpha <= 0:
            return
        m = r * 1.3 + soft * 3 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        if angle:
            c, s = math.cos(angle), math.sin(angle)
            X, Y = X * c - Y * s, X * s + Y * c
        a1 = -0.5 * Y - 0.4330127 * X + r * 0.5
        a2 = 0.5 * Y - 0.4330127 * X + r * 0.5
        a3 = 0.8660254 * X + r * 0.5
        d = np.maximum(np.maximum(a1, a2), a3)
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        self._blend(box, a.astype(np.float32), color, mode)

    def ball(self, cx, cy, rx, ry, color, alpha=1.0, spec=0.42, rim=0.0,
             rim_color=None, mode="over"):
        """Ellipse with a soft directional light: reads as a solid, weighted body."""
        if rx <= 0.4 or ry <= 0.4 or alpha <= 0:
            return
        m = max(rx, ry) + 5
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = (self.X[y0:y1, x0:x1] - cx) / rx
        Y = (self.Y[y0:y1, x0:x1] - cy) / ry
        r2 = X * X + Y * Y
        norm = np.sqrt(np.maximum(r2, 1e-9))
        d = (norm - 1.0) * min(rx, ry)
        aa = np.clip(0.5 - d, 0.0, 1.0) * alpha
        shade = 0.66 + 0.44 * (1.0 - np.clip(norm, 0, 1)) ** 0.9
        col = np.asarray(color, np.float32)[None, None, :] * shade[:, :, None]
        if spec > 0:
            sp = np.exp(-(((X + 0.36) / 0.46) ** 2 + ((Y + 0.40) / 0.50) ** 2) * 1.9)
            col = col + sp[:, :, None] * spec * np.array([1.0, 0.97, 0.90], np.float32)
        if rim > 0:
            rc = np.asarray(rim_color if rim_color is not None else color, np.float32)
            edge = np.exp(-((1.0 - np.clip(norm, 0, 1)) / 0.055) ** 2) * rim
            col = col + edge[:, :, None] * rc
        self._blend(box, aa.astype(np.float32), np.clip(col, 0, 2.0), mode)

    def ellipse_ring(self, cx, cy, rx, ry, thickness, color, alpha=1.0, soft=1.2,
                     mode="over"):
        """Squashed ring — ground shockwaves read better as flat ellipses."""
        if rx <= 0.5 or ry <= 0.5 or alpha <= 0:
            return
        m = max(rx, ry) + thickness + soft * 3 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = (self.X[y0:y1, x0:x1] - cx) / rx
        Y = (self.Y[y0:y1, x0:x1] - cy) / ry
        d = (np.sqrt(X * X + Y * Y) - 1.0) * min(rx, ry)
        a = np.clip(0.5 - np.abs(d) / max(thickness, 1e-3), 0.0, 1.0) * alpha
        self._blend(box, a.astype(np.float32), color, mode)

    def arc_ring(self, cx, cy, r, thickness, a0, a1, color, alpha=1.0, soft=1.4,
                 mode="over"):
        """Antialiased thick arc with smooth caps (used for the mark)."""
        if r <= 1 or alpha <= 0 or a1 <= a0:
            return
        m = r + thickness + soft * 3 + 2
        box = self._slice(cx - m, cy - m, cx + m, cy + m)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - cx
        Y = self.Y[y0:y1, x0:x1] - cy
        rad = np.sqrt(X * X + Y * Y)
        d = np.abs(rad - r) - thickness * 0.5
        ang = np.arctan2(Y, X)
        centre = 0.5 * (a0 + a1)
        half = 0.5 * (a1 - a0)
        diff = (ang - centre + math.pi) % math.tau - math.pi
        inner = np.maximum(np.abs(diff) - half, 0.0)
        d = np.maximum(d, inner * r)
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        self._blend(box, a.astype(np.float32), color, mode)

    def dashed(self, x1, y1, x2, y2, width, color, alpha=1.0, dash=14, gap=12,
               progress=1.0, mode="over"):
        """Dashed straight segment, optionally drawn on up to `progress`."""
        vx, vy = x2 - x1, y2 - y1
        L = math.hypot(vx, vy)
        if L < 1 or alpha <= 0:
            return
        ux, uy = vx / L, vy / L
        s = 0.0
        Lp = L * progress
        while s < Lp:
            e = min(s + dash, Lp)
            self.line(x1 + ux * s, y1 + uy * s, x1 + ux * e, y1 + uy * e,
                      width, color, alpha, 1.0, mode)
            s += dash + gap

    def line(self, x1, y1, x2, y2, width, color, alpha=1.0, soft=1.2, mode="over"):
        if alpha <= 0:
            return
        pad = width + soft * 3 + 2
        box = self._slice(min(x1, x2) - pad, min(y1, y2) - pad,
                          max(x1, x2) + pad, max(y1, y2) + pad)
        if box is None:
            return
        bx0, by0, bx1, by1 = box
        PX = self.X[by0:by1, bx0:bx1]
        PY = self.Y[by0:by1, bx0:bx1]
        vx, vy = x2 - x1, y2 - y1
        L2 = vx * vx + vy * vy
        if L2 < 1e-6:
            return
        tt = np.clip(((PX - x1) * vx + (PY - y1) * vy) / L2, 0, 1)
        dx = PX - (x1 + tt * vx)
        dy = PY - (y1 + tt * vy)
        d = np.sqrt(dx * dx + dy * dy) - width * 0.5
        a = np.clip(0.5 - d / max(soft, 1e-3), 0.0, 1.0) * alpha
        self._blend(box, a.astype(np.float32), color, mode)

    def arc(self, cx, cy, r, a0, a1, width, color, alpha=1.0, soft=1.2, mode="over"):
        """Polyline approximation of an arc (used for curve drawings)."""
        n = max(2, int(abs(a1 - a0) * r / 6) + 2)
        pts = [(cx + r * math.cos(a0 + (a1 - a0) * i / n),
                cy + r * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
        for i in range(n):
            self.line(*pts[i], *pts[i + 1], width, color, alpha, soft, mode)

    def polyline(self, pts, width, color, alpha=1.0, soft=1.2, mode="over"):
        for i in range(len(pts) - 1):
            self.line(*pts[i], *pts[i + 1], width, color, alpha, soft, mode)

    def glow_point(self, x, y, radius, color, alpha=1.0):
        """Additive soft light blob."""
        if radius <= 0 or alpha <= 0:
            return
        box = self._slice(x - radius * 2.2, y - radius * 2.2, x + radius * 2.2, y + radius * 2.2)
        if box is None:
            return
        x0, y0, x1, y1 = box
        X = self.X[y0:y1, x0:x1] - x
        Y = self.Y[y0:y1, x0:x1] - y
        d2 = (X * X + Y * Y) / (radius * radius)
        a = np.exp(-d2 * 1.6) * alpha
        self._blend(box, a.astype(np.float32), color, "add")

    # -- images -------------------------------------------------------------
    def img_paste(self, pil, x, y, w, h, alpha=1.0, crop=None, mode="over",
                  resample=None, mask=None, blur=0.0):
        """Draw a PIL image into the frame with optional crop, mask and blur."""
        if alpha <= 0 or w <= 1 or h <= 1:
            return
        from PIL import Image as _I
        src = pil if crop is None else pil.crop(tuple(int(round(c)) for c in crop))
        r = resample or _I.BICUBIC
        small = src.resize((max(1, int(round(w))), max(1, int(round(h)))), r)
        if blur > 0:
            from PIL import ImageFilter
            small = small.filter(ImageFilter.GaussianBlur(blur))
        arr = np.asarray(small, np.float32) / 255.0
        if mask is not None:
            m = mask if isinstance(mask, np.ndarray) else mask(arr.shape[0], arr.shape[1])
            if m.shape[:2] != arr.shape[:2]:
                m = np.asarray(_I.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize(
                    (arr.shape[1], arr.shape[0]), _I.NEAREST), np.float32) / 255.0
            m = m[:, :, None] if m.ndim == 2 else m
            self._put(arr, x, y, (alpha * m), mode)
        else:
            self._put(arr, x, y, alpha, mode)

    def _put(self, arr, x, y, alpha, mode="over"):
        h, w = arr.shape[:2]
        x, y = int(round(x)), int(round(y))
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, self.w), min(y + h, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        sub = arr[y0 - y:y1 - y, x0 - x:x1 - x]
        a = alpha if isinstance(alpha, np.ndarray) else None
        if a is not None:
            a = a[y0 - y:y1 - y, x0 - x:x1 - x]
            if a.ndim == 2:
                a = a[:, :, None]
        else:
            a = float(alpha)
        dst = self.rgb[y0:y1, x0:x1]
        if mode == "add":
            np.add(dst, sub * a, out=dst)
        elif mode == "screen":
            np.add(dst, sub * a * (1.0 - dst), out=dst)
        elif mode == "multiply":
            np.multiply(dst, 1.0 - (1.0 - sub) * a, out=dst)
        else:
            np.multiply(dst, 1.0 - a, out=dst)
            np.add(dst, sub * a, out=dst)

    def grade(self, shadow_tint=(0.03, 0.09, 0.10), high_tint=(1.03, 0.98, 0.90),
              contrast=1.06, lift=0.004, saturation=1.02):
        """Simple film grade: teal shadows, warm highlights, gentle S-curve."""
        rgb = self.rgb
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        l3 = lum[:, :, None]
        # tint shadows and highlights
        lo = np.asarray(shadow_tint, np.float32)[None, None, :]
        hi = np.asarray(high_tint, np.float32)[None, None, :]
        rgb *= (lo * (1.0 - l3) + hi * l3)
        # saturation
        if saturation != 1.0:
            g = rgb.mean(axis=2, keepdims=True)
            rgb *= 1.0
            rgb += (rgb - g) * (saturation - 1.0)
        # contrast S-curve around 0.42
        rgb += lift
        rgb -= 0.42
        rgb *= contrast
        rgb += 0.42
        np.clip(rgb, 0.0, 1.6, out=rgb)

    # -- text ---------------------------------------------------------------
    def text(self, s, x, y, size, color, alpha=1.0, tracking=0.0, font=FONT_BOLD,
             align="left", baseline="center", mode="over", scale=1.0):
        if alpha <= 0 or not s:
            return
        mask = _text_mask(s, font, int(round(size)), tracking)
        if scale != 1.0:
            hh, ww = mask.shape
            nw, nh = max(1, int(ww * scale)), max(1, int(hh * scale))
            mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (nw, nh), Image.LANCZOS), np.float32) / 255.0
        mh, mw = mask.shape
        if align == "center":
            x -= mw / 2
        elif align == "right":
            x -= mw
        if baseline == "center":
            y -= mh / 2
        elif baseline == "bottom":
            y -= mh
        ox, oy = int(round(x)), int(round(y))
        box = self._slice(ox, oy, ox + mw, oy + mh)
        if box is None:
            return
        bx0, by0, bx1, by1 = box
        sub = mask[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox]
        self._blend(box, (sub * alpha).astype(np.float32), color, mode)

    def text_width(self, s, size, tracking=0.0, font=FONT_BOLD):
        return _text_mask(s, font, int(round(size)), tracking).shape[1]

    # -- finishing ----------------------------------------------------------
    def grain(self, amount=0.02, seed=0):
        rng = np.random.default_rng(seed)
        n = rng.standard_normal((self.h // 2, self.w // 2)).astype(np.float32)
        n = np.repeat(np.repeat(n, 2, axis=0), 2, axis=1)
        self.rgb += (n * amount)[:, :, None]

    def vignette_pass(self, strength=1.0):
        v = (1.0 - strength) + strength * self.vignette
        self.rgb *= v[:, :, None]

    def scanlines(self, alpha=0.02, period=4):
        rows = np.where((np.arange(self.h) % period) < 1, -alpha, alpha * 0.35).astype(np.float32)
        self.rgb += rows[:, None, None]

    def shake(self, dx, dy):
        if not dx and not dy:
            return
        out = np.empty_like(self.rgb)
        src = self.rgb
        x0, y0 = int(round(dx)), int(round(dy))
        out[:] = src
        if x0 > 0:
            out[:, x0:] = src[:, :-x0]
        elif x0 < 0:
            out[:, :x0] = src[:, -x0:]
        tmp = out.copy()
        if y0 > 0:
            out[y0:, :] = tmp[:-y0, :]
        elif y0 < 0:
            out[:y0, :] = tmp[-y0:, :]
        self.rgb = out

    def finish(self, exposure=1.0, bloom=None):
        if bloom is not None:
            self.rgb += bloom
        img = np.clip(self.rgb * exposure, 0, 1)
        # filmic shoulder keeps highlights from clipping harshly
        img = img * (1.0 + 0.12 * img) / (1.0 + 0.12 * img + 1e-6)
        return (np.clip(img, 0, 1) ** (1 / 1.02) * 255).astype(np.uint8)


@lru_cache(maxsize=512)
def _text_mask(s, font_path, size, tracking):
    font = ImageFont.truetype(font_path, size)
    pad = max(4, size // 6)
    if tracking:
        gap = int(round(size * tracking))
        widths = []
        for ch in s:
            widths.append(font.getbbox(ch)[2] if ch != " " else int(size * 0.32))
        total = sum(widths) + gap * max(len(s) - 1, 0)
        img = Image.new("L", (max(total, 1) + pad * 2, int(size * 2.2) + pad * 2), 0)
        d = ImageDraw.Draw(img)
        x = pad
        for ch, w in zip(s, widths):
            if ch != " ":
                d.text((x, pad), ch, font=font, fill=255)
            x += w + gap
    else:
        bbox = font.getbbox(s)
        img = Image.new("L", (max(bbox[2] - bbox[0], 1) + pad * 2, bbox[3] + pad * 2), 0)
        d = ImageDraw.Draw(img)
        d.text((pad - bbox[0], pad), s, font=font, fill=255)
    # crop to ink
    arr = np.asarray(img, np.float32) / 255.0
    cols = np.where(arr.max(axis=0) > 0.02)[0]
    rows = np.where(arr.max(axis=1) > 0.02)[0]
    if len(cols) and len(rows):
        arr = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return arr.astype(np.float32)


def save_png(rgb_uint8, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(rgb_uint8).save(path, optimize=True)
