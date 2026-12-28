"""REGALIA L-08 — the Grand Tour.

The car drives the coastal road borrowed from the Grand Tour world: 311 chunks
of terrain, road, town and trees decoded out of the viewer's meshopt buffers,
lit by a low sun with distance haze and a sea plane at y=0. The camera is
car-to-car — chase, side, low, drone — on a 2.0 m sampled racing line.

    python tour.py --still 4.0 9.0
    python tour.py --all
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import raster as R
import scene3d as S3
import film3d as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CACHE = os.path.join(HERE, "assets", "world_cache.npz")

RW, RH = 1920, 804
FW, FH = 1920, 1080
FPS = 24
DUR = 30.0

DS = 2.0002          # track sample spacing, metres
WORLD_MAT = 0
SEA_MAT = 1

RAD = math.radians


# ------------------------------------------------------------------ world --
class World:
    def __init__(self):
        z = np.load(CACHE)
        self.pos = z["pos"]
        self.nrm = z["nrm"]
        self.alb = z["alb"].astype(np.float32) / 255.0
        self.tri = z["tri"]
        self.track = z["track"].astype(np.float64)
        self.clo = z["chunk_lo"]
        self.chi = z["chunk_hi"]
        self.ct0 = z["chunk_t0"]
        self.ct1 = z["chunk_t1"]
        self.ckind = z["chunk_kind"]
        vkind = np.zeros(len(self.pos), np.int32)
        for c in range(len(self.ct0)):
            v = np.unique(self.tri[self.ct0[c]:self.ct1[c]])
            vkind[v] = self.ckind[c]
        self.vkind = vkind
        self.uv = z["uv"]
        self.tint = z["tint"]
        self.ccen = (self.clo + self.chi) * 0.5
        self.crad = np.linalg.norm(self.chi - self.clo, axis=1) * 0.5

        # sea: four corners we move under the camera every frame
        W = __import__("world")
        self.alb = W.albedo_rules(self.pos, self.nrm, self.uv, self.tint, self.vkind)
        nv = len(self.pos)
        self.sea_v = np.arange(nv, nv + 4)
        self.pos = np.concatenate([self.pos, np.zeros((4, 3), np.float32)])
        self.nrm = np.concatenate([self.nrm, np.tile(np.float32([0, 1, 0]), (4, 1))])
        self.alb = np.concatenate([self.alb, np.zeros((4, 3), np.float32)])
        self.tri = np.concatenate([self.tri, np.array([[nv, nv + 1, nv + 2],
                                                       [nv, nv + 2, nv + 3]], np.int32)])
        self.sea_t0 = len(self.tri) - 2
        self.tmat = np.zeros(len(self.tri), np.int32)
        self.tmat[self.sea_t0:] = SEA_MAT

    # -- road ------------------------------------------------------------
    def at(self, s):
        """Position, heading and up at arc length s (metres)."""
        n = len(self.track) - 1
        u = min(max(s / DS, 0.0), n - 1.001)
        i = int(u)
        f = u - i
        p0, p1 = self.track[i], self.track[i + 1]
        p = p0[:3] * (1 - f) + p1[:3] * f
        j = min(i + 4, n)
        k = max(i - 2, 0)
        h = self.track[j, :3] - self.track[k, :3]
        h[1] = 0.0
        h /= np.linalg.norm(h) + 1e-9
        return p, h

    def frame(self, s):
        p, h = self.at(s)
        right = np.array([-h[2], 0.0, h[0]])
        return p, h, right

    # -- culling ---------------------------------------------------------
    def select(self, cam, view, radius, fwd_only=True):
        d = self.ccen - cam
        dist = np.linalg.norm(d, axis=1)
        keep = dist < radius + self.crad
        if fwd_only:
            dot = d @ view
            keep &= dot > -(self.crad + 30.0)
        idx = np.nonzero(keep)[0]
        if not len(idx):
            return np.zeros(0, np.int64)
        return np.concatenate([np.arange(self.ct0[c], self.ct1[c]) for c in idx])

    def move_sea(self, cam):
        y = 0.0
        e = 7000.0
        self.pos[self.sea_v] = np.array([
            [cam[0] - e, y, cam[2] - e], [cam[0] + e, y, cam[2] - e],
            [cam[0] + e, y, cam[2] + e], [cam[0] - e, y, cam[2] + e]], np.float32)


# ------------------------------------------------------------------ camera --
def basis(pos, target):
    return S3.camera_basis(np.asarray(pos, np.float32), np.asarray(target, np.float32))


def place(v, n, pos, heading, pitch=0.0, roll=0.0):
    """Rigid-transform the car: model front is -X, up is +Y."""
    th = math.atan2(heading[2], -heading[0])
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # yaw about +Y, then pitch about the car's right axis
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    M = (Ry @ Rx).astype(np.float32)
    p = np.asarray(pos, np.float32)
    return v @ M.T + p, n @ M.T


# ------------------------------------------------------------------- shots --
def car_pose(world, s):
    p, h = world.at(s)
    j = min(int(s / DS) + 6, len(world.track) - 1)
    pitch = math.atan2(world.track[j, 1] - p[1], 12.0)
    return p, h, pitch


def car_state(world, t, speed=26.0, s0=0.0):
    return car_pose(world, s0 + speed * t)


def _h(t):
    return min(1.0, max(0.0, t))


def cam_chase(world, t, speed, s0, u=0.0, focal=45):
    """Low tracking shot from behind, easing back and up."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    back = 6.6 + 15.4 * _h(u) ** 1.4
    up = 1.0 + 9.0 * _h(u) ** 1.7
    pos = p - h * back + np.array([0, up, 0]) + right * (0.4 * _h(u))
    tgt = p + h * (7.0 - 2.0 * u) + np.array([0, 0.75 + 0.3 * u, 0])
    return pos, tgt, focal, p, h, pitch


def cam_side(world, t, speed, s0, u=0.0, focal=52):
    """Camera car running alongside, closing slowly."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    dist = 9.4 - 2.2 * _h(u)
    pos = p + right * dist + np.array([0, 1.02 + 0.16 * u, 0])
    tgt = p + h * (0.5 + 0.5 * u) + np.array([0, 0.74, 0])
    return pos, tgt, focal, p, h, pitch


def cam_front(world, t, speed, s0, u=0.0, focal=64, up=1.18, side=3.1,
              near=13.0, far=8.0):
    """Car comes at us, we trail backwards."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    dist = near - (near - far) * _h(u)
    pos = p + h * dist + right * (side - 1.0 * u) + np.array([0, up, 0])
    tgt = p + np.array([0, 0.80, 0])
    return pos, tgt, focal, p, h, pitch


def cam_detail(world, t, speed, s0, u=0.0, focal=88):
    """Front wheel and flank, very shallow, camera skimming the tarmac."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    pos = p + h * (4.2 - 1.4 * u) + right * (2.55 - 0.45 * u) + np.array([0, 0.66, 0])
    tgt = p + h * (0.4 - 0.25 * u) + np.array([0, 0.50, 0])
    return pos, tgt, focal, p, h, pitch


def cam_drone(world, t, speed, s0, u=0.0, focal=38):
    """Airborne, drifting down and in over the car."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    back = 27.0 - 9.0 * _h(u)
    up = 20.0 - 7.5 * _h(u)
    side = 17.0 - 6.0 * _h(u)
    pos = p - h * back + right * side + np.array([0, up, 0])
    tgt = p + h * (8.0 + 6.0 * u) + np.array([0, 1.0, 0])
    return pos, tgt, focal, p, h, pitch


def cam_pass(world, t, speed, s0, u=0.0, focal=52, side=8.2, up=1.30, s_mid=0.0):
    """Fixed camera at the roadside, panning with the car as it sweeps past."""
    p, h, pitch = car_state(world, t, speed, s0)
    pm, hm, _ = car_pose(world, s_mid)
    right = np.array([-hm[2], 0.0, hm[0]])
    pos = pm + right * side + np.array([0, up, 0])
    tgt = p + np.array([0, 0.72, 0]) + h * 0.4 * (1.0 - 2.0 * u)
    return pos, tgt, focal, p, h, pitch


def cam_crane(world, t, speed, s0, u=0.0, focal=44):
    """On the viaduct, beside the road and dropping to the deck."""
    p, h, pitch = car_state(world, t, speed, s0)
    right = np.array([-h[2], 0.0, h[0]])
    pos = p + right * (15.0 - 5.0 * _h(u)) + h * (6.5 - 4.5 * _h(u)) \
        + np.array([0, 5.4 - 3.8 * _h(u), 0])
    tgt = p + h * 1.2 + np.array([0, 0.95, 0])
    return pos, tgt, focal, p, h, pitch


# -------------------------------------------------------------------- sky --
SKY_TOP = np.array([0.085, 0.150, 0.300], np.float32)
SKY_HOR = np.array([0.72, 0.55, 0.40], np.float32)
FOG_C = np.array([0.50, 0.45, 0.42], np.float32)
FOG_D = 1.0 / 4400.0
SUN = np.array([-0.62, 0.15, 0.77], np.float32)
SUN = SUN / np.linalg.norm(SUN)


def rig(view_r, view_u, view_f):
    """Sun, sky fill and bounce, expressed in view space like scene3d wants."""
    M = np.stack([view_r, view_u, -view_f]).astype(np.float32)
    sun = M @ SUN
    sky = M @ np.array([0.10, 1.0, 0.05], np.float32)
    bounce = M @ np.array([0.0, -0.85, 0.35], np.float32)
    sky /= np.linalg.norm(sky)
    bounce /= np.linalg.norm(bounce)
    ld = np.stack([sun, sky, bounce]).astype(np.float32)
    lc = np.array([[3.05, 2.05, 1.12],
                   [0.30, 0.40, 0.62],
                   [0.15, 0.13, 0.11]], np.float32)
    return ld, lc


SOFT = np.array([
    [-0.62, 0.15, 0.77, 3.4, 3.30, 2.05, 1.05, 14.0],   # the sun as a softbox
    [0.10, 1.00, 0.05, 2.2, 0.64, 0.82, 1.20, 3.0],     # sky dome
    [0.00, -0.85, 0.35, 0.9, 0.20, 0.19, 0.17, 3.0],    # ground bounce
    [0.62, 0.30, -0.72, 2.4, 0.62, 0.38, 0.24, 5.0],    # haze behind
], np.float32)


def contact_mask(cpos, f, r, u, fpx, W, H, cp, ch, right, strength=0.55):
    """A soft ellipse under the tyres: without it the car floats."""
    def proj(p):
        d = np.asarray(p, np.float32) - cpos
        z = float(d @ f)
        if z < 0.3:
            return None
        return (W * 0.5 + fpx * float(d @ r) / z, H * 0.5 - fpx * float(d @ u) / z)

    off = np.array([0, 0.04, 0])
    cc = proj(cp + off)
    cx = proj(cp + right * 1.30 + off)
    cx2 = proj(cp - right * 1.30 + off)
    cz = proj(cp + ch * 3.10 + off)
    cz2 = proj(cp - ch * 3.10 + off)
    if None in (cc, cx, cz, cx2, cz2):
        return None
    half_l = max(abs(cz[0] - cz2[0]), abs(cz[1] - cz2[1])) * 0.5 + 1.0
    half_w = max(abs(cx[0] - cx2[0]), abs(cx[1] - cx2[1])) * 0.5 + 1.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = ((xx - cc[0]) / half_w) ** 2 + ((yy - cc[1]) / half_l) ** 2
    return ((1.0 - strength * np.exp(-rr * 2.2))
            * (1.0 - strength * 0.5 * np.exp(-rr * 8.0))).astype(np.float32)


def render_world(rd, world, scene, campos, camtgt, focal, s_car, speed, s0,
                 aperture=0.0, radius=900.0, gain=1.0, refl=0.0):
    t0 = time.time()
    W, H = rd.W, rd.H
    cam = np.asarray(campos, np.float32)
    cpos, f, r, u = basis(campos, camtgt)
    fpx = focal / rd.sensor * W

    world.move_sea(cam)
    sp, Z, _ = rd.project(world.pos, cpos, f, r, u, focal)
    vn = np.empty_like(world.nrm)
    vn[:, 0] = world.nrm @ r
    vn[:, 1] = world.nrm @ u
    vn[:, 2] = -(world.nrm @ f)

    ld, lc = rig(r, u, f)
    m2w = np.stack([r, u, -f]).astype(np.float32)

    img = rd.img
    zb = rd.zbuf

    rd.bg[0:3] = SKY_TOP
    rd.bg[3:6] = SKY_HOR
    rd._bg_for(cpos, f, u, fpx)
    rd.bg[7] = H * 0.95

    sel = world.select(cam, f, radius)
    lists = rd._prep(sp, Z, world.tri, sel)

    def call(spp, tri, bands, vnn, tmat, mat_sel, alb, clear, gain, vc, fog=1.0):
        R.raster(rd.H, rd.W, rd.bh, spp, tri, bands[0], bands[1], vnn, tmat,
                 mat_sel, ld, lc, rd.sky_top, rd.sky_bot, SOFT,
                 np.float32(1.0), np.float32(1.0), m2w, img, zb, rd.bg, fpx,
                 np.float32(W * 0.5), np.float32(H * 0.5), rd.fcol,
                 np.float32(0), np.float32(0.85), np.float32(9.0), np.float32(0),
                 rd.amb_top, rd.amb_bot, np.float32(rd.spec_gain),
                 clear, np.float32(gain), np.float32(0.0),
                 alb, FOG_C, np.float32(fog * FOG_D), np.int64(vc))

    call(sp, world.tri, lists, vn, world.tmat, rd.material, world.alb, 1, 1.0, WORLD_MAT)

    pc, hc, _pit = car_pose(world, s_car)
    m = contact_mask(cpos, f, r, u, fpx, W, H, pc, hc,
                     np.array([-hc[2], 0.0, hc[0]], np.float32))
    if m is not None:
        img.reshape(R.NB * rd.bh, W, 3)[:H] *= m[..., None]

    # the car
    rot = scene.part_transforms({})
    v, n = scene.deform(rot)
    p, h, pitch = car_pose(world, s_car)
    v, n = place(v, n, p, h, pitch)
    csp, cZ, _ = rd.project(v, cpos, f, r, u, focal)
    cvn = np.empty_like(n)
    cvn[:, 0] = n @ r
    cvn[:, 1] = n @ u
    cvn[:, 2] = -(n @ f)
    cl = rd._prep(csp, cZ, scene.tris, scene.opaque)
    call(csp, scene.tris, cl, cvn, scene.tmat, rd.material,
         np.zeros((1, 3), np.float32), 0, gain, -1)

    tl = rd._prep(csp, cZ, scene.tris, scene.transp, cull=False)
    if len(tl[0]):
        R.raster_alpha(rd.H, rd.W, rd.bh, csp, scene.tris, tl[0], tl[1], cvn,
                       scene.tmat, rd.material, ld, lc, rd.sky_top, rd.sky_bot,
                       SOFT, np.float32(1.0), np.float32(1.0), m2w, img, zb,
                       fpx, np.float32(W * 0.5), np.float32(H * 0.5),
                       rd.amb_top, rd.amb_bot, np.float32(rd.spec_gain))

    flat = img.reshape(R.NB * rd.bh, W, 3)[:H]
    depth = zb.reshape(R.NB * rd.bh, W)[:H]
    return flat, depth, time.time() - t0


# ------------------------------------------------------------------- shots --
SHOTS = []


def build_shots():
    SHOTS.clear()
    #        start  end   rig        car                      render
    SHOTS.append((0.00, 4.20, cam_drone, dict(speed=27, s0=1000.0, focal=36),
                  dict(rad=1900, ap=0.30, samp=2)))
    SHOTS.append((4.20, 8.60, cam_side, dict(speed=26, s0=1075.0, focal=52),
                  dict(rad=1200, ap=0.45, samp=2)))
    SHOTS.append((8.60, 12.20, cam_detail, dict(speed=26, s0=1120.0, focal=88),
                  dict(rad=900, ap=0.30, samp=3)))
    SHOTS.append((12.20, 16.80, cam_front, dict(speed=26, s0=1160.0, focal=62),
                  dict(rad=1200, ap=0.45, samp=2)))
    SHOTS.append((16.80, 21.40, cam_front,
                  dict(speed=26, s0=1252.0, focal=80, up=0.66, side=3.9,
                       near=11.5, far=7.2),
                  dict(rad=1400, ap=0.35, samp=2)))
    SHOTS.append((21.40, 26.00, cam_crane, dict(speed=29, s0=2190.0, focal=42),
                  dict(rad=1800, ap=0.40, samp=2)))
    SHOTS.append((26.00, 30.00, cam_chase, dict(speed=28, s0=2380.0, focal=46),
                  dict(rad=1600, ap=0.35, samp=2)))


def shot_at(t):
    for a, b, fn, kw, ex in SHOTS:
        if a <= t < b:
            return fn, kw, ex, (t - a) / (b - a)
    return None, None, None, 0.0


def render_frame(world, scene, rd, lens, t, w, h, fh, off):
    fn, kw, ex, u = shot_at(t)
    out = np.zeros((fh, w, 3), np.uint8)
    if fn is None:
        return out
    n = int(ex["samp"])
    acc = None
    depth = None
    for i in range(n):
        ts = t + (i + 0.5) / n * F.SHUTTER - F.SHUTTER * 0.5
        fu = (t - shot_at(ts)[3] * 0 + u) if False else u
        pos, tgt, focal, cp, ch, pitch = fn(world, ts, u=fu, **kw)
        s_car = kw["s0"] + kw["speed"] * ts
        img, dep, _ = render_world(rd, world, scene, pos, tgt, focal, s_car,
                                   kw["speed"], kw["s0"], radius=ex["rad"])
        acc = img if acc is None else acc + img
        depth = dep
    img = acc / n
    pos0, tgt0, focal0, cp0, ch0, pi0 = fn(world, t, u=u, **kw)
    focus = float(np.linalg.norm(np.asarray(pos0) - np.asarray(cp0)))
    img = lens.dof(img, depth, focus, ex["ap"])
    img = lens.bloom(img)
    fade = min(1.0, F.ss(0.0, 1.2, t)) * (1.0 - F.ss(29.0, 30.0, t))
    rgb = lens.finish(img, 1.20, fade, int(t * 1000))
    out[off:off + h] = rgb
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    scale = 1.0
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i:i + 2]
    start, stop, outdir = 0.0, 30.0, None
    if "--range" in args:
        i = args.index("--range")
        start, stop = float(args[i + 1]), float(args[i + 2])
        del args[i:i + 3]
    if "--out" in args:
        i = args.index("--out")
        outdir = args[i + 1]
        del args[i:i + 2]
    w, h = int(RW * scale) // 2 * 2, int(RH * scale) // 2 * 2
    fh = int(round(h * FH / RH / 2)) * 2
    off = (fh - h) // 2

    world = World()
    scene = S3.Scene()
    scene.emis_base = scene.material[:, 5:8].copy()
    mat = np.zeros((len(scene.material) + 2, 10), np.float32)
    mat[0] = [0.42, 0.40, 0.36, 0.0, 0.92, 0.0, 0.0, 0.0, 0.0, 1.0]
    mat[1] = [0.010, 0.030, 0.048, 0.0, 0.62, 0.0, 0.0, 0.0, 0.0, 1.0]
    mat[2:] = scene.material
    scene.tmat = scene.tmat + 2
    scene.material = mat

    rd = S3.Renderer(w, h)
    rd.material = mat
    rd.sky_top = SKY_TOP
    rd.sky_bot = np.array([0.34, 0.30, 0.26], np.float32)
    rd.amb_top = np.array([0.26, 0.33, 0.52], np.float32)
    rd.amb_bot = np.array([0.13, 0.13, 0.12], np.float32)
    rd.spec_gain = 0.42
    lens = F.Lens(w, h)
    build_shots()

    if "--still" in args:
        for t in args[args.index("--still") + 1:]:
            tf = float(t)
            t0 = time.time()
            rgb = render_frame(world, scene, rd, lens, tf, w, h, fh, off)
            p = os.path.join(OUT, f"tour_{tf:05.1f}.png")
            Image.fromarray(rgb).save(p)
            print(f"{p}  {time.time() - t0:.1f}s", flush=True)
        return

    if outdir is None:
        print("need --out"); return
    os.makedirs(outdir, exist_ok=True)
    n0 = int(round(start * FPS))
    n1 = int(round(stop * FPS))
    for n in range(n0, n1):
        p = os.path.join(outdir, f"f{n:05d}.png")
        if os.path.exists(p):
            continue
        t0 = time.time()
        rgb = render_frame(world, scene, rd, lens, n / FPS, w, h, fh, off)
        Image.fromarray(rgb).save(p)
        if n % 12 == 0:
            print(f"{n}/{n1}  {time.time() - t0:.2f}s  {time.time():.0f}",
                  flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
