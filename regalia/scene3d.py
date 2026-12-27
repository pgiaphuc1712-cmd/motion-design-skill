"""Scene wrapper: camera, part animation, culling and tone mapping around the
numba rasteriser in raster.py.

    python scene3d.py 900 500 0.6      # quick test still at WxH
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

import raster as R

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "assets", "regalia_cache.npz")
GROUPS = ["Door_FR", "Door_FL", "Door_RR", "Door_RL", "Hood", "Boot",
          "Wheel_FR", "Wheel_FL", "Wheel_RR", "Wheel_RL"]
GI = {n: i for i, n in enumerate(GROUPS)}


class Scene:
    def __init__(self, cache=CACHE):
        d = np.load(cache)
        self.verts = d["verts"]
        self.norms = d["norms"]
        self.tris = d["tris"]
        self.tmat = d["tmat"]
        self.vgroup = d["vgroup"]
        self.pivots = d["pivots"]
        self.groups = list(d["group_names"])

        # material table: albedo(3) metal rough emissive(3) cc alpha
        n = len(d["mat_albedo"])
        m = np.zeros((n + 1, 10), np.float32)
        m[:n, 0:3] = d["mat_albedo"]
        m[:n, 3] = d["mat_metal"]
        m[:n, 4] = np.clip(d["mat_rough"], 0.04, 1.0)
        m[:n, 5:8] = np.maximum(d["mat_emis"], 0.0) * 0.55
        m[:n, 8] = d["mat_cc"]
        m[:n, 9] = d["mat_alpha"]
        self.material = m

        # floor: a grid so triangles near the camera survive near-plane culling
        step = 5.0
        ext = 70.0
        g = np.arange(-ext, ext + 1e-6, step, dtype=np.float32)
        fverts = []
        for i in range(len(g) - 1):
            for j in range(len(g) - 1):
                x0, x1 = g[i], g[i + 1]
                z0, z1 = g[j], g[j + 1]
                # skip cells fully off to the side of the play area? keep all: cheap
                a = (x0, 0.0, z0)
                b = (x1, 0.0, z0)
                c = (x1, 0.0, z1)
                q3 = (x0, 0.0, z1)
                fverts += [a, c, b, a, q3, c]
        fverts = np.array(fverts, np.float32)
        base = len(self.verts)
        self.verts = np.concatenate([self.verts, fverts]).astype(np.float32)
        self.norms = np.concatenate(
            [self.norms, np.tile([0, 1, 0], (len(fverts), 1))]).astype(np.float32)
        self.vgroup = np.concatenate(
            [self.vgroup, np.full(len(fverts), -1, np.int8)])
        nf = np.arange(len(fverts), dtype=np.int32).reshape(-1, 3) + base
        self.floor_tris = len(self.tris) + np.arange(len(nf))
        self.tris = np.concatenate([self.tris, nf]).astype(np.int32)
        self.tmat = np.concatenate(
            [self.tmat, np.full(len(nf), -1, np.int16)])

        # draw lists (after the floor is appended: it is fully opaque)
        alpha = np.where(self.tmat >= 0, d["mat_alpha"][np.maximum(self.tmat, 0)], 1.0)
        self.opaque = np.where(alpha >= 0.985)[0]
        self.transp = np.where(alpha < 0.985)[0]

        self.nv = len(self.verts)
        self.fix_winding()

    def fix_winding(self):
        """Bake mirrors can leave a mesh inside-out; align every triangle's
        geometric normal with its vertex normals."""
        v, n, t = self.verts, self.norms, self.tris
        p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        gn = np.cross(p1 - p0, p2 - p0)
        ng = n[t[:, 0]] + n[t[:, 1]] + n[t[:, 2]]
        bad = np.einsum('ij,ij->i', gn, ng) < 0.0
        t[bad] = t[bad][:, [0, 2, 1]]
        print(f"winding fixed on {int(bad.sum())} of {len(t)} triangles")

    # ---------------------------------------------------------------- anim --
    def part_transforms(self, state):
        """state: {group name: (rx, ry, rz) radians} about the group pivot."""
        rot = np.tile(np.eye(3, dtype=np.float32), (len(self.groups), 1, 1))
        for name, ang in state.items():
            g = GI[name]
            a, b, c = ang
            ca, sa = math.cos(a), math.sin(a)
            cb, sb = math.cos(b), math.sin(b)
            cc, sc = math.cos(c), math.sin(c)
            Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], np.float32)
            Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]], np.float32)
            Rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]], np.float32)
            rot[g] = Rz @ Ry @ Rx
        return rot

    def deform(self, rot):
        """Return world verts/normals with the animated groups rotated."""
        v = self.verts
        n = self.norms
        changed = np.any(np.abs(rot - np.eye(3, dtype=np.float32)[None]) > 1e-6)
        if not changed:
            return v, n
        v = v.copy()
        n = n.copy()
        for g in range(len(self.groups)):
            if np.allclose(rot[g], np.eye(3, dtype=np.float32)):
                continue
            sel = np.where(self.vgroup == g)[0]
            if len(sel) == 0:
                continue
            p = self.pivots[g]
            v[sel] = (v[sel] - p) @ rot[g].T + p
            n[sel] = n[sel] @ rot[g].T
        return v, n


def camera_basis(pos, target, up=(0, 1, 0)):
    pos = np.asarray(pos, np.float64)
    target = np.asarray(target, np.float64)
    f = target - pos
    f /= np.linalg.norm(f)
    up = np.asarray(up, np.float64)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return pos, f, r, u


class Renderer:
    def __init__(self, W=1920, H=1080, sensor=36.0):
        self.W, self.H = W, H
        self.sensor = sensor
        self.bh = int(math.ceil(H / R.NB))
        self.img = np.zeros((R.NB, self.bh, W, 3), np.float32)
        self.zbuf = np.zeros((R.NB, self.bh, W), np.float32)

        # studio lighting, world space
        self.ld = np.array([
            [0.35, 0.86, 0.36],      # key, high front-right
            [-0.75, 0.42, -0.50],    # cool back-left rim
            [0.10, 0.28, -0.95],     # low rear kicker
            [-0.85, 0.30, 0.42],     # front fill (camera-relative)
            [0.55, -0.55, 0.62],     # floor bounce fill
        ], np.float32)
        self.ld /= np.linalg.norm(self.ld, axis=1, keepdims=True)
        self.lc = np.array([
            [0.95, 0.93, 0.88],
            [0.32, 0.55, 0.70],
            [0.55, 0.42, 0.30],
            [0.62, 0.66, 0.72],
            [0.30, 0.32, 0.34],
        ], np.float32) * 1.25

        # procedural environment: sky + softboxes
        self.sky_top = np.array([0.030, 0.038, 0.044], np.float32)
        self.sky_bot = np.array([0.014, 0.018, 0.021], np.float32)
        self.amb_top = np.array([0.34, 0.40, 0.44], np.float32)
        self.amb_bot = np.array([0.030, 0.038, 0.042], np.float32)
        self.spec_gain = 0.55
        soft = np.array([
            [0.22, 1.00, 0.42, 2.6, 2.6],      # big overhead strip
            [-0.95, 0.22, 0.18, 2.2, 1.9],     # cool side strip
            [0.35, 0.16, -0.92, 1.8, 1.4],     # rear kicker
            [0.05, -0.9, 0.30, 1.2, 0.30],     # floor bounce
        ], np.float32)
        soft[:, :3] /= np.linalg.norm(soft[:, :3], axis=1, keepdims=True)
        self.soft = soft
        self.env_str = 0.85
        self.amb = 1.05

        self.bg = np.array([0.010, 0.014, 0.017], np.float32)
        self.fcol = np.array([0.075, 0.082, 0.090], np.float32)

    def project(self, v, pos, f, r, u, focal):
        d = v - pos
        X = d @ r
        Y = d @ u
        Z = d @ f
        fpx = focal / self.sensor * self.W
        sp = np.empty((len(v), 6), np.float32)
        inv = 1.0 / np.maximum(Z, 1e-4)
        sp[:, 0] = self.W * 0.5 + fpx * X * inv
        sp[:, 1] = self.H * 0.5 - fpx * Y * inv
        sp[:, 2] = Z
        sp[:, 3:6] = v
        return sp, Z, fpx

    def render(self, scene, pos, target, focal=50.0, state=None, floor=None,
               exposure=1.0, lights=True):
        t0 = time.time()
        rot = scene.part_transforms(state or {})
        v, n = scene.deform(rot)
        cpos, f, r, u = camera_basis(pos, target)
        sp, Z, fpx = self.project(v, cpos, f, r, u, focal)

        # view-space normals
        vn = np.empty_like(n)
        vn[:, 0] = n @ r
        vn[:, 1] = n @ u
        vn[:, 2] = -(n @ f)

        tri = scene.tris
        z0, z1, z2 = Z[tri[:, 0]], Z[tri[:, 1]], Z[tri[:, 2]]
        near = 0.12
        visible = (z0 > near) & (z1 > near) & (z2 > near)

        # screen-space winding decides facing
        ax, ay = sp[tri[:, 0], 0], sp[tri[:, 0], 1]
        bx, by = sp[tri[:, 1], 0], sp[tri[:, 1], 1]
        cx_, cy_ = sp[tri[:, 2], 0], sp[tri[:, 2], 1]
        area = (bx - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay)
        front = area < 0.0   # counter-clockwise in world space
        outside = (np.maximum(ax, np.maximum(bx, cx_)) < 0) | \
                  (np.minimum(ax, np.minimum(bx, cx_)) > self.W) | \
                  (np.maximum(ay, np.maximum(by, cy_)) < 0) | \
                  (np.minimum(ay, np.minimum(by, cy_)) > self.H)

        opaque = scene.opaque
        transp = scene.transp
        vis_o = opaque[(visible[opaque]) & front[opaque] & (~outside[opaque])]
        vis_t = transp[(visible[transp]) & (~outside[transp])]

        ov = sp[tri[vis_o]]
        ymin = ov[:, :, 1].min(axis=1)
        ymax = ov[:, :, 1].max(axis=1)
        band_idx, band_off = self._bin(vis_o, ymin, ymax)
        if len(vis_t):
            tv = sp[tri[vis_t]]
            ymin_t = tv[:, :, 1].min(axis=1)
            ymax_t = tv[:, :, 1].max(axis=1)
        else:
            ymin_t = ymax_t = np.zeros(0, np.float32)
        band_idx_t, band_off_t = self._bin(vis_t, ymin_t, ymax_t)

        fl = floor or {}
        stripe = np.float32(fl.get("stripe", 0.0))
        shadow = np.float32(fl.get("shadow", 0.85))
        radius = np.float32(fl.get("radius", 9.0))
        phase = np.float32(fl.get("phase", 0.0))

        # view->world rotation for the environment term
        m2w = np.stack([r, u, -f]).astype(np.float32)

        lc = self.lc if lights else self.lc * 0.0
        R.raster(self.H, self.W, self.bh, sp, tri, band_idx, band_off, vn,
                 scene.tmat, scene.material,
                 self.ld, lc, self.sky_top, self.sky_bot, self.soft,
                 np.float32(self.env_str), np.float32(self.amb), m2w,
                 self.img, self.zbuf, self.bg, fpx,
                 np.float32(self.W * 0.5), np.float32(self.H * 0.5),
                 self.fcol, stripe, shadow, radius, phase,
                 self.amb_top, self.amb_bot, np.float32(self.spec_gain))

        if len(vis_t):
            R.raster_alpha(self.H, self.W, self.bh, sp, tri, band_idx_t,
                           band_off_t, vn, scene.tmat, scene.material, self.ld, lc, self.sky_top, self.sky_bot,
                           self.soft, np.float32(self.env_str), np.float32(self.amb),
                           m2w, self.img, self.zbuf, fpx,
                           np.float32(self.W * 0.5), np.float32(self.H * 0.5),
                           self.amb_top, self.amb_bot, np.float32(self.spec_gain))

        out = self.img.reshape(R.NB * self.bh, self.W, 3)[:self.H]
        return out, time.time() - t0

    def _bin(self, idx, ymin, ymax):
        bh = self.bh
        counts = np.zeros(R.NB + 1, np.int64)
        lists = []
        for b in range(R.NB):
            y0 = b * bh
            y1 = min(self.H, y0 + bh)
            sel = (ymax > y0) & (ymin < y1)
            sub = idx[sel]
            lists.append(sub)
            counts[b + 1] = counts[b] + len(sub)
        if not lists:
            return np.zeros(0, np.int64), counts
        return np.concatenate(lists) if len(lists) else np.zeros(0, np.int64), counts


def tonemap(img, exposure=1.0, white=1.1):
    c = np.maximum(img, 0.0) * exposure
    out = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    out = np.clip(out, 0.0, 1.0)
    out = np.power(out, 1.0 / 2.2)
    return (out * 255.0 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 900
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 506
    t = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    from PIL import Image
    sc = Scene()
    rd = Renderer(W, H)
    pos = (5.2, 1.35, 5.0)
    tgt = (0.1, 0.62, 0.0)
    img, dt = rd.render(sc, pos, tgt, focal=55)
    Image.fromarray(tonemap(img, 1.0)).save(os.path.join(HERE, "out", "test3d.png"))
    print(f"{W}x{H} in {dt*1000:.0f} ms  tris {len(sc.tris)}")
