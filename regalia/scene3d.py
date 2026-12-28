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

        # draw lists: car shell, glass, and the floor (blended for reflections)
        alpha = np.where(self.tmat >= 0, d["mat_alpha"][np.maximum(self.tmat, 0)], 1.0)
        car = np.ones(len(self.tris), bool)
        car[self.floor_tris] = False
        self.opaque = np.where(car & (alpha >= 0.985))[0]
        self.transp = np.where(car & (alpha < 0.985))[0]
        self.floor_idx = np.asarray(self.floor_tris, np.int64)
        # mirrored copy for the floor reflection: swap two corners (mirror flips winding)
        self.tris_m = self.tris.copy()
        self.tris_m[:, [1, 2]] = self.tris_m[:, [2, 1]]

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
        self.min_area = 0.0
        self.vcol = np.zeros((1, 3), np.float32)
        self.vc_mat = -1
        self.fogc = np.zeros(3, np.float32)
        self.fogd = np.float32(0.0)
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
            [0.22, 1.00, 0.42, 2.6, 2.5, 2.45, 2.35, 70.0],   # overhead strip
            [-0.95, 0.22, 0.18, 2.2, 1.35, 1.75, 2.10, 26.0],  # cool side strip
            [0.35, 0.16, -0.92, 1.8, 2.00, 1.45, 0.85, 44.0],  # warm kicker
            [0.05, -0.9, 0.30, 1.2, 0.30, 0.30, 0.30, 6.0],    # floor bounce
            [0.90, 0.32, 0.26, 1.3, 1.70, 1.55, 1.35, 22.0],   # front-right strip
        ], np.float32)
        soft[:, :3] /= np.linalg.norm(soft[:, :3], axis=1, keepdims=True)
        self.soft = soft
        self.env_str = 0.85
        self.amb = 1.05

        # background: [top rgb, horizon rgb, horizon row, falloff]
        self.bg = np.array([0.0075, 0.0110, 0.0135,
                            0.0230, 0.0270, 0.0310,
                            self.H * 0.52, self.H * 0.42], np.float32)
        self.fcol = np.array([0.075, 0.082, 0.090], np.float32)

    def _bg_for(self, cpos, f, u, fpx):
        """Put the horizon glow where a real lens would place it."""
        d = np.array([f[0], 0.0, f[2]], np.float32)
        nl = np.sqrt(d[0] * d[0] + d[2] * d[2])
        if nl < 1e-5:
            return
        d /= nl
        dfw = float(d @ f)
        if dfw < 1e-4:
            return
        sy = self.H * 0.5 - fpx * float(d @ u) / dfw
        self.bg[6] = np.clip(sy, -self.H * 2.0, self.H * 3.0)
        self.bg[7] = self.H * 0.30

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
               refl=0.5, soft=None, gain=1.0):
        """Four passes: mirrored shell, floor blended over it, shell, glass."""
        t0 = time.time()
        rot = scene.part_transforms(state or {})
        v, n = scene.deform(rot)
        cpos, f, r, u = camera_basis(pos, target)
        W, H = self.W, self.H

        vn = np.empty_like(n)
        vn[:, 0] = n @ r
        vn[:, 1] = n @ u
        vn[:, 2] = -(n @ f)
        sp, Z, fpx = self.project(v, cpos, f, r, u, focal)

        # mirrored shell: flip world y, project again
        vm = v.copy()
        vm[:, 1] = -vm[:, 1]
        spm, Zm, _ = self.project(vm, cpos, f, r, u, focal)
        nm = n.copy()
        nm[:, 1] = -nm[:, 1]
        vnm = np.empty_like(nm)
        vnm[:, 0] = nm @ r
        vnm[:, 1] = nm @ u
        vnm[:, 2] = -(nm @ f)
        del vm, nm

        use_m = refl > 0.0
        order = []
        if use_m:
            order.append((scene.opaque, spm, Zm, scene.tris_m, vnm, 0.55, 0.0))
        order.append((scene.floor_idx, sp, Z, scene.tris, vn, gain, refl))
        order.append((scene.opaque, sp, Z, scene.tris, vn, gain, 0.0))
        lists = [(self._prep(spp, Zp, tri, idx), spp, vnn, tri, gn, rf)
                 for idx, spp, Zp, tri, vnn, gn, rf in order]
        tlist = self._prep(sp, Z, scene.tris, scene.transp, cull=False)

        fl = floor or {}
        stripe = np.float32(fl.get("stripe", 0.0))
        shadow = np.float32(fl.get("shadow", 0.85))
        radius = np.float32(fl.get("radius", 9.0))
        phase = np.float32(fl.get("phase", 0.0))
        m2w = np.stack([r, u, -f]).astype(np.float32)
        sft = self.soft if soft is None else np.asarray(soft, np.float32)

        bx = (np.float32(self.W * 0.5), np.float32(self.H * 0.5))
        self._bg_for(cpos, f, u, fpx)
        # mirrored shell, then the floor blended over it, then the shell
        for i, ((band_idx, band_off), spp, vnn, tri, gn, rf) in enumerate(lists):
            if use_m and i == 1:
                self.smear()
            R.raster(self.H, self.W, self.bh, spp, tri, band_idx, band_off, vnn,
                     scene.tmat, scene.material, self.ld, self.lc, self.sky_top,
                     self.sky_bot, sft, np.float32(self.env_str), np.float32(self.amb),
                     m2w, self.img, self.zbuf, self.bg, fpx, bx[0], bx[1],
                     self.fcol, stripe, shadow, radius, phase,
                     self.amb_top, self.amb_bot, np.float32(self.spec_gain),
                     1 if i == 0 else 0,
                     np.float32(gn), np.float32(rf),
                     self.vcol, self.fogc, np.float32(self.fogd),
                     np.int64(self.vc_mat))

        if len(tlist[0]):
            R.raster_alpha(self.H, self.W, self.bh, sp, scene.tris, tlist[0],
                           tlist[1], vn, scene.tmat, scene.material, self.ld,
                           self.lc, self.sky_top, self.sky_bot, sft,
                           np.float32(self.env_str), np.float32(self.amb), m2w,
                           self.img, self.zbuf, fpx, bx[0], bx[1],
                           self.amb_top, self.amb_bot, np.float32(self.spec_gain))

        flat = self.img.reshape(R.NB * self.bh, W, 3)[:H]
        depth = self.zbuf.reshape(R.NB * self.bh, W)[:H]
        return flat, depth, time.time() - t0

    def smear(self, rv=3, rh=1):
        """Blur the mirror buffer: a polished floor softens what it shows."""
        W = self.W
        buf = self.img.reshape(R.NB * self.bh, W, 3)
        a = buf
        # vertical running sum
        n = a.shape[0]
        pad = np.concatenate([a[:1]] * rv + [a] + [a[-1:]] * rv, axis=0)
        cs = np.cumsum(pad, axis=0, dtype=np.float32)
        cs = np.concatenate([cs[:1] * 0.0, cs], axis=0)
        k = 2 * rv + 1
        v = (cs[k:k + n] - cs[0:n]) * (1.0 / k)
        buf[...] = v

    def _prep(self, sp, Z, tri, idx, cull=True):
        """Cull, project-clip and bin one draw list into the band order."""
        if len(idx) == 0:
            return np.zeros(0, np.int64), np.zeros(R.NB + 1, np.int64)
        t = tri[idx]
        z = Z[t]
        ok = (z[:, 0] > 0.12) & (z[:, 1] > 0.12) & (z[:, 2] > 0.12)
        sel = idx[ok]
        if len(sel) == 0:
            return np.zeros(0, np.int64), np.zeros(R.NB + 1, np.int64)
        t = tri[sel]
        p = sp[t]
        x = p[:, :, 0]
        y = p[:, :, 1]
        if cull:
            ax, bx_, cx_ = x[:, 0], x[:, 1], x[:, 2]
            ay, by, cy_ = y[:, 0], y[:, 1], y[:, 2]
            area = (bx_ - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay)
            keep = area < -self.min_area
        else:
            keep = np.ones(len(sel), bool)
        outside = (x.max(axis=1) < 0) | (x.min(axis=1) > self.W) | \
                  (y.max(axis=1) < 0) | (y.min(axis=1) > self.H)
        keep &= ~outside
        sel = sel[keep]
        if len(sel) == 0:
            return np.zeros(0, np.int64), np.zeros(R.NB + 1, np.int64)
        p = p[keep]
        yv = p[:, :, 1]
        return self._bin(sel, yv.min(axis=1), yv.max(axis=1))

    def _bin(self, idx, ymin, ymax):
        bh = self.bh
        NB = R.NB
        n = len(idx)
        if n == 0:
            return np.zeros(0, np.int64), np.zeros(NB + 1, np.int64)
        b0 = np.clip((ymin / bh).astype(np.int64), 0, NB - 1)
        b1 = np.clip((ymax / bh).astype(np.int64), 0, NB - 1)
        cnt = b1 - b0 + 1
        tot = int(cnt.sum())
        src = np.repeat(np.arange(n), cnt)
        offs = (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + b0[src])
        order = np.argsort(offs, kind="stable")
        band_idx = np.ascontiguousarray(idx[src[order]])
        counts = np.bincount(offs, minlength=NB)
        band_off = np.zeros(NB + 1, np.int64)
        band_off[1:] = np.cumsum(counts)
        return band_idx, band_off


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
