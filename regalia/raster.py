"""A small software rasteriser (numba) for the Regalia model.

No GPU in this sandbox, so this is a banded scanline triangle rasteriser that
runs on both cores. Shading is a compact PBR shader — GGX specular with a
clearcoat lobe, hemispheric ambient and three procedural softboxes standing in
for a studio environment. That environment is what makes the paint read as
paint while the camera moves.

Colour is written to a float32 (H, W, 3) buffer in linear space; the caller
tone-maps to 8-bit.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

NB = 16                      # horizontal bands, one per thread slot
FLOOR_MAT = -1


@njit(inline="always", fastmath=True)
def _ggx(ndoth, rough):
    a = rough * rough
    a2 = a * a
    d = ndoth * ndoth * (a2 - 1.0) + 1.0
    return a2 / (3.14159265 * d * d + 1e-7)


@njit(inline="always", fastmath=True)
def _geom(ndotv, ndotl, rough):
    a = rough * rough
    gv = ndotl * (ndotv * (1 - a) + a)
    gl = ndotv * (ndotl * (1 - a) + a)
    return 0.5 / (gv + gl + 1e-7)


@njit(inline="always", fastmath=True)
def _env_spec(rx, ry, rz, sky_top, sky_bot, soft):
    up = ry * 0.5 + 0.5
    r = sky_bot[0] + (sky_top[0] - sky_bot[0]) * up
    g = sky_bot[1] + (sky_top[1] - sky_bot[1]) * up
    b = sky_bot[2] + (sky_top[2] - sky_bot[2]) * up
    # soft horizon band: the long strip of light every studio car reflects
    band = np.exp(-(ry + 0.045) * (ry + 0.045) * 900.0)
    r += band * 0.30
    g += band * 0.32
    b += band * 0.35
    for i in range(soft.shape[0]):
        d = rx * soft[i, 0] + ry * soft[i, 1] + rz * soft[i, 2]
        if d > 0.0:
            p = d ** soft[i, 7]
            w = soft[i, 3]
            r += p * w * soft[i, 4]
            g += p * w * soft[i, 5]
            b += p * w * soft[i, 6]
    return r, g, b


@njit(fastmath=True)
def _shade(nx, ny, nz, vx, vy, vz, alb, metal, rough, emi, cc,
           ld, lc, sky_top, sky_bot, soft, env_str, amb, m2w, amb_top, amb_bot,
           spec_gain):
    """Linear RGB for one point. N, V in view space; env in world space."""
    f0r = 0.04 + (alb[0] - 0.04) * metal
    f0g = 0.04 + (alb[1] - 0.04) * metal
    f0b = 0.04 + (alb[2] - 0.04) * metal
    difr = alb[0] * (1.0 - metal)
    difg = alb[1] * (1.0 - metal)
    difb = alb[2] * (1.0 - metal)

    ndotv = nx * vx + ny * vy + nz * vz
    if ndotv < 0.0:
        ndotv = 0.0

    # world-space normal for the hemisphere term
    wny = m2w[1, 0] * nx + m2w[1, 1] * ny + m2w[1, 2] * nz
    up = wny * 0.5 + 0.5
    ar = (amb_bot[0] + (amb_top[0] - amb_bot[0]) * up) * amb
    ag = (amb_bot[1] + (amb_top[1] - amb_bot[1]) * up) * amb
    ab = (amb_bot[2] + (amb_top[2] - amb_bot[2]) * up) * amb

    outr = difr * ar + f0r * ar * 0.5
    outg = difg * ag + f0g * ag * 0.5
    outb = difb * ab + f0b * ab * 0.5

    for i in range(ld.shape[0]):
        lx = ld[i, 0]
        ly = ld[i, 1]
        lz = ld[i, 2]
        ndotl = nx * lx + ny * ly + nz * lz
        if ndotl <= 0.0:
            continue
        hx = lx + vx
        hy = ly + vy
        hz = lz + vz
        hn = 1.0 / (np.sqrt(hx * hx + hy * hy + hz * hz) + 1e-7)
        hx *= hn
        hy *= hn
        hz *= hn
        ndoth = nx * hx + ny * hy + nz * hz
        if ndoth < 0.0:
            ndoth = 0.0
        vdoth = vx * hx + vy * hy + vz * hz
        if vdoth < 0.0:
            vdoth = 0.0
        D = _ggx(ndoth, rough)
        G = _geom(ndotv, ndotl, rough)
        k = D * G * spec_gain
        fr = f0r + (1 - f0r) * (1 - vdoth) ** 5
        fg = f0g + (1 - f0g) * (1 - vdoth) ** 5
        fb = f0b + (1 - f0b) * (1 - vdoth) ** 5
        outr += lc[i, 0] * ndotl * (difr * 0.3183 + fr * k)
        outg += lc[i, 1] * ndotl * (difg * 0.3183 + fg * k)
        outb += lc[i, 2] * ndotl * (difb * 0.3183 + fb * k)

    # mirror direction, world space
    rx = 2.0 * ndotv * nx - vx
    ry = 2.0 * ndotv * ny - vy
    rz = 2.0 * ndotv * nz - vz
    wrx = m2w[0, 0] * rx + m2w[0, 1] * ry + m2w[0, 2] * rz
    wry = m2w[1, 0] * rx + m2w[1, 1] * ry + m2w[1, 2] * rz
    wrz = m2w[2, 0] * rx + m2w[2, 1] * ry + m2w[2, 2] * rz

    er, eg, eb = _env_spec(wrx, wry, wrz, sky_top, sky_bot, soft)
    fres = (1 - ndotv) ** 5
    fr = f0r + (1 - f0r) * fres
    fg = f0g + (1 - f0g) * fres
    fb = f0b + (1 - f0b) * fres
    gloss = (1.0 - rough) ** 2
    outr += er * fr * gloss * env_str
    outg += eg * fg * gloss * env_str
    outb += eb * fb * gloss * env_str

    if cc > 0.01:
        cr = 0.04 + 0.52 * fres
        outr += er * cr * cc * env_str * (0.6 * gloss + 0.4)
        outg += eg * cr * cc * env_str * (0.6 * gloss + 0.4)
        outb += eb * cr * cc * env_str * (0.6 * gloss + 0.4)

    outr += emi[0]
    outg += emi[1]
    outb += emi[2]
    return outr, outg, outb


@njit(inline="always", fastmath=True)
def _floor_shade(wx, wy, wz, fcol, stripe, shadow, radius, line_phase):
    r = np.sqrt(wx * wx + wz * wz)
    fall = 1.0 / (1.0 + (r / radius) * (r / radius) * 0.6)
    ex = wx / 2.9
    ez = wz / 1.45
    e = ex * ex + ez * ez
    # tight contact shadow under the sills, plus a wide soft pool
    sh = 1.0 - shadow * np.exp(-e * 2.1) * 0.92
    gx = wx / 5.2
    gz = wz / 3.0
    sh *= 1.0 - 0.34 * np.exp(-(gx * gx + gz * gz) * 1.1)
    g = fall * sh
    cr = fcol[0] * g
    cg = fcol[1] * g
    cb = fcol[2] * g
    if stripe > 0.0:
        p = wz / 2.2 - line_phase
        s = abs(p - np.rint(p))
        line = max(0.0, 1.0 - s * 22.0) * stripe
        fade = max(0.0, 1.0 - abs(wx) / 30.0)
        cr += line * fade * 0.10
        cg += line * fade * 0.11
        cb += line * fade * 0.12
    return cr, cg, cb


@njit(parallel=True, fastmath=True)
def raster(H, W, bh, sp, tri, band_idx, band_off, vn, tm, material, ld, lc, sky_top,
           sky_bot, soft, env_str, amb, m2w, img, zbuf, bg, fpx, cx, cy,
           fcol, stripe, shadow, radius, line_phase, amb_top, amb_bot, spec_gain,
           clear, gain, refl, vcol, fogc, fogd, vc_mat):
    """Opaque pass over 16 bands. sp = (V,6): screen x, y, depth, world x, y, z."""

    if clear == 1:
        rows = np.arange(H, dtype=np.float64)
        dd = (rows - bg[6]) / bg[7]
        kk = 1.0 - dd
        kk = np.where(kk < 0.0, 0.0, kk)
        kk = np.where(kk > 1.0, 1.0, kk)
        kk = kk * kk * (3.0 - 2.0 * kk)
        cr = bg[0] + (bg[3] - bg[0]) * kk
        cg = bg[1] + (bg[4] - bg[1]) * kk
        cb = bg[2] + (bg[5] - bg[2]) * kk
        for b in prange(NB):
            y0 = b * bh
            y1 = min(H, y0 + bh)
            n = y1 - y0
            for x in range(1):
                zbuf[b, :n, :] = 1e30
            for yy in range(n):
                img[b, yy, :, 0] = cr[y0 + yy]
                img[b, yy, :, 1] = cg[y0 + yy]
                img[b, yy, :, 2] = cb[y0 + yy]

    for b in prange(NB):
        y0 = b * bh
        y1 = min(H, y0 + bh)
        for k in range(band_off[b], band_off[b + 1]):
            t = band_idx[k]
            i0 = tri[t, 0]
            i1 = tri[t, 1]
            i2 = tri[t, 2]
            ax = sp[i0, 0]
            ay = sp[i0, 1]
            az = sp[i0, 2]
            bx = sp[i1, 0]
            by = sp[i1, 1]
            bz = sp[i1, 2]
            cx2 = sp[i2, 0]
            cy2 = sp[i2, 1]
            cz2 = sp[i2, 2]
            tmin_y = min(ay, by, cy2)
            tmax_y = max(ay, by, cy2)
            if tmax_y < y0 or tmin_y >= y1:
                continue
            px0 = max(int(np.floor(min(ax, bx, cx2))), 0)
            px1 = min(int(np.ceil(max(ax, bx, cx2))) + 1, W)
            if px1 <= px0:
                continue
            py0 = max(int(np.floor(tmin_y)), y0)
            py1 = min(int(np.ceil(tmax_y)) + 1, y1)
            if py1 <= py0:
                continue

            area = (bx - ax) * (cy2 - ay) - (cx2 - ax) * (by - ay)
            if area == 0.0:
                continue
            inv_area = 1.0 / area
            iz0 = 1.0 / az
            iz1 = 1.0 / bz
            iz2 = 1.0 / cz2
            m = tm[t]
            is_floor = m == FLOOR_MAT

            for py in range(py0, py1):
                fy = py + 0.5
                for px in range(px0, px1):
                    fx = px + 0.5
                    w0 = (bx - fx) * (cy2 - fy) - (cx2 - fx) * (by - fy)
                    w1 = (cx2 - fx) * (ay - fy) - (ax - fx) * (cy2 - fy)
                    w2 = (ax - fx) * (by - fy) - (bx - fx) * (ay - fy)
                    if area > 0:
                        if w0 < 0 or w1 < 0 or w2 < 0:
                            continue
                    else:
                        if w0 > 0 or w1 > 0 or w2 > 0:
                            continue
                    l0 = w0 * inv_area
                    l1 = w1 * inv_area
                    l2 = w2 * inv_area
                    iz = l0 * iz0 + l1 * iz1 + l2 * iz2
                    if iz <= 1e-9:
                        continue
                    z = 1.0 / iz
                    if z >= zbuf[b, py - y0, px]:
                        continue
                    zbuf[b, py - y0, px] = z

                    if is_floor:
                        wx = l0 * sp[i0, 3] + l1 * sp[i1, 3] + l2 * sp[i2, 3]
                        wy = l0 * sp[i0, 4] + l1 * sp[i1, 4] + l2 * sp[i2, 4]
                        wz = l0 * sp[i0, 5] + l1 * sp[i1, 5] + l2 * sp[i2, 5]
                        cr, cg, cb = _floor_shade(wx, wy, wz, fcol, stripe, shadow,
                                                  radius, line_phase)
                        if refl > 0.0:
                            # blend the mirror pass already in the buffer
                            rr = refl * np.exp(-(wx * wx + wz * wz) * 0.030)
                            rr *= 1.0 - 0.82 * np.exp(-((wx / 2.9) ** 2 + (wz / 1.45) ** 2) * 1.4)
                            ir = img[b, py - y0, px, 0]
                            ig = img[b, py - y0, px, 1]
                            ib = img[b, py - y0, px, 2]
                            cr = cr * (1.0 - rr) + ir * rr
                            cg = cg * (1.0 - rr) + ig * rr
                            cb = cb * (1.0 - rr) + ib * rr
                        img[b, py - y0, px, 0] = cr
                        img[b, py - y0, px, 1] = cg
                        img[b, py - y0, px, 2] = cb
                        continue

                    p0 = l0 * iz0
                    p1 = l1 * iz1
                    p2 = l2 * iz2
                    s = p0 + p1 + p2
                    p0 /= s
                    p1 /= s
                    p2 /= s
                    nx = p0 * vn[i0, 0] + p1 * vn[i1, 0] + p2 * vn[i2, 0]
                    ny = p0 * vn[i0, 1] + p1 * vn[i1, 1] + p2 * vn[i2, 1]
                    nz = p0 * vn[i0, 2] + p1 * vn[i1, 2] + p2 * vn[i2, 2]
                    nl = 1.0 / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-7)
                    nx *= nl
                    ny *= nl
                    nz *= nl

                    # camera at origin looking -Z; pixel ray gives V
                    vxx = -(fx - cx) / fpx * z
                    vyy = (fy - cy) / fpx * z
                    vzz = -z
                    vl = 1.0 / (np.sqrt(vxx * vxx + vyy * vyy + vzz * vzz) + 1e-7)
                    vx = vxx * vl
                    vy = vyy * vl
                    vz = vzz * vl

                    if nx * vx + ny * vy + nz * vz < 0.0:
                        nx = -nx
                        ny = -ny
                        nz = -nz
                    if m == vc_mat:
                        alb = np.empty(3, np.float32)
                        alb[0] = p0 * vcol[i0, 0] + p1 * vcol[i1, 0] + p2 * vcol[i2, 0]
                        alb[1] = p0 * vcol[i0, 1] + p1 * vcol[i1, 1] + p2 * vcol[i2, 1]
                        alb[2] = p0 * vcol[i0, 2] + p1 * vcol[i1, 2] + p2 * vcol[i2, 2]
                    else:
                        alb = np.empty(3, np.float32)
                        alb[0] = material[m, 0]
                        alb[1] = material[m, 1]
                        alb[2] = material[m, 2]
                    cr, cg, cb = _shade(nx, ny, nz, vx, vy, vz,
                                        alb, material[m, 3],
                                        material[m, 4], material[m, 5:8],
                                        material[m, 8], ld, lc, sky_top, sky_bot,
                                        soft, env_str, amb, m2w, amb_top, amb_bot,
                                        spec_gain)
                    if fogd > 0.0:
                        fd = z * fogd
                        f = 1.0 - np.exp(-fd * fd * 1.15)
                        cr = cr * (1.0 - f) + fogc[0] * f
                        cg = cg * (1.0 - f) + fogc[1] * f
                        cb = cb * (1.0 - f) + fogc[2] * f
                    img[b, py - y0, px, 0] = cr * gain
                    img[b, py - y0, px, 1] = cg * gain
                    img[b, py - y0, px, 2] = cb * gain


@njit(parallel=True, fastmath=True)
def raster_alpha(H, W, bh, sp, tri, band_idx, band_off, vn, tm, material, ld, lc, sky_top,
                 sky_bot, soft, env_str, amb, m2w, img, zbuf, fpx, cx, cy,
                 amb_top, amb_bot, spec_gain):
    """Transparent pass: depth-tested, blended, no depth write."""

    for b in prange(NB):
        y0 = b * bh
        y1 = min(H, y0 + bh)
        for k in range(band_off[b], band_off[b + 1]):
            t = band_idx[k]
            i0 = tri[t, 0]
            i1 = tri[t, 1]
            i2 = tri[t, 2]
            ax = sp[i0, 0]
            ay = sp[i0, 1]
            az = sp[i0, 2]
            bx = sp[i1, 0]
            by = sp[i1, 1]
            bz = sp[i1, 2]
            cx2 = sp[i2, 0]
            cy2 = sp[i2, 1]
            cz2 = sp[i2, 2]
            px0 = max(int(np.floor(min(ax, bx, cx2))), 0)
            px1 = min(int(np.ceil(max(ax, bx, cx2))) + 1, W)
            if px1 <= px0:
                continue
            py0 = max(int(np.floor(min(ay, by, cy2))), y0)
            py1 = min(int(np.ceil(max(ay, by, cy2))) + 1, y1)
            if py1 <= py0:
                continue
            area = (bx - ax) * (cy2 - ay) - (cx2 - ax) * (by - ay)
            if area == 0.0:
                continue
            inv_area = 1.0 / area
            iz0 = 1.0 / az
            iz1 = 1.0 / bz
            iz2 = 1.0 / cz2
            m = tm[t]
            alpha = material[m, 9]

            for py in range(py0, py1):
                fy = py + 0.5
                for px in range(px0, px1):
                    fx = px + 0.5
                    w0 = (bx - fx) * (cy2 - fy) - (cx2 - fx) * (by - fy)
                    w1 = (cx2 - fx) * (ay - fy) - (ax - fx) * (cy2 - fy)
                    w2 = (ax - fx) * (by - fy) - (bx - fx) * (ay - fy)
                    if area > 0:
                        if w0 < 0 or w1 < 0 or w2 < 0:
                            continue
                    else:
                        if w0 > 0 or w1 > 0 or w2 > 0:
                            continue
                    l0 = w0 * inv_area
                    l1 = w1 * inv_area
                    l2 = w2 * inv_area
                    iz = l0 * iz0 + l1 * iz1 + l2 * iz2
                    if iz <= 1e-9:
                        continue
                    z = 1.0 / iz
                    if z >= zbuf[b, py - y0, px]:
                        continue

                    p0 = l0 * iz0
                    p1 = l1 * iz1
                    p2 = l2 * iz2
                    s = p0 + p1 + p2
                    p0 /= s
                    p1 /= s
                    p2 /= s
                    nx = p0 * vn[i0, 0] + p1 * vn[i1, 0] + p2 * vn[i2, 0]
                    ny = p0 * vn[i0, 1] + p1 * vn[i1, 1] + p2 * vn[i2, 1]
                    nz = p0 * vn[i0, 2] + p1 * vn[i1, 2] + p2 * vn[i2, 2]
                    nl = 1.0 / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-7)
                    nx *= nl
                    ny *= nl
                    nz *= nl

                    vxx = -(fx - cx) / fpx * z
                    vyy = (fy - cy) / fpx * z
                    vzz = -z
                    vl = 1.0 / (np.sqrt(vxx * vxx + vyy * vyy + vzz * vzz) + 1e-7)
                    vx = vxx * vl
                    vy = vyy * vl
                    vz = vzz * vl

                    if nx * vx + ny * vy + nz * vz < 0.0:
                        nx = -nx
                        ny = -ny
                        nz = -nz
                    cr, cg, cb = _shade(nx, ny, nz, vx, vy, vz,
                                        material[m, 0:3], material[m, 3],
                                        material[m, 4], material[m, 5:8],
                                        material[m, 8], ld, lc, sky_top, sky_bot,
                                        soft, env_str, amb, m2w, amb_top, amb_bot,
                                        spec_gain)
                    a = alpha
                    img[b, py - y0, px, 0] = img[b, py - y0, px, 0] * (1 - a) + cr * a
                    img[b, py - y0, px, 1] = img[b, py - y0, px, 1] * (1 - a) + cg * a
                    img[b, py - y0, px, 2] = img[b, py - y0, px, 2] * (1 - a) + cb * a
