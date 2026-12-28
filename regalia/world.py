"""Decode the Grand Tour world (meshopt-packed) into a render cache.

`tools/tour/bake.mjs` unpacks world.bin — meshopt vertex/index buffers, 311
chunks: terrain, road, buildings, trees, boats — into one flat binary plus a
JSON of chunk ranges. This module turns that into renderable arrays: world
triangles, world-space normals, and a per-vertex albedo taken from the same
texture array the web viewer samples (12 1024px tiles addressed per vertex).

    node tools/tour/bake.mjs /tmp/world.bin /tmp/world_raw.bin
    python world.py            # -> assets/world_cache.npz
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "assets", "world_cache.npz")
TEX = "/tmp/tex"
RAW = "/tmp/world_raw.bin"

TILES = ["asphalt", "rock", "scrub", "dirt", "sand", "wall",
         "plaster", "roof", "cobble", "conc", "bark", "cliff"]


def bake():
    meta = json.load(open(RAW + ".json"))
    nv, ni = meta["nvTotal"], meta["niTotal"]
    b = open(RAW, "rb").read()
    o = 0

    def take(shape, dtype):
        nonlocal o
        n = int(np.prod(shape))
        a = np.frombuffer(b, dtype=dtype, count=n, offset=o).reshape(shape)
        o += n * np.dtype(dtype).itemsize
        return a

    pos = take((nv, 3), np.float32)
    nrm = take((nv, 3), np.int8).astype(np.float32) / 127.0
    uv = take((nv, 2), np.float32)
    lay = take((nv,), np.uint8)
    tint = take((nv, 3), np.uint8)
    idx = take((ni,), np.uint32).reshape(-1, 3).astype(np.int32)

    tex = [np.asarray(Image.open(os.path.join(TEX, f"{t}_d.jpg")).convert("RGB"),
                      np.float32) / 255.0 for t in TILES]
    th, tw = tex[0].shape[:2]
    alb = np.zeros((nv, 3), np.float32)
    for L in range(len(tex)):
        sel = np.nonzero(lay == L)[0]
        if not len(sel):
            continue
        x = ((uv[sel, 0] % 1.0) * tw).astype(np.int32) % tw
        y = ((uv[sel, 1] % 1.0) * th).astype(np.int32) % th
        alb[sel] = tex[L][y, x]
    alb *= (tint.astype(np.float32) / 255.0)

    chunks = []
    for m in meta["meta"]:
        v = pos[m["vo"]:m["vo"] + m["nv"]]
        chunks.append(dict(name=m["name"], k=m["k"],
                           lo=v.min(0).astype(np.float32),
                           hi=v.max(0).astype(np.float32),
                           t0=m["io"] // 3, t1=(m["io"] + m["ni"]) // 3))
    hdr = meta["hdr"]
    track = np.frombuffer(open("/tmp/world.bin", "rb").read(), np.float32, count=0)
    raw = open("/tmp/world.bin", "rb").read()
    hl, pad = np.frombuffer(raw[:8], "<u4")
    base = 8 + int(hl) + int(pad)
    to, tl = hdr["tab"]["track"]
    track = np.frombuffer(raw, np.float32, count=tl // 4, offset=base + to).reshape(-1, 10)

    np.savez_compressed(
        CACHE, pos=pos, nrm=nrm, alb=(alb * 255).astype(np.uint8), tri=idx,
        uv=uv, tint=tint, track=track,
        chunk_lo=np.array([c["lo"] for c in chunks], np.float32),
        chunk_hi=np.array([c["hi"] for c in chunks], np.float32),
        chunk_t0=np.array([c["t0"] for c in chunks], np.int64),
        chunk_t1=np.array([c["t1"] for c in chunks], np.int64),
        chunk_kind=np.array([["terr", "road", "built", "tree", "boat",
                              "lampmesh", "boulder"].index(c["k"]) for c in chunks]),
        chunk_name=np.array([c["name"] for c in chunks]),
    )
    print(f"{CACHE}  {nv} verts  {len(idx)} tris  {len(chunks)} chunks")


# --------------------------------------------------------------- materials --
LAY = {k: i for i, k in enumerate(TILES)}


def albedo_rules(pos, nrm, uv, tint, vkind):
    """Assign each vertex a plausible surface, then sample the real tile."""
    tex = [np.asarray(Image.open(os.path.join(TEX, f"{t}_d.jpg")).convert("RGB"),
                      np.float32) / 255.0 for t in TILES]
    th, tw = tex[0].shape[:2]
    n = len(pos)
    layer = np.full(n, LAY["scrub"], np.int32)
    flat = nrm[:, 1]
    steep = np.clip((1.0 - flat) * 1.6, 0, 1)
    h = pos[:, 1]

    terr = vkind == 0
    layer[terr & (h < 7.0)] = LAY["sand"]
    layer[terr & (steep > 0.45) & (h >= 7.0)] = LAY["rock"]
    layer[terr & (steep > 0.80)] = LAY["cliff"]
    m = terr & (steep <= 0.45) & (h >= 7.0)
    patchy = (np.sin(pos[:, 0] * 0.031) * np.sin(pos[:, 2] * 0.027)) > 0.35
    layer[m & patchy] = LAY["dirt"]

    road = vkind == 1
    layer[road] = LAY["asphalt"]
    layer[vkind == 2] = LAY["wall"]
    layer[(vkind == 2) & (flat > 0.62)] = LAY["roof"]
    layer[(vkind == 2) & (flat > 0.90)] = LAY["conc"]
    layer[vkind == 3] = LAY["scrub"]
    layer[vkind == 4] = LAY["plaster"]
    layer[vkind == 5] = LAY["conc"]
    layer[vkind == 6] = LAY["rock"]

    alb = np.zeros((n, 3), np.float32)
    for L in range(len(tex)):
        sel = np.nonzero(layer == L)[0]
        if not len(sel):
            continue
        x = ((uv[sel, 0] % 1.0) * tw).astype(np.int32) % tw
        y = ((uv[sel, 1] % 1.0) * th).astype(np.int32) % th
        alb[sel] = tex[L][y, x]

    # a little per-vertex break-up so tiling does not read as wallpaper
    n1 = np.sin(pos[:, 0] * 0.13 + pos[:, 2] * 0.07) * 0.5 + 0.5
    n2 = np.sin(pos[:, 0] * 0.021 - pos[:, 2] * 0.033 + 1.7) * 0.5 + 0.5
    alb *= (0.72 + 0.26 * n1 * 0.5 + 0.22 * n2)[:, None]
    alb *= (tint.astype(np.float32) / 255.0)
    tree = vkind == 3
    alb[tree] *= np.array([0.48, 0.62, 0.40], np.float32)
    return np.clip(alb, 0.0, 1.0)


if __name__ == "__main__":
    bake()
