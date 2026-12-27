"""Load Regalia.glb, bake node transforms, cache a triangle soup for the
software rasteriser.

The model is 243 meshes / 618 k triangles with a real node tree, so the parts
that can move (four doors, hood, boot, four wheels) are kept as separate
groups and re-transformed per frame around their hinge.

    python glb.py            # writes assets/regalia_cache.npz and prints a report
"""

from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GLB = os.path.join(HERE, "assets", "Regalia.glb")
CACHE = os.path.join(HERE, "assets", "regalia_cache.npz")

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
      5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

# node groups that animate; pivot is the node's own translation (the hinge)
GROUPS = ["Door_FR", "Door_FL", "Door_RR", "Door_RL", "Hood", "Boot",
          "Wheel_FR", "Wheel_FL", "Wheel_RR", "Wheel_RL"]


def _trs(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float32).reshape(4, 4).T
    t = np.eye(4, dtype=np.float32)
    if "translation" in node:
        t[:3, 3] = node["translation"]
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], np.float32)
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = r
        t = t @ m
    if "scale" in node:
        s = np.eye(4, dtype=np.float32)
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
        t = t @ s
    return t


def load_glb():
    data = open(GLB, "rb").read()
    off, chunks = 12, []
    while off < len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunks.append((ctype, off + 8, clen))
        off += 8 + clen
    gj = json.loads(data[chunks[0][1]:chunks[0][1] + chunks[0][2]].decode("utf-8"))
    bin_off = chunks[1][1]
    blob = data[bin_off:bin_off + chunks[1][2]]

    def accessor(i):
        a = gj["accessors"][i]
        bv = gj["bufferViews"][a["bufferView"]]
        n, comp = a["count"], NC[a["type"]]
        dt = CT[a["componentType"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(blob, dtype=dt, count=n * comp, offset=start)
        return arr.reshape(n, comp).astype(np.float32 if dt == np.float32 else np.int64)

    mats = gj["materials"]
    mat_albedo = np.ones((len(mats), 3), np.float32)
    mat_metal = np.zeros(len(mats), np.float32)
    mat_rough = np.ones(len(mats), np.float32) * 0.5
    mat_emis = np.zeros((len(mats), 3), np.float32)
    mat_alpha = np.ones(len(mats), np.float32)
    mat_cc = np.zeros(len(mats), np.float32)
    for i, m in enumerate(mats):
        p = m.get("pbrMetallicRoughness", {})
        bc = p.get("baseColorFactor", [1, 1, 1, 1])
        mat_albedo[i] = bc[:3]
        mat_alpha[i] = bc[3]
        mat_metal[i] = p.get("metallicFactor", 1.0)
        mat_rough[i] = p.get("roughnessFactor", 1.0)
        e = m.get("emissiveFactor", [0, 0, 0])
        s = m.get("extensions", {}).get("KHR_materials_emissive_strength", {}) \
            .get("emissiveStrength", 1.0)
        mat_emis[i] = np.array(e, np.float32) * s
        cc = m.get("extensions", {}).get("KHR_materials_clearcoat", {})
        mat_cc[i] = cc.get("clearcoatFactor", 0.0)

    nodes = gj["nodes"]
    world = {}
    node_group = {}
    group_of = {}
    pivots = []

    def walk(i, parent, group):
        n = nodes[i]
        m = parent @ _trs(n)
        world[i] = m
        name = n.get("name", "")
        g = group
        if name in GROUPS and name not in group_of:
            group_of[name] = len(pivots)
            pivots.append(m[:3, 3].copy())
            g = group_of[name]
        node_group[i] = g
        for c in n.get("children", []):
            walk(c, m, g)

    for root in gj["scenes"][gj.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4, dtype=np.float32), -1)

    verts, norms, tris, tmat, vgroup = [], [], [], [], []
    voff = 0
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        M = world[i]
        nm = np.linalg.inv(M[:3, :3]).T
        g = node_group.get(i, -1)
        for prim in gj["meshes"][n["mesh"]]["primitives"]:
            pos = accessor(prim["attributes"]["POSITION"])
            nor = accessor(prim["attributes"]["NORMAL"]) if "NORMAL" in prim["attributes"] \
                else np.zeros_like(pos)
            idx = accessor(prim["indices"]).reshape(-1, 3) if "indices" in prim else \
                np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
            p = pos @ M[:3, :3].T + M[:3, 3]
            q = nor @ nm[:3, :3].T
            q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)
            verts.append(p.astype(np.float32))
            norms.append(q.astype(np.float32))
            tris.append((idx + voff).astype(np.int32))
            tmat.append(np.full(len(idx), prim.get("material", 0), np.int16))
            vgroup.append(np.full(len(p), g, np.int8))
            voff += len(p)

    V = np.concatenate(verts)
    Nn = np.concatenate(norms)
    T = np.concatenate(tris)
    TM = np.concatenate(tmat)
    VG = np.concatenate(vgroup)

    # animated meshes sit under their group node, so re-tag per triangle
    out = dict(verts=V, norms=Nn, tris=T, tmat=TM, vgroup=VG,
               mat_albedo=mat_albedo, mat_metal=mat_metal, mat_rough=mat_rough,
               mat_emis=mat_emis, mat_alpha=mat_alpha, mat_cc=mat_cc,
               pivots=np.array(pivots, np.float32),
               group_names=np.array(GROUPS))
    np.savez(CACHE, **out)
    return out


if __name__ == "__main__":
    d = load_glb()
    print("verts", d["verts"].shape, "tris", d["tris"].shape)
    print("groups", d["group_names"], d["pivots"])
    print("bounds", d["verts"].min(0), d["verts"].max(0))
    print("alpha<1 materials", np.where(d["mat_alpha"] < 0.99)[0],
          d["mat_alpha"][d["mat_alpha"] < 0.99])
    print("cache ->", CACHE, os.path.getsize(CACHE) // 1024, "KB")
