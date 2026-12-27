# REGALIA L-08 — a 3D studio film

A 55-second film of car 09 from the Car Design Studio archive, rendered from the
actual 3D model — `assets/Regalia.glb` — by a CPU rasteriser. Every frame is a
real camera move through the model: nothing in the picture is a still, a render
plate or a screen recording. The doors open, the rear deck lifts, the wheels
turn, the lamps switch on and off, and the camera orbits, cranes and tracks
around them.

Output: `regalia_3d.mp4` (1920×1080, 2.39:1 letterbox, 30 fps, H.264 + AAC),
`poster.png`.

There is no GPU and no browser in the build environment, so the renderer is
written from scratch: `glb.py` parses the GLB and bakes the node graph into a
triangle soup, `raster.py` is a numba scanline rasteriser with a GGX +
clearcoat shader, and `scene3d.py` wraps it with a camera, part articulation
and tone mapping.

## Pipeline

| file | role |
|------|------|
| `glb.py` | GLB parse → world-space triangle soup (1.28 M tris), materials, animated-node pivots → `assets/regalia_cache.npz` |
| `raster.py` | 16-band parallel scanline rasteriser, opaque + alpha passes, GGX specular, clearcoat, procedural softbox studio |
| `scene3d.py` | camera basis, per-part rotation about pivots, backface culling, two-sided normal fix, ACES tone map |
| `film3d.py` | the shot list, lamp state, part animation, grade, end card, x264 encode |
| `score3d.py` | the 55 s score (synthesis from `../video/audio.py`) |

Both `assets/Regalia.glb` (18.8 MB, from `Regalia-L08-Archive.zip` on Drive) and
the baked `assets/regalia_cache.npz` (44 MB) are kept out of git — drop the GLB
back in before rebuilding.

Rebuild:

```sh
.venv/bin/python glb.py        # bake the cache from assets/Regalia.glb
.venv/bin/python score3d.py    # out/score3d.wav
.venv/bin/python film3d.py --all
```

A single frame for checking: `python film3d.py --still 22.0` (writes
`out/still_022.0.png`).

## The cut

Geometry notes that drive the numbers: the car is 5.3 m long on X, the nose is
at −X, wheelbase 3.27 m, roof height 1.53 m. The four door groups hinge on the
front and rear edges, the rear deck hinges at its leading edge, the wheels spin
about Z through their own centres.

| time | shot | camera | parts |
|------|------|--------|-------|
| 0–7 | ignition | creep in from a low three-quarter, 9.6 m → 8.2 m | headlamps strike at 2.0 s |
| 7–15 | profile | lateral track at 12.6 m, 56–62 mm | wheels begin to turn at 11.4 s |
| 15–26 | doors | 92° orbit, 10.8 m → 9.0 m, rising | all four doors swing to 54° at 17–19.6 s |
| 26–33 | nose | low glide across the front wing, 52–62 mm | — |
| 33–40 | rear deck | crane up behind the car | deck lifts 33° at 35–37.4 s |
| 40–47 | wheel pass | low lateral track at 4.5 m | wheels spin at 11 rad/s, camera passes the arch |
| 47–55 | departure | pull back 7.6 m → 11.8 m and up to 3.3 m | doors and deck close, lamps fade at 50.2 s, end card at 53 s |

The picture is lit as a photographic studio rather than as a level: a key, a
cool rim and a kicker that stay camera-relative (a re-light per setup, as a car
shoot does), a world-locked environment of four soft strips plus a thin horizon
strip that gives the paint its long highlight, and a hemispheric fill. Paint and
trim come straight from the GLB's PBR values — teal metallic, ivory, copper,
bronze wheels, clearcoat over all of it.

Two things the model needed that a GPU pipeline would have hidden: 46 % of the
triangles are baked from mirrored nodes and arrive inside-out (fixed by aligning
each triangle's geometric normal with its vertex normals), and the panel shells
are single-sided, so the shader flips the normal toward the eye before shading.

## The score

`score3d.py` builds 55.4 s in D minor from the same primitives as the rest of
the repo: a drone under the dark room, the first Dm(add9) pad on the profile,
four servo-and-latch pairs as the doors open, sharp metal ticks on the nose
detail, one impact and a latch on the rear deck, a filtered saw rumble while the
camera passes the wheel, and the largest chord on the departure. RMS −17 dBFS,
peak −0.5 dBFS.

## Frames

`out/still_*.png` are single-frame checks from the shot list. `poster.png` is
grab 21.5 s — the doors at full swing.
