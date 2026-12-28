# REGALIA L-08 — a 40-second commercial

A film of car 09 from the Car Design Studio archive, rendered from the actual 3D
model — `assets/Regalia.glb` — by a CPU rasteriser. Every frame is a real camera
move through the model: nothing in the picture is a still, a render plate or a
screen recording. The doors open, the rear deck lifts, the wheels turn, the lamps
switch on and off, and the camera tracks, orbits and cranes around them.

Output: `regalia_3d.mp4` (1920×1080, 2.39:1 letterbox, 24 fps, H.264 + AAC),
`poster.png`.

There is no GPU and no browser in the build environment, so the renderer is
written from scratch: `glb.py` parses the GLB and bakes the node graph into a
triangle soup, `raster.py` is a numba scanline rasteriser with a GGX +
clearcoat shader, and `scene3d.py` wraps it with a camera, a mirrored floor
pass, part articulation and tone mapping.

## Pipeline

| file | role |
|------|------|
| `glb.py` | GLB parse → world-space triangle soup (1.28 M tris), materials, animated-node pivots → `assets/regalia_cache.npz` |
| `raster.py` | 16-band parallel scanline rasteriser, opaque + alpha passes, GGX specular, clearcoat, procedural softbox environment, glossy floor with contact shadow |
| `scene3d.py` | camera basis, per-part rotation about pivots, backface culling, mirrored-floor pass, vertical smear of the reflection, ACES tone map |
| `film3d.py` | shot list, lens (DOF, bloom/halation, CA, vignette, grain), grade, shutters, end card, x264 encode |
| `score3d.py` | the 40 s score (synthesis from `../video/audio.py`) |

Both `assets/Regalia.glb` (18.8 MB, from `Regalia-L08-Archive.zip` on Drive) and
the baked `assets/regalia_cache.npz` (44 MB) are kept out of git — drop the GLB
back in before rebuilding.

Rebuild:

```sh
.venv/bin/python glb.py        # bake the cache from assets/Regalia.glb
.venv/bin/python score3d.py    # out/score3d.wav
.venv/bin/python film3d.py --all
```

Checks: `film3d.py --still 22.0` renders one frame at full size;
`film3d.py --scale 0.25 --step 2` writes a fast animatic to `out/preview.mp4`.

## The cut

Geometry notes that drive the numbers: the car is 5.3 m long on X, the nose is
at −X, wheelbase 3.27 m, roof height 1.53 m. The four door groups hinge on the
front and rear edges, the rear deck hinges at its leading edge, the wheels spin
about Z through their own centres.

| time | shot | camera | parts |
|------|------|--------|-------|
| 0.0–2.4 | lamp macro | 96 mm drift across the headlamp, 2.9 m | lamps strike at 1.15 s |
| 2.4–4.2 | whip | snap pan, 3 shutter samples | — |
| 4.2–8.2 | reveal | low push, 46→56 mm, bumper height | — |
| 8.2–11.4 | profile track | lateral at 13.6 m, 62→58 mm | wheels turn from 8.9 s |
| 11.4–15.4 | doors | 54° orbit, 8.6→7.1 m, rising | all four doors to 54° at 11.75–13.55 s |
| 15.4–18.4 | interior | through the glass, 48→54 mm | focus rack 2.3→3.35 m at 16.5–17.7 s |
| 18.4–21.2 | wheel | 88→96 mm on the caliper | wheels at 5.2 rad/s |
| 21.2–24.4 | tail | 76→84 mm on the corner cluster | tail bar swells 21.4–22.4 s |
| 24.4–27.6 | deck | crane up behind, 56→66 mm | deck lifts 21° at 25.1–26.5 s |
| 27.6–30.6 | vertigo | dolly out with focal 7.4 × distance | — |
| 30.6–33.6 | light sweep | slow drift, a strip rakes the flank | — |
| 33.6–37.9 | finale | pull back 12 m and up to 3 m | doors and deck close, lamps fade at 36–37.1 s |
| 37.9–40.0 | end card | — | — |

## What makes it read as a commercial

* **Glossy floor.** The shell is drawn a second time mirrored through y=0 before
  the floor pass, then the floor blends it back at `refl·exp(−r²·0.03)`, softened
  by a vertical smear and killed under the sills by a contact term. That is the
  wet-studio look, and it costs one extra pass.
* **Layered paint.** The environment is seven directional softbox lobes with
  per-source exponents — a crisp overhead strip for the highlight line, a broad
  low-frequency card so the flank has a value ramp instead of a flat fill, a cool
  side and a warm kicker so the two ends of the car separate. Clearcoat sits on
  top through a second Fresnel lobe.
* **A real lens.** Depth of field from the depth buffer with a three-level
  bokeh ramp, bloom and warm halation on anything over 0.7 linear, 0.18 %
  chromatic aberration, radial vignette, and grain. The horizon glow in the
  background is placed by projecting the horizon through the actual focal length,
  so it stays put as the camera tilts.
* **A 180° shutter.** Every frame is 1–3 sub-frames integrated across half a
  frame of time, so the whip pan streaks and the wheels blur while the body stays
  sharp.
* **Grade.** ACES tone curve, cool shadows / warm highlights split tone, an
  S-curve that protects blacks.

## The score

`score3d.py` builds 40.4 s in D minor from the same primitives as the rest of the
repo: a sub drone in the dark, an electrical tick and shimmer as the lamps
strike, a whoosh through the whip, the first Dm(add9) pad on the reveal, a
filtered pulse under the middle, four servo-and-latch pairs on the doors, a
quieter F chord for the interior, a rising mechanical figure on the wheel, a
shimmer sweep on the tail bar, a whoosh into the deck, a drop-out and rising sub
through the vertigo move, the biggest impact and chord on the hero, then
everything closing as the lamps go out — a beat of near-silence — and one bell
on the card.

## Frames

`out/still_*.png` are single-frame checks; `out/sheet_v3*.png` are contact sheets
from the shot list. `poster.png` is grab 22.9 s — the tail-light macro.
