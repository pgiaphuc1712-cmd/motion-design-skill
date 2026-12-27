# MOTION — a 60-second code-driven motion study

A 1-minute motion graphic, rendered entirely from code: 1920×1080, 30 fps,
stereo 48 kHz, H.264 MP4 with a synthesised score.

**Output:** [`motion.mp4`](motion.mp4) · **Poster:** [`poster.png`](poster.png)

Five chapters, five principles from this skill — anticipation, easing, rhythm,
weight, form:

| Time | Chapter | What moves | Principle it demonstrates |
|------|---------|-----------|---------------------------|
| 0:00 | Intro | a dot, a ring, a grid | staging, ambient life |
| 0:02–0:12 | **01 Anticipation** | an orb winds up, launches, hits an invisible wall, settles | anticipation → action → follow-through; ease-out entry, ease-in exit; squash & stretch |
| 0:12–0:22 | **02 Easing** | three dots race the same distance under linear / ease-out / spring | same distance, same duration, different *feeling*; deceleration vs overshoot |
| 0:22–0:32 | **03 Rhythm** | 13×7 grid pulsing on a diagonal beat wave | stagger, syncopation, 1/3 rule (small amplitudes, many elements) |
| 0:32–0:42 | **04 Weight** | a heavy block falls and slams; a light orb drifts and settles | mass is felt: gravity easing, contact shadows, shockwaves, screen shake |
| 0:42–0:52 | **05 Form** | 380 particles spiral in and resolve into the mark | chaos → order; a long-form reveal (600 ms+) |
| 0:52–1:00 | End card | mark, wordmark, tagline | brand motion identity, breathing ambient layer |

## How it is made

No After Effects, no browser, no GPU, no asset files.

```
scene.py    SDF rasteriser: circles, balls (shaded), rounded rects, arcs,
            dashed lines, additive glows, film grain, vignette, text masks
render.py   the film: a timeline of eased intervals, one function per chapter
audio.py    the score: pads, sub bass, kick/hats/clap, bells, whooshes and
            impacts, all synthesised with numpy on the same 120 BPM grid
```

Every frame is computed from scratch in numpy. Shapes are signed-distance
fields evaluated only inside their bounding boxes, so edges are antialiased at
1080p without supersampling and each frame costs ~0.25 s on one core.
Typography is rasterised once per size/tracking pair with Pillow and cached.

The picture and the sound share one clock: 120 BPM, one beat every 0.5 s. Chapter
cuts land on bar lines (12, 22, 32, 42, 52 s), the orb's impact is at 6.95 s in
both code paths, and the kick pattern in `audio.py` is written against the same
`BEAT` constant that drives the grid pulses.

## Motion system

- **Personality:** premium + energetic — long, decelerating reveals, one
  signature curve (`out_cubic`/`out_expo`) for 80% of entrances, spring only
  where mass or overshoot is the point.
- **Three layers everywhere:** primary (the orb, the dots, the masses),
  secondary (rings, shadows, trails, converging particles), ambient (drifting
  dust, slow background glow, grain).
- **1/3 rules:** no element travels more than a third of the frame without a
  keyframe change; at most a third of the grid is in active motion at once.
- **Never linear for spatial movement** — linear appears in chapter 02 on
  purpose, as the control case the other two easings are compared against.

## Render it

```bash
cd video
python3 -m venv .venv && .venv/bin/pip install numpy pillow imageio-ffmpeg
./.venv/bin/python audio.py                     # -> out/score.wav  (~8 s)
../.venv/bin/python render.py --video --out motion.mp4 --workers 2   # ~7 min on 2 cores
```

Preview helpers:

```bash
./.venv/bin/python render.py --stills 6.2 15.4 34.1   # PNGs in out/stills/
./.venv/bin/python -c "import render; render.contact_sheet([1,6,15,25,34,47,56],'out/sheet.png')"
```

`ffmpeg` comes from the `imageio-ffmpeg` wheel, so nothing needs to be installed
system-wide. Rendering is embarrassingly parallel: `--workers N` scales with
cores (`--start` / `--end` render a slice, handy for iterating on one chapter).

## Notes

- 1080p30, H.264 High, CRF 22, faststart, AAC 192 kb/s — ~25 MB for the minute.
- Everything is deterministic (fixed RNG seeds), so re-renders are identical.
- The score is original and generated at build time; `out/score.wav` is not
  committed, only the muxed MP4.
