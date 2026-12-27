"""REGALIA L-08 — the 3D film.

Real camera moves through the actual GLB: a CPU rasteriser (raster.py) shot
list with opening doors, bonnet, boot, spinning wheels and switched lamps.

    python film3d.py --still 3.2          # one frame to out/still_3.2.png
    python film3d.py --all                # the whole film
    python film3d.py --range 12 18        # a slice (seconds)
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scene3d as S3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

RW, RH = 1920, 804          # 2.39:1 render
FW, FH = 1920, 1080         # padded delivery
OFF_Y = (FH - RH) // 2
FPS = 30
DUR = 55.0

# emissive material index groups (see the material table in glb.py)
L_HEAD = (7, 8)
L_TAIL = (9,)
L_AMBER = (10,)
L_INT = (24, 28, 29)

FRONT_DOORS = ("Door_RR", "Door_FR")   # +Z and -Z, hinged at the front edge
REAR_DOORS = ("Door_FL", "Door_RL")    # +Z and -Z, hinged at the rear edge
BONNET = "Boot"                        # group named "Boot" is at the nose (-X)
BOOTLID = "Hood"                       # group named "Hood" is the rear deck (+X)
WHEELS = ("Wheel_FR", "Wheel_FL", "Wheel_RR", "Wheel_RL")


# ------------------------------------------------------------------ easing --
def ss(a, b, t):
    """smoothstep of t between a and b."""
    if b == a:
        return 1.0 if t >= b else 0.0
    u = min(max((t - a) / (b - a), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def ease_out(u):
    u = min(max(u, 0.0), 1.0)
    return 1.0 - (1.0 - u) ** 3


def ease_io(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def vlerp(a, b, u):
    return tuple(lerp(x, y, u) for x, y in zip(a, b))


# ------------------------------------------------------------------- shots --
# each shot: (start, end, exposure, fn(t_local, u) -> dict)
def shot_ignition(t, u):
    e = ease_io(u)
    pos = vlerp((-9.6, 0.62, -4.9), (-8.2, 1.02, -3.9), e)
    tgt = vlerp((0.15, 0.56, 0.10), (0.02, 0.64, 0.0), e)
    return dict(pos=pos, tgt=tgt, focal=lerp(54, 62, e),
                lamps=dict(head=ss(2.0, 2.7, t), tail=0.0, interior=0.0),
                exposure=lerp(0.9, 1.45, ss(0.4, 3.0, t)),
                state={})


def shot_profile(t, u):
    x = lerp(-1.25, 1.05, ease_io(u))
    spin = ss(11.4, 13.4, t) * (t - 11.4) * 2.1
    return dict(pos=(x, 1.08, 12.6), tgt=(x - 0.45, 0.70, 0.0),
                focal=lerp(62, 56, u),
                lamps=dict(head=1.0, tail=1.0, interior=ss(13.2, 14.6, t)),
                exposure=1.42,
                floor=dict(shadow=0.9, radius=9.0),
                state={w: (0, 0, spin) for w in WHEELS})


def shot_doors(t, u):
    ang = math.radians(196 + 30 * ss(0.0, 0.30, u) + 62 * ss(0.40, 1.0, u))
    r = lerp(10.8, 9.0, ease_io(u))
    h = lerp(1.05, 1.45, ease_io(u))
    pos = (0.10 + r * math.cos(ang), h, r * math.sin(ang))
    tgt = (0.08, lerp(0.68, 0.76, ease_io(u)), 0.0)
    open_a = math.radians(54) * ss(16.6, 18.6, t)
    wig = math.radians(1.2) * math.sin(t * 6.0) * ss(19.6, 21.0, t) * (1 - ss(21.4, 22.4, t))
    a = open_a + wig
    state = {"Door_RR": (0, -a, 0), "Door_FL": (0, a, 0),
             "Door_FR": (0, a, 0), "Door_RL": (0, -a, 0)}
    return dict(pos=pos, tgt=tgt, focal=lerp(52, 46, u),
                lamps=dict(head=1.0, tail=1.0, interior=lerp(0.55, 1.0, ss(20.6, 22.0, t))),
                exposure=1.40, state=state)


def shot_nose(t, u):
    """Low glide across the nose: lamps, grille, the shoulder of the wing."""
    e = ease_io(u)
    pos = vlerp((-7.3, 0.92, -3.35), (-5.3, 0.56, -1.75), e)
    tgt = vlerp((-1.60, 0.80, -0.50), (-1.30, 0.64, -0.30), e)
    open_a = math.radians(54)
    state = {"Door_RR": (0, -open_a, 0), "Door_FL": (0, open_a, 0),
             "Door_FR": (0, open_a, 0), "Door_RL": (0, -open_a, 0)}
    return dict(pos=pos, tgt=tgt, focal=lerp(52, 62, e),
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=lerp(1.52, 1.44, e), state=state)


def shot_bonnet(t, u):
    e = ease_io(u)
    pos = vlerp((7.1, 0.92, 6.3), (5.5, 1.92, 4.7), e)
    tgt = vlerp((0.85, 0.70, 0.0), (0.55, 0.78, 0.0), e)
    lift = math.radians(33) * ss(35.0, 37.4, t)
    state = {BOOTLID: (0, 0, lift)}
    return dict(pos=pos, tgt=tgt, focal=lerp(54, 64, e),
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.42, state=state)


def shot_wheels(t, u):
    x = lerp(-2.35, 1.15, ease_io(u))
    spin = (t - 40.0) * 11.0
    return dict(pos=(x, 0.62, 4.55), tgt=(x - 0.55, 0.55, 0.0), focal=lerp(52, 58, u),
                lamps=dict(head=1.0, tail=1.0, interior=1.0),
                exposure=1.34,
                state={w: (0, 0, spin) for w in WHEELS})


def shot_depart(t, u):
    e = ease_io(u)
    pos = vlerp((7.6, 1.55, 7.7), (11.8, 3.30, 11.2), e)
    tgt = vlerp((0.1, 0.66, 0.0), (0.1, 0.62, 0.0), e)
    close = 1.0 - ss(46.6, 48.6, t)
    state = {"Door_RR": (0, -math.radians(54) * close, 0),
             "Door_FL": (0, math.radians(54) * close, 0),
             "Door_FR": (0, math.radians(54) * close, 0),
             "Door_RL": (0, -math.radians(54) * close, 0),
             BOOTLID: (0, 0, math.radians(33) * close)}
    lamp = 1.0 - ss(50.2, 51.6, t)
    return dict(pos=pos, tgt=tgt, focal=lerp(52, 42, e),
                lamps=dict(head=lamp, tail=lamp, interior=lamp * 0.6),
                exposure=lerp(1.40, 1.10, ss(49.0, 53.0, t)), state=state)


SHOTS = [
    (0.0, 7.0, shot_ignition),
    (7.0, 15.0, shot_profile),
    (15.0, 26.0, shot_doors),
    (26.0, 33.0, shot_nose),
    (33.0, 40.0, shot_bonnet),
    (40.0, 47.0, shot_wheels),
    (47.0, 55.0, shot_depart),
]


def frame_spec(t):
    for a, b, fn in SHOTS:
        if a <= t < b:
            u = (t - a) / (b - a)
            d = fn(t, u)   # shots key event timing off the global clock
            # global fade in / out
            fade = min(1.0, ss(0.0, 1.4, t)) * (1.0 - ss(52.6, 53.9, t))
            d["fade"] = fade
            return d
    return None


# ------------------------------------------------------------------- lamps --
def apply_lamps(scene, lamps):
    base = scene.emis_base
    scene.material[:, 5:8] = base
    for grp, key in ((L_HEAD, "head"), (L_TAIL, "tail"), (L_AMBER, "amber"),
                     (L_INT, "interior")):
        k = float(lamps.get(key, 1.0))
        for m in grp:
            scene.material[m, 5:8] = base[m] * k


# -------------------------------------------------------------------- post --
def make_vignette(w, h, strength=0.42):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx - w * 0.5) / (w * 0.5)
    y = (yy - h * 0.5) / (h * 0.5)
    r = np.sqrt(x * x * 0.72 + y * y * 0.88)
    return np.clip(1.0 - strength * np.clip(r - 0.28, 0, None) ** 1.55, 0, 1)[..., None]


def finish(img, exposure, fade, vign, rng):
    c = np.maximum(img, 0.0) * exposure
    out = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    np.clip(out, 0.0, 1.0, out=out)
    out = np.power(out, 1.0 / 2.2)
    out *= vign
    out *= fade
    b = (out * 255.0 + rng.normal(0.0, 0.85, out.shape[:2] + (1,))).astype(np.int16)
    return np.clip(b, 0, 255).astype(np.uint8)


def end_card(u):
    img = Image.new("RGB", (FW, FH), (4, 6, 7))
    d = ImageDraw.Draw(img)
    a = ss(0.10, 0.55, u) * (1.0 - ss(0.82, 1.0, u))
    col = tuple(int(c * a) for c in (226, 231, 234))
    try:
        f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 44)
        f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((FW // 2, FH // 2 - 26), "REGALIA  L-08", font=f1, fill=col, anchor="mm")
    d.text((FW // 2, FH // 2 + 34), "a  three-dimensional  study", font=f2,
           fill=tuple(int(c * 0.62) for c in col), anchor="mm")
    w = int(120 * a)
    if w > 1:
        d.line([(FW // 2 - w, FH // 2 + 4), (FW // 2 + w, FH // 2 + 4)],
               fill=tuple(int(c * 0.5) for c in col), width=1)
    return np.asarray(img)


# ------------------------------------------------------------------ render --
def render_frame(scene, rd, t, vign, rng):
    if t >= 53.0:
        return end_card((t - 53.0) / 2.0)
    d = frame_spec(t)
    if d is None:
        return np.zeros((FH, FW, 3), np.uint8)
    apply_lamps(scene, d["lamps"])
    img, _ = rd.render(scene, d["pos"], d["tgt"], focal=d["focal"],
                       state=d["state"], floor=d.get("floor"))
    rgb = finish(img, d["exposure"], d["fade"], vign, rng)
    out = np.zeros((FH, FW, 3), np.uint8)
    out[OFF_Y:OFF_Y + RH] = rgb
    return out


def replace_and_encode(scene, rd, vign, rng, a, b):
    """Keep every frame outside [a, b) from the existing cut, re-render inside."""
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    src = os.path.join(HERE, "regalia_3d.mp4")
    tmp = os.path.join(HERE, "regalia_3d_tmp.mp4")
    wav = os.path.join(OUT, "score3d.wav")
    nfr = int(round(DUR * FPS))
    i0, i1 = int(round(a * FPS)), int(round(b * FPS))

    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}",
           "-r", str(FPS), "-i", "pipe:0", "-i", wav,
           "-c:v", "libx264", "-preset", "slow", "-crf", "19",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-tune", "film",
           "-movflags", "+faststart", "-g", str(FPS * 2),
           "-c:a", "aac", "-b:a", "192k", "-shortest", tmp]
    out = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    dec = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-i", src,
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    fsz = FW * FH * 3
    t0 = time.time()
    for i in range(nfr):
        buf = dec.stdout.read(fsz)
        if len(buf) < fsz:
            break
        if i0 <= i < i1:
            buf = render_frame(scene, rd, i / FPS, vign, rng).tobytes()
        out.stdin.write(buf)
        if i % 120 == 0:
            print(f"  {i}/{nfr}  {time.time() - t0:5.1f}s", flush=True)
    dec.stdout.close()
    dec.wait()
    out.stdin.close()
    out.wait()
    os.replace(tmp, src)
    print(f"replaced {a:.1f}-{b:.1f}s in {src} in {(time.time() - t0) / 60:.1f} min")


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    scene = S3.Scene()
    scene.emis_base = scene.material[:, 5:8].copy()
    rd = S3.Renderer(RW, RH)
    vign = make_vignette(RW, RH)
    rng = np.random.default_rng(7)

    if "--still" in args:
        for t in args[args.index("--still") + 1:]:
            tf = float(t)
            t0 = time.time()
            rgb = render_frame(scene, rd, tf, vign, rng)
            p = os.path.join(OUT, f"still_{tf:05.1f}.png")
            Image.fromarray(rgb).save(p)
            print(f"{p}  {time.time() - t0:.1f}s")
        return

    if "--replace" in args:
        i = args.index("--replace")
        replace_and_encode(scene, rd, vign, rng, float(args[i + 1]), float(args[i + 2]))
        return

    a, b = 0.0, DUR
    if "--range" in args:
        i = args.index("--range")
        a, b = float(args[i + 1]), float(args[i + 2])
    n0, n1 = int(round(a * FPS)), int(round(b * FPS))
    total = n1 - n0
    path = os.path.join(HERE, "regalia_3d.mp4")

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    wav = os.path.join(OUT, "score3d.wav")
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}",
           "-r", str(FPS), "-i", "pipe:0"]
    if os.path.exists(wav):
        cmd += ["-ss", f"{a:.3f}", "-i", wav]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", "19",
            "-pix_fmt", "yuv420p", "-profile:v", "high", "-tune", "film",
            "-movflags", "+faststart", "-g", str(FPS * 2)]
    if os.path.exists(wav):
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [path]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n0, n1):
        t = i / FPS
        proc.stdin.write(render_frame(scene, rd, t, vign, rng).tobytes())
        if i % 30 == 0:
            rate = (i - n0 + 1) / max(time.time() - t0, 1e-6)
            eta = (n1 - i - 1) / max(rate, 1e-9) / 60
            print(f"  {i - n0 + 1}/{total}  {rate:4.2f} fps  eta {eta:4.1f} min",
                  flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"wrote {path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
