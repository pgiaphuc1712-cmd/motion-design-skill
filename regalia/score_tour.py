"""Score for the 30 s REGALIA L-08 in-world film — D minor, stereo 48 kHz.

Written against the shot list in film3d.py:

     0.00  dark, room tone, sub drone creeping in
     1.15  lamps strike            (electrical tick, shimmer, sub)
     2.40  whip pan                (whoosh, riser)
     4.20  reveal                 (soft impact, first chord)
     8.20  profile track          (pulse under, tyre hiss, wheel ticks)
    11.40  orbit + doors          (servos 12.1, latches 12.4-14.0)
    15.40  interior               (pad thins, close and warm)
    16.50  focus rack             (filtered sweep)
    18.40  wheel macro            (mechanical pulse, rising)
    21.40  tail-light swipe       (shimmer sweep, hit)
    24.40  deck lift              (servo 25.2, latch 26.6)
    27.60  dolly zoom             (drop-out, rising sub, tension)
    30.60  light sweep            (bright shimmer, ticks)
    33.60  hero                   (biggest impact, full chord, rumble)
    36.00  lamps out              (everything decays)
    37.20  a beat of silence
    37.90  end card               (single bell, low drone)
"""

from __future__ import annotations

import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "video"))
import audio as A  # noqa: E402

SR = A.SR
DUR = 30.4
N = int(SR * DUR)
A.N = N
A._buf = np.zeros((N, 2), np.float64)

OUT = os.path.join(HERE, "out")
rng = np.random.default_rng(908)

D1, D2, F2, G2, A2, C3 = 36.71, 73.42, 87.31, 98.00, 110.00, 130.81
D3, E3, F3, G3, A3, Bb3, C4, D4, E4, F4, A4, Bb4 = (
    146.83, 164.81, 174.61, 196.00, 220.00, 233.08, 261.63, 293.66, 329.63,
    349.23, 440.00, 466.16)


def tick(gain=1.0, start=0.0, freq=3200.0, length=0.06, pan=0.0, decay=90.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = A.bandpass(noise, freq * 0.5, freq * 1.8, 2)
    e = np.exp(-t * decay) * np.clip(t / 0.0008, 0, 1)
    A.add(band * e * gain, start, pan=pan)


def drone(freq, dur, gain=0.5, start=0.0, bright=0.35, attack=2.4):
    n = int(dur * SR)
    t = np.arange(n) / SR
    v = np.sin(2 * np.pi * freq * t)
    v += 0.55 * np.sin(2 * np.pi * freq * 1.5 * t + 0.4)
    v += 0.30 * np.sin(2 * np.pi * freq * 2.0 * t + 1.1)
    v += 0.12 * bright * np.sin(2 * np.pi * freq * 3.0 * t + 2.0)
    v *= 1.0 + 0.12 * np.sin(2 * np.pi * 0.11 * t)
    v = A.lowpass(v, 170 + 230 * bright, 2)
    e = A.env_asr(n, attack, 3.0, 1.0)
    A.add(v * e * gain, start, pan=0.0)


def air(dur, gain=0.3, start=0.0, lo=600.0, hi=2600.0, rise=False, pan=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    band = A.bandpass(rng.standard_normal(n), lo, hi, 2)
    u = np.clip(t / dur, 0, 1)
    e = (u ** 2.0 if rise else np.sin(np.pi * u) ** 1.4) * np.clip(t / 0.01, 0, 1)
    A.add(band * e * gain, start, pan=pan)


def whoosh(dur, gain=0.3, start=0.0, f0=300.0, f1=4200.0, pan0=0.0, pan1=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    noise = rng.standard_normal(n)
    lo = A.lowpass(noise, 900, 2)
    hi = A.highpass(noise, 1400, 2)
    v = lo * (1 - u) ** 1.5 + hi * u ** 2.0
    e = np.sin(np.pi * np.clip(u, 0, 1)) ** 1.1
    v = (v * e * gain).astype(np.float64)
    pan = pan0 + (pan1 - pan0) * u
    m = np.clip((pan + 1) * 0.5, 0, 1)
    i = int(start * SR)
    seg = min(n, N - i)
    A._buf[i:i + seg, 0] += v[:seg] * np.sqrt(1 - m[:seg])
    A._buf[i:i + seg, 1] += v[:seg] * np.sqrt(m[:seg])
    _ = f0, f1


def chord(root, notes, start, dur=5.2, gain=0.075, bright=0.5, attack=1.3,
          release=2.4, spread=0.30):
    for j, f in enumerate(notes):
        A.pad_note(f, dur, gain=gain, bright=bright, attack=attack, release=release,
                   pan=(-spread + 2 * spread * j / max(len(notes) - 1, 1)), start=start)
    A.pad_note(root * 2, dur, gain=gain * 0.55, bright=bright * 0.8, attack=attack,
               release=release, start=start)


def servo(dur, gain=0.09, start=0.0, f0=210.0, f1=340.0, pan=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    f = f0 + (f1 - f0) * u
    v = np.sin(2 * np.pi * np.cumsum(f) / SR)
    v += 0.4 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    v *= 0.8 + 0.2 * np.sin(2 * np.pi * 31.0 * t)
    e = np.clip(t / 0.05, 0, 1) * np.clip((dur - t) / 0.18, 0, 1)
    A.add(A.lowpass(v, 1500, 2) * e * gain, start, pan=pan)


def rumble(dur, gain=0.4, start=0.0, f0=54.0, rev_amt=1.0, pan=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    rev = np.clip(u * 1.25, 0, 1) * rev_amt
    f = f0 * (1.0 + 0.85 * rev ** 1.4)
    phase = 2 * np.pi * np.cumsum(f) / SR
    v = np.zeros(n)
    for k in range(1, 8):
        v += (1.0 / k) * np.sin(phase * k + 0.3 * k)
    v *= 0.72 + 0.28 * np.sin(2 * np.pi * 19 * t)
    v = A.highpass(v, 42, 1)
    v = A.lowpass(v, 640, 2) * (1.0 - 0.6 * rev) + A.bandpass(v, 600, 3200, 2) * rev
    e = np.clip(t / 0.18, 0, 1) * np.clip((dur - t) / 0.5, 0, 1)
    A.add(np.tanh(v * 1.3) * e * gain, start, pan=pan)


def pulse(dur, gain=0.16, start=0.0, bpm=104.0, lo=180.0, hi=90.0, bright=0.35):
    """Filtered rhythmic sub-pulse: the heartbeat under the middle section."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    step = 60.0 / bpm / 2.0
    v = np.zeros(n)
    k = 0
    while k * step < dur:
        i = int(k * step * SR)
        ln = int(0.16 * SR)
        seg = np.arange(min(ln, n - i)) / SR
        f = 96.0 if k % 2 == 0 else 72.0
        body = np.sin(2 * np.pi * f * seg) * np.exp(-seg * 22.0)
        v[i:i + len(seg)] += body
        k += 1
    v = A.lowpass(v, lo, 2)
    hiss = A.bandpass(rng.standard_normal(n), 2200, 6400, 2)
    env = np.zeros(n)
    k = 0
    while k * step < dur:
        i = int(k * step * SR)
        ln = int(0.05 * SR)
        seg = np.arange(min(ln, n - i)) / SR
        env[i:i + len(seg)] += np.exp(-seg * 160.0)
        k += 1
    v = v * (1.0 - bright * 0.4) + hiss * env * bright * 0.55
    e = np.clip(t / 0.6, 0, 1) * np.clip((dur - t) / 0.8, 0, 1)
    A.add(v * e * gain, start, pan=0.0)
    _ = hi


def shimmer(dur, start, gain=0.05, f0=880.0, f1=2640.0, pan0=-0.6, pan1=0.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    v = np.zeros(n)
    for j, r in enumerate((1.0, 1.5, 2.0, 3.0)):
        f = f0 * r * (1.0 + (f1 / f0 - 1.0) * u * 0.35)
        v += (0.5 ** j) * np.sin(2 * np.pi * np.cumsum(f) / SR + j)
    v = A.highpass(v, 600, 2)
    e = np.sin(np.pi * u) ** 1.8
    m = np.linspace(pan0, pan1, n)
    mm = np.clip((m + 1) * 0.5, 0, 1)
    v = v * e * gain
    i = int(start * SR)
    seg = min(n, N - i)
    A._buf[i:i + seg, 0] += v[:seg] * np.sqrt(1 - mm[:seg])
    A._buf[i:i + seg, 1] += v[:seg] * np.sqrt(mm[:seg])


# ------------------------------------------------------------- arrangement --
# Shot map (tour.py SHOTS):
#   0.00 aerial over the coast town      4.20 side tracking
#   8.60 wheel macro                    12.20 hero front quarter
#  16.80 hero front quarter, long lens  21.40 viaduct crane
#  26.00 pull back and away             30.00 out


def engine(dur, gain=0.10, start=0.0, f0=44.0, f1=52.0, pan=0.0):
    """Road and drivetrain bed: a few detuned partials under a moving road."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 + (f1 - f0) * (t / max(dur, 1e-6))
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = (np.sin(ph) + 0.42 * np.sin(2.01 * ph) + 0.22 * np.sin(3.03 * ph)
           + 0.10 * np.sin(4.97 * ph))
    noise = A.lowpass(rng.standard_normal(n), 320.0, 2) * 0.30
    e = np.clip(t / 0.35, 0, 1) * np.clip((dur - t) / 0.5, 0, 1)
    A.add((sig + noise) * e * gain, start, pan=pan)


def build():
    # ---- 0.0 the coast, drone in the air -------------------------------
    drone(D1, 5.4, gain=0.16, start=0.0, bright=0.10, attack=1.8)
    air(4.4, 0.040, 0.0, 260, 1400)
    engine(5.2, 0.075, 0.0, 40.0, 46.0, pan=-0.1)
    pulse(4.6, 0.070, 0.9, bpm=92.0, bright=0.14)

    # 4.20 cut to the side track
    whoosh(0.80, 0.20, 4.05, pan0=-0.5, pan1=0.4)
    engine(4.6, 0.105, 4.2, 46.0, 54.0, pan=0.15)
    rumble(4.2, 0.15, 4.25, f0=50.0, rev_amt=0.55)
    for i in range(10):
        u = i / 9.0
        tick(0.06 + 0.04 * u, 4.5 + 3.4 * u, 2600 + 1100 * u, 0.04,
             pan=-0.5 + 0.9 * u, decay=150)

    # 8.60 wheel macro: mechanical, tightening
    whoosh(0.55, 0.16, 8.42, pan0=0.35, pan1=-0.3)
    A.riser(2.6, 0.14, 9.0)
    engine(3.7, 0.09, 8.6, 54.0, 62.0, pan=-0.2)
    pulse(3.4, 0.11, 8.7, bpm=124.0, bright=0.26)
    for i in range(18):
        u = i / 17.0
        tick(0.05 + 0.05 * u, 8.8 + 3.2 * u, 3200 + 2600 * u, 0.035,
             pan=-0.6 + 0.7 * u, decay=170)

    # 12.20 first chord, the hero front quarter
    A.impact(0.34, 12.20, size=1.0)
    chord(D3, [A3, D4, F4, E4], 12.20, dur=4.6, gain=0.076, bright=0.50,
          attack=0.9, release=2.4)
    drone(D2, 4.8, gain=0.12, start=12.1, bright=0.26, attack=1.0)
    engine(4.6, 0.11, 12.2, 62.0, 58.0, pan=0.2)
    rumble(4.2, 0.17, 12.2, f0=46.0, rev_amt=0.45)
    A.bell(880.00, 0.045, 13.4, length=2.4, pan=-0.2)

    # 16.80 long lens, second chord, the drive
    whoosh(0.65, 0.15, 16.62, pan0=0.4, pan1=-0.35)
    A.impact(0.24, 16.80, size=0.75)
    chord(Bb3, [D4, F4, Bb4, A4], 16.80, dur=4.6, gain=0.072, bright=0.58,
          attack=0.7, release=2.2)
    engine(4.6, 0.12, 16.8, 58.0, 66.0, pan=0.0)
    pulse(4.4, 0.10, 16.8, bpm=112.0, bright=0.24)
    for i in range(8):
        tick(0.05, 17.0 + i * 0.5, 2200 + 120 * i, 0.04, pan=-0.4 + 0.1 * i,
             decay=160)

    # 21.40 the viaduct: lift, air, shimmer
    whoosh(1.10, 0.22, 21.20, pan0=-0.6, pan1=0.5)
    A.riser(2.4, 0.18, 21.3)
    chord(F2 * 4, [A4, C4, F4], 21.40, dur=4.4, gain=0.062, bright=0.46,
          attack=1.5, release=2.2, spread=0.24)
    drone(D1, 4.6, gain=0.13, start=21.3, bright=0.14, attack=1.2)
    engine(4.6, 0.10, 21.4, 66.0, 60.0, pan=-0.15)
    shimmer(2.6, 21.5, 0.045, 900, 4200, -0.7, 0.7)
    air(3.4, 0.045, 21.5, 500, 3200, rise=True)

    # 26.00 the pull back: biggest chord, then let it go
    A.impact(0.46, 26.00, size=1.3)
    A.impact(0.20, 26.06, size=0.75)
    chord(D3, [A3, D4, F4, A4, E4], 26.00, dur=4.0, gain=0.090, bright=0.66,
          attack=0.45, release=3.0)
    drone(D1, 4.2, gain=0.17, start=25.9, bright=0.32, attack=0.35)
    rumble(3.6, 0.20, 26.0, f0=44.0, rev_amt=0.28)
    engine(3.6, 0.10, 26.0, 60.0, 42.0, pan=0.0)
    A.bell(587.33, 0.070, 27.05, length=3.0, pan=-0.25)
    A.bell(880.00, 0.048, 27.60, length=2.6, pan=0.25)
    air(2.6, 0.035, 26.1, 800, 3000)

    # 28.90 the last of the light
    drone(D1, 1.6, gain=0.09, start=28.85, bright=0.10, attack=0.6)
    A.bell(293.66, 0.055, 29.05, length=2.2, pan=0.0)


def master():
    mix = A._buf
    wet = A.reverb(mix * 0.9, mix=1.0, decay=2.6, length=2.6)
    mix = mix + wet * 0.28

    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1e-6)
    shelf_hi = 1.0 + 1.5 / (1.0 + (2400.0 / f) ** 2)
    shelf_lo = 1.0 - 0.55 / (1.0 + (f / 95.0) ** 2)
    for ch in range(2):
        X = np.fft.rfft(mix[:, ch])
        mix[:, ch] = np.fft.irfft(X * shelf_hi * shelf_lo, N)

    mix /= np.abs(mix).max() + 1e-9
    mix = np.tanh(mix * 1.10)
    mix *= 1.10 / max(np.abs(mix).max(), 1e-9)
    knee = 0.62
    mix = np.where(np.abs(mix) < knee, mix,
                   np.sign(mix) * (knee + (1 - knee) *
                                   np.tanh((np.abs(mix) - knee) / (1 - knee))))

    t = np.arange(N) / SR
    fade = np.clip(t / 0.04, 0, 1) * np.clip((DUR - t) / 0.9, 0, 1)
    mix *= fade[:, None]
    return mix


def main():
    build()
    mix = master()
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "score_tour.wav")
    with wave.open(p, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    print(f"{p}  {DUR:.1f}s  peak {np.abs(mix).max():.3f}")


if __name__ == "__main__":
    main()
