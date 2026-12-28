"""Score for the 40 s REGALIA L-08 commercial — D minor, stereo 48 kHz.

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
DUR = 40.4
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
def build():
    # ---- 0.0 room tone, sub creeping in --------------------------------
    drone(D1, 6.0, gain=0.17, start=0.0, bright=0.12, attack=2.6)
    air(3.6, 0.030, 0.0, 300, 1500)

    # 1.15 lamps strike
    whoosh(0.55, 0.10, 1.05, pan0=-0.3, pan1=0.2)
    tick(0.26, 1.15, 5200, 0.05, pan=0.05)
    tick(0.18, 1.19, 3000, 0.09, pan=0.05, decay=45)
    A.impact(0.16, 1.16, size=0.5)
    shimmer(1.5, 1.20, 0.040, 1400, 4200, -0.5, 0.5)
    A.bell(1174.66, 0.050, 1.22, length=2.2, pan=-0.15)

    # 2.40 whip -> 4.20 reveal
    whoosh(1.05, 0.34, 2.35, pan0=-0.7, pan1=0.5)
    air(1.7, 0.05, 2.6, 700, 4200, rise=True)
    A.riser(1.9, 0.17, 2.35)

    # 4.20 reveal
    A.impact(0.30, 4.20, size=0.9)
    chord(D3, [A3, D4, F4, E4], 4.20, dur=4.6, gain=0.072, bright=0.52,
          attack=1.1, release=2.4)
    drone(D2, 5.0, gain=0.13, start=4.10, bright=0.30, attack=1.2)

    # 8.20 profile track
    rumble(3.4, 0.20, 8.20, f0=48.0, rev_amt=0.55)
    pulse(7.4, 0.10, 8.20, bpm=100.0, bright=0.18)
    for i in range(12):
        u = i / 11.0
        tick(0.09 + 0.05 * u, 8.8 + 2.4 * u, 2500 + 900 * u, 0.045,
             pan=-0.45 + 0.9 * u, decay=150)

    # 11.40 orbit + doors
    air(2.4, 0.055, 11.5, 600, 3000, rise=True)
    A.riser(2.2, 0.15, 11.6)
    for i, t0 in enumerate((12.10, 12.32, 12.62, 12.86)):
        servo(1.55, 0.080, t0, 190 + 14 * i, 330 + 20 * i, pan=-0.45 + 0.30 * i)
        tick(0.26, t0 + 0.02, 1900, 0.07, pan=-0.45 + 0.30 * i, decay=60)
        tick(0.20, t0 + 1.10, 1250, 0.09, pan=-0.45 + 0.30 * i, decay=45)
    chord(D3, [D4, F4, A4, C4], 12.4, dur=3.6, gain=0.070, bright=0.58,
          attack=1.4, release=2.2)

    # 15.40 interior — thinner, closer, warmer
    chord(F2 * 2, [A3, C4, F4], 15.4, dur=3.4, gain=0.068, bright=0.36,
          attack=0.9, release=1.8, spread=0.18)
    drone(D1, 3.6, gain=0.10, start=15.3, bright=0.16, attack=0.8)
    air(2.4, 0.028, 15.45, 1100, 4200)
    # 16.50 focus rack
    whoosh(1.25, 0.10, 16.5, pan0=0.35, pan1=-0.15)
    tick(0.10, 17.72, 4200, 0.05, pan=-0.1)

    # 18.40 wheel macro
    pulse(3.0, 0.13, 18.4, bpm=118.0, bright=0.30)
    rumble(2.9, 0.16, 18.35, f0=56.0, rev_amt=0.75, pan=-0.25)
    for i in range(16):
        u = i / 15.0
        tick(0.07 + 0.05 * u, 18.5 + 2.5 * u, 3000 + 2200 * u, 0.04,
             pan=-0.55 + 0.5 * u, decay=160)

    # 21.20 tail light
    drone(F2, 3.5, gain=0.11, start=21.15, bright=0.18, attack=0.7)
    chord(F2 * 2, [A3, C4, F4, D4], 21.30, dur=3.0, gain=0.058, bright=0.44,
          attack=0.8, release=1.5, spread=0.22)
    A.impact(0.20, 21.35, size=0.6)
    shimmer(1.6, 21.35, 0.055, 900, 3600, -0.7, 0.35)
    tick(0.22, 21.42, 6200, 0.06, pan=-0.2)
    A.bell(880.00, 0.055, 22.30, length=2.4, pan=0.15)

    # 23.2 the tail shot resolves into the cut
    drone(D2, 1.9, gain=0.09, start=23.05, bright=0.16, attack=0.5)
    air(1.4, 0.030, 23.1, 700, 3000)

    # 24.40 deck lift
    whoosh(0.65, 0.13, 23.88, pan0=0.4, pan1=-0.3)
    servo(2.2, 0.090, 25.05, 150, 260, pan=-0.05)
    tick(0.22, 25.10, 1700, 0.08, pan=-0.05, decay=55)
    tick(0.32, 26.62, 900, 0.12, pan=0.10, decay=38)
    A.bell(587.33, 0.050, 26.9, length=1.8, pan=0.1)

    # 27.60 dolly zoom — pull everything out, leave a rising sub
    A.riser(2.9, 0.26, 27.5)
    air(2.9, 0.05, 27.5, 400, 3600, rise=True)
    drone(D1, 3.1, gain=0.12, start=27.5, bright=0.10, attack=1.6)
    for i in range(5):
        tick(0.05, 27.9 + i * 0.52, 1800, 0.05, pan=-0.3 + 0.15 * i, decay=170)

    # 30.60 light sweep
    shimmer(2.4, 30.6, 0.045, 1200, 5200, -0.8, 0.8)
    for i in range(9):
        tick(0.05 + 0.02 * i, 30.7 + i * 0.3, 2600 + 300 * i, 0.04,
             pan=-0.6 + 0.15 * i, decay=170)

    # 33.60 the hero
    A.impact(0.42, 33.60, size=1.25)
    A.impact(0.18, 33.66, size=0.7)
    chord(D3, [A3, D4, F4, A4, E4], 33.60, dur=4.2, gain=0.088, bright=0.66,
          attack=0.55, release=2.6)
    drone(D1, 4.4, gain=0.16, start=33.5, bright=0.34, attack=0.4)
    rumble(3.4, 0.20, 33.6, f0=44.0, rev_amt=0.30)
    A.bell(587.33, 0.070, 34.55, length=3.0, pan=-0.25)
    A.bell(880.00, 0.050, 35.10, length=2.6, pan=0.25)

    # 36.0 lamps out: the top end closes
    air(1.4, 0.035, 36.0, 500, 2400)
    tick(0.16, 36.05, 1500, 0.10, pan=0.0, decay=50)

    # 37.90 end card
    drone(D1, 2.6, gain=0.11, start=37.85, bright=0.14, attack=0.5)
    A.bell(587.33, 0.085, 37.90, length=2.4, pan=0.0)
    A.bell(293.66, 0.060, 37.92, length=2.6, pan=0.0)


def master():
    mix = A._buf
    wet = A.reverb(mix * 0.9, mix=1.0, decay=2.6, length=2.6)
    mix = mix + wet * 0.26

    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1e-6)
    shelf_hi = 1.0 + 1.7 / (1.0 + (2400.0 / f) ** 2)
    shelf_lo = 1.0 - 0.60 / (1.0 + (f / 95.0) ** 2)
    for ch in range(2):
        X = np.fft.rfft(mix[:, ch])
        mix[:, ch] = np.fft.irfft(X * shelf_hi * shelf_lo, N)

    # the silence before the card
    env = np.ones(N)
    a, b = int(37.15 * SR), int(37.90 * SR)
    u = np.linspace(0, 1, b - a)
    env[a:b] = np.clip(1.0 - u * 1.35, 0.02, 1.0)
    mix *= env[:, None]

    mix /= np.abs(mix).max() + 1e-9
    mix = np.tanh(mix * 1.12)
    mix *= 1.12 / max(np.abs(mix).max(), 1e-9)
    knee = 0.62
    mix = np.where(np.abs(mix) < knee, mix,
                   np.sign(mix) * (knee + (1 - knee) *
                                   np.tanh((np.abs(mix) - knee) / (1 - knee))))

    t = np.arange(N) / SR
    fade = np.clip(t / 0.05, 0, 1) * np.clip((DUR - t) / 0.5, 0, 1)
    mix *= fade[:, None]
    return mix


def main():
    build()
    mix = master()
    p = os.path.join(OUT, "score3d.wav")
    os.makedirs(OUT, exist_ok=True)
    with wave.open(p, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    print(f"{p}  {DUR:.1f}s  peak {np.abs(mix).max():.3f}")


if __name__ == "__main__":
    main()
