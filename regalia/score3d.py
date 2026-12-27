"""Score for the 3D REGALIA L-08 film — 55 s, D minor, stereo 48 kHz.

Written against the shot list in film3d.py:

     0.0  dark room, low drone, air
     2.0  lamps ignite          (bell + tick)
     7.0  profile              (open Dm add9 pad enters)
    11.4  wheels begin         (soft clock of ticks)
    15.0  doors               (pulse under the orbit)
    17.0  four doors open      (servo air + four mechanical ticks)
    26.0  nose detail          (sharp metal ticks)
    33.0  rear deck            (single mech hit, servo, latch)
    40.0  wheel pass           (engine rumble, accelerating ticks)
    47.0  departure            (biggest chord, bells)
    50.2  lamps out            (filter closes)
    53.0  end card             (resolve)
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
DUR = 55.4
N = int(SR * DUR)
A.N = N
A._buf = np.zeros((N, 2), np.float64)

OUT = os.path.join(HERE, "out")
rng = np.random.default_rng(71)

D2, G2, A2, C3, F2 = 73.42, 98.00, 110.00, 130.81, 87.31
D3, E3, F3, G3, A3, Bb3, C4, D4, E4, F4, A4 = (
    146.83, 164.81, 174.61, 196.00, 220.00, 233.08, 261.63, 293.66, 329.63,
    349.23, 440.00)


def tick(gain=1.0, start=0.0, freq=3200.0, length=0.06, pan=0.0, decay=90.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = A.bandpass(noise, freq * 0.5, freq * 1.8, 2)
    e = np.exp(-t * decay) * np.clip(t / 0.0008, 0, 1)
    A.add(band * e * gain, start, pan=pan)


def drone(freq, dur, gain=0.5, start=0.0, bright=0.35):
    n = int(dur * SR)
    t = np.arange(n) / SR
    v = np.sin(2 * np.pi * freq * t)
    v += 0.55 * np.sin(2 * np.pi * freq * 1.5 * t + 0.4)
    v += 0.30 * np.sin(2 * np.pi * freq * 2.0 * t + 1.1)
    v += 0.12 * bright * np.sin(2 * np.pi * freq * 3.0 * t + 2.0)
    v *= 1.0 + 0.12 * np.sin(2 * np.pi * 0.11 * t)
    v = A.lowpass(v, 170 + 230 * bright, 2)
    e = A.env_asr(n, 2.4, 3.0, 1.0)
    A.add(v * e * gain, start, pan=0.0)


def air(dur, gain=0.3, start=0.0, lo=600.0, hi=2600.0, rise=False):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = A.bandpass(noise, lo, hi, 2)
    u = np.clip(t / dur, 0, 1)
    e = u ** 1.6 if rise else np.sin(np.pi * u) ** 1.4
    A.add(band * e * gain, start, pan=0.0)


def chord(root, notes, start, dur=5.2, gain=0.075, bright=0.5, attack=1.3,
          release=2.4, spread=0.30):
    for j, f in enumerate(notes):
        A.pad_note(f, dur, gain=gain, bright=bright, attack=attack, release=release,
                   pan=(-spread + 2 * spread * j / max(len(notes) - 1, 1)), start=start)
    A.pad_note(root * 2, dur, gain=gain * 0.55, bright=bright * 0.8, attack=attack,
               release=release, start=start)


def servo(dur, gain=0.09, start=0.0, f0=210.0, f1=340.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    f = f0 + (f1 - f0) * u
    v = np.sin(2 * np.pi * np.cumsum(f) / SR)
    v += 0.4 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    v *= 0.8 + 0.2 * np.sin(2 * np.pi * 31.0 * t)
    e = np.clip(t / 0.05, 0, 1) * np.clip((dur - t) / 0.18, 0, 1)
    A.add(A.lowpass(v, 1500, 2) * e * gain, start)


def rumble(dur, gain=0.4, start=0.0, f0=54.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    rev = np.clip(u * 1.25, 0, 1)
    f = f0 * (1.0 + 0.85 * rev ** 1.4)
    phase = 2 * np.pi * np.cumsum(f) / SR
    v = np.zeros(n)
    for k in range(1, 8):
        v += (1.0 / k) * np.sin(phase * k + 0.3 * k)
    v *= 0.72 + 0.28 * np.sin(2 * np.pi * 19 * t)
    v = A.highpass(v, 42, 1)
    v = A.lowpass(v, 640, 2) * (1.0 - 0.6 * rev) + A.bandpass(v, 600, 3200, 2) * rev
    e = np.clip(t / 0.18, 0, 1) * np.clip((dur - t) / 0.5, 0, 1)
    A.add(np.tanh(v * 1.3) * e * gain, start)


# ------------------------------------------------------------- arrangement --
def build():
    # 0-7: cold room
    drone(D2, 8.0, gain=0.16, start=0.0, bright=0.22)
    air(5.2, 0.045, 0.4, 400, 1800)
    # lamps
    A.bell(587.33, 0.10, 2.02, length=2.6, pan=-0.18)
    A.bell(880.00, 0.07, 2.20, length=2.0, pan=0.22)
    tick(0.35, 2.00, 5200, 0.05, pan=0.0)

    # 7-15: profile, first chord
    chord(D3, [A3, D4, F4, E4], 6.7, dur=7.4, gain=0.070, bright=0.55,
          attack=2.0, release=3.2)
    drone(D2, 9.0, gain=0.11, start=6.6, bright=0.3)
    # wheels begin turning
    for i in range(10):
        tick(0.16 + 0.02 * i, 11.4 + i * 0.34, 2600 + 40 * i, 0.05,
             pan=-0.35 + 0.07 * i, decay=110)

    # 15-26: doors
    air(3.0, 0.06, 14.6, 500, 2400, rise=True)
    A.riser(2.6, 0.20, 14.4)
    for i, t0 in enumerate((17.0, 17.28, 17.62, 17.94)):
        servo(1.5, 0.085, t0, 190 + 12 * i, 330 + 18 * i)
        tick(0.30, t0 + 0.02, 1900, 0.07, pan=-0.4 + 0.26 * i, decay=60)
        tick(0.22, t0 + 1.02, 1250, 0.09, pan=-0.4 + 0.26 * i, decay=45)
    chord(D3, [D4, F4, A4, C4], 18.2, dur=7.2, gain=0.078, bright=0.6,
          attack=1.8, release=3.0)

    # 26-33: the nose, sharp details
    for i in range(7):
        tick(0.20 - 0.012 * i, 26.3 + i * 0.55, 3400 + 120 * i, 0.05,
             pan=0.3 - 0.09 * i, decay=130)
    air(4.2, 0.05, 26.2, 900, 3800, rise=True)

    # 33-40: rear deck
    A.impact(0.30, 33.0, size=0.8)
    servo(2.5, 0.10, 34.9, 150, 260)
    tick(0.34, 37.3, 900, 0.12, pan=0.15, decay=38)
    A.bell(440.00, 0.06, 37.6, length=1.8, pan=0.2)

    # 40-47: wheel pass
    rumble(5.6, 0.34, 40.2)
    for i in range(22):
        u = i / 21.0
        tick(0.10 + 0.07 * u, 40.2 + 5.4 * (u ** 0.85), 2200 + 2600 * u, 0.045,
             pan=-0.5 + 1.0 * u, decay=140)

    # 47-55: departure
    A.impact(0.26, 46.9, size=1.1)
    chord(D3, [A3, D4, F4, A4, E4], 47.0, dur=6.4, gain=0.085, bright=0.65,
          attack=1.2, release=3.6)
    drone(D2, 6.0, gain=0.13, start=46.9, bright=0.35)
    A.bell(587.33, 0.11, 47.6, length=3.2, pan=-0.2)
    A.bell(880.00, 0.07, 48.3, length=2.6, pan=0.25)
    # lamps out: a soft close of the top end
    air(2.2, 0.05, 50.0, 700, 3000)
    tick(0.18, 50.2, 1500, 0.10, pan=0.0, decay=50)
    # end card
    drone(D2, 3.0, gain=0.10, start=52.6, bright=0.2)
    chord(D3, [A3, D4, F4], 52.8, dur=2.6, gain=0.055, bright=0.4,
          attack=0.7, release=1.8)
    A.bell(587.33, 0.10, 53.0, length=2.4, pan=0.0)


def master():
    mix = A._buf
    wet = A.reverb(mix * 0.9, mix=1.0, decay=2.8, length=2.8)
    mix = mix + wet * 0.28

    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1e-6)
    shelf_hi = 1.0 + 1.7 / (1.0 + (2400.0 / f) ** 2)
    shelf_lo = 1.0 - 0.55 / (1.0 + (f / 95.0) ** 2)
    for ch in range(2):
        X = np.fft.rfft(mix[:, ch])
        mix[:, ch] = np.fft.irfft(X * shelf_hi * shelf_lo, N)

    mix /= np.abs(mix).max() + 1e-9
    mix = np.tanh(mix * 1.05)
    mix *= 1.15 / max(np.abs(mix).max(), 1e-9)
    knee = 0.60
    mix = np.where(np.abs(mix) < knee, mix,
                   np.sign(mix) * (knee + (1 - knee) * np.tanh((np.abs(mix) - knee) / (1 - knee))))

    t = np.arange(N) / SR
    fade = np.clip(t / 0.8, 0, 1) * np.clip((DUR - 0.4 - t) / 1.8, 0, 1) ** 1.3
    mix = mix * fade[:, None]
    rms = np.sqrt((mix ** 2).mean())
    mix *= (10 ** (-17.0 / 20)) / max(rms, 1e-9)
    peak = np.abs(mix).max()
    if peak > 0.94:
        mix *= 0.94 / peak
    rms = np.sqrt((mix ** 2).mean())

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "score3d.wav")
    pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"{path}  {DUR:.1f}s  RMS {20 * np.log10(rms):.1f} dBFS")


if __name__ == "__main__":
    build()
    master()
