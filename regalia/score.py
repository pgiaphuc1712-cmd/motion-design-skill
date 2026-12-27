"""
Score for REGALIA L-08 — 60 s, D minor, 120 BPM, stereo 48 kHz.

The picture alternates between the dark archive and the lit studio, so the
music does too: a low drone under the blueprint, warm open chords for the car,
a mechanical rumble for the engine bay, and a soft resolve on the wordmark.

Instrument primitives are reused from ../video/audio.py so both films share a
sound; the arrangement below is written against the cut in film.py:

     0.0  drone           10.0  blueprint        20.0  REVEAL (big)
    32.0  engine bay      34.6  V12 (dark)       38.0  detail prints
    46.0  HERO (biggest)  54.0  end card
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
DUR = 60.4
N = int(SR * DUR)
A.N = N
A._buf = np.zeros((N, 2), np.float64)

OUT = os.path.join(HERE, "out")
rng = np.random.default_rng(23)

D3, E3, F3, G3, A3, Bb3, C4, D4, E4, F4, G4, A4 = (
    146.83, 164.81, 174.61, 196.00, 220.00, 233.08, 261.63, 293.66, 329.63,
    349.23, 392.00, 440.00)
Bb2, F2, C3, D2, G2 = 116.54, 87.31, 130.81, 73.42, 98.00


# ---------------------------------------------------------------- textures --
def tick(gain=1.0, start=0.0, freq=3200.0, length=0.06, pan=0.0, decay=90.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = A.bandpass(noise, freq * 0.5, freq * 1.8, 2)
    e = np.exp(-t * decay) * np.clip(t / 0.0008, 0, 1)
    A.add(band * e * gain, start, pan=pan)


def drone(freq, dur, gain=0.5, start=0.0, bright=0.35):
    """Low sustained body with a slow beating fifth."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    v = np.sin(2 * np.pi * freq * t)
    v += 0.55 * np.sin(2 * np.pi * freq * 1.5 * t + 0.4)
    v += 0.30 * np.sin(2 * np.pi * freq * 2.0 * t + 1.1)
    v += 0.12 * bright * np.sin(2 * np.pi * freq * 3.0 * t + 2.0)
    v *= 1.0 + 0.12 * np.sin(2 * np.pi * 0.11 * t)
    v = A.lowpass(v, 180 + 220 * bright, 2)
    e = A.env_asr(n, 2.4, 3.0, 1.0)
    A.add(v * e * gain, start, pan=0.0)


def air(dur, gain=0.3, start=0.0, lo=600.0, hi=2600.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = A.bandpass(noise, lo, hi, 2)
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.4
    A.add(band * e * gain, start, pan=0.0)


def engine(dur=3.4, gain=0.55, start=34.62):
    """V12: low saw stack with a slow rev and a mechanical flutter."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    rev = np.clip((t - 0.5) / 1.6, 0, 1)
    f0 = 46.0 * (1.0 + 0.9 * rev ** 1.6) * (1.0 - 0.25 * np.clip((t - 2.2) / 1.2, 0, 1))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    v = np.zeros(n)
    for k in range(1, 9):
        v += (1.0 / k) * np.sin(phase * k + 0.3 * k)
    flutter = 0.72 + 0.28 * np.sin(2 * np.pi * 22 * t + 0.5)
    v *= flutter
    v = A.highpass(v, 45, 1)
    v = A.lowpass(v, 760, 2) * (1.0 - 0.65 * rev) + A.bandpass(v, 700, 3600, 2) * rev * 1.1
    e = np.clip(t / 0.25, 0, 1) * np.clip((dur - t) / 0.7, 0, 1)
    A.add(np.tanh(v * 1.4) * e * gain, start)


def hit(start=0.0, gain=0.6, size=1.2):
    A.impact(gain, start, size=size)


def chord(root, notes, start, dur=5.2, gain=0.075, bright=0.5, attack=1.3,
          release=2.4, spread=0.30):
    for j, f in enumerate(notes):
        A.pad_note(f, dur, gain=gain, bright=bright, attack=attack, release=release,
                   pan=(-spread + 2 * spread * j / max(len(notes) - 1, 1)), start=start)
    A.pad_note(root * 2, dur, gain=gain * 0.55, bright=bright * 0.8, attack=attack,
               release=release, start=start)


# ------------------------------------------------------------- arrangement --
def build():
    # ---- 0–10 : dark, patient -------------------------------------------
    drone(D2, 11.0, gain=0.155, start=0.0, bright=0.25)
    chord(D3, [A3, C4, E4], 0.0, dur=6.0, gain=0.034, bright=0.22, attack=1.8,
          release=2.6)
    chord(Bb2, [F3, A3, D4], 5.6, dur=6.2, gain=0.041, bright=0.32, attack=1.4,
          release=2.8)
    for i in range(9):
        tick(0.05 + 0.01 * i, 0.55 + i * 1.0, freq=2600, pan=0.25 - 0.06 * (i % 3))
    A.bell(587.33, 0.15, 3.0, length=3.0, pan=0.2)
    A.whoosh(1.0, 0.22, 4.6, pan=-0.3)
    A.riser(2.6, 0.16, 7.4)

    # ---- 10–20 : the archive -------------------------------------------
    hit(10.0, 0.34, 1.3)
    drone(D2, 10.0, gain=0.135, start=10.4, bright=0.35)
    chord(D3, [A3, C4, F4], 10.0, dur=5.4, gain=0.058, bright=0.38, attack=1.0,
          release=2.2)
    chord(Bb2, [F3, Bb3, D4], 14.6, dur=5.6, gain=0.060, bright=0.44, attack=1.0,
          release=2.2)
    # plotter ticks, straight sixteenths
    for i in range(38):
        t0 = 11.0 + i * 0.25
        if t0 > 19.4:
            break
        tick(0.030 + 0.018 * (0.5 + 0.5 * np.sin(i * 0.7)), t0,
             freq=3000 + 500 * (i % 3), pan=0.45 - 0.9 * ((i % 5) / 4))
    air(4.0, 0.10, 15.6, 900, 4200)
    A.riser(1.7, 0.30, 18.3)

    # ---- 20–32 : the reveal, warm and open ------------------------------
    hit(20.0, 0.60, 1.45)
    chord(Bb2, [F3, Bb3, D4, F4], 20.0, dur=6.4, gain=0.090, bright=0.75, attack=0.5,
          release=2.6)
    chord(F2, [C3, F3, A3, C4], 24.0, dur=5.2, gain=0.088, bright=0.85, attack=0.45,
          release=2.4)
    chord(D3, [A3, D4, F4, A4], 28.0, dur=5.4, gain=0.086, bright=0.90, attack=0.45,
          release=2.4)
    for k in range(24):                      # slow quarter-note pulse
        t0 = 20.0 + k * 0.5
        A.bass_note(Bb2 if k < 8 else (F2 if k < 16 else D2), 0.46, gain=0.185,
                    decay=0.26, start=t0)
    for i, (t0, f) in enumerate([(21.9, 587.33), (25.9, 440.00), (29.5, 698.46),
                                 (31.2, 880.00)]):
        A.bell(f, 0.15, t0, length=2.6, pan=(-0.35, 0.35, -0.2, 0.3)[i])
    for i in range(22):
        tick(0.026, 21.0 + i * 0.5, freq=3400, pan=0.5 - 0.05 * (i % 4), decay=120)

    # ---- 32–38 : engine bay, then the V12 ------------------------------
    hit(32.0, 0.34, 1.25)
    chord(F2, [C3, F3, A3, C4], 32.0, dur=3.4, gain=0.070, bright=0.95, attack=0.25,
          release=1.2)
    air(2.4, 0.09, 32.0, 1200, 5200)
    hit(34.62, 0.48, 1.5)
    drone(D2, 4.2, gain=0.16, start=34.6, bright=0.5)
    engine(3.35, 0.24, 34.62)
    for i in range(9):
        tick(0.05, 34.7 + i * 0.36, freq=1800, pan=-0.4 + 0.1 * i, decay=70)

    # ---- 38–46 : detail prints -----------------------------------------
    hit(38.0, 0.28, 1.1)
    for i, (t0, pan) in enumerate([(38.0, -0.5), (40.55, 0.5), (43.05, -0.5),
                                   (45.05, 0.5)]):
        A.whoosh(0.55, 0.20, t0 - 0.28, pan=pan)
        tick(0.09, t0 + 0.30, freq=2600, pan=pan * -0.8, decay=55)
    chord(D3, [A3, D4, E4], 38.0, dur=4.2, gain=0.092, bright=0.45, attack=0.6,
          release=1.6)
    chord(Bb2, [F3, Bb3, D4], 42.2, dur=4.0, gain=0.094, bright=0.55, attack=0.6,
          release=1.6)
    for k in range(16):
        A.bass_note(D2, 0.30, gain=0.16, decay=0.20, start=38.25 + k * 0.5)
    A.riser(2.2, 0.26, 43.8)

    # ---- 46–54 : hero ---------------------------------------------------
    hit(46.0, 0.66, 1.55)
    chord(Bb2, [F3, Bb3, D4, F4], 46.0, dur=4.4, gain=0.142, bright=0.8, attack=0.4,
          release=2.2)
    chord(F2, [C3, F3, A3, C4], 49.4, dur=2.6, gain=0.132, bright=0.9, attack=0.4,
          release=1.8)
    chord(C3, [G3, C4, E4, G4], 51.8, dur=2.6, gain=0.136, bright=1.0, attack=0.35,
          release=1.8)
    for k in range(15):
        A.bass_note(Bb2 if k < 7 else (F2 if k < 12 else C3), 0.44, gain=0.235,
                    decay=0.24, start=46.25 + k * 0.5)
    for i, (t0, f) in enumerate([(46.7, 587.33), (47.4, 880.00), (50.2, 698.46),
                                 (52.4, 587.33)]):
        A.bell(f, 0.14, t0, length=2.8, pan=(-0.3, 0.35, -0.2, 0.25)[i])
    for i in range(12):
        tick(0.022, 49.0 + i * 0.5, freq=3600, pan=0.45 - 0.06 * (i % 3), decay=130)

    # ---- 54–60 : end card ----------------------------------------------
    hit(54.0, 0.26, 1.3)
    drone(D2, 5.6, gain=0.15, start=54.0, bright=0.25)
    chord(D3, [A3, D4, F4, A4], 54.0, dur=5.8, gain=0.052, bright=0.5, attack=0.8,
          release=3.0)
    A.bell(587.33, 0.14, 55.4, length=3.4, pan=0.0)
    A.bell(880.00, 0.09, 57.4, length=2.6, pan=-0.25)
    air(3.2, 0.07, 54.2, 700, 3000)


def master():
    mix = A._buf
    wet = A.reverb(mix * 0.9, mix=1.0, decay=3.0, length=3.0)
    mix = mix + wet * 0.30

    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1e-6)
    shelf_hi = 1.0 + 2.0 / (1.0 + (2200.0 / f) ** 2)
    shelf_lo = 1.0 - 0.62 / (1.0 + (f / 100.0) ** 2)
    for ch in range(2):
        X = np.fft.rfft(mix[:, ch])
        mix[:, ch] = np.fft.irfft(X * shelf_hi * shelf_lo, N)

    mix /= np.abs(mix).max() + 1e-9
    mix = np.tanh(mix * 1.05)
    peak = np.abs(mix).max()
    mix *= 1.15 / max(peak, 1e-9)
    knee = 0.60
    mix = np.where(np.abs(mix) < knee, mix,
                   np.sign(mix) * (knee + (1 - knee) * np.tanh((np.abs(mix) - knee) / (1 - knee))))

    t = np.arange(N) / SR
    fade = np.clip(t / 0.7, 0, 1) * np.clip((59.9 - t) / 1.6, 0, 1) ** 1.4
    mix *= fade[:, None]
    rms = np.sqrt((mix ** 2).mean())
    mix *= (10 ** (-16.8 / 20)) / max(rms, 1e-9)
    mix *= min(1.0, 0.88 / max(np.abs(mix).max(), 1e-9))

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "score.wav")
    pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    rms = np.sqrt((mix ** 2).mean())
    print(f"wrote {path}  {N/SR:.1f}s  peak {np.abs(mix).max():.2f}  "
          f"rms {20*np.log10(rms):.1f} dBFS")


if __name__ == "__main__":
    build()
    master()
