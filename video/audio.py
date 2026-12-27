"""
Procedural score for MOTION (60 s, 120 BPM, stereo 48 kHz).

Everything here is synthesised: no samples, no loops.  The arrangement is
written against the same beat grid as render.py, so the picture and the music
share one clock:

    0–12   pad swell, heartbeat kick, first launch + impact
    12–22  pulse enters, dots "land" on bells
    22–32  full groove for the rhythm grid, fill at the bar-13 accent
    32–42  half-time: heavy impact (34.0) and a soft landing (37.0)
    42–52  riser into the form, resolves at 47.0
    52–60  end card, chord tail fades to silence
"""

from __future__ import annotations

import os
import wave

import numpy as np

SR = 48000
DUR = 60.5
N = int(SR * DUR)
BPM = 120.0
BEAT = 60.0 / BPM
BAR = BEAT * 4
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

rng = np.random.default_rng(11)
_t = np.arange(N) / SR
_buf = np.zeros((N, 2), np.float64)


def add(sig, start, gain=1.0, pan=0.0):
    """Mix a mono signal into the stereo bus at `start` seconds."""
    i = int(round(start * SR))
    if i >= N:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    n = min(len(sig), N - i)
    if n <= 0:
        return
    gl = np.sqrt(0.5 * (1 - pan))
    gr = np.sqrt(0.5 * (1 + pan))
    _buf[i:i + n, 0] += sig[:n] * gain * gl
    _buf[i:i + n, 1] += sig[:n] * gain * gr


def tvec(dur):
    return np.arange(int(dur * SR)) / SR


def env_ad(n, attack=0.01, decay=0.4, curve=4.0):
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-4) * curve)
    return a * d


def env_asr(n, attack, release, sustain=1.0):
    t = np.arange(n) / SR
    total = n / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    r = np.clip((total - t) / max(release, 1e-4), 0, 1)
    return np.minimum(a, r) * sustain


# ------------------------------------------------------------- filtering ---
def _freqs(n):
    return np.fft.rfftfreq(n, 1 / SR)


def lowpass(sig, fc, order=2):
    n = len(sig)
    f = np.maximum(_freqs(n), 1e-6)
    h = 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))
    return np.fft.irfft(np.fft.rfft(sig) * h, n)


def highpass(sig, fc, order=2):
    n = len(sig)
    f = np.maximum(_freqs(n), 1e-6)
    h = 1.0 / np.sqrt(1.0 + (fc / f) ** (2 * order))
    return np.fft.irfft(np.fft.rfft(sig) * h, n)


def bandpass(sig, lo, hi, order=2):
    return highpass(lowpass(sig, hi, order), lo, order)


# ------------------------------------------------------------ instruments --
def pad_note(freq, dur, gain=1.0, bright=1.0, attack=0.7, release=1.4, pan=0.0,
             start=0.0, detune=0.0015):
    n = int(dur * SR)
    t = np.arange(n) / SR
    e = env_asr(n, attack, release)
    vib = 1 + 0.0025 * np.sin(2 * np.pi * 0.21 * t + freq)
    voice = np.zeros(n)
    for det, g in ((1 - detune, 0.5), (1 + detune, 0.5)):
        base = freq * det
        for k in range(1, 8):
            amp = g / k ** 1.7 * (bright if k > 1 else 1.0)
            voice += amp * np.sin(2 * np.pi * base * k * t * vib + k * 1.7 + freq)
    voice = lowpass(voice, 900 + 2600 * bright, order=2)
    add(voice * e * gain, start, gain=1.0, pan=pan)


def bass_note(freq, dur, gain=1.0, attack=0.006, decay=0.9, pan=0.0, start=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    e = env_ad(n, attack, decay, curve=3.0)
    v = (np.sin(2 * np.pi * freq * t)
         + 0.28 * np.sin(4 * np.pi * freq * t)
         + 0.10 * np.sin(6 * np.pi * freq * t))
    v = np.tanh(v * 1.15)
    add(lowpass(v * e, 260, 1) * gain, start, pan=pan)


def kick(gain=1.0, start=0.0, length=0.42):
    n = int(length * SR)
    t = np.arange(n) / SR
    f = 50 + 120 * np.exp(-32 * t)
    phase = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-6.5 * t)
    click = rng.standard_normal(n) * np.exp(-140 * t) * 0.20
    click = highpass(click, 1800, 1)
    sig = np.tanh((body + click) * 1.3)
    sig *= np.clip(t / 0.0015, 0, 1)
    add(sig * gain, start)


def hat(gain=1.0, start=0.0, length=0.09, open_=False):
    n = int((0.28 if open_ else length) * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    noise = highpass(noise, 7000, 2)
    e = np.exp(-t * (11 if open_ else 55))
    add(noise * e * gain, start, pan=0.18)


def clap(gain=1.0, start=0.0):
    n = int(0.26 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    band = bandpass(noise, 900, 3600, 2)
    e = np.zeros(n)
    for k, off in enumerate((0.0, 0.011, 0.023)):
        idx = int(off * SR)
        e[idx:] += np.exp(-np.arange(n - idx) / SR * (150 - k * 30)) * (1.0 - k * 0.16)
    sig = band * e * np.clip(t / 0.002, 0, 1)
    add(sig * gain, start, pan=-0.1)


def bell(freq, gain=1.0, start=0.0, length=2.4, pan=0.0):
    n = int(length * SR)
    t = np.arange(n) / SR
    mod = 1.8 * np.exp(-2.2 * t) * np.sin(2 * np.pi * freq * 2.01 * t)
    v = np.sin(2 * np.pi * freq * t + mod)
    v += 0.22 * np.sin(2 * np.pi * freq * 2.76 * t) * np.exp(-4.5 * t)
    e = np.exp(-2.0 * t) * np.clip(t / 0.004, 0, 1)
    add(lowpass(v * e, 8000, 1) * gain, start, pan=pan)


def whoosh(dur=1.1, gain=1.0, start=0.0, pan=0.0, reverse=False):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    # sweeping "air": modulate noise with a rising band of filtered noise
    sweep = np.sin(2 * np.pi * (180 + 1500 * (t / dur) ** 2) * t) * 0.35
    sig = bandpass(noise, 350, 5200, 2) + sweep * bandpass(noise, 200, 1200, 1)
    e = (t / dur) ** 2.2 if not reverse else (1 - t / dur) ** 2.2
    e *= np.clip((1 - t / dur) / 0.15, 0, 1) ** 0.6
    add(sig * e * gain, start, pan=pan)


def impact(gain=1.0, start=0.0, size=1.0):
    n = int((1.6 * size) * SR)
    t = np.arange(n) / SR
    f = 34 + 70 * np.exp(-7 * t)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-2.2 * t / size)
    burst = lowpass(rng.standard_normal(n), 900, 2) * np.exp(-14 * t) * 0.55
    crack = highpass(rng.standard_normal(n), 2500, 2) * np.exp(-70 * t) * 0.16
    sig = np.tanh((sub + burst + crack) * 1.25)
    sig *= np.clip(t / 0.004, 0, 1)          # no click at onset
    add(sig * gain, start)


def riser(dur, gain=1.0, start=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    p = t / dur
    noise = rng.standard_normal(n)
    noise = bandpass(noise, 320, 6200, 2) * (0.35 + 0.65 * p)
    tone_f = 180 * (2 ** (3.0 * p))
    tone = np.sin(2 * np.pi * np.cumsum(tone_f) / SR) * 0.25
    e = p ** 2.4 * np.clip((dur - t) / 0.12, 0, 1)
    add((noise * 0.8 + tone) * e * gain, start, pan=0.0)


# ------------------------------------------------------------- arrangement --
CHORDS = [
    (110.00, [220.00, 261.63, 329.63, 392.00]),   # Am7
    (87.31, [174.61, 220.00, 261.63, 329.63]),    # Fmaj7
    (130.81, [196.00, 246.94, 329.63, 392.00]),   # Cmaj7
    (98.00, [196.00, 246.94, 293.66, 349.23]),    # G
]


def chord_at(t):
    i = int(t // 4.0)
    return CHORDS[i % 4]


def build_pad():
    # 15 overlapping 4-second chords with slow swells
    for i in range(16):
        start = i * 4.0
        if start > DUR:
            break
        root, notes = CHORDS[i % 4]
        bright = 0.40 + 0.60 * np.clip(start / 24.0, 0, 1)
        if 42 <= start < 48:
            bright = 1.0
        # gentle filter opening over the first 20 seconds
        for j, f in enumerate(notes):
            pad_note(f, 5.0, gain=0.085, bright=bright, attack=1.1, release=2.0,
                     pan=(-0.35 + 0.23 * j), start=start)
        pad_note(root * 2, 5.0, gain=0.05, bright=bright * 0.8, attack=1.2,
                 release=2.2, pan=0.0, start=start)
    # final resolve: Am(add9) held to the end
    for j, f in enumerate([220.0, 261.63, 329.63, 493.88]):
        pad_note(f, 8.6, gain=0.075, bright=1.0, attack=0.5, release=3.2,
                 pan=(-0.4 + 0.27 * j), start=52.0)
    pad_note(110.0, 8.6, gain=0.055, bright=0.7, attack=0.4, release=3.4, start=52.0)


def build_bass():
    for i in range(15):
        start = i * 4.0
        root, _ = CHORDS[i % 4]
        if start < 2:
            continue
        if 22 <= start < 42:
            # pulsing eighths
            for k in range(8):
                bass_note(root, 0.42, gain=0.19, decay=0.22, start=start + k * 0.5)
        elif 42 <= start < 48:
            for k in range(8):
                bass_note(root, 0.42, gain=0.17, decay=0.22, start=start + k * 0.5)
        else:
            bass_note(root, 3.6, gain=0.24, decay=1.2, start=start)
    bass_note(110.0, 7.0, gain=0.20, decay=1.6, start=52.0)


def build_drums():
    # 2–12: heartbeat
    for bar in range(1, 6):
        t0 = bar * BAR
        kick(0.55, t0)
        kick(0.34, t0 + 1.0)
        for k in range(4):
            hat(0.05, t0 + k * BEAT * 0.5)
    # 12–22: four on the floor, soft
    for bar in range(6, 11):
        t0 = bar * BAR
        for k in range(4):
            kick(0.62 if k % 2 == 0 else 0.5, t0 + k * BEAT)
        for k in range(8):
            hat(0.055 if k % 2 else 0.035, t0 + k * 0.25)
        clap(0.10, t0 + BEAT)
        clap(0.10, t0 + 3 * BEAT)
    # 22–32: full groove
    for bar in range(11, 16):
        t0 = bar * BAR
        for k in range(4):
            kick(0.70 if k % 2 == 0 else 0.56, t0 + k * BEAT)
        for k in range(8):
            hat(0.07 if k % 2 else 0.042, t0 + k * 0.25)
            if k % 2 == 1:
                hat(0.05, t0 + k * 0.25, open_=True)
        clap(0.13, t0 + BEAT)
        clap(0.13, t0 + 3 * BEAT)
    # fill into 32
    for k in range(6):
        clap(0.05 + 0.02 * k, 31.0 + k * 0.16)
    # 32–42: half time
    for bar in range(16, 21):
        t0 = bar * BAR
        kick(0.55, t0)
        kick(0.40, t0 + 2 * BEAT)
        for k in range(4):
            hat(0.035, t0 + k * 0.5)
    # 42–47: build
    for bar in range(21, 24):
        t0 = bar * BAR
        for k in range(4):
            kick(0.50 + 0.06 * (bar - 21), t0 + k * BEAT)
        for k in range(8):
            hat(0.05 + 0.01 * (bar - 21), t0 + k * 0.25)


def build_bells():
    events = [
        (3.0, 440.00, 0.5, 0.0),
        (7.15, 523.25, 0.45, 0.3),
        (10.4, 659.25, 0.34, -0.3),
        (15.45, 587.33, 0.40, 0.0),
        (15.55, 880.00, 0.22, -0.4),
        (21.3, 783.99, 0.26, 0.4),
        (27.55, 659.25, 0.34, -0.2),
        (30.3, 880.00, 0.24, 0.3),
        (37.15, 523.25, 0.34, 0.0),
        (38.4, 587.33, 0.22, -0.3),
        (47.25, 440.00, 0.42, 0.0),
        (47.6, 659.25, 0.26, 0.35),
        (50.4, 523.25, 0.28, -0.35),
        (53.3, 523.25, 0.36, 0.0),
        (55.5, 659.25, 0.26, 0.3),
        (57.2, 880.00, 0.18, -0.25),
    ]
    for t0, f, g, pan in events:
        bell(f, g, t0, length=2.8, pan=pan)


def build_fx():
    for t0, pan in ((5.85, -0.2), (11.55, -0.6), (21.5, -0.6),
                    (31.55, -0.6), (41.3, -0.6), (50.9, -0.4)):
        whoosh(1.25, 0.32, t0, pan=pan)
    impact(0.50, 6.95, size=1.15)
    impact(0.58, 34.05, size=1.25)
    impact(0.30, 47.0, size=1.0)
    impact(0.26, 52.0, size=0.85)
    riser(5.0, 0.26, 42.0)
    riser(3.5, 0.16, 27.0)
    # soft "landing" swish for the light mass
    whoosh(0.9, 0.12, 36.6, pan=0.5)


def reverb(bus, mix=0.26, decay=2.4, length=2.4):
    n = int(length * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t / (decay / 3.0))[:, None]
    ir[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))[:, None]
    ir = ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
    nfft = 1 << int(np.ceil(np.log2(len(bus) + n)))
    wet = np.zeros_like(bus)
    for ch in range(2):
        H = np.fft.rfft(ir[:, ch], nfft)
        X = np.fft.rfft(bus[:, ch], nfft)
        wet[:, ch] = np.fft.irfft(X * H, nfft)[: len(bus)]
    return bus + wet * mix


def sidechain():
    """Duck the pad/bass bus under every kick so the low end breathes."""
    kicks = []
    for bar in range(30):
        t0 = bar * BAR
        if 12 <= t0 < 32 or 42 <= t0 < 48:
            kicks += [t0 + k * BEAT for k in range(4)]
        elif 2 <= t0 < 12:
            kicks += [t0, t0 + 1.0]
        elif 32 <= t0 < 42:
            kicks += [t0, t0 + 2 * BEAT]
    t = np.arange(N) / SR
    duck = np.ones(N)
    for tk in kicks:
        i = int(tk * SR)
        seg = np.exp(-np.maximum(t[i:i + int(0.32 * SR)] - tk, 0) / 0.11)
        duck[i:i + len(seg)] -= 0.30 * seg
    return np.clip(duck, 0.35, 1.0)


def main():
    global _buf
    print("synthesising pad…")
    build_pad()
    pad_bus = _buf.copy()
    _buf = np.zeros((N, 2))
    print("bass…")
    build_bass()
    bass_bus = _buf.copy()
    _buf = np.zeros((N, 2))
    print("drums…")
    build_drums()
    drum_bus = _buf.copy()
    _buf = np.zeros((N, 2))
    print("bells…")
    build_bells()
    bell_bus = _buf.copy()
    _buf = np.zeros((N, 2))
    print("fx…")
    build_fx()
    fx_bus = _buf.copy()

    duck = sidechain()[:, None]
    low = (pad_bus * 0.95 + bass_bus) * duck
    mix = low + drum_bus + bell_bus * 1.15 + fx_bus

    wet_send = pad_bus * 0.45 + bell_bus * 0.8 + fx_bus * 0.6
    mix = mix + reverb(wet_send, mix=1.0, decay=2.6, length=2.6) * 0.28

    # master tone: trim the sub, open up the top so it survives laptop speakers
    f = np.maximum(np.fft.rfftfreq(N, 1 / SR), 1e-6)
    shelf_hi = 1.0 + 1.7 / (1.0 + (2600.0 / f) ** 2)
    shelf_lo = 1.0 - 0.50 / (1.0 + (f / 120.0) ** 2)
    for ch in range(2):
        X = np.fft.rfft(mix[:, ch])
        mix[:, ch] = np.fft.irfft(X * shelf_hi * shelf_lo, N)
    mix /= np.abs(mix).max() + 1e-9
    mix *= 0.9

    # gentle bus glue + master fade
    mix = np.tanh(mix * 1.05)
    t = np.arange(N) / SR
    fade = np.clip(t / 0.55, 0, 1) * np.clip((60.0 - t) / 1.8, 0, 1) ** 1.4
    mix *= fade[:, None]

    peak = np.abs(mix).max()
    mix *= 1.15 / max(peak, 1e-9)
    # transparent soft-knee limiter (never square-waves the sub)
    knee = 0.62
    mix = np.where(np.abs(mix) < knee, mix,
                   np.sign(mix) * (knee + (1 - knee) * np.tanh((np.abs(mix) - knee) / (1 - knee))))
    mix *= 0.86 / max(np.abs(mix).max(), 1e-9)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "score.wav")
    pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    dur = N / SR
    rms = np.sqrt((mix ** 2).mean())
    print(f"wrote {path}  {dur:.1f}s  peak {peak:.2f}  rms {20*np.log10(rms):.1f} dBFS")


if __name__ == "__main__":
    main()
