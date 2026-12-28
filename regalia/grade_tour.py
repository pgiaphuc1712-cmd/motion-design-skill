"""Final grade for the in-world film: contrast, split tone, saturation.

The renderer already carries lens character (veiling glare, CA, vignette,
grain); this pass adds the print-style grade on top, in display space.
"""

import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "out", "tourframes")
DST = os.path.join(HERE, "out", "tourgrade")

WARM = np.array([0.045, 0.016, -0.038], np.float32)
COOL = np.array([-0.034, 0.002, 0.050], np.float32)


def grade(x, curve=0.20, sat=1.18, warm=1.0, cool=1.0):
    y = x + curve * (x - 0.40) * (1.0 - np.abs(x - 0.40) / 0.60)
    y = np.clip(y, 0.0, 1.0)
    l = y @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y = l[..., None] + (y - l[..., None]) * sat
    hi = np.clip((l - 0.50) / 0.50, 0, 1)[..., None]
    sh = np.clip((0.42 - l) / 0.42, 0, 1)[..., None]
    y = y + WARM * hi * warm + COOL * sh * cool
    return np.clip(y, 0.0, 1.0)


def main():
    os.makedirs(DST, exist_ok=True)
    names = sorted(n for n in os.listdir(SRC) if n.endswith(".png"))
    for i, n in enumerate(names):
        p = os.path.join(DST, n)
        if os.path.exists(p):
            continue
        im = np.asarray(Image.open(os.path.join(SRC, n)).convert("RGB"),
                        np.float32) / 255.0
        Image.fromarray((grade(im) * 255.0 + 0.5).astype(np.uint8)).save(p)
        if i % 60 == 0:
            print(n, flush=True)
    print("graded", len(names), flush=True)


if __name__ == "__main__":
    main()
