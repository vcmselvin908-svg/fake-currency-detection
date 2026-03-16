"""
generate_dummy_data.py
----------------------
Generates IMPROVED synthetic currency images with very clear
visual differences between REAL and FAKE notes so the CNN
can learn strong distinguishing features.

Usage:
    python generate_dummy_data.py
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
NUM_IMAGES  = 300   # per class — more data = better accuracy


def make_real_note(size=(224, 224)) -> Image.Image:
    """
    REAL note characteristics:
    - Consistent warm green-brown color  (#C8B466 base)
    - Sharp fine detail lines (micro-printing)
    - Clear vertical security thread
    - Distinct watermark ellipse (bright region)
    - Low noise (high print quality)
    - Fine cross-hatch pattern
    - Serial number band
    """
    rng = np.random.default_rng()
    w, h = size

    # ── Base: warm greenish-brown ──────────────────────────────────────────────
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = rng.uniform(0.72, 0.82, (h, w))   # R
    base[:, :, 1] = rng.uniform(0.68, 0.76, (h, w))   # G
    base[:, :, 2] = rng.uniform(0.35, 0.45, (h, w))   # B

    # Very fine Gaussian noise (low = high quality print)
    noise = rng.normal(0, 0.015, (h, w, 3))
    img_f = np.clip(base + noise, 0, 1)

    # ── Security thread — sharp dark vertical stripe ───────────────────────────
    tx = int(w * 0.42)
    img_f[:, tx:tx+4, :] = [0.08, 0.08, 0.08]
    # Thread shimmer (metallic look)
    for i in range(0, h, 6):
        img_f[i:i+2, tx:tx+4, :] = [0.55, 0.55, 0.85]

    # ── Watermark ellipse — brighter oval region ───────────────────────────────
    cx, cy, rx, ry = int(w*0.18), int(h*0.38), int(w*0.13), int(h*0.22)
    Y, X = np.ogrid[:h, :w]
    ellipse_mask = ((X-cx)**2/rx**2 + (Y-cy)**2/ry**2) <= 1
    img_f[ellipse_mask] = np.clip(img_f[ellipse_mask] + 0.18, 0, 1)

    # ── Fine micro-print horizontal lines ─────────────────────────────────────
    for row in range(0, h, 5):
        img_f[row, :, :] = np.clip(img_f[row, :, :] - 0.06, 0, 1)

    # ── Fine diagonal cross-hatch (intaglio print simulation) ─────────────────
    for d in range(0, w+h, 9):
        for x in range(w):
            y = d - x
            if 0 <= y < h:
                img_f[y, x, :] = np.clip(img_f[y, x, :] - 0.04, 0, 1)

    # ── Serial number band — top strip ────────────────────────────────────────
    img_f[8:22, 10:110, :] = [0.12, 0.38, 0.12]   # dark green band
    # Serial number dots
    for i in range(10, 105, 8):
        img_f[12:18, i:i+5, :] = rng.uniform(0.6, 0.9, (6, 5, 3))

    # ── Border lines ──────────────────────────────────────────────────────────
    img_f[0:3, :, :]  = [0.15, 0.25, 0.10]
    img_f[-3:, :, :]  = [0.15, 0.25, 0.10]
    img_f[:, 0:3, :]  = [0.15, 0.25, 0.10]
    img_f[:, -3:, :]  = [0.15, 0.25, 0.10]

    img = (img_f * 255).astype(np.uint8)
    return Image.fromarray(img)


def make_fake_note(size=(224, 224)) -> Image.Image:
    """
    FAKE note characteristics:
    - Washed-out / wrong color (too grey or too bright)
    - High noise (poor inkjet/photocopy quality)
    - NO security thread
    - NO watermark
    - Blurry / smudged edges
    - Random ink blotches
    - Missing or wrong serial band
    """
    rng = np.random.default_rng()
    w, h = size

    # ── Base: washed out, greyish, wrong color ─────────────────────────────────
    # Randomly pick one of several "wrong" color profiles
    fake_style = rng.integers(0, 3)

    if fake_style == 0:
        # Too grey (photocopy look)
        base_r = rng.uniform(0.58, 0.68, (h, w))
        base_g = rng.uniform(0.56, 0.66, (h, w))
        base_b = rng.uniform(0.50, 0.60, (h, w))
    elif fake_style == 1:
        # Too yellow (wrong ink)
        base_r = rng.uniform(0.80, 0.92, (h, w))
        base_g = rng.uniform(0.76, 0.88, (h, w))
        base_b = rng.uniform(0.20, 0.32, (h, w))
    else:
        # Too dark / muddy
        base_r = rng.uniform(0.38, 0.52, (h, w))
        base_g = rng.uniform(0.36, 0.50, (h, w))
        base_b = rng.uniform(0.22, 0.36, (h, w))

    base = np.stack([base_r, base_g, base_b], axis=2).astype(np.float32)

    # HIGH noise (poor print quality)
    noise = rng.normal(0, 0.08, (h, w, 3))
    img_f = np.clip(base + noise, 0, 1)

    # ── Ink blotches (bleeding ink) ────────────────────────────────────────────
    n_blotches = int(rng.integers(4, 12))
    for _ in range(n_blotches):
        cx_ = int(rng.integers(10, w-10))
        cy_ = int(rng.integers(10, h-10))
        r_  = int(rng.integers(3, 18))
        Y_, X_ = np.ogrid[:h, :w]
        mask = (X_-cx_)**2 + (Y_-cy_)**2 <= r_**2
        img_f[mask] = np.clip(img_f[mask] - rng.uniform(0.15, 0.45), 0, 1)

    # ── Streaks / scan lines (scanner artifact) ────────────────────────────────
    n_streaks = int(rng.integers(2, 7))
    for _ in range(n_streaks):
        row = int(rng.integers(0, h))
        img_f[row:row+2, :, :] = np.clip(img_f[row:row+2, :, :] + rng.uniform(-0.3, 0.3), 0, 1)

    # ── Wrong / missing border ─────────────────────────────────────────────────
    if rng.random() > 0.5:
        img_f[0:2, :, :] = rng.uniform(0.3, 0.7, (2, w, 3))

    # ── Smudge: apply blur simulation via pixel averaging ─────────────────────
    # Simple box-blur approximation
    kernel_size = 3
    blurred = np.copy(img_f)
    for dy in range(-kernel_size, kernel_size+1):
        for dx in range(-kernel_size, kernel_size+1):
            shifted = np.roll(np.roll(img_f, dy, axis=0), dx, axis=1)
            blurred += shifted
    blurred /= ((2*kernel_size+1)**2 + 1)
    img_f = np.clip(blurred, 0, 1)

    # ── No security thread, no watermark (intentionally absent) ───────────────

    img = (img_f * 255).astype(np.uint8)
    return Image.fromarray(img)


def generate(n=NUM_IMAGES):
    print(f"🖨️  Generating {n} REAL + {n} FAKE synthetic currency images...")
    print("   (More distinct features for better CNN accuracy)\n")

    for cls, fn in [("real", make_real_note), ("fake", make_fake_note)]:
        folder = os.path.join(DATASET_DIR, cls)
        os.makedirs(folder, exist_ok=True)
        for i in range(n):
            fn().save(os.path.join(folder, f"{cls}_{i:04d}.png"))
            if (i+1) % 50 == 0:
                print(f"   {cls}: {i+1}/{n} done...")
        print(f"✅  {n} {cls.upper()} images saved → {folder}")

    print(f"\n🎉  Dataset ready! ({n} real + {n} fake = {n*2} total)")
    print("▶️   Now retrain:\n    py -3.11 -m src.train_model\n")


if __name__ == "__main__":
    generate()