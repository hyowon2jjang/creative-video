"""Low-res comparison: run photo-driven Gray-Scott on several photos side by side.

usage: python rd_preview.py sunrise_beach autumn_forest
"""
import sys
import time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from rd import init_state, step

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
W, H = 270, 480                 # 1/4 of 1080x1920
STEPS = 8000
SNAP = 1200                     # "growing" snapshot

# bright pixel -> sparse spots, dark pixel -> dense coral/maze
F_BRIGHT, K_BRIGHT = 0.0367, 0.0649
F_DARK, K_DARK = 0.0545, 0.0620


def load_crop(name):
    img = cv2.cvtColor(cv2.imread(str(ASSETS / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if w / h > 9 / 16:
        cw = int(round(h * 9 / 16)); x0 = (w - cw) // 2
        img = img[:, x0:x0 + cw]
    else:
        ch = int(round(w * 16 / 9)); y0 = (h - ch) // 2
        img = img[y0:y0 + ch]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def brightness_map(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    lo, hi = np.percentile(g, (2, 98))
    return np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)


def mono(U):
    u = np.clip((U - 0.2) / 0.8, 0, 1)
    return (np.stack([u] * 3, -1) * 255).astype(np.uint8)


def colored(U, rgb):
    u = np.clip((U - 0.2) / 0.8, 0, 1)[..., None]
    base = rgb.astype(np.float32)
    out = base * (0.15 + 1.0 * u) + 40 * u          # pattern modulates the photo
    return np.clip(out, 0, 255).astype(np.uint8)


font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 16)


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 8 + 9 * len(text), 22), fill="black")
    d.text((4, 2), text, font=font, fill="yellow")
    return np.asarray(im)


rows = []
for name in sys.argv[1:]:
    t0 = time.time()
    rgb = load_crop(name)
    b = brightness_map(rgb)
    f = (F_DARK + (F_BRIGHT - F_DARK) * b).astype(np.float32)
    k = (K_DARK + (K_BRIGHT - K_DARK) * b).astype(np.float32)
    U, V = init_state(H, W, n_seeds=120, seed_r=4, rng=np.random.default_rng(3), density=1 - b)
    step(U, V, f, k, SNAP)
    grow = mono(U)
    step(U, V, f, k, STEPS - SNAP)
    rows.append(np.hstack([label(rgb, name), label(grow, f"step {SNAP}"),
                           label(mono(U), f"step {STEPS}"), label(colored(U, rgb), "colored")]))
    print(f"{name}: {time.time()-t0:.1f}s", flush=True)

out = HERE / "preview_compare.png"
cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print("saved", out)
