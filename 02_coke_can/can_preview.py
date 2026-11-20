"""Compare Gray-Scott pattern scales on the can photo (still images only)."""
import time
from pathlib import Path
import numpy as np
import cv2
from rd import init_state, step

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "assets" / "download.jpeg"

# brightness -> (f, k), a tone ladder measured from the patterns' on-screen brightness:
#   holes (0.20) -> maze (0.47) -> dense dots (0.68) -> sparse dots (0.77) -> dead/white (1.0)
B_STOPS = [0.00, 0.30, 0.55, 0.75, 0.90, 1.00]
F_STOPS = [0.0390, 0.0545, 0.0300, 0.0367, 0.0367, 0.0367]
K_STOPS = [0.0580, 0.0620, 0.0620, 0.0649, 0.0720, 0.0720]


def load_crop(w, h):
    img = cv2.cvtColor(cv2.imread(str(SRC)), cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]
    if iw / ih > 9 / 16:
        cw = int(round(ih * 9 / 16)); x0 = (iw - cw) // 2
        img = img[:, x0:x0 + cw]
    else:
        ch = int(round(iw * 16 / 9)); y0 = (ih - ch) // 2
        img = img[y0:y0 + ch]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_CUBIC)


def run(SW, SH, steps, seeds):
    rgb = load_crop(SW, SH)
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), SW / 540)
    lo, hi = np.percentile(g, (1, 99))
    b = np.clip((g - lo) / (hi - lo), 0, 1)
    f = np.interp(b, B_STOPS, F_STOPS).astype(np.float32)
    k = np.interp(b, B_STOPS, K_STOPS).astype(np.float32)
    dens = np.where(b < 0.85, (1 - b) ** 2, 0)
    U, V = init_state(SH, SW, n_seeds=seeds, seed_r=max(3, SW // 135), rng=np.random.default_rng(2), density=dens)
    t = time.time()
    step(U, V, f, k, steps)
    print(f"{SW}x{SH}: {time.time()-t:.0f}s", flush=True)
    return U, rgb


def tone(U, w, h):
    up = cv2.resize(U, (w, h), interpolation=cv2.INTER_CUBIC)
    t = np.clip((up - 0.30) / 0.55, 0, 1)
    return t * t * (3 - 2 * t)


PW, PH = 540, 960
photo = load_crop(PW, PH)
panels = [photo]
for SW, SH, steps, seeds in [(810, 1440, 12000, 400)]:
    U, _ = run(SW, SH, steps, seeds)
    u = tone(U, PW, PH)
    panels.append((np.stack([u] * 3, -1) * 255).astype(np.uint8))
    # what the eye averages: blurred pattern vs photo
    blur = cv2.GaussianBlur(u, (0, 0), 6)
    panels.append((np.stack([blur] * 3, -1) * 255).astype(np.uint8))
sheet = np.hstack(panels)
cv2.imwrite(str(HERE / "preview_compare.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
# zoom on logo for legibility check
cv2.imwrite(str(HERE / "preview_zoom.png"),
            cv2.cvtColor(np.hstack([p[330:650, 60:480] for p in panels]), cv2.COLOR_RGB2BGR))
print("saved")
