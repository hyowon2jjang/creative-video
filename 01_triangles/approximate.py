"""Approximate a photo with semi-transparent triangles (Primitive-style hill climbing).

Each step:
  1. try many random triangles, keep the one that lowers the error most
     (its colour is solved analytically for the fixed alpha)
  2. hill-climb: jiggle its vertices, keep changes that help
  3. paint it onto the canvas and repeat

Output: triangles.npz (vertices in work-resolution pixels, colours, similarity history)
"""
import sys
import time
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
SRC = str(HERE.parent / "assets" / "red_chairs_lake.jpg")
OUT = str(HERE / "triangles.npz")

W, H = 180, 320            # work resolution (9:16); video is 6x this
ALPHA = 0.5                # every triangle is 50% transparent
MAX_TRIS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
TARGET_SIM = 0.99
N_RANDOM = 150             # random candidates per step
CLIMB_MAX = 250            # hill-climb mutation budget
CLIMB_PATIENCE = 80        # stop climbing after this many failures in a row
SEED = 7

rng = np.random.default_rng(SEED)

# ---- target image: centre crop to 9:16, downscale -------------------------
img = cv2.cvtColor(cv2.imread(SRC), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
cw = int(round(h * 9 / 16))
x0 = (w - cw) // 2
crop = img[:, x0:x0 + cw]
target = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
current = np.zeros_like(target)                     # start from black
NPIX = W * H * 3


def similarity(cur):
    """1 - mean absolute error / 255  (100% = identical)."""
    return 1.0 - np.abs(cur - target).mean() / 255.0


def raster(pts):
    xs, ys = pts[:, 0], pts[:, 1]
    bx0 = max(int(np.floor(xs.min())), 0)
    bx1 = min(int(np.ceil(xs.max())) + 1, W)
    by0 = max(int(np.floor(ys.min())), 0)
    by1 = min(int(np.ceil(ys.max())) + 1, H)
    if bx1 - bx0 < 1 or by1 - by0 < 1:
        return None
    mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    p = np.round((pts - (bx0, by0)) * 16).astype(np.int32)
    cv2.fillConvexPoly(mask, p, 1, lineType=cv2.LINE_8, shift=4)
    m = mask.astype(bool)
    if not m.any():
        return None
    return bx0, by0, m


def evaluate(pts):
    """Return (error delta, best colour, raster) for painting this triangle."""
    r = raster(pts)
    if r is None:
        return np.inf, None, None
    bx0, by0, m = r
    hh, ww = m.shape
    T = target[by0:by0 + hh, bx0:bx0 + ww][m]
    C = current[by0:by0 + hh, bx0:bx0 + ww][m]
    col = np.clip(((T - C * (1 - ALPHA)) / ALPHA).mean(0), 0, 255)
    new = C * (1 - ALPHA) + col * ALPHA
    d = np.abs(new - T).sum() - np.abs(C - T).sum()
    return d, col, r


def clamp(pts):
    pts[:, 0] = np.clip(pts[:, 0], -20, W + 20)
    pts[:, 1] = np.clip(pts[:, 1], -20, H + 20)
    return pts


def step(k):
    size = 6 + 90 * np.exp(-k / 120)     # big shapes first, small detail later
    best = (np.inf, None, None, None)
    for _ in range(N_RANDOM):
        c = rng.uniform((0, 0), (W, H))
        pts = clamp(c + rng.uniform(-size, size, (3, 2)))
        d, col, r = evaluate(pts)
        if d < best[0]:
            best = (d, col, r, pts)
    d, col, r, pts = best
    sigma = max(2.0, size * 0.3)
    fails = 0
    for _ in range(CLIMB_MAX):
        cand = pts.copy()
        cand[rng.integers(3)] += rng.normal(0, sigma, 2)
        cand = clamp(cand)
        d2, col2, r2 = evaluate(cand)
        if d2 < d:
            d, col, r, pts = d2, col2, r2, cand
            fails = 0
        else:
            fails += 1
            if fails >= CLIMB_PATIENCE:
                break
    return d, col, r, pts


tris, cols, sims = [], [], []
t0 = time.time()
for k in range(MAX_TRIS):
    d, col, r, pts = step(k)
    if r is None or d >= 0:
        continue                          # nothing helps this round
    bx0, by0, m = r
    hh, ww = m.shape
    sub = current[by0:by0 + hh, bx0:bx0 + ww]
    sub[m] = sub[m] * (1 - ALPHA) + col * ALPHA
    tris.append(pts)
    cols.append(col)
    s = similarity(current)
    sims.append(s)
    if len(tris) % 100 == 0:
        print(f"{len(tris):5d} tris  sim {s*100:6.2f}%  {time.time()-t0:6.1f}s", flush=True)
    if s >= TARGET_SIM:
        print(f"reached {s*100:.2f}% with {len(tris)} triangles")
        break

np.savez(OUT, tris=np.array(tris, np.float32), cols=np.array(cols, np.float32),
         sims=np.array(sims, np.float32), alpha=ALPHA, work_size=(W, H), crop_x0=x0, crop_w=cw)
cv2.imwrite(str(HERE / "preview_work.png"), cv2.cvtColor(current.astype(np.uint8), cv2.COLOR_RGB2BGR))
print(f"saved {len(tris)} triangles, final sim {sims[-1]*100:.2f}%, {time.time()-t0:.1f}s")
