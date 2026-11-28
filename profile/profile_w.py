"""Profile picture: a circle packed with balls; the balls inside a bold "W" are lit.

    python profile_w.py   -> profile_w_mono.png, profile_w_color.png, profile_preview.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "05_balls"))
from balls import draw_balls  # noqa: E402  same ball shading as the reel

S = 1080
CEN = S / 2
RAD_OUT = 520            # packing circle (Instagram crops to a circle)
R_MIN, R_MAX = 14.0, 20.0


def pack(seed=3, iters=400):
    rng = np.random.default_rng(seed)
    area = np.pi * RAD_OUT ** 2 * 0.86
    mean_a = np.pi * ((R_MIN + R_MAX) / 2) ** 2
    n = int(area / mean_a)
    r = rng.uniform(R_MIN, R_MAX, n)
    a = rng.uniform(0, 2 * np.pi, n)
    d = RAD_OUT * np.sqrt(rng.uniform(0, 1, n))
    p = np.stack([CEN + d * np.cos(a), CEN + d * np.sin(a)], 1)
    for _ in range(iters):
        diff = p[:, None, :] - p[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + np.eye(n)
        over = np.clip(r[:, None] + r[None, :] - dist, 0, None)
        np.fill_diagonal(over, 0)
        p += 0.5 * (diff / dist[..., None] * over[..., None]).sum(1)
        v = p - CEN
        dl = np.linalg.norm(v, axis=1)
        lim = RAD_OUT - r
        k = dl > lim
        p[k] = CEN + v[k] / dl[k, None] * lim[k, None]
    return p, r


def w_mask():
    im = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype("C:/Windows/Fonts/seguibl.ttf", 720)
    bb = dr.textbbox((0, 0), "W", font=font)
    dr.text((CEN - (bb[0] + bb[2]) / 2, CEN - (bb[1] + bb[3]) / 2 + 10), "W", font=font, fill=255)
    return np.asarray(im).astype(np.float32) / 255


def coverage(mask, p, r):
    """fraction of each ball's disk inside the mask"""
    yy, xx = np.mgrid[-R_MAX:R_MAX + 1, -R_MAX:R_MAX + 1]
    out = np.zeros(len(p))
    for i, ((x, y), ri) in enumerate(zip(p, r)):
        disk = (xx ** 2 + yy ** 2) <= ri ** 2
        ys = np.clip((y + yy[disk]).astype(int), 0, S - 1)
        xs = np.clip((x + xx[disk]).astype(int), 0, S - 1)
        out[i] = mask[ys, xs].mean()
    return out


def render(p, r, col, path):
    img = np.zeros((S, S, 3), np.float32)
    draw_balls(img, p.astype(np.float32), r.astype(np.float32), col.astype(np.float32),
               np.ones(len(p), np.bool_))
    out = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return out


def main():
    p, r = pack()
    cov = coverage(w_mask(), p, r)
    lit = (cov > 0.45).astype(np.float32)[:, None]        # a ball is either in the W or not
    rng = np.random.default_rng(8)
    print(f"{len(p)} balls, {int((lit > 0.5).sum())} in the W")

    dark = np.array([38, 38, 42], np.float32) * rng.uniform(0.8, 1.2, (len(p), 1))
    white = np.array([238, 236, 232], np.float32) * rng.uniform(0.92, 1.0, (len(p), 1))
    mono = render(p, r, dark * (1 - lit) + white * lit, HERE / "profile_w_mono.png")

    # colour: the W in the reels' palette (red chair, blue sky, warm sunrise, white)
    pal = np.array([[232, 60, 50], [60, 130, 230], [245, 170, 70], [240, 238, 232]], np.float32)
    pick = pal[rng.choice(len(pal), len(p), p=[0.3, 0.3, 0.2, 0.2])]
    color = render(p, r, dark * (1 - lit) + pick * lit, HERE / "profile_w_color.png")

    # how it looks on Instagram: circle crop at 110 px and 40 px, on white and dark UI
    def icon(img, size):
        im = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        m = np.zeros((size, size), np.uint8)
        cv2.circle(m, (size // 2, size // 2), size // 2, 255, -1, cv2.LINE_AA)
        return im, m[..., None] / 255

    sheet = np.full((300, 620, 3), 255, np.uint8)
    sheet[150:] = 18
    for row, bg in ((0, 255), (150, 18)):
        x = 20
        for img in (mono, color):
            for size in (110, 40):
                im, m = icon(img, size)
                y = row + (150 - size) // 2
                reg = sheet[y:y + size, x:x + size].astype(np.float32)
                sheet[y:y + size, x:x + size] = (reg * (1 - m) + im * m).astype(np.uint8)
                x += size + 30
            x += 40
    cv2.imwrite(str(HERE / "profile_preview.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
