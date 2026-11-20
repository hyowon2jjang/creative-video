"""Compare ASCII renderings (mono / colour) of several photos.

usage: python ascii_preview.py lone_tree_shore coast_pavilion red_chairs_lake sunrise_beach
"""
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent.parent / "assets"
VW, VH = 1080, 1920
COLS = 64
FONT_PATH = "C:/Windows/Fonts/consolab.ttf"
# dark -> bright (drawn bright on black); short ramp = clean, readable texture
RAMP = " .:-=+*#%@"

cell_w = VW / COLS
font = ImageFont.truetype(FONT_PATH, int(round(cell_w / 0.55)))
asc, desc = font.getmetrics()
cell_h = asc + desc
ROWS = int(VH // cell_h)


def load_crop(name):
    img = cv2.cvtColor(cv2.imread(str(ASSETS / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if w / h > 9 / 16:
        cw = int(round(h * 9 / 16)); x0 = (w - cw) // 2
        img = img[:, x0:x0 + cw]
    else:
        ch = int(round(w * 16 / 9)); y0 = (h - ch) // 2
        img = img[y0:y0 + ch]
    return img


def ascii_render(rgb, colour):
    small = cv2.resize(rgb, (COLS, ROWS), interpolation=cv2.INTER_AREA).astype(np.float32)
    lum = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) / 255.0
    lum = np.clip((lum - np.percentile(lum, 2)) / (np.percentile(lum, 98) - np.percentile(lum, 2) + 1e-6), 0, 1)
    lum = lum ** 1.3                                   # deepen shadows -> more empty space
    idx = np.round(lum * (len(RAMP) - 1)).astype(int)
    im = Image.new("RGB", (VW, VH), (0, 0, 0))
    d = ImageDraw.Draw(im)
    y_off = (VH - ROWS * cell_h) / 2
    for r in range(ROWS):
        for c in range(COLS):
            ch = RAMP[idx[r, c]]
            if ch == " ":
                continue
            if colour:
                px = small[r, c]
                col = tuple(int(v) for v in np.clip(px * (230 / max(px.max(), 1)), 0, 255))  # full-brightness hue
            else:
                g = int(90 + 165 * lum[r, c])
                col = (g, g, g)
            d.text((c * cell_w, y_off + r * cell_h), ch, font=font, fill=col)
    return np.asarray(im)


mono_row, col_row = [], []
for name in sys.argv[1:]:
    rgb = load_crop(name)
    mono_row.append(cv2.resize(ascii_render(rgb, False), (405, 720), interpolation=cv2.INTER_AREA))
    col_row.append(cv2.resize(ascii_render(rgb, True), (405, 720), interpolation=cv2.INTER_AREA))
    print(name, flush=True)
sheet = np.vstack([np.hstack(mono_row), np.hstack(col_row)])
cv2.imwrite(str(HERE / "preview_compare.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
# one full-size colour sample to judge legibility of the characters
cv2.imwrite(str(HERE / "preview_full_sample.png"),
            cv2.cvtColor(ascii_render(load_crop(sys.argv[1]), True)[700:1300, 200:900], cv2.COLOR_RGB2BGR))
print(f"grid {COLS}x{ROWS}, cell {cell_w:.1f}x{cell_h}px")
