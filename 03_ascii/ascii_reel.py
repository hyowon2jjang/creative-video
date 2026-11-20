"""ASCII sunrise reel: decode in -> resolution climbs as the sun rises -> scramble out.

usage:
  python ascii_reel.py --preview   # key-frame contact sheet
  python ascii_reel.py             # full 1080x1920 H.264 render
"""
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "assets" / "sunrise_timelapse.mp4"   # credit: 박흥식 작가
OUT = HERE / "ascii_reel.mp4"
FPS = 30
VW, VH = 1080, 1920

# ---- source clip ------------------------------------------------------------------
T0, T1 = 31.583, 40.2           # the whole sun shot (cuts at 31.58 and 40.25)
SPEED = 0.7
CROP_H, TOP = 290, 70           # fixed vertical window: sea at the bottom

cap = cv2.VideoCapture(str(SRC))
SFPS = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(T0 * SFPS)))
raw = []
for _ in range(int(round(T0 * SFPS)), int(round(T1 * SFPS)) + 2):
    ok, f = cap.read()
    if not ok:
        break
    raw.append(f)
# keep the sun horizontally centred: track it, fit a line, pan the crop along it
sx, sf = [], []
for i, f in enumerate(raw):
    g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:290].astype(np.float32), (0, 0), 4)
    y, x = np.unravel_index(g.argmax(), g.shape)
    if g.max() >= 235 and y > 100:
        sx.append(x); sf.append(i)
fit = np.polyfit(sf, sx, 1)
w = raw[0].shape[1]
cw = int(round(CROP_H * 9 / 16))
src = []
for i, f in enumerate(raw):
    x0 = float(np.clip(np.polyval(fit, i) - cw / 2, 0, w - cw))
    M = np.float32([[1, 0, -x0], [0, 1, -TOP]])
    crop = cv2.warpAffine(f, M, (cw, CROP_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    src.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32))
CLIP_S = (T1 - T0) / SPEED      # output seconds


def source_at(s):
    """Clip time s (output seconds) -> blended source frame."""
    x = np.clip(s * SPEED * SFPS, 0, len(src) - 1)
    a = int(np.floor(x)); b = min(a + 1, len(src) - 1); t = x - a
    return (src[a] * (1 - t) + src[b] * t).astype(np.float32)


# ---- grids ---------------------------------------------------------------------------
RAMP = " .:-=+*#%@"
GLITCH = "!#$%&*+=-:;<>?/\\|~^"
FONT_PATH = "C:/Windows/Fonts/consolab.ttf"


class Grid:
    def __init__(self, cols):
        self.cols = cols
        self.cw = VW / cols
        self.font = ImageFont.truetype(FONT_PATH, max(8, int(round(self.cw / 0.55))))
        self.ch = sum(self.font.getmetrics())
        self.rows = int(VH // self.ch)
        self.y_off = (VH - self.rows * self.ch) / 2


LEVELS = [12, 18, 24, 36, 48, 72, 96]
GRIDS = {c: Grid(c) for c in LEVELS}
# clip seconds at which each level starts (last level holds longest)
LEVEL_AT = [0.0, 2.0, 3.3, 4.6, 5.9, 7.2, 8.5]
SETTLE = 0.35                   # seconds a re-gridded cell may glitch before settling

_l = np.concatenate([cv2.cvtColor(cv2.resize(s, (48, 48), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_RGB2GRAY).ravel() for s in src[::6]]) / 255
LO, HI = np.percentile(_l, 2), np.percentile(_l, 99.5)


def cells(img, g):
    small = cv2.resize(img, (g.cols, g.rows), interpolation=cv2.INTER_AREA)
    lum = np.clip((cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) / 255 - LO) / (HI - LO), 0, 1) ** 1.1
    idx = np.round(lum * (len(RAMP) - 1)).astype(int)
    col = small * (235 / np.maximum(small.max(-1, keepdims=True), 1)) * (0.45 + 0.55 * lum[..., None])
    return idx, lum, np.clip(col, 0, 255).astype(int)


# per-level random maps (fixed seeds so the preview and the render match)
_rs = np.random.default_rng(7)
RAND = {c: _rs.random((GRIDS[c].rows, GRIDS[c].cols)) for c in LEVELS}

# ---- timeline -------------------------------------------------------------------------
INTRO, DECODE, OUT_S, OUTRO = 0.3, 1.2, 1.5, 0.5
TOTAL = INTRO + CLIP_S + OUTRO
N = int(round(TOTAL * FPS))
WIN = 0.15                      # fraction of a decode/scramble phase a cell spends glitching

# text overlay
TFONT = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 30)
TEXT_Y = 230
TEXT_COL = (215, 190, 160)


def frame(fi, rng):
    t = fi / FPS
    im = Image.new("RGB", (VW, VH), (0, 0, 0))
    s = t - INTRO                               # clip time
    if s < 0 or s > CLIP_S:
        return np.asarray(im), None
    li = max(i for i, a in enumerate(LEVEL_AT) if s >= a)
    g = GRIDS[LEVELS[li]]
    idx, lum, col = cells(source_at(s), g)
    rnd = RAND[g.cols]
    # state per cell: 0 hidden, 1 glitching, 2 settled
    state = np.full(idx.shape, 2)
    if s < DECODE:                              # decode in: bright cells first
        p = s / DECODE
        reveal = WIN + (1 - WIN) * np.clip(0.6 * (1 - lum) + 0.4 * rnd, 0, 1)
        state = np.where(p < reveal - WIN, 0, np.where(p < reveal, 1, 2))
    elif li > 0 and s - LEVEL_AT[li] < SETTLE:  # re-grid: brief glitch, random settle order
        state = np.where(s - LEVEL_AT[li] < rnd * SETTLE, 1, 2)
    if s > CLIP_S - OUT_S:                      # scramble out: dark cells first, sun last
        p = (s - (CLIP_S - OUT_S)) / OUT_S
        die = WIN + (1 - WIN) * np.clip(0.6 * lum + 0.4 * rnd, 0, 1)
        state = np.minimum(state, np.where(p > die, 0, np.where(p > die - WIN, 1, 2)))
    d = ImageDraw.Draw(im)
    drawn = 0
    for r in range(g.rows):
        y = g.y_off + r * g.ch
        for c in range(g.cols):
            st = state[r, c]
            if idx[r, c] == 0 or st == 0:
                continue
            if st == 1:
                ch = GLITCH[rng.integers(len(GLITCH))]
                fill = tuple(int(v * 0.8) for v in col[r, c])
            else:
                ch = RAMP[idx[r, c]]
                fill = tuple(int(v) for v in col[r, c])
            d.text((c * g.cw, y), ch, font=g.font, fill=fill)
            drawn += 1
    # terminal-style label on a black strip
    lines = ["> sunrise.txt", f"{g.cols}x{g.rows}  ·  {drawn:,} chars"]
    lh = 40
    d.rectangle([0, TEXT_Y - 16, VW, TEXT_Y + lh * len(lines) + 8], fill=(0, 0, 0))
    for k, line in enumerate(lines):
        tw = d.textlength(line, font=TFONT)
        d.text(((VW - tw) / 2, TEXT_Y + k * lh), line, font=TFONT, fill=TEXT_COL)
    return np.asarray(im), drawn


if __name__ == "__main__":
    print(f"{N} frames ({TOTAL:.1f}s), clip {CLIP_S:.1f}s, levels {LEVELS}")
    rng = np.random.default_rng(1)
    if "--preview" in sys.argv:
        picks = [int(round((INTRO + x) * FPS)) for x in
                 [0.6, 1.6, 2.1, 2.8, 4.0, 5.3, 6.6, 7.9, 9.5, 10.6, CLIP_S - 0.9, CLIP_S - 0.4]]
        th = [cv2.resize(frame(i, rng)[0], (VW // 4, VH // 4), interpolation=cv2.INTER_AREA) for i in picks]
        sheet = np.vstack([np.hstack(th[k:k + 6]) for k in range(0, 12, 6)])
        cv2.imwrite(str(HERE / "preview_reel_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_reel_top.png"),
                    cv2.cvtColor(frame(int(round((INTRO + 10.0) * FPS)), rng)[0][150:750], cv2.COLOR_RGB2BGR))
        print("saved")
    else:
        ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(N):
            ff.stdin.write(frame(i, rng)[0].tobytes())
            if i % 60 == 0:
                print(f"  frame {i}/{N}  {time.time() - t0:.0f}s", flush=True)
        ff.stdin.close(); ff.wait()
        print("wrote", OUT, f"{time.time() - t0:.0f}s")
