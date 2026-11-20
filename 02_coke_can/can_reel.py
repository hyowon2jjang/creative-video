"""Gray-Scott can reel: the pattern itself becomes the photo (tone ladder), then dies.

usage:
  python can_reel.py --preview   # key-frame contact sheet only
  python can_reel.py             # full 1080x1920 H.264 render
"""
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from rd import init_state, step

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "assets" / "download.jpeg"
OUT = HERE / "can_reel.mp4"
PREVIEW = "--preview" in sys.argv

FPS = 30
VW, VH = 1080, 1920
SW, SH = 810, 1440                    # simulation grid (3/4 of video)

# brightness -> (f, k): a tone ladder measured from each pattern's on-screen brightness
#   holes (0.20) -> maze (0.47) -> dense dots (0.68) -> sparse dots (0.77) -> dead/white (1.0)
B_STOPS = [0.00, 0.30, 0.55, 0.75, 0.90, 1.00]
F_STOPS = [0.0390, 0.0545, 0.0300, 0.0367, 0.0367, 0.0367]
K_STOPS = [0.0580, 0.0620, 0.0620, 0.0649, 0.0720, 0.0720]
KILL_ADD = 0.016                      # extra kill rate at the end -> pattern dies away

N_SEEDS, SEED_R, SEED = 400, 6, 2
PAPER = np.array([255, 255, 255], np.float32)
INK = np.array([12, 12, 12], np.float32)
SHOW_TEXT = True

T = dict(intro=0.5, grow=7.0, hold=2.5, dissolve=5.0, outro=0.5)

# 9:16 crop around the can (source pixels): centre and width
CROP_CX, CROP_CY, CROP_W = 370, 520, 560


# ---- source --------------------------------------------------------------
def load_crop(w, h):
    img = cv2.cvtColor(cv2.imread(str(SRC)), cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]
    ch = int(round(CROP_W * 16 / 9))
    x0 = int(np.clip(CROP_CX - CROP_W // 2, 0, iw - CROP_W))
    y0 = int(np.clip(CROP_CY - ch // 2, 0, ih - ch))
    img = img[y0:y0 + ch, x0:x0 + CROP_W]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)


rgb = load_crop(SW, SH)
g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), SW / 540)
lo, hi = np.percentile(g, (1, 99))
b = np.clip((g - lo) / (hi - lo), 0, 1)
f_map = np.interp(b, B_STOPS, F_STOPS).astype(np.float32)
k_map = np.interp(b, B_STOPS, K_STOPS).astype(np.float32)
U, V = init_state(SH, SW, n_seeds=N_SEEDS, seed_r=SEED_R, rng=np.random.default_rng(SEED),
                  density=np.where(b < 0.85, (1 - b) ** 2, 0))


# ---- drawing ---------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 30)


def render(U, total_steps, fade=0.0):
    up = cv2.resize(U, (VW, VH), interpolation=cv2.INTER_CUBIC)
    u = smoothstep(0.30, 0.85, up)[..., None]          # 1 = paper, 0 = ink
    if fade > 0:                                        # melt leftover dots into paper
        u = u + (1 - u) * fade
    frame = np.clip(INK + (PAPER - INK) * u, 0, 255).astype(np.uint8)
    if SHOW_TEXT:
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        text = f"Gray-Scott  ·  step {total_steps:,}"
        tw = d.textlength(text, font=font)
        d.text(((VW - tw) / 2, 250), text, font=font, fill=(12, 12, 12, 200))
        frame = np.asarray(im)
    return frame


# ---- timeline ----------------------------------------------------------------
def frames():
    """Yield (sim steps this frame, extra kill, fade to paper) per frame."""
    nf = lambda s: int(round(s * FPS))
    for _ in range(nf(T["intro"])):
        yield 0, 0.0, 0.0
    n = nf(T["grow"])
    for i in range(n):                                  # slow start, then faster
        yield int(3 + 77 * (i / n) ** 1.4), 0.0, 0.0
    for _ in range(nf(T["hold"])):
        yield 8, 0.0, 0.0
    n = nf(T["dissolve"])
    for i in range(n):
        t = i / n
        yield 50, KILL_ADD * float(smoothstep(0, 0.7, t)), float(smoothstep(0.76, 1.0, t))
    for _ in range(nf(T["outro"])):
        yield -1, KILL_ADD, 1.0                         # -1: force blank paper


plan = list(frames())
print(f"{len(plan)} frames ({len(plan)/FPS:.1f}s), {sum(max(p[0],0) for p in plan):,} sim steps")

if PREVIEW:
    picks = set(range(0, len(plan), 40)) | {len(plan) - 1}
    thumbs = []
else:
    ffmpeg = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(OUT)],
        stdin=subprocess.PIPE)

t0 = time.time()
total = 0
for fi, (n, kadd, fade) in enumerate(plan):
    if n > 0:
        step(U, V, f_map, k_map + kadd if kadd else k_map, n)
        total += n
    if n < 0:
        U[:] = 1.0; V[:] = 0.0
    if PREVIEW and fi not in picks:
        continue
    frame = render(U, total, fade)
    if PREVIEW:
        thumbs.append(cv2.resize(frame, (VW // 4, VH // 4), interpolation=cv2.INTER_AREA))
        print(f"  frame {fi:4d}  t={fi/FPS:5.1f}s  step {total:6d}  V mean {V.mean():.4f}  {time.time()-t0:.0f}s", flush=True)
    else:
        ffmpeg.stdin.write(frame.tobytes())
        if fi % 60 == 0:
            print(f"  frame {fi}/{len(plan)}  {time.time()-t0:.0f}s", flush=True)

if PREVIEW:
    cols = 8
    while len(thumbs) % cols:
        thumbs.append(np.full_like(thumbs[0], 128))
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    cv2.imwrite(str(HERE / "preview_reel_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("saved preview_reel_sheet.png", f"{time.time()-t0:.0f}s")
else:
    ffmpeg.stdin.close(); ffmpeg.wait()
    print("wrote", OUT, f"{time.time()-t0:.0f}s")
