"""Photo-driven Gray-Scott reel: ink pattern grows, sunrise colours bleed in, pattern dies.

usage:
  python rd_reel.py --preview   # quick contact sheet of key frames, no video
  python rd_reel.py             # full 1080x1920 H.264 render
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
SRC = HERE / "sunrise_clean.jpg"
OUT = HERE / "rd_reel.mp4"
PREVIEW = "--preview" in sys.argv

FPS = 30
VW, VH = 1080, 1920
SW, SH = 540, 960                     # simulation grid (half of video)

# bright pixel -> sparse spots, dark pixel -> dense coral/maze
F_BRIGHT, K_BRIGHT = 0.0367, 0.0649
F_DARK, K_DARK = 0.0545, 0.0620
KILL_ADD = 0.011                      # extra kill rate at the end -> pattern dies

N_SEEDS, SEED_R, SEED = 220, 4, 5
PAPER = np.array([244, 239, 228], np.float32)
INK = np.array([28, 30, 42], np.float32)
SHOW_TEXT = True

# timeline: (name, seconds)
T = dict(intro=0.5, grow=9.0, bleed=3.0, hold=2.5, dissolve=4.5, outro=0.5)


# ---- source --------------------------------------------------------------
def load_crop(path, w, h):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]
    if iw / ih > 9 / 16:
        cw = int(round(ih * 9 / 16)); x0 = (iw - cw) // 2
        img = img[:, x0:x0 + cw]
    else:
        ch = int(round(iw * 16 / 9)); y0 = (ih - ch) // 2
        img = img[y0:y0 + ch]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


rgb_v = load_crop(SRC, VW, VH).astype(np.float32)
rgb_s = cv2.resize(rgb_v, (SW, SH), interpolation=cv2.INTER_AREA)
g = cv2.GaussianBlur(cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY), (0, 0), 3.0)
lo, hi = np.percentile(g, (2, 98))
b = np.clip((g - lo) / (hi - lo), 0, 1).astype(np.float32)
f_map = (F_DARK + (F_BRIGHT - F_DARK) * b).astype(np.float32)
k_map = (K_DARK + (K_BRIGHT - K_DARK) * b).astype(np.float32)

U, V = init_state(SH, SW, n_seeds=N_SEEDS, seed_r=SEED_R,
                  rng=np.random.default_rng(SEED))


# ---- drawing ---------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 30)


def render(U, c, total_steps):
    up = cv2.resize(U, (VW, VH), interpolation=cv2.INTER_CUBIC)
    u = smoothstep(0.30, 0.85, up)[..., None]          # 1 = paper, 0 = ink
    mono = INK + (PAPER - INK) * u
    out = mono
    if c > 0:
        col = rgb_v * (0.12 + 1.0 * u) + 30 * u
        out = mono * (1 - c) + col * c
    frame = np.clip(out, 0, 255).astype(np.uint8)
    if SHOW_TEXT:
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        text = f"Gray-Scott  ·  step {total_steps:,}"
        tw = d.textlength(text, font=font)
        x, y = (VW - tw) / 2, 250
        d.rounded_rectangle((x - 22, y - 12, x + tw + 22, y + 44), radius=28,
                            fill=(244, 239, 228, 215))
        d.text((x, y), text, font=font, fill=(28, 30, 42, 230))
        frame = np.asarray(im)
    return frame


# ---- timeline ----------------------------------------------------------------
def frames():
    """Yield (steps_this_frame, colour_mix, kill_add) for every frame."""
    nf = lambda s: int(round(s * FPS))
    for _ in range(nf(T["intro"])):
        yield 0, 0.0, 0.0
    n = nf(T["grow"])
    for i in range(n):                                  # slow start, then faster
        yield int(4 + 66 * (i / n) ** 1.5), 0.0, 0.0
    n = nf(T["bleed"])
    for i in range(n):
        yield 60, float(smoothstep(0, 1, i / n)), 0.0
    for _ in range(nf(T["hold"])):
        yield 15, 1.0, 0.0
    n = nf(T["dissolve"])
    for i in range(n):
        t = i / n
        yield 70, float(1 - smoothstep(0, 0.45, t)), KILL_ADD * float(smoothstep(0, 0.6, t))
    for _ in range(nf(T["outro"])):
        yield -1, 0.0, KILL_ADD                         # -1: force blank paper


plan = list(frames())
print(f"{len(plan)} frames ({len(plan)/FPS:.1f}s), {sum(max(s,0) for s,_,_ in plan):,} sim steps")

if PREVIEW:
    picks = set(range(0, len(plan), 45)) | {len(plan) - 1}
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
for fi, (n, c, kadd) in enumerate(plan):
    if n > 0:
        step(U, V, f_map, k_map + kadd if kadd else k_map, n)
        total += n
    if n < 0:
        U[:] = 1.0; V[:] = 0.0
    need = (not PREVIEW) or fi in picks
    if need:
        frame = render(U, c, total)
        if PREVIEW:
            thumbs.append(cv2.resize(frame, (VW // 4, VH // 4), interpolation=cv2.INTER_AREA))
            print(f"  frame {fi:4d}  t={fi/FPS:5.1f}s  step {total:6d}  V mean {V.mean():.4f}", flush=True)
        else:
            ffmpeg.stdin.write(frame.tobytes())
    if not PREVIEW and fi % 60 == 0:
        print(f"  frame {fi}/{len(plan)}  {time.time()-t0:.0f}s", flush=True)

if PREVIEW:
    cols = 8
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    cv2.imwrite(str(HERE / "preview_reel_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("saved preview_reel_sheet.png", f"{time.time()-t0:.0f}s")
else:
    ffmpeg.stdin.close(); ffmpeg.wait()
    print("wrote", OUT, f"{time.time()-t0:.0f}s")
