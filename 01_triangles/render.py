"""Render the triangle build-up / random tear-down as a 1080x1920 H.264 reel."""
import subprocess
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = str(HERE.parent / "assets" / "red_chairs_lake.jpg")
DATA = str(HERE / "triangles.npz")
OUT = str(HERE / "triangles_reel.mp4")
FPS = 30
VW, VH = 1080, 1920

# timeline (seconds)
T_INTRO, T_BUILD, T_HOLD, T_REMOVE, T_OUTRO = 0.5, 12.0, 1.5, 3.0, 0.5
SHOW_TEXT = True
SEED = 11

d = np.load(DATA)
tris, cols, ALPHA = d["tris"], d["cols"], float(d["alpha"])
W, H = (int(v) for v in d["work_size"])
S = VW / W                                     # work -> video scale (6x)
N = len(tris)
tris_v = tris * S

# target at work resolution, for the on-screen similarity number
img = cv2.cvtColor(cv2.imread(SRC), cv2.COLOR_BGR2RGB)
x0, cw = int(d["crop_x0"]), int(d["crop_w"])
target = cv2.resize(img[:, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def draw(canvas, i):
    pts = tris_v[i]
    bx0 = max(int(np.floor(pts[:, 0].min())) - 1, 0)
    bx1 = min(int(np.ceil(pts[:, 0].max())) + 2, VW)
    by0 = max(int(np.floor(pts[:, 1].min())) - 1, 0)
    by1 = min(int(np.ceil(pts[:, 1].max())) + 2, VH)
    if bx1 <= bx0 or by1 <= by0:
        return
    mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    p = np.round((pts - (bx0, by0)) * 16).astype(np.int32)
    cv2.fillConvexPoly(mask, p, 255, lineType=cv2.LINE_AA, shift=4)
    m = (mask.astype(np.float32) * (ALPHA / 255.0))[..., None]
    region = canvas[by0:by1, bx0:bx1]
    region *= 1 - m
    region += cols[i] * m


def draw_work(work, i):
    """Same rasterisation as approximate.py, so the on-screen % matches the optimiser."""
    pts = tris[i]
    bx0 = max(int(np.floor(pts[:, 0].min())), 0)
    bx1 = min(int(np.ceil(pts[:, 0].max())) + 1, W)
    by0 = max(int(np.floor(pts[:, 1].min())), 0)
    by1 = min(int(np.ceil(pts[:, 1].max())) + 1, H)
    if bx1 <= bx0 or by1 <= by0:
        return
    mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    p = np.round((pts - (bx0, by0)) * 16).astype(np.int32)
    cv2.fillConvexPoly(mask, p, 1, lineType=cv2.LINE_8, shift=4)
    m = mask.astype(bool)
    sub = work[by0:by1, bx0:bx1]
    sub[m] = sub[m] * (1 - ALPHA) + cols[i] * ALPHA


def similarity(work):
    return 1.0 - np.abs(work - target).mean() / 255.0


font_big = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 64)
font_small = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 34)


def to_frame(canvas, work, count):
    frame = np.clip(canvas, 0, 255).astype(np.uint8)
    if not SHOW_TEXT:
        return frame
    sim = similarity(work) * 100
    im = Image.fromarray(frame)
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    y = 1440                                    # inside the Reels safe zone
    for text, font, dy, a in ((f"{sim:5.2f}%", font_big, 0, 235),
                              (f"{count:,} triangles", font_small, 82, 190)):
        tw = dr.textlength(text, font=font)
        x = (VW - tw) / 2
        dr.text((x + 2, y + dy + 3), text, font=font, fill=(0, 0, 0, a // 2))
        dr.text((x, y + dy), text, font=font, fill=(255, 255, 255, a))
    im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    return np.asarray(im)


ffmpeg = subprocess.Popen(
    [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
     "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
     "-movflags", "+faststart", OUT],
    stdin=subprocess.PIPE)


def emit(canvas, work, count):
    ffmpeg.stdin.write(to_frame(canvas, work, count).tobytes())


black = np.zeros((VH, VW, 3), np.float32)
black_w = np.zeros((H, W, 3), np.float32)
nf = lambda t: int(round(t * FPS))

# intro
for _ in range(nf(T_INTRO)):
    emit(black, black_w, 0)

# build: count grows as N * t^2 (one at a time at first, then a flood)
canvas, work = black.copy(), black_w.copy()
drawn = 0
fb = nf(T_BUILD)
for f in range(1, fb + 1):
    want = int(np.ceil(N * (f / fb) ** 2))
    while drawn < want:
        draw(canvas, drawn)
        draw_work(work, drawn)
        drawn += 1
    emit(canvas, work, drawn)
cv2.imwrite(str(HERE / "preview_final.png"), cv2.cvtColor(to_frame(canvas, work, drawn), cv2.COLOR_RGB2BGR))
print(f"built {N} triangles, on-screen similarity {similarity(work)*100:.2f}%")

# hold
for _ in range(nf(T_HOLD)):
    emit(canvas, work, N)

# remove in random order (accelerating); re-render survivors in original order
order = np.random.default_rng(SEED).permutation(N)
alive = np.ones(N, bool)
removed = 0
fr = nf(T_REMOVE)
for f in range(1, fr + 1):
    want = int(np.ceil(N * (f / fr) ** 2))
    if want > removed:
        alive[order[removed:want]] = False
        removed = want
        canvas, work = black.copy(), black_w.copy()
        for i in np.flatnonzero(alive):
            draw(canvas, i)
            draw_work(work, i)
    emit(canvas, work, N - removed)
    if f % 15 == 0:
        print(f"  removal frame {f}/{fr}", flush=True)

# outro
for _ in range(nf(T_OUTRO)):
    emit(black, black_w, 0)

ffmpeg.stdin.close()
ffmpeg.wait()
print(f"wrote {OUT}")
