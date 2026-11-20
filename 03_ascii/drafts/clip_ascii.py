"""ASCII version of a real sunrise time-lapse clip, slowed down 2x.

usage:
  python clip_ascii.py --preview   # key-frame contact sheet
  python clip_ascii.py             # full 1080x1920 H.264 render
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
SRC = HERE.parent.parent / "assets" / "sunrise_timelapse.mp4"
OUT = HERE / "sunrise_clip_reel.mp4"
T0, T1 = 31.583, 40.2           # source seconds: the whole sun shot (cuts at 31.58 and 40.25)
SLOW = 1 / 0.7                  # play at 70% speed
# vertical: zoom in a little and pan the window down while the sun rises,
# so the sun travels from low (~63%) to high (~16%) on screen
CROP_H = 290                    # source rows shown (of 360)
TOP0, TOP1 = 70, 70             # window top at start / end (fixed: sea stays put at the bottom)
FPS = 30
VW, VH = 1080, 1920
COLS = 64
RAMP = " .:-=+*#%@"
FONT = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", int(round(VW / COLS / 0.55)))
CELL_W = VW / COLS
CELL_H = sum(FONT.getmetrics())
ROWS = int(VH // CELL_H)

# ---- load the clip, 9:16 centre crop ------------------------------------------------
cap = cv2.VideoCapture(str(SRC))
SFPS = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(T0 * SFPS)))
raw = []
for _ in range(int(round(T0 * SFPS)), int(round(T1 * SFPS)) + 2):
    ok, f = cap.read()
    if not ok:
        break
    raw.append(f)

# track the sun (brightest blurred spot in the sky); drop frames where clouds hide it,
# then fit a straight line so the crop pans smoothly and keeps the sun centred
sx, sf = [], []
for i, f in enumerate(raw):
    g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[:290].astype(np.float32), (0, 0), 4)
    y, x = np.unravel_index(g.argmax(), g.shape)
    if g.max() >= 235 and y > 100:
        sx.append(x); sf.append(i)
fit = np.polyfit(sf, sx, 1)
h, w = raw[0].shape[:2]
cw = int(round(CROP_H * 9 / 16))
src = []
for i, f in enumerate(raw):
    x0 = int(np.clip(round(np.polyval(fit, i) - cw / 2), 0, w - cw))
    top = TOP0 + (TOP1 - TOP0) * i / (len(raw) - 1)
    # sub-pixel vertical pan (warpAffine) so the slow tilt doesn't step row by row
    M = np.float32([[1, 0, -x0], [0, 1, -top]])
    crop = cv2.warpAffine(f, M, (cw, CROP_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    src.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32))
print(f"sun x {np.polyval(fit, 0):.0f} -> {np.polyval(fit, len(raw) - 1):.0f} (tracked {len(sf)}/{len(raw)} frames)")
print(f"{len(src)} source frames @ {SFPS}fps, crop {src[0].shape[1]}x{src[0].shape[0]}")

N_OUT = int(round((T1 - T0) * SLOW * FPS))


def source_at(i):
    """Output frame i -> blended source frame (slow motion by cross-fading neighbours)."""
    x = i / (SLOW * FPS) * SFPS
    a = int(np.floor(x)); w = x - a
    a = min(a, len(src) - 1); b = min(a + 1, len(src) - 1)
    return (src[a] * (1 - w) + src[b] * w).astype(np.float32)


def small_of(img):
    return cv2.resize(img, (COLS, ROWS), interpolation=cv2.INTER_AREA)


# one fixed tone mapping for the whole clip so brightness changes stay real
_l = np.concatenate([cv2.cvtColor(small_of(s), cv2.COLOR_RGB2GRAY).ravel() for s in src[::6]]) / 255
LO, HI = np.percentile(_l, 2), np.percentile(_l, 99.5)


def ascii_frame(img):
    small = small_of(img)
    lum = np.clip((cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) / 255 - LO) / (HI - LO), 0, 1) ** 1.1
    idx = np.round(lum * (len(RAMP) - 1)).astype(int)
    im = Image.new("RGB", (VW, VH), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    y_off = (VH - ROWS * CELL_H) / 2
    for r in range(ROWS):
        for c in range(COLS):
            if idx[r, c] == 0:
                continue
            px = small[r, c]
            col = px * (235 / max(px.max(), 1)) * (0.45 + 0.55 * lum[r, c])
            dr.text((c * CELL_W, y_off + r * CELL_H), RAMP[idx[r, c]], font=FONT,
                    fill=tuple(int(v) for v in np.clip(col, 0, 255)))
    return np.asarray(im)


print(f"{N_OUT} frames ({N_OUT / FPS:.1f}s)")
if "--preview" in sys.argv:
    picks = np.linspace(0, N_OUT - 1, 8).astype(int)
    th = [cv2.resize(ascii_frame(source_at(i)), (VW // 4, VH // 4), interpolation=cv2.INTER_AREA) for i in picks]
    cv2.imwrite(str(HERE / "preview_clip_sheet.png"),
                cv2.cvtColor(np.vstack([np.hstack(th[:4]), np.hstack(th[4:])]), cv2.COLOR_RGB2BGR))
    print("saved")
else:
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(N_OUT):
        ff.stdin.write(ascii_frame(source_at(i)).tobytes())
        if i % 60 == 0:
            print(f"  frame {i}/{N_OUT}  {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close(); ff.wait()
    print("wrote", OUT, f"{time.time() - t0:.0f}s")
