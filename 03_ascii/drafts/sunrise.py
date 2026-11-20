"""ASCII sunrise: the photo's sun sinks below the horizon, then rises again in characters.

usage:
  python sunrise.py --preview   # key-frame contact sheet
  python sunrise.py             # full 1080x1920 H.264 render
"""
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "_archive_reaction_diffusion" / "sunrise_clean.jpg"
VW, VH = 1080, 1920
COLS = 64
RAMP = " .:-=+*#%@"
FONT = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", int(round(VW / COLS / 0.55)))
CELL_W = VW / COLS
CELL_H = sum(FONT.getmetrics())
ROWS = int(VH // CELL_H)

# ---- scene (work resolution, 9:16) -----------------------------------------------
WW, WH = 576, 1024
SUN_SRC = (1610, 1977)          # sun in source pixels
HORIZON_SRC = 2052              # sea horizon row in source pixels

src = cv2.cvtColor(cv2.imread(str(SRC)), cv2.COLOR_BGR2RGB)
sh, sw = src.shape[:2]
cw = int(round(sh * 9 / 16))
x0 = int(np.clip(SUN_SRC[0] - cw // 2, 0, sw - cw))
S = WH / sh
photo = cv2.resize(src[:, x0:x0 + cw], (WW, WH), interpolation=cv2.INTER_AREA).astype(np.float32)
SX, SY = (SUN_SRC[0] - x0) * S, SUN_SRC[1] * S
HY = int(round(HORIZON_SRC * S))

# remove the photo's own sun so we can move it
m = np.zeros((WH, WW), np.uint8)
cv2.circle(m, (int(SX), int(SY)), 14, 255, -1)
photo = cv2.inpaint(photo.astype(np.uint8), m, 9, cv2.INPAINT_TELEA).astype(np.float32)
sky0, ground = photo[:HY], photo[HY:]

SUN_R = 30                      # drawn sun radius (work px), exaggerated so it reads in ASCII
Y_LOW = HY + SUN_R * 1.2        # fully hidden
Y_HIGH = HY - SUN_R * 3.2       # end of the rise
yy, xx = np.mgrid[0:WH, 0:WW].astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def scene(t, rng):
    """t in [0,1]: 0 = deep pre-dawn, 1 = sun well above the horizon."""
    sun_y = Y_LOW + (Y_HIGH - Y_LOW) * smoothstep(0.25, 1.0, t)
    # sky gradient follows the sun: shift the photo's sky by the sun's offset from where it was shot
    dy = int(round(sun_y - SY))
    idx = np.clip(np.arange(HY) - dy, 0, HY - 1)
    sky = sky0[idx]
    img = np.vstack([sky, ground]).copy()
    # light level: pre-dawn darkness + blue tint
    light = 0.12 + 0.88 * smoothstep(0.0, 0.75, t)
    tint = np.array([0.55, 0.65, 1.0]) * (1 - smoothstep(0.1, 0.7, t)) + smoothstep(0.1, 0.7, t)
    img *= light * tint
    # glow + sun disc (only above the horizon)
    d = np.hypot(xx - SX, yy - sun_y)
    above = (yy < HY).astype(np.float32)
    up = smoothstep(0.2, 0.6, t)
    glow = np.exp(-(d / (SUN_R * 2.4)) ** 2) * up
    img += glow[..., None] * np.array([255, 110, 30]) * 0.28 * above[..., None]
    disc = smoothstep(SUN_R + 1.5, SUN_R - 1.5, d) * above
    img = img * (1 - disc[..., None]) + disc[..., None] * np.array([255, 250, 225])
    # shimmering reflection column on the water
    vis = float(np.clip((HY - (sun_y - SUN_R)) / (2 * SUN_R), 0, 1))     # visible fraction of the sun
    rows = np.arange(HY, int(HY + 75 * S * 4))
    for r in rows:
        if r >= WH:
            break
        fall = np.exp(-(r - HY) / 60)
        cx = SX + rng.normal(0, 4)
        wdt = SUN_R * (0.6 + 0.5 * rng.random())
        a = np.exp(-((xx[r] - cx) / wdt) ** 2) * fall * vis * (0.5 + 0.5 * rng.random())
        img[r] += a[:, None] * np.array([255, 170, 70]) * 0.9
    return np.clip(img, 0, 255)


# fixed tone mapping taken from the brightest (final) frame, so darkness stays dark
_ref = cv2.resize(scene(1.0, np.random.default_rng(0)), (COLS, ROWS), interpolation=cv2.INTER_AREA)
_ref_l = cv2.cvtColor(_ref.astype(np.float32), cv2.COLOR_RGB2GRAY) / 255
LO, HI = np.percentile(_ref_l, 2), np.percentile(_ref_l, 98.5)


GLITCH = "!#$%&*+=-:;<>?/\|~^"


def ascii_frame(img, rng, gone=None):
    """gone: None, or (die, p) -- per-cell death times and progress; cells scramble just before dying."""
    small = cv2.resize(img.astype(np.float32), (COLS, ROWS), interpolation=cv2.INTER_AREA)
    lum = np.clip((cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) / 255 - LO) / (HI - LO), 0, 1) ** 0.9
    idx = np.round(lum * (len(RAMP) - 1)).astype(int)
    im = Image.new("RGB", (VW, VH), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    y_off = (VH - ROWS * CELL_H) / 2
    for r in range(ROWS):
        for c in range(COLS):
            if idx[r, c] == 0:
                continue
            ch = RAMP[idx[r, c]]
            fade = 1.0
            if gone is not None:
                die, p = gone
                left = die[r, c] - p
                if left <= 0:
                    continue
                if left < SCRAMBLE:                       # scrambling: random glyph, a little dimmer
                    ch = GLITCH[rng.integers(len(GLITCH))]
                    fade = 0.55 + 0.45 * left / SCRAMBLE
            px = small[r, c]
            col = px * (230 / max(px.max(), 1)) * (0.45 + 0.55 * lum[r, c]) * fade
            dr.text((c * CELL_W, y_off + r * CELL_H), ch, font=FONT,
                    fill=tuple(int(v) for v in np.clip(col, 0, 255)))
    return np.asarray(im)


# ---- timeline -------------------------------------------------------------------
FPS = 30
T = dict(intro=1.0, rise=9.0, hold=2.5, scramble=2.5, outro=0.5)
SCRAMBLE = 0.18                 # fraction of the scramble phase a cell spends glitching before it vanishes

# death order: dark cells first, the sun last, with some randomness
_lum = np.clip((cv2.cvtColor(_ref.astype(np.float32), cv2.COLOR_RGB2GRAY) / 255 - LO) / (HI - LO), 0, 1)
_rank = _lum.ravel().argsort().argsort().reshape(_lum.shape) / _lum.size
DIE = SCRAMBLE + (1 - SCRAMBLE) * np.clip(0.65 * _rank + 0.35 * np.random.default_rng(3).random(_lum.shape), 0, 1)


def plan():
    nf = lambda k: int(round(T[k] * FPS))
    for _ in range(nf("intro")):
        yield None
    n = nf("rise")
    for i in range(n):
        yield ("rise", i / (n - 1))
    for _ in range(nf("hold")):
        yield ("rise", 1.0)
    n = nf("scramble")
    for i in range(n):
        yield ("gone", (i + 1) / n * (1 + 1e-3))
    for _ in range(nf("outro")):
        yield None


def render(item, rng):
    if item is None:
        return np.zeros((VH, VW, 3), np.uint8)
    kind, v = item
    if kind == "rise":
        return ascii_frame(scene(v, rng), rng)
    return ascii_frame(scene(1.0, rng), rng, gone=(DIE, v))


if __name__ == "__main__":
    import subprocess, time, imageio_ffmpeg
    frames = list(plan())
    print(f"{len(frames)} frames ({len(frames)/FPS:.1f}s)")
    rng = np.random.default_rng(1)
    if "--preview" in sys.argv:
        picks = list(range(0, len(frames), 24)) + [len(frames) - 16]
        thumbs = [cv2.resize(render(frames[i], rng), (VW // 5, VH // 5), interpolation=cv2.INTER_AREA) for i in picks]
        while len(thumbs) % 10:
            thumbs.append(np.full_like(thumbs[0], 40))
        sheet = np.vstack([np.hstack(thumbs[r:r + 10]) for r in range(0, len(thumbs), 10)])
        cv2.imwrite(str(HERE / "preview_sunrise_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        mid = frames[int((T["intro"] + T["rise"] + T["hold"] + T["scramble"] * 0.5) * FPS)]
        cv2.imwrite(str(HERE / "preview_scramble_zoom.png"),
                    cv2.cvtColor(render(mid, rng)[600:1400, 140:940], cv2.COLOR_RGB2BGR))
        print("saved")
    else:
        out = HERE / "sunrise_reel.mp4"
        ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        t0 = time.time()
        for i, it in enumerate(frames):
            ff.stdin.write(render(it, rng).tobytes())
            if i % 60 == 0:
                print(f"  frame {i}/{len(frames)}  {time.time()-t0:.0f}s", flush=True)
        ff.stdin.close(); ff.wait()
        print("wrote", out, f"{time.time()-t0:.0f}s")
