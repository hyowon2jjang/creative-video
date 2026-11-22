"""05 - Balls pour in and become a photo (Montreal Old Town).

1. Simulate ~14k balls pouring from swaying nozzles into the screen (numba,
   position-based dynamics), store every frame.
2. Read where each ball ended up when the pile is complete, and give it the photo
   colour of that spot.
3. Re-render the stored motion with those colours: the chaos was "painted" from the
   start, so the picture assembles itself bottom-up. Then the floor opens and it drains.

    python balls.py --preview   # key-frame sheet + half-res video
    python balls.py             # full 1080x1920 render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "assets" / "old_town_street.jpg"
PREVIEW = "--preview" in sys.argv

W, H, FPS = 1080, 1920, 30
SUB = 10                      # substeps per frame
DT = 1.0 / (FPS * SUB)
ITERS = 3                     # constraint passes per substep
G = 1800.0                    # px/s^2
VMAX = 2400.0                 # terminal speed, px/s (also stops tunnelling)
R_MIN, R_MAX = 5.0, 6.5
N = 15500                     # balls (tuned so the pile ends just under the text strip)
CELL = 2 * R_MAX
Y0 = -400.0                   # grid starts above the screen (nozzles live there)
GX = int(np.ceil(W / CELL))
GY = int(np.ceil((H + 200 - Y0) / CELL))

# nozzles
N_NOZ = 5
PER_ROW = 5                   # balls side by side in one nozzle
EMIT_EVERY = 4                # substeps between rows
SPEED = 1100.0
NOZ_Y = -20.0

PRE_ROLL = 0.6                # s simulated before frame 0, so streams are already falling
SETTLE_AFTER_LAST = 0.9       # s after last spawn before freezing damping kicks in
FREEZE = 0.8                  # s of heavy damping (pile goes still)
HOLD = 2.2                    # s the finished picture is shown
DRAIN_OPEN = 1.2              # s for the floor hole to open fully
TAIL = 0.3                    # s of black at the end

TEXT_Y = 140
PHOTO_Y0 = 900                # crop away some empty sky


# ----------------------------------------------------------------------------- physics
@nb.njit(cache=True)
def substep(pos, prev, rad, active, n, damp, hole_lo, hole_hi, head, nxt):
    vm = VMAX * DT
    for i in range(n):
        if not active[i]:
            continue
        vx = (pos[i, 0] - prev[i, 0]) * damp
        vy = (pos[i, 1] - prev[i, 1]) * damp
        sp = np.sqrt(vx * vx + vy * vy)
        if sp > vm:
            vx *= vm / sp
            vy *= vm / sp
        prev[i, 0] = pos[i, 0]
        prev[i, 1] = pos[i, 1]
        pos[i, 0] += vx
        pos[i, 1] += vy + G * DT * DT

    for _ in range(ITERS):
        head[:] = -1
        for i in range(n):
            if not active[i]:
                continue
            cx = min(max(int(pos[i, 0] / CELL), 0), GX - 1)
            cy = min(max(int((pos[i, 1] - Y0) / CELL), 0), GY - 1)
            c = cy * GX + cx
            nxt[i] = head[c]
            head[c] = i
        for i in range(n):
            if not active[i]:
                continue
            cx = min(max(int(pos[i, 0] / CELL), 0), GX - 1)
            cy = min(max(int((pos[i, 1] - Y0) / CELL), 0), GY - 1)
            for oy in range(-1, 2):
                yy = cy + oy
                if yy < 0 or yy >= GY:
                    continue
                for ox in range(-1, 2):
                    xx = cx + ox
                    if xx < 0 or xx >= GX:
                        continue
                    j = head[yy * GX + xx]
                    while j != -1:
                        if j > i:
                            dx = pos[i, 0] - pos[j, 0]
                            dy = pos[i, 1] - pos[j, 1]
                            rr = rad[i] + rad[j]
                            d2 = dx * dx + dy * dy
                            if d2 < rr * rr and d2 > 1e-9:
                                d = np.sqrt(d2)
                                k = 0.5 * (rr - d) / d
                                pos[i, 0] += dx * k
                                pos[i, 1] += dy * k
                                pos[j, 0] -= dx * k
                                pos[j, 1] -= dy * k
                        j = nxt[j]
        for i in range(n):
            if not active[i]:
                continue
            r = rad[i]
            if pos[i, 0] < r:
                pos[i, 0] = r
            elif pos[i, 0] > W - r:
                pos[i, 0] = W - r
            x = pos[i, 0]
            if pos[i, 1] > H - r and not (hole_lo < x < hole_hi):
                pos[i, 1] = H - r
    for i in range(n):
        if active[i] and pos[i, 1] > H + 3 * R_MAX:
            active[i] = False


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def simulate():
    rng = np.random.default_rng(5)
    pos = np.zeros((N, 2), np.float64)
    prev = np.zeros((N, 2), np.float64)
    rad = rng.uniform(R_MIN, R_MAX, N)
    active = np.zeros(N, np.bool_)
    head = np.empty(GX * GY, np.int64)
    nxt = np.empty(N, np.int64)

    n = 0
    frames, alive = [], []
    marks = {}
    f = 0
    step_i = 0
    t_last = None
    pre = int(round(PRE_ROLL * FPS))
    while True:
        t = f / FPS
        # phase logic
        if t_last is None:
            damp = 0.999
            hole = (0.0, 0.0)
        else:
            ts = t - t_last
            if ts < SETTLE_AFTER_LAST:
                damp = 0.999
            else:
                damp = 0.96
            if "full" not in marks and ts >= SETTLE_AFTER_LAST + FREEZE:
                marks["full"] = f
            hole = (0.0, 0.0)
            if "full" in marks and f >= marks["full"] + int(HOLD * FPS):
                marks.setdefault("drain", f)
                damp = 0.999
                o = smoothstep((f - marks["drain"]) / (DRAIN_OPEN * FPS))
                hw = 8 * R_MAX + o * (W / 2)
                hole = (W / 2 - hw, W / 2 + hw)

        for s in range(SUB):
            if n < N and step_i % EMIT_EVERY == 0:
                ts_ = step_i * DT
                for k in range(N_NOZ):
                    if n >= N:
                        break
                    x = W * (k + 0.5) / N_NOZ + 85 * np.sin(2 * np.pi * 0.33 * ts_ + 1.3 * k)
                    th = 0.38 * np.sin(2 * np.pi * 0.47 * ts_ + 2.1 * k)
                    d = np.array([np.sin(th), np.cos(th)])
                    p = np.array([np.cos(th), -np.sin(th)])
                    for b in range(PER_ROW):
                        if n >= N:
                            break
                        q = np.array([x, NOZ_Y]) + (b - (PER_ROW - 1) / 2) * 2.05 * R_MAX * p
                        q[0] = min(max(q[0], R_MAX), W - R_MAX)
                        pos[n] = q
                        prev[n] = q - SPEED * d * DT
                        active[n] = True
                        n += 1
                if n >= N:
                    t_last = t
            substep(pos, prev, rad, active, n, damp, hole[0], hole[1], head, nxt)
            step_i += 1

        if f >= pre:
            frames.append(pos.astype(np.float32))
            alive.append(active.copy())
        if "drain" in marks and not active.any():
            marks.setdefault("empty", f)
            if f >= marks["empty"] + int(TAIL * FPS):
                break
        f += 1
    marks = {k: v - pre for k, v in marks.items()}
    marks["pour_end"] = int(round(t_last * FPS)) - pre
    return np.stack(frames), np.stack(alive), rad.astype(np.float32), marks


# ----------------------------------------------------------------------------- colour
def colours_from_photo(P, rad):
    top = float(np.percentile(P[:, 1] - rad, 0.5))
    img = cv2.cvtColor(cv2.imread(str(PHOTO)), cv2.COLOR_BGR2RGB)
    ph, pw = img.shape[:2]
    sh = H - top
    ch = ph - PHOTO_Y0
    cw = ch * W / sh
    if cw > pw:
        cw = pw
        ch = cw * sh / W
    x0 = (pw - cw) / 2
    y1 = ph
    y0 = y1 - ch
    crop = img[int(y0):int(y1), int(x0):int(x0 + cw)]
    scr = cv2.resize(crop, (W, int(round(sh))), interpolation=cv2.INTER_AREA).astype(np.float32)
    scr = cv2.GaussianBlur(scr, (0, 0), 3.0)
    xs = np.clip(P[:, 0].round().astype(int), 0, W - 1)
    ys = np.clip((P[:, 1] - top).round().astype(int), 0, scr.shape[0] - 1)
    col = scr[ys, xs]
    col = 255 * (col / 255) ** 0.9 * 1.08          # gaps are black: lift a little
    return np.clip(col, 0, 255).astype(np.float32), top


# ----------------------------------------------------------------------------- render
@nb.njit(cache=True)
def draw_balls(img, P, rad, col, alive):
    hh, ww = img.shape[0], img.shape[1]
    lx, ly, lz = -0.42, -0.55, 0.72
    for i in range(P.shape[0]):
        if not alive[i]:
            continue
        x, y, r = P[i, 0], P[i, 1], rad[i]
        if y < -r or y > hh + r:
            continue
        x0 = max(int(x - r - 1), 0)
        x1 = min(int(x + r + 2), ww)
        y0 = max(int(y - r - 1), 0)
        y1 = min(int(y + r + 2), hh)
        for py in range(y0, y1):
            for px in range(x0, x1):
                dx = px + 0.5 - x
                dy = py + 0.5 - y
                d = np.sqrt(dx * dx + dy * dy)
                cover = r + 0.5 - d
                if cover <= 0:
                    continue
                if cover > 1:
                    cover = 1.0
                u = dx / r
                v = dy / r
                q = 1 - u * u - v * v
                nz = np.sqrt(q) if q > 0 else 0.0
                lam = u * lx + v * ly + nz * lz
                if lam < 0:
                    lam = 0.0
                shade = 0.62 + 0.48 * lam
                spec = lam ** 24 * 0.30 * 255
                for c in range(3):
                    val = col[i, c] * shade + spec
                    if val > 255:
                        val = 255.0
                    img[py, px, c] = img[py, px, c] * (1 - cover) + val * cover


def text_layer(lines):
    """lines: list of (text, size, rgb). Returns RGBA float image of the top strip."""
    im = Image.new("RGBA", (W, 330), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    y = TEXT_Y
    for txt, size, rgb in lines:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
        bb = dr.textbbox((0, 0), txt, font=font)
        tw = bb[2] - bb[0]
        dr.text(((W - tw) / 2 - bb[0], y - bb[1]), txt, font=font, fill=rgb + (255,))
        y += (bb[3] - bb[1]) + 18
    a = np.asarray(im).astype(np.float32) / 255
    # soft shadow so it reads over the balls
    sh = cv2.GaussianBlur(a[..., 3], (0, 0), 6) * 0.85
    return a[..., :3] * 255, a[..., 3], sh


def composite_text(frame, layer, alpha):
    if alpha <= 0:
        return
    rgb, a, sh = layer
    hh = rgb.shape[0]
    reg = frame[:hh]
    reg *= (1 - sh[..., None] * alpha)
    reg[:] = reg * (1 - a[..., None] * alpha) + rgb * (a[..., None] * alpha)


def main():
    t0 = time.time()
    frames, alive, rad, marks = simulate()
    print(f"sim: {len(frames)} frames ({len(frames)/FPS:.1f}s) in {time.time()-t0:.0f}s, marks={marks}")

    full = marks["full"]
    col, top = colours_from_photo(frames[full].astype(np.float64), rad)
    print(f"pile top y={top:.0f}")

    hook = text_layer([("wait for it…", 64, (255, 255, 255))])
    payoff = text_layer([(f"{N:,} balls", 64, (255, 255, 255)),
                         ("each one colored before it fell", 36, (225, 225, 225))])
    fade = 0.25 * FPS
    t_payoff = full - int(0.2 * FPS)

    def frame_at(i):
        img = np.zeros((H, W, 3), np.float32)
        draw_balls(img, frames[i], rad, col, alive[i])
        a_hook = 1 - smoothstep((i - (t_payoff - fade)) / fade)
        a_pay = smoothstep((i - t_payoff) / fade) * (1 - smoothstep((i - marks["drain"] - 0.3 * FPS) / fade))
        composite_text(img, hook, a_hook)
        composite_text(img, payoff, a_pay)
        return np.clip(img, 0, 255).astype(np.uint8)

    if PREVIEW:
        keys = [0, 15, 45, 90, 150, marks["pour_end"], full, marks["drain"] + 20, marks["drain"] + 40]
        thumbs = [cv2.resize(frame_at(min(k, len(frames) - 1)), (270, 480), interpolation=cv2.INTER_AREA)
                  for k in keys]
        sheet = np.concatenate(thumbs, axis=1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_full.png"),
                    cv2.cvtColor(frame_at(full + 30), cv2.COLOR_RGB2BGR))
        print("keys (s):", [round(k / FPS, 2) for k in keys])

    out = HERE / ("preview.mp4" if PREVIEW else "balls_reel.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(len(frames)):
        proc.stdin.write(frame_at(i).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"wrote {out.name} ({len(frames)/FPS:.1f}s) total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
