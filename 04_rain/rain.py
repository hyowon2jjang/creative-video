"""Rain on a night window: droplet simulation + lens rendering.

usage:
  python rain.py --test           # 5 s half-res motion test
  python rain.py --test --sheet   # half-res key frames of the 25 s loop + seam check
  python rain.py                  # full 1080x1920 25 s seamless loop
"""
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
FPS = 30
TEST = "--test" in sys.argv
S = 0.5 if TEST else 1.0                 # render scale (all sizes are given at full res)
VW, VH = int(1080 * S), int(1920 * S)
rng = np.random.default_rng(11)

# ---- background: procedural night street bokeh (full-res units, scaled by S) ------------
PALETTE = np.array([(255, 170, 70), (255, 200, 120), (255, 120, 150),
                    (120, 200, 255), (255, 80, 60), (90, 255, 160)], np.float32) / 255
WEIGHTS = np.array([0.34, 0.22, 0.12, 0.12, 0.12, 0.08])
_br = np.random.default_rng(4)
N_LIGHTS = 140
L_POS = np.column_stack([_br.uniform(-0.05, 1.05, N_LIGHTS) * VW,
                         np.clip(_br.normal(0.62, 0.17, N_LIGHTS), 0.05, 1.0) * VH])
L_COL = PALETTE[_br.choice(len(PALETTE), N_LIGHTS, p=WEIGHTS)]
L_SIZE = _br.uniform(0.4, 1.0, N_LIGHTS) ** 2
L_INT = _br.uniform(0.25, 0.9, N_LIGHTS)


def background(defocus):
    defocus *= S
    yy = np.linspace(0, 1, VH)[:, None, None]
    sky = np.array([0.02, 0.03, 0.07]) * (1 - yy) + np.array([0.07, 0.05, 0.07]) * yy
    img = np.broadcast_to(sky, (VH, VW, 3)).astype(np.float32).copy()
    acc = np.zeros_like(img)
    for (x, y), c, s, a in zip(L_POS, L_COL, L_SIZE, L_INT):
        r = max(2.0, defocus * (0.25 + s))
        x0, x1 = int(max(x - r - 3, 0)), int(min(x + r + 4, VW))
        y0, y1 = int(max(y - r - 3, 0)), int(min(y + r + 4, VH))
        if x1 <= x0 or y1 <= y0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(gx - x, gy - y) / r
        disc = np.clip((1 - d) * r / 1.5, 0, 1)
        ring = np.exp(-((d - 0.92) / 0.08) ** 2) * 0.35
        acc[y0:y1, x0:x1] += (disc * (0.75 + ring))[..., None] * c * a * 0.55
    img += acc
    img += cv2.GaussianBlur(acc, (0, 0), defocus * 0.8 + 6 * S) * 0.6
    return img


BG_FOG = cv2.GaussianBlur(background(70), (0, 0), 6 * S)
BG_CLEAR = background(45)
BG_LENS = cv2.GaussianBlur(background(55), (0, 0), 4 * S)
FOG_TINT = np.array([0.035, 0.04, 0.05], np.float32)
GLASS_FOG = BG_FOG * 0.8 + FOG_TINT
GLASS_CLEAR = BG_CLEAR * 1.2 + 0.022

# ---- moving lights (25 s period, so the loop is exact) ------------------------------------
PERIOD = 25.0
XFADE = 2.0
QW, QH = VW // 4, VH // 4


def _circ(t, a, b, ramp=0.4):
    """Smooth indicator of the circular interval [a, b) within PERIOD."""
    v = 0.0
    for k in (-1, 0, 1):
        tt = t + k * PERIOD
        v += np.clip((tt - a) / ramp + 0.5, 0, 1) * np.clip((b - tt) / ramp + 0.5, 0, 1)
    return min(v, 1.0)


def dyn_lights(t):
    """Traffic light + two passing cars, drawn as bokeh at quarter res."""
    t = t % PERIOD
    can = np.zeros((QH, QW, 3), np.float32)
    q = S / 4

    def disc(x, y, rad, col, a):
        # sub-pixel centre (shift=4 -> 1/16 px) so slow cars glide instead of stepping
        cv2.circle(can, (int(x * q * 16), int(y * q * 16)), max(16, int(rad * q * 16)),
                   tuple(float(c * a) for c in col), -1, cv2.LINE_AA, shift=4)
    # traffic light: green 0-10 s, amber 10-12.5 s, red 12.5-25 s
    for (a, b), col in [((0, 10), (0.35, 1.0, 0.6)), ((10, 12.5), (1.0, 0.7, 0.15)), ((12.5, 25), (1.0, 0.25, 0.2))]:
        w = _circ(t, a, b)
        if w > 0:
            disc(185, 905, 40, col, 0.75 * w)
    # car going right (headlights), car going left (tail lights), each crosses once per period
    ph = t / PERIOD
    cx = -350 + (W + 700) * ph
    for dx in (0, 120):
        disc(cx + dx, 1460, 44, (1.0, 0.93, 0.78), 0.8)
    cx = W + 350 - (W + 700) * ((ph + 0.45) % 1)
    for dx in (0, 105):
        disc(cx + dx, 1330, 36, (1.0, 0.22, 0.15), 0.7)
    can = cv2.GaussianBlur(can, (0, 0), 1.2)
    big = cv2.resize(can, (VW, VH), interpolation=cv2.INTER_LINEAR)
    glow = cv2.resize(cv2.GaussianBlur(can, (0, 0), 8), (VW, VH), interpolation=cv2.INTER_LINEAR)
    return big * 0.55 + glow * 0.5


# ---- simulation (full-res pixel units) ------------------------------------------------------
W, H = 1080, 1920
R_SLIDE = 13.0              # drops bigger than this start to slide
SPAWN_PER_S = 140           # rain hits per second
MIST_TARGET = 2600          # tiny condensation drops kept on the glass
FOG_RECOVER_S = 6.0         # seconds for a wiped trail to fog over again

x = np.zeros(0, np.float32); y = np.zeros(0, np.float32); r = np.zeros(0, np.float32)
vy = np.zeros(0, np.float32); vx = np.zeros(0, np.float32)
grip = np.zeros(0, np.float32)          # stick-slip state, 0..1 (1 = stuck)
last_dep = np.zeros(0, np.float32)      # y where a moving drop last left a trail drop
FOG = np.ones((H // 4, W // 4), np.float32)


def add(nx, ny, nr):
    global x, y, r, vy, vx, grip, last_dep
    n = len(nx)
    x = np.concatenate([x, nx]); y = np.concatenate([y, ny]); r = np.concatenate([r, nr])
    vy = np.concatenate([vy, np.zeros(n, np.float32)]); vx = np.concatenate([vx, np.zeros(n, np.float32)])
    grip = np.concatenate([grip, rng.uniform(0.3, 1, n).astype(np.float32)])
    last_dep = np.concatenate([last_dep, ny])


def keep(mask):
    global x, y, r, vy, vx, grip, last_dep
    x, y, r, vy, vx, grip, last_dep = (a[mask] for a in (x, y, r, vy, vx, grip, last_dep))


def merge_into(i, others):
    """Merge drops `others` into drop i (volume conserving, centre pulled toward the mass)."""
    vol_i = r[i] ** 3
    vol_o = r[others] ** 3
    tot = vol_i + vol_o.sum()
    x[i] = (x[i] * vol_i + (x[others] * vol_o).sum()) / tot
    y[i] = max(y[i], (y[i] * vol_i + (y[others] * vol_o).sum()) / tot)   # never pulled back up
    r[i] = tot ** (1 / 3)


def step(dt):
    global FOG
    # 1. new rain hits (+ tiny condensation to keep the mist topped up)
    n = rng.poisson(SPAWN_PER_S * dt)
    nr = np.clip(1.5 + rng.exponential(4.0, n), 1.5, 12).astype(np.float32)
    n_mist = max(0, int((MIST_TARGET - (r < 3.2).sum()) * dt / 3))
    nr = np.concatenate([nr, rng.uniform(1.0, 3.0, n_mist).astype(np.float32)])
    nx = rng.uniform(0, W, len(nr)).astype(np.float32)
    ny = rng.uniform(0, H, len(nr)).astype(np.float32)
    for k in range(len(nr)):                     # a hit landing on a drop joins it
        if len(r):
            d = np.hypot(x - nx[k], y - ny[k])
            j = np.argmin(d)
            if d[j] < (r[j] + nr[k]) * 0.9:
                vol = r[j] ** 3 + nr[k] ** 3
                r[j] = vol ** (1 / 3)
                nr[k] = 0
    sel = nr > 0
    add(nx[sel], ny[sel], nr[sel])

    # 2. heavy drops slide: stick-slip speed, wandering sideways
    heavy = r > R_SLIDE
    grip[heavy] = np.clip(grip[heavy] + rng.normal(0, 0.25, heavy.sum()) * dt * 6
                          - 0.04 * (r[heavy] - R_SLIDE) * dt, 0, 1)
    target = (60 + 38 * (r - R_SLIDE)) * (1 - grip) ** 2
    vy[:] = np.where(heavy, vy + (target - vy) * min(1, 6 * dt), 0)
    vx[:] = np.where(heavy, vx * 0.92 + rng.normal(0, 14, len(r)) * dt * 6, 0)
    vy[:] = np.minimum(vy, 900)
    x[:] += vx * dt; y[:] += vy * dt

    # 3. moving drops swallow what they touch, wipe the fog, drop trail beads
    moving = np.flatnonzero(vy > 2)
    dead = np.zeros(len(r), bool)
    beads = []
    for i in moving:
        if dead[i]:
            continue
        d = np.hypot(x - x[i], y - y[i])
        hit = np.flatnonzero((d < (r + r[i]) * 0.85) & ~dead)
        hit = hit[hit != i]
        if len(hit):
            merge_into(i, hit)
            dead[hit] = True
        fy, fx = int(y[i] / 4), int(x[i] / 4)
        cv2.ellipse(FOG, (fx, fy), (max(1, int(r[i] * 0.8 / 4)), max(1, int(r[i] * 1.6 / 4))), 0, 0, 360, 0, -1)
        if y[i] - last_dep[i] > rng.uniform(18, 45):
            br = r[i] * rng.uniform(0.18, 0.32)
            beads.append((x[i] + rng.normal(0, 1.5), y[i] - r[i] * 1.1, br))
            r[i] = max(0.5, (r[i] ** 3 - br ** 3)) ** (1 / 3)
            last_dep[i] = y[i]
    keep(~dead & (y - r < H + 40) & (x > -40) & (x < W + 40))
    if beads:
        b = np.array(beads, np.float32)
        add(b[:, 0], b[:, 1], b[:, 2])
    FOG = np.minimum(1, FOG + dt / FOG_RECOVER_S)


# ---- rendering ---------------------------------------------------------------------------------
_sprites = {}


def sprite(rad, stretch):
    """Sphere-cap height patch (scaled px) and the half-size; stretch elongates downward."""
    key = (round(rad * 4) / 4, round(stretch * 10) / 10)
    if key not in _sprites:
        rr, st = key
        ry = rr * st
        hw = int(np.ceil(rr)) + 1
        top, bot = hw, int(np.ceil(ry)) + 1
        gy, gx = np.mgrid[-top:bot + 1, -hw:hw + 1].astype(np.float32)
        dy = np.where(gy > 0, gy / ry, gy / rr)
        h = rr * np.sqrt(np.clip(1 - (gx / rr) ** 2 - dy ** 2, 0, 1))
        _sprites[key] = (h.astype(np.float32), top, hw)
    return _sprites[key]


K = 3.5
L = np.array([-0.35, -0.6, 0.72]); L /= np.linalg.norm(L)
YY, XX = np.mgrid[0:VH, 0:VW].astype(np.float32)


def snapshot():
    return (x.copy(), y.copy(), r.copy(), vy.copy(), FOG.copy())


def render(t, state=None):
    x, y, r, vy, FOG = state if state is not None else (globals()["x"], globals()["y"], globals()["r"],
                                                        globals()["vy"], globals()["FOG"])
    dl = dyn_lights(t)
    Hm = np.zeros((VH, VW), np.float32)
    Rm = np.zeros((VH, VW), np.float32)
    stretch = 1 + np.clip(vy / 400, 0, 0.6)
    for xi, yi, ri, si in zip(x * S, y * S, r * S, stretch):
        if ri < 0.45:
            continue
        h, top, hw = sprite(ri, si)
        cx, cy = int(round(xi)), int(round(yi))
        y0, x0 = cy - top, cx - hw
        y1, x1 = y0 + h.shape[0], x0 + h.shape[1]
        if y1 <= 0 or x1 <= 0 or y0 >= VH or x0 >= VW:
            continue
        sy0, sx0 = max(0, -y0), max(0, -x0)
        sy1, sx1 = h.shape[0] - max(0, y1 - VH), h.shape[1] - max(0, x1 - VW)
        hs = h[sy0:sy1, sx0:sx1]
        sub = Hm[max(y0, 0):min(y1, VH), max(x0, 0):min(x1, VW)]
        win = hs > sub
        sub[win] = hs[win]
        Rm[max(y0, 0):min(y1, VH), max(x0, 0):min(x1, VW)][win] = ri
    Hs = cv2.GaussianBlur(Hm, (0, 0), 0.8 * max(S, 0.6))
    gx = cv2.Sobel(Hs, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(Hs, cv2.CV_32F, 0, 1, ksize=3) / 8
    norm = np.sqrt(1 + gx * gx + gy * gy)
    nx, ny, nz = -gx / norm, -gy / norm, 1 / norm
    inside = cv2.GaussianBlur((Hm > 0.15 * S).astype(np.float32), (0, 0), 0.7)
    refr = cv2.remap(BG_LENS + dl, XX + nx * K * Rm, YY + ny * K * Rm, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)
    rim = np.clip((1 - nz - 0.55) * 3, 0, 1) * np.clip((Rm / S - 4) / 10, 0, 1)
    spec = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1) ** 60 * inside
    drop = (refr * 1.5 + 0.04) * (1 - 0.6 * rim[..., None]) + spec[..., None] * 0.8
    fog = cv2.resize(cv2.GaussianBlur(FOG, (0, 0), 1.5), (VW, VH), interpolation=cv2.INTER_LINEAR)
    fog = (fog ** 0.7)[..., None]
    glass = (GLASS_CLEAR + dl) * (1 - fog) + (GLASS_FOG + cv2.GaussianBlur(dl, (0, 0), 6 * S) * 0.8) * fog
    out = glass * (1 - inside[..., None]) + drop * inside[..., None]
    return (np.clip(out, 0, 1) ** (1 / 1.1) * 255).astype(np.uint8)


# ---- main ------------------------------------------------------------------------------------------
if __name__ == "__main__":
    dt = 1 / FPS
    t0 = time.time()
    # start with an already-wet window: mist + some drops, then let it rain a while
    add(rng.uniform(0, W, MIST_TARGET).astype(np.float32), rng.uniform(0, H, MIST_TARGET).astype(np.float32),
        rng.uniform(1.0, 3.0, MIST_TARGET).astype(np.float32))
    for _ in range(int(40 * FPS)):
        step(dt)
    print(f"warm-up {time.time() - t0:.0f}s, {len(r)} drops, r>5: {(r > 5).sum()}, r>{R_SLIDE}: {(r > R_SLIDE).sum()}, moving {(vy > 2).sum()}")
    if TEST and "--sheet" not in sys.argv:
        out = HERE / "rain_test.mp4"
        ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)],
            stdin=subprocess.PIPE)
        for fi in range(5 * FPS):
            step(dt)
            ff.stdin.write(render(fi / FPS).tobytes())
        ff.stdin.close(); ff.wait()
        print("saved", out)
        sys.exit()

    # seamless loop: output frame i shows sim frame F+i; over the last F frames it cross-fades
    # into the saved first F sim frames, so frame N-1 leads straight into frame 0.
    N, F = int(PERIOD * FPS), int(XFADE * FPS)
    SHEET = "--sheet" in sys.argv
    picks = {0, 5 * FPS, 10 * FPS, 15 * FPS, 20 * FPS, N - F - 1, N - F // 2, N - 1}
    head = []
    for k in range(F):                          # sim frames 0..F-1, kept for the cross-fade
        step(dt)
        head.append(snapshot())
    if not SHEET:
        out = HERE / "rain_reel.mp4"
        ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    thumbs = {}
    t1 = time.time()
    for i in range(N):
        step(dt)
        if SHEET and i not in picks:
            continue
        t = i / FPS
        fr = render(t)
        j = i - (N - F)
        if j >= 0:                              # cross-fade toward the head of the sim
            w = (j + 1) / F
            w = w * w * (3 - 2 * w)
            fr = (fr * (1 - w) + render(t, head[j]) * w).astype(np.uint8)
        if SHEET:
            thumbs[i] = fr
        else:
            ff.stdin.write(fr.tobytes())
            if i % 60 == 0:
                print(f"  frame {i}/{N}  {time.time() - t1:.0f}s", flush=True)
    if SHEET:
        seq = [thumbs[k] for k in sorted(thumbs)]
        cv2.imwrite(str(HERE / "preview_loop_sheet.png"),
                    cv2.cvtColor(np.hstack([cv2.resize(f, (VW // 2, VH // 2)) for f in seq]), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_seam.png"),
                    cv2.cvtColor(np.hstack([thumbs[N - 1], thumbs[0]]), cv2.COLOR_RGB2BGR))
        print("saved sheet", f"{time.time() - t1:.0f}s")
    else:
        ff.stdin.close(); ff.wait()
        print("wrote", out, f"{time.time() - t1:.0f}s")
