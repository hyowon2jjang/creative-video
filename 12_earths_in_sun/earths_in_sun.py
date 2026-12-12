"""
12 · How many Earths fit inside the Sun?

Opens on a close-up of Earth just above the Sun's surface. It falls in, the camera pulls back,
and Earths pour into a see-through Sun until it is full. Everything is to scale: the Sun is
109 Earths wide. Whole Earths are stacked as tightly as balls can be (face-centred cubic, 74%),
which comes to about 960,000; melted down to fill every gap it would be 1.3 million.

The pile is rendered in 3-D (orthographic, slowly turning), with only the spheres that can be
seen drawn each frame (coarse depth buffer), so all ~960k are really there.

    python earths_in_sun.py --preview   # contact sheet + half-res video (with sound)
    python earths_in_sun.py             # full render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont, Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
import venus as V  # noqa: E402  sprites, text, mallet
from moon_mosaic import SR, note, synth_pad, ting, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep

R_SUN = 109.0 / 2                 # in Earth diameters
PX = 8.3                          # px per Earth diameter when zoomed out (Sun radius 452 px)
C = np.array([540.0, 1080.0])     # Sun centre on screen
PITCH = np.radians(16)            # looking slightly down
SPOUT_Y = R_SUN + 26.0

T_FIRST = 2.0                     # first Earth lands
T_TRICKLE = 3.5                   # 100 Earths by here
T_FULL = 9.0                      # full
T_END = 12.6
Z0 = 24.0
ZOOM = (0.6, 2.9)


def ease(x):
    return V.ease_io(x)


def yaw_at(t):
    return np.radians(-24 + 46 * t / T_END)


# ----------------------------------------------------------------------------- the Sun
def band_noise(n, lo, hi, rng, shape=None):
    """Tileable band-pass noise (FFT-filtered white noise), normalised to about -1..1."""
    shape = shape or (n, n)
    f = np.fft.fft2(rng.standard_normal(shape))
    ky = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    kx = np.fft.fftfreq(shape[1])[None] * shape[1]
    k = np.hypot(kx * (shape[0] / shape[1]), ky)
    g = np.real(np.fft.ifft2(f * np.exp(-((np.log(k + 1e-9) - np.log(np.sqrt(lo * hi))) ** 2)
                                         / (2 * (np.log(hi / lo) / 2.5) ** 2))))
    return (g / (3 * g.std())).astype(np.float32)


def sun_textures():
    rng = np.random.default_rng(12)
    # large plasma structure, equirectangular (wraps in longitude)
    big = band_noise(0, 3, 14, rng, (512, 1024)) + 0.6 * band_noise(0, 14, 60, rng, (512, 1024))
    big = np.tanh(big * 1.3)
    # granulation: bright convection cells with dark lanes (tileable Worley noise, F2 - F1)
    n, k = 256, 140
    pts = rng.uniform(0, n, (k, 2))
    pts = np.concatenate([pts + np.array([dx, dy]) * n for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    d1 = np.full((n, n), np.inf, np.float32)
    d2 = np.full((n, n), np.inf, np.float32)
    for px, py in pts:
        dd = np.hypot(xx - px, yy - py)
        d2 = np.minimum(d2, np.maximum(d1, dd))
        d1 = np.minimum(d1, dd)
    cell = d2 - d1
    cell = np.clip(cell / np.percentile(cell, 80), 0, 1) ** 0.5
    gran = (cell - cell.mean()) * 2.0 + 0.25 * band_noise(n, 30, 80, rng)
    return big.astype(np.float32), gran.astype(np.float32)


def remap1d(tex, mx, my):
    """Bilinear, wrapping texture lookup for a flat list of coordinates (cv2.remap wants 2-D maps)."""
    n = len(mx)
    m = -(-n // 1024) * 1024
    pad = lambda a: np.pad(a.astype(np.float32), (0, m - n)).reshape(-1, 1024)
    return cv2.remap(tex, pad(mx), pad(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).ravel()[:n]


PAL_X =np.array([0.0, 0.35, 0.55, 0.72, 0.88, 1.05])
PAL_C = np.array([[0.20, 0.02, 0.00], [0.62, 0.12, 0.01], [0.92, 0.32, 0.03],
                  [1.00, 0.55, 0.10], [1.00, 0.78, 0.35], [1.00, 0.95, 0.75]], np.float32)


def palette(v):
    v = np.clip(v, PAL_X[0], PAL_X[-1])
    return np.stack([np.interp(v, PAL_X, PAL_C[:, c]) for c in range(3)], -1).astype(np.float32)


# ----------------------------------------------------------------------------- lattice
def fcc_in_sphere(R):
    a = np.sqrt(2.0)                              # nearest-neighbour distance 1
    n = int(np.ceil(R / a)) + 1
    g = np.arange(-n, n + 1) * a
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    base = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    pts = np.concatenate([base + o for o in
                          (np.zeros(3), [0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0])])
    pts = pts[np.linalg.norm(pts, axis=1) <= R - 0.5]
    return pts.astype(np.float32)


def main():
    t0w = time.time()
    rng = np.random.default_rng(4)
    P = fcc_in_sphere(R_SUN)
    P += rng.normal(0, 0.04, P.shape).astype(np.float32)
    N = len(P)
    print(f"{N:,} whole Earths fit (FCC), {109 ** 3:,} by volume")

    # fill order: bottom-up, slightly uneven surface; the first one lands at the very bottom
    key = P[:, 1] + rng.uniform(0, 1.6, N)
    key[np.argmin(np.hypot(P[:, 0], P[:, 2]) + (P[:, 1] + R_SUN) * 3)] = -1e9
    order = np.argsort(key)
    P = P[order]

    # time each one lands
    k = np.arange(N, dtype=np.float64)
    t_land = np.empty(N)
    t_land[0] = T_FIRST
    tr = np.arange(1, 100)
    t_land[1:100] = T_FIRST + 0.25 + (T_TRICKLE - T_FIRST - 0.25) * (np.log(tr) / np.log(99))
    u = np.linspace(0, 1, 4001)
    rate = SM(u / 0.25) * (1 - 0.0 * u) * (1 - SM((u - 0.8) / 0.2) * 0.75) + 0.02
    cum = np.cumsum(rate)
    cum = (cum - cum[0]) / (cum[-1] - cum[0])
    t_land[100:] = T_TRICKLE + (T_FULL - T_TRICKLE) * np.interp(np.linspace(0, 1, N - 100), cum, u)
    dur = np.where(k == 0, T_FIRST + 0.3, np.where(k < 100, 0.9, 0.32))  # first is already falling at frame 0
    t_spawn = t_land - dur
    spawn = np.zeros((N, 3), np.float32)
    # the first hundred pour in from above; after that they rain down just over the rising surface
    spawn[:100, 0] = P[:100, 0] * 0.12 + rng.normal(0, 0.8, 100)
    spawn[:100, 2] = P[:100, 2] * 0.12 + rng.normal(0, 0.8, 100)
    spawn[:100, 1] = SPOUT_Y
    spawn[100:] = P[100:] + np.float32([0, 1, 0]) * rng.uniform(2, 6, (N - 100, 1)).astype(np.float32)
    spawn[0] = (0.0, 64.0, 0.0)                   # the first one starts out in black space

    def positions(t, idx):
        s = np.clip((t - t_spawn[idx]) / dur[idx], 0, 1)[:, None]
        p = spawn[idx] + (P[idx] - spawn[idx]) * (1 - (1 - s) ** 2)     # xz eases out
        pw = np.where(idx == 0, 4.0, 2.0)                           # the first drifts, then plunges
        p[:, 1] = spawn[idx, 1] + (P[idx, 1] - spawn[idx, 1]) * s[:, 0] ** pw   # y falls (gravity)
        return p

    def project(p, yaw, scale, focus):
        cy, sy = np.cos(yaw), np.sin(yaw)
        x = p[:, 0] * cy + p[:, 2] * sy
        d = -p[:, 0] * sy + p[:, 2] * cy
        y = p[:, 1] * np.cos(PITCH) + d * np.sin(PITCH)
        depth = d * np.cos(PITCH) - p[:, 1] * np.sin(PITCH)
        fx, fy = focus
        return np.stack([C[0] + (x - fx) * scale, C[1] - (y - fy) * scale], 1), depth

    def focus_proj(p, yaw):
        cy, sy = np.cos(yaw), np.sin(yaw)
        x = p[0] * cy + p[2] * sy
        d = -p[0] * sy + p[2] * cy
        return np.array([x, p[1] * np.cos(PITCH) + d * np.sin(PITCH)])

    def camera(t):
        w = ease((t - ZOOM[0]) / (ZOOM[1] - ZOOM[0]))
        z = Z0 ** (1 - w)
        yaw = yaw_at(t)
        first = positions(t, np.array([0]))[0]
        g = float(SM((t - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
        f = focus_proj(first, yaw) * (1 - g)
        return z, PX * z, f, yaw

    # sprites
    earth = V.Body("Earth.jpg", 1.0, 0.06, base_r=360)
    r_small = PX / 2
    e_rgb, e_disc, _ = earth.at(r_small)
    s = e_rgb.shape[0]
    yy, xx = np.mgrid[:s, :s]
    light = np.clip(1.15 - 0.35 * ((xx - s / 2 + 1.5) ** 2 + (yy - s / 2 + 1.5) ** 2) / (r_small ** 2), 0.55, 1.15)
    variants = [np.rot90(np.clip(e_rgb * light[..., None] * 1.45, 0, 1), k_) for k_ in range(4)]
    variants += [v[:, ::-1] for v in variants]
    variants = np.stack(variants).astype(np.float32)               # (8, s, s, 3)
    mask = e_disc > 0.45
    oy, ox = np.nonzero(mask)
    oy, ox = oy - s // 2, ox - s // 2
    vcols = variants[:, mask]                                       # (8, m, 3)

    gy, gx = np.mgrid[:H, :W].astype(np.float32)
    srng = np.random.default_rng(8)
    space_bg = np.zeros((H, W), np.float32)
    for x_, y_, v_ in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space_bg[int(y_), int(x_)] += min(v_, 0.5)
    space_bg = (space_bg + cv2.GaussianBlur(space_bg, (0, 0), 1.2))[..., None] * np.float32([0.85, 0.9, 1.0])

    tex_big, tex_gran = sun_textures()
    TB_H, TB_W = tex_big.shape
    TG = tex_gran.shape[0]

    def sun_shade(X, Y, Z, mu, t):
        """Surface brightness at world-space unit vectors (X, Y, Z) -> RGB (limb-darkened)."""
        # texture poles on the left/right limb (along world X), where the pinch can't be seen
        lon = np.arctan2(Z, Y) + 0.02 * t                           # slow drift
        lat = np.arcsin(np.clip(X, -1, 1))
        u = (lon / (2 * np.pi)) % 1.0
        v = 0.5 - lat / np.pi
        big = remap1d(tex_big, u * TB_W, v * TB_H)
        # granulation: a tileable texture repeated 64x round the Sun (cells ~1/4 of an Earth)
        gu, gv = (u * 64 * TG) % TG, (v * 32 * TG) % TG
        gran = remap1d(tex_gran, gu, gv)
        val = 0.62 + 0.22 * big + 0.16 * gran
        val = val * (0.42 + 0.58 * mu ** 0.6)                       # limb darkening
        return palette(val)

    def draw_sun(z, focus, yaw, t):
        rs = R_SUN * PX * z
        cxy = np.array([C[0] - focus[0] * PX * z, C[1] + focus[1] * PX * z])
        if rs > 60000:
            return None
        d = np.hypot(gx - cxy[0], gy - cxy[1])
        disc = np.clip(rs + 0.5 - d, 0, 1)
        # corona: a tight bright rim glow and a wide soft one
        out_d = np.maximum(d - rs, 0) / min(rs, 600)              # glow stays near the limb in close-up
        cor = (np.exp(-out_d / 0.025) * 0.9 + np.exp(-out_d / 0.18) * 0.35) * (1 - disc)
        glow = cor[..., None] * np.array([1.0, 0.55, 0.18], np.float32)
        front = np.zeros((H, W, 3), np.float32)
        back = np.zeros((H, W, 3), np.float32)
        ys, xs = np.nonzero(d < rs + 1)
        if len(ys):
            x = (xs - cxy[0]) / rs
            y = -(ys - cxy[1]) / rs
            nz = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
            cy_, sy_ = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(PITCH), np.sin(PITCH)
            for depth, buf in ((-nz, front), (nz, back)):
                Yw = y * cp - depth * sp
                dd = y * sp + depth * cp
                Xw = x * cy_ - dd * sy_
                Zw = x * sy_ + dd * cy_
                buf[ys, xs] = sun_shade(Xw, Yw, Zw, nz, t)
        rim = np.clip(d / rs, 0, 1) ** 5                            # glass ball: clear middle, bright rim
        return front, back, disc[..., None], glow, rim[..., None]

    def render(t):
        z, scale, focus, yaw = camera(t)
        sn = draw_sun(z, focus, yaw, t)
        out = space_bg.copy()
        # how see-through the Sun is: solid in the close-up, glass once Earths start piling in
        clear = float(SM((t - T_FIRST + 0.6) / 1.2))
        if sn is not None:
            front, back, disc, glow, rim = sn
            out = out * (1 - disc) + back * disc * (1.0 - 0.72 * clear) + glow
        landed_n = int((t_land <= t).sum())
        idx = np.nonzero(t_spawn <= t)[0]
        if len(idx) > 0:
            flying = idx[t_land[idx] > t]
            pts = np.concatenate([P[:landed_n] if landed_n else np.zeros((0, 3), np.float32),
                                  positions(t, flying)]) if len(flying) else P[:landed_n]
            sid = np.concatenate([np.arange(landed_n), flying]) if len(flying) else np.arange(landed_n)
            xy, depth = project(pts, yaw, scale, focus)
            r = r_small * z
            on = (xy[:, 0] > -r) & (xy[:, 0] < W + r) & (xy[:, 1] > -r) & (xy[:, 1] < H + r)
            xy, depth, sid = xy[on], depth[on], sid[on]
            if len(sid) > 400:
                # coarse depth buffer: keep only spheres near the front at each spot
                bs = max(2.0, r * 0.8)
                bx = np.clip((xy[:, 0] / bs).astype(np.int64), 0, int(W / bs) + 1)
                by = np.clip((xy[:, 1] / bs).astype(np.int64), 0, int(H / bs) + 1)
                b = by * (int(W / bs) + 2) + bx
                zb = np.full((int(H / bs) + 2) * (int(W / bs) + 2), np.inf)
                np.minimum.at(zb, b, depth)
                keep = depth <= zb[b] + 2.2
                xy, depth, sid = xy[keep], depth[keep], sid[keep]
            o = np.argsort(-depth)                                  # far first
            xy, sid = xy[o], sid[o]
            if z < 1.6:
                cx = np.round(xy[:, 0]).astype(np.int64)
                cy = np.round(xy[:, 1]).astype(np.int64)
                var = sid % 8
                X = cx[:, None] + ox[None]
                Y = cy[:, None] + oy[None]
                col = vcols[var]                                    # (n, m, 3)
                ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
                flat = (Y * W + X)[ok]
                out.reshape(-1, 3)[flat] = col[ok]                  # later (nearer) writes win
            else:
                rgb_b, disc_b, _ = earth.at(r)
                sb = rgb_b.shape[0]
                for (px_, py_) in xy:
                    x0, y0 = int(round(px_)) - sb // 2, int(round(py_)) - sb // 2
                    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + sb, W), min(y0 + sb, H)
                    if xa >= xb or ya >= yb:
                        continue
                    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
                    a = disc_b[sl][..., None]
                    out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - a) + rgb_b[sl] * a
        if sn is not None:
            front, back, disc, glow, rim = sn
            a = disc * (0.12 + 0.8 * rim) * float(SM((t - 1.5) / 0.7))   # no glass sheen in the close-up
            out = out * (1 - a) + front * a * 1.15
        return out, z, landed_n

    # text
    TL = V.text_layer
    hook = TL([("How many Earths fit", 62, (1, 1, 1)), ("inside the Sun?", 62, (1, 1, 1))])
    wide = TL([("the Sun is 109 Earths wide", 50, (1, 1, 1))])
    rev = TL([("about 930,000 Earths", 70, (1, 1, 1)),
              ("1.3 million if you melted them", 40, (1.0, 0.85, 0.55)),
              ("to fill the gaps", 40, (1.0, 0.85, 0.55))])
    credit = TL([("to scale  ·  Earth photo: NASA", 26, (0.6, 0.6, 0.6))], 60)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 64)
    font_s = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
    cache = {}

    def counter(n):
        txt = f"{n:,}"
        if txt not in cache:
            im = Image.new("L", (W, 130), 0)
            dr = ImageDraw.Draw(im)
            bb = dr.textbbox((0, 0), txt, font=font)
            dr.text(((W - bb[2] + bb[0]) / 2 - bb[0], 10 - bb[1]), txt, font=font, fill=255)
            bb2 = dr.textbbox((0, 0), "Earths", font=font_s)
            dr.text(((W - bb2[2] + bb2[0]) / 2 - bb2[0], 92 - bb2[1]), "Earths", font=font_s, fill=150)
            cache[txt] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[txt]

    frame0 = None

    def frame_at(i):
        nonlocal frame0
        t = i / FPS
        out, z, n = render(t)
        a_hook = 1 - float(SM((t - 2.6) / 0.3))
        a_wide = float(SM((t - 3.6) / 0.3)) * (1 - float(SM((t - 7.8) / 0.3)))
        a_rev = float(SM((t - T_FULL - 0.1) / 0.35)) * (1 - float(SM((t - T_END + 0.9) / 0.3)))
        V.composite(out, hook, a_hook, 150)
        V.composite(out, wide, a_wide, 170)
        V.composite(out, rev, a_rev, 150)
        V.composite(out, credit, a_rev, 1840)
        a_c = float(SM((t - T_FIRST + 0.1) / 0.3)) * (1 - float(SM((t - T_END + 1.0) / 0.3)))
        if a_c > 0.01:
            cl = counter(n) * a_c
            reg = out[1640:1770]
            col = np.array([1.0, 0.9, 0.7]) if t > T_FULL else np.array([1.0, 1.0, 1.0])
            reg[:] = reg * (1 - cl) + col * cl
        out = np.clip(out, 0, 1)
        if i == 0:
            frame0 = out.copy()
        xf = float(SM((t - T_END + 0.3) / 0.3))                    # loop: fade back to frame 0
        if xf > 0 and frame0 is not None:
            out = out * (1 - xf) + frame0 * xf
        return (out * 255).astype(np.uint8)

    if "--stills" in sys.argv:                                     # quick look at a few moments
        ts = [0.0, 0.5, 0.75, 0.9, 1.2, 1.6, 2.2]
        ims = [cv2.resize(frame_at(int(t_ * FPS)), (270, 480), interpolation=cv2.INTER_AREA) for t_ in ts]
        cv2.imwrite(str(HERE / "preview_stills.png"), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))
        return

    # ------------------------------------------------------------------ audio
    ns = int(T_END * SR)
    mix = np.zeros((ns, 2))
    arng = np.random.default_rng(2)

    def add(sig, t0, g, pan):
        i0 = int(t0 * SR)
        if i0 >= ns or i0 < 0:
            return
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig), 0] += sig * g * np.cos(pan * np.pi / 2)
        mix[i0:i0 + len(sig), 1] += sig * g * np.sin(pan * np.pi / 2)

    def tock(f, dur=0.12):
        L = int(dur * SR)
        tt = np.arange(L) / SR
        s = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 45) + 0.4 * np.sin(2 * np.pi * f * 2.7 * tt) * np.exp(-tt * 80)
        return s * np.clip(tt / 0.001, 0, 1)

    add(V.mallet(note(50), 1.6, arng), T_FIRST, 0.35, 0.5)                    # the first one lands
    penta = [62, 64, 66, 69, 71, 74, 76, 78, 81, 83]
    for j in range(1, 100):
        m = penta[min(int(j / 12), len(penta) - 1)]
        add(V.mallet(note(m), 0.5, arng), t_land[j], 0.10 * (1 - j / 140), float(arng.uniform(0.25, 0.75)))
    # the flood: a rain of tiny clicks, rising in pitch with the level, then a pouring hiss
    lvl = (P[:, 1] + R_SUN) / (2 * R_SUN)
    pick = np.sort(arng.choice(np.arange(100, N), 2600, replace=False))
    for j in pick:
        f = 1400 * 2 ** (1.6 * lvl[j]) * arng.uniform(0.92, 1.08)
        add(tock(f), t_land[j], 0.035, float(arng.uniform(0.15, 0.85)))
    tt = np.arange(ns) / SR
    dens = np.interp(tt, t_land[::500], np.gradient(np.arange(0, N, 500), t_land[::500]))
    env = np.clip(dens / dens.max(), 0, 1) ** 0.7
    hiss = arng.standard_normal((ns, 2))
    b = np.ones(6) / 6
    hiss = np.stack([np.convolve(hiss[:, c], b, "same") - np.convolve(hiss[:, c], np.ones(60) / 60, "same")
                     for c in range(2)], 1)
    mix += hiss * env[:, None] * 0.05
    mix += V.synth_lines([], [], (ZOOM[0], ZOOM[1] - 0.6), ns)
    # bell when full
    L = int(3.0 * SR)
    tb = np.arange(L) / SR
    bell = sum(a * np.sin(2 * np.pi * note(m) * tb) * np.exp(-tb * d)
               for m, a, d in ((50, 1.0, 1.2), (57, 0.5, 1.6), (62, 0.4, 2.0), (66, 0.25, 2.6), (74, 0.15, 3.5)))
    add(bell * np.clip(tb / 0.004, 0, 1), T_FULL, 0.14, 0.5)
    mix += synth_pad(ns, T_FULL, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "earths_in_sun_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "earths_in_sun_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_frames = int(round(T_END * FPS))
    key_t = [0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 7.5, 9.5, 11.0, T_END - 0.5]
    keys = {int(k_ * FPS) for k_ in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
        if i % 60 == 0:
            print(f"  frame {i}/{n_frames}  {time.time() - t0w:.0f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t_, (240, 427), interpolation=cv2.INTER_AREA) for t_ in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    final = HERE / ("preview.mp4" if PREVIEW else "earths_in_sun_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
