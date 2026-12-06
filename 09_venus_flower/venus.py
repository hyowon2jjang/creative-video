"""
09 · Venus flower: draw a line between Earth and Venus every few days for 8 years.

8 Earth years are almost exactly 13 Venus years, so the pattern closes on itself and the lines
draw a five-petal flower. Orbits are real Kepler ellipses (J2000 elements), starting today.
Sun, Earth and Venus are NASA photos (planets not to scale). Opens on a close-up of Earth and
pulls back to the whole inner solar system while the first lines shoot out.

    python venus.py --preview   # contact sheet + half-res video (with sound)
    python venus.py             # full render
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "07_moon_mosaic"))
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402  same pad + mixer

ASSETS = ROOT / "assets"
PREVIEW = "--preview" in sys.argv
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H, FPS = 1080, 1920, 30
C = np.array([540.0, 990.0])     # sun position on screen (when zoomed out)
AU = 450.0                        # px per AU (Earth's orbit)
R_SUN, R_EARTH, R_VENUS = 58, 30, 27
STEP = 4.0                        # days between lines
YEARS = 8
START = dt.date(2026, 12, 5)
T_HOOK = 0.6                      # first line
T_BUILD = 8.4
T_HOLD = 2.3
T_OUT = 1.5
Z0 = 11.0                         # opening zoom: Earth fills the width
ZOOM = (0.35, 3.1)                # s: pull-back from Earth to the full view
LINE_W = 0.22                     # how much one line adds before tone mapping
GAIN = 1.7
HOT = 0.72                        # per-frame decay of the flash on a new line

# J2000 mean elements: a [AU], e, longitude of perihelion, mean longitude at J2000 [deg], period [days]
EARTH = (1.00000, 0.01671, 102.937, 100.464, 365.256)
VENUS = (0.72333, 0.00677, 131.532, 181.979, 224.701)


# ----------------------------------------------------------------------------- orbits
def kepler_xy(el, days_j2000):
    a, e, varpi, L0, P = el
    M = np.radians(L0 - varpi + 360.0 / P * np.asarray(days_j2000, np.float64))
    E = M.copy()
    for _ in range(8):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x, y = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    w = np.radians(varpi)
    return np.stack([x * np.cos(w) - y * np.sin(w), x * np.sin(w) + y * np.cos(w)], -1)


def to_screen(p):
    return np.stack([C[0] + p[..., 0] * AU, C[1] - p[..., 1] * AU], -1)     # north up, CCW


# ----------------------------------------------------------------------------- helpers
def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease_io(x):
    x = float(np.clip(x, 0, 1))
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


class Body:
    """A disc cut out of a NASA photo, kept at high resolution and resized per frame."""

    def __init__(self, name, extra, thr, base_r=360):
        im = np.asarray(Image.open(ASSETS / name).convert("RGB")).astype(np.float32) / 255
        g = cv2.GaussianBlur(im.mean(2), (0, 0), 4)
        m = (g > thr).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fill = np.zeros_like(m)
        cv2.drawContours(fill, [max(cs, key=cv2.contourArea)], -1, 1, -1)
        mo = cv2.moments(fill, True)
        cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
        r = np.sqrt(mo["m00"] / np.pi)
        half = int(round(r * extra))
        pad = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cx, cy = int(round(cx)) + half, int(round(cy)) + half
        crop = pad[cy - half:cy + half + 1, cx - half:cx + half + 1]
        s = int(2 * round(base_r * extra) + 1)
        self.base = cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA)
        self.base_r, self.extra = base_r, extra
        self.col = self.base[s // 2 - base_r // 2:s // 2 + base_r // 2,
                             s // 2 - base_r // 2:s // 2 + base_r // 2].reshape(-1, 3).mean(0)

    def at(self, radius):
        s = max(int(2 * round(radius * self.extra) + 1), 3)
        interp = cv2.INTER_AREA if s < self.base.shape[0] else cv2.INTER_LINEAR
        rgb = cv2.resize(self.base, (s, s), interpolation=interp)
        yy, xx = np.mgrid[:s, :s]
        d = np.hypot(xx - (s - 1) / 2, yy - (s - 1) / 2).astype(np.float32)
        disc = np.clip(radius + 0.5 - d, 0, 1)
        return rgb, disc, d


def vivid(c, sat=1.6):
    c = np.asarray(c, np.float32)
    g = c.mean()
    c = g + (c - g) * sat
    return np.clip(c / c.max(), 0, 1)


def text_layer(lines, height=360):
    im = Image.new("RGBA", (W, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    y = 0
    for txt, size, rgb in lines:
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", size)
        bb = dr.textbbox((0, 0), txt, font=font)
        x = (W - (bb[2] - bb[0])) / 2 - bb[0]
        for dx, dy in ((0, 3), (2, 2), (-2, 2)):              # shadow, for the Earth close-up
            dr.text((x + dx, y - bb[1] + dy), txt, font=font, fill=(0, 0, 0, 160))
        dr.text((x, y - bb[1]), txt, font=font, fill=tuple(int(c * 255) for c in rgb) + (255,))
        y += (bb[3] - bb[1]) + 24
    a = np.asarray(im).astype(np.float32) / 255
    return a[..., :3], a[..., 3]


def composite(frame, layer, alpha, y):
    if alpha <= 0.002:
        return
    rgb, a = layer
    reg = frame[y:y + rgb.shape[0]]
    aa = a[..., None] * alpha
    reg[:] = reg * (1 - aa) + rgb * aa


def line_pixels(p0, p1):
    """Anti-aliased 1 px line, clipped to the frame: (ys, xs, coverage, t 0 at p0 -> 1 at p1)."""
    x0, y0 = p0
    x1, y1 = p1
    bx, by = int(np.clip(min(x0, x1) - 3, 0, W)), int(np.clip(min(y0, y1) - 3, 0, H))
    ex, ey = int(np.clip(max(x0, x1) + 4, 0, W)), int(np.clip(max(y0, y1) + 4, 0, H))
    if ex - bx < 1 or ey - by < 1:
        return (np.zeros(0, int),) * 2 + (np.zeros(0, np.float32),) * 2
    m = np.zeros((ey - by, ex - bx), np.uint8)
    a = (int(round((x0 - bx) * 16)), int(round((y0 - by) * 16)))
    b = (int(round((x1 - bx) * 16)), int(round((y1 - by) * 16)))
    cv2.line(m, a, b, 255, 1, cv2.LINE_AA, shift=4)
    ys, xs = np.nonzero(m)
    cov = m[ys, xs].astype(np.float32) / 255
    ys, xs = ys + by, xs + bx
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
    return ys, xs, cov, t.astype(np.float32)


# ----------------------------------------------------------------------------- audio
PENTA = [0, 2, 4, 7, 9]


def mallet(f, dur, rng):
    """Soft wooden marimba note: fundamental + tuned-bar overtones (4x, 9.9x) + a mallet thump."""
    L = int(dur * SR)
    t = np.arange(L) / SR
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 3.2 / dur)
         + 0.32 * np.sin(2 * np.pi * f * 4.0 * t) * np.exp(-t * 14 / dur)
         + 0.07 * np.sin(2 * np.pi * f * 9.9 * t) * np.exp(-t * 30 / dur))
    k = int(0.006 * SR)
    thump = np.convolve(rng.standard_normal(k), np.ones(8) / 8, "same") * np.exp(-np.arange(k) / k * 5)
    s[:k] += 0.25 * thump
    return s * np.clip(t / 0.0015, 0, 1)


def synth_lines(events, conj, whoosh, n_samples):
    """events: (time, length AU, x -1..1, lines per second). Closer planets -> higher note."""
    rng = np.random.default_rng(9)
    dry = np.zeros((n_samples, 2))
    out = np.zeros((n_samples, 2))
    cache = {}

    def add(buf, sig, t0, g, pan):
        i0 = int(t0 * SR)
        if i0 >= n_samples:
            return
        sig = sig[: n_samples - i0]
        buf[i0:i0 + len(sig), 0] += sig * g * np.cos(pan * np.pi / 2)
        buf[i0:i0 + len(sig), 1] += sig * g * np.sin(pan * np.pi / 2)

    for t, L, x, rate in events:
        u = np.clip((1.73 - L) / 1.46, 0, 1)
        deg = int(round(u * 11))
        m = 57 + 12 * (deg // 5) + PENTA[deg % 5]                  # A3 .. ~E6, D major pentatonic
        dur = float(np.clip(3.0 / np.sqrt(rate), 0.3, 1.4))
        key = (m, round(dur, 1))
        if key not in cache:
            cache[key] = mallet(note(m), key[1], rng)
        g = 0.16 * min(1.0, (10 / rate) ** 0.55) * rng.uniform(0.8, 1.0)
        add(dry, cache[key], t + rng.uniform(0, 0.008), g, 0.5 + 0.35 * x)
    # ping-pong echo on the mallets (dotted eighth-ish), for space
    dl = int(0.27 * SR)
    wet = np.zeros_like(dry)
    src = dry.copy()
    for k in range(4):
        src = np.roll(src, dl, 0)
        src[:dl] = 0
        src = src[:, ::-1] * 0.42                                  # bounce left <-> right
        wet += src
    out += dry + wet
    # a low bell each time Venus passes closest to Earth (once per petal)
    for t, x in conj:
        L = int(2.5 * SR)
        tt = np.arange(L) / SR
        s = sum(a * np.sin(2 * np.pi * note(m) * tt) * np.exp(-tt * d)
                for m, a, d in ((50, 1.0, 1.4), (57, 0.5, 1.8), (62, 0.35, 2.4), (74, 0.15, 3.5)))
        add(out, s * np.clip(tt / 0.004, 0, 1), t, 0.10, 0.5 + 0.3 * x)
    # whoosh while the camera pulls back from Earth
    t0, t1 = whoosh
    L = int((t1 - t0 + 0.6) * SR)
    tt = np.arange(L) / SR
    nz = rng.standard_normal(L)
    a = 0.01 + 0.18 * np.sin(np.pi * np.clip(tt / (t1 - t0 + 0.6), 0, 1)) ** 2
    y = np.zeros(L)
    acc = 0.0
    for i in range(L):
        acc += a[i] * (nz[i] - acc)
        y[i] = acc
    add(out, y * np.sin(np.pi * np.clip(tt / (t1 - t0 + 0.6), 0, 1)), t0, 0.45, 0.5)
    return out


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    d0 = (START - dt.date(2000, 1, 1)).days - 0.5
    D = YEARS * 365.25

    # time -> day: slow start (each line readable), accelerating, eased stop on the full 8 years
    tt = np.linspace(0, T_BUILD, 20001)
    u = tt / T_BUILD
    rate = (0.2 + 1.8 * u) * smoothstep(u / 0.06) * smoothstep((1 - u) / 0.12)
    cum = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(tt))])
    days_of = D * cum / cum[-1]

    t_done = T_HOOK + T_BUILD
    t_out = t_done + T_HOLD
    t_end = t_out + T_OUT
    n_frames = int(round(t_end * FPS))

    def day_at(t):
        return float(np.interp(t - T_HOOK, tt, days_of))

    def bodies(day):
        day = d0 + np.asarray(day, np.float64)
        return to_screen(kepler_xy(EARTH, day)), to_screen(kepler_xy(VENUS, day))

    def camera(t):
        """Zoom z and a map world-screen -> frame. Starts centred on Earth at Z0, ends at 1x on the sun."""
        p1 = (t - ZOOM[0]) / (ZOOM[1] - ZOOM[0])
        p2 = (t - t_out - 0.1) / (T_OUT - 0.1)     # dive back into Earth at the end -> loops
        w = ease_io(p1) * (1 - ease_io(p2))
        z = Z0 ** (1 - w)
        e, _ = bodies(day_at(t))
        # Earth's frame offset from centre, 0 -> 1 of its true offset
        g = float(smoothstep(p1)) * (1 - float(smoothstep(p2)))
        cam = e - (e - C) * g / z
        return z, cam

    def to_frame(P, z, cam):
        return (np.asarray(P) - cam) * z + C

    # lines, and when each one is drawn
    k_days = np.arange(0, D + 1e-6, STEP)
    k_time = T_HOOK + np.interp(k_days, days_of, tt)
    E_k, V_k = bodies(k_days)
    L_k = np.hypot(*(E_k - V_k).T) / AU
    print(f"{len(k_days)} lines, Venus orbits: {D / VENUS[4]:.3f}, Earth orbits: {D / EARTH[4]:.3f}")

    sun = Body("Sun.jpg", 1.5, 0.25, base_r=320)
    earth = Body("Earth.jpg", 1.0, 0.06, base_r=360)
    venus = Body("Venus.jpg", 1.0, 0.06, base_r=320)
    col_e, col_v = vivid(earth.col), vivid(venus.col)
    print("line colours", np.round(col_e, 2), np.round(col_v, 2))

    orbit_pts = [to_screen(kepler_xy(el, np.linspace(0, el[4], 1441))) for el in (EARTH, VENUS)]

    def draw_orbits(z, cam):
        m = np.zeros((H, W), np.uint8)
        for pts in orbit_pts:
            f = to_frame(pts, z, cam)
            f = np.clip(f, -30000, 30000)
            cv2.polylines(m, [np.round(f * 16).astype(np.int32)], True, 255, 1, cv2.LINE_AA, shift=4)
        return (m.astype(np.float32) / 255 * 0.16)[..., None]

    orb1 = draw_orbits(1.0, C)

    hook = text_layer([("draw a line between Earth and Venus", 52, (1, 1, 1)),
                       ("every 4 days…", 40, (0.85, 0.85, 0.85))])
    keep = text_layer([("…for 8 years", 52, (1, 1, 1))])
    done = text_layer([("Venus draws a flower", 64, (1, 1, 1)),
                       ("8 Earth years = 13 Venus years", 40, (0.8, 0.8, 0.8))])
    credit = text_layer([("photos: NASA  ·  planets not to scale", 28, (0.55, 0.55, 0.55))], 60)
    date_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 44)

    acc = np.zeros((H, W, 3), np.float32)       # all lines so far, at 1x
    hot = np.zeros((H, W, 3), np.float32)       # flash on fresh lines, at 1x
    drawn = 0

    def splat(buf, p0, p1, w_col, w_hot=0.0, hot_buf=None):
        ys, xs, cov, s = line_pixels(p0, p1)
        if len(ys) == 0:
            return
        c = col_e[None] * (1 - s[:, None]) + col_v[None] * s[:, None]
        np.add.at(buf, (ys, xs), (cov * w_col)[:, None] * c)
        if w_hot > 0:
            np.add.at(hot_buf if hot_buf is not None else buf, (ys, xs), (cov * w_hot)[:, None] * (0.5 + 0.5 * c))

    def paste(out, rgb, alpha, pos, add=None):
        """Alpha-over `rgb` at pos; optional additive layer `add` (glow) on top."""
        s = rgb.shape[0]
        x0, y0 = int(round(pos[0])) - s // 2, int(round(pos[1])) - s // 2
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if xa >= xb or ya >= yb:
            return
        sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        reg = out[ya:yb, xa:xb]
        al = alpha[sl][..., None]
        reg[:] = reg * (1 - al) + rgb[sl] * al
        if add is not None:
            reg += add[sl]

    def frame_at(i):
        nonlocal drawn
        t = i / FPS
        day = day_at(t)
        z, cam = camera(t)
        zoomed = z > 1.0005
        new = []
        while drawn < len(k_days) and k_time[drawn] <= t + 1e-9:
            splat(acc, E_k[drawn], V_k[drawn], LINE_W, 0.9, hot)
            new.append(drawn)
            drawn += 1
        fade = 1 - float(smoothstep((t - t_out) / T_OUT))
        if zoomed:
            # few lines exist yet: redraw them in camera space, fresh ones flashing
            lay = np.zeros((H, W, 3), np.float32)
            for j in range(drawn if fade > 0.01 else 0):
                age = (t - k_time[j]) * FPS
                splat(lay, to_frame(E_k[j], z, cam), to_frame(V_k[j], z, cam),
                      LINE_W, 0.9 * HOT ** age)
            out = draw_orbits(z, cam) * (0.6 + 0.4 * fade) + (1 - np.exp(-lay * GAIN)) * fade
        else:
            out = orb1 * (0.6 + 0.4 * fade) + (1 - np.exp(-acc * GAIN)) * fade + hot
        hot[:] *= HOT

        # live line between the planets (sub-frame positions = motion blur)
        E_s, V_s = [], []
        for k in range(5):
            ts = t - k / FPS * 0.12
            zs, cs = camera(ts)
            e_, v_ = bodies(day_at(ts))
            E_s.append(to_frame(e_, zs, cs))
            V_s.append(to_frame(v_, zs, cs))
        E_s, V_s = np.array(E_s), np.array(V_s)
        live = np.zeros((H, W), np.float32)
        for k in range(5):
            ys, xs, cov, _ = line_pixels(E_s[k], V_s[k])
            live[ys, xs] = np.maximum(live[ys, xs], cov)
        live_a = 0.5 * (1 - float(smoothstep((t - t_done) / 0.5)) + float(smoothstep((t - t_end + 0.6) / 0.5)))
        out += live[..., None] * live_a * 0.8

        # sun: the disc covers what's behind it; corona and flare are added as light (no black halo)
        rs = R_SUN * z
        sp = to_frame(C, z, cam)
        if rs * 1.5 < 4000 and -rs * 1.5 < sp[0] < W + rs * 1.5 and -rs * 1.5 < sp[1] < H + rs * 1.5:
            rgb, disc, d = sun.at(rs)
            glow = rgb * ((1 - disc) * (1 - smoothstep((d - rs) / (rs * 0.48))))[..., None]
            paste(out, rgb, disc, sp, add=glow)
        # planets, motion-blurred over the sub-frame positions
        for body, R, P in ((earth, R_EARTH, E_s), (venus, R_VENUS, V_s)):
            r = R * z
            if not any(-r < p[0] < W + r and -r < p[1] < H + r for p in P):
                continue
            rgb, disc, _ = body.at(r)
            lay = np.zeros((H, W, 3), np.float32)
            la = np.zeros((H, W, 3), np.float32)
            for p in P:                                             # premultiplied average
                s = rgb.shape[0]
                x0, y0 = int(round(p[0])) - s // 2, int(round(p[1])) - s // 2
                xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
                if xa >= xb or ya >= yb:
                    continue
                sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
                lay[ya:yb, xa:xb] += rgb[sl] * disc[sl][..., None] / len(P)
                la[ya:yb, xa:xb] += disc[sl][..., None] / len(P)
            out = out * (1 - la) + lay

        # text
        a_hook = 1 - float(smoothstep((t - 2.4) / 0.35))
        a_hook = max(a_hook, float(smoothstep((t - t_end + 0.55) / 0.4)))
        a_keep = float(smoothstep((t - 2.9) / 0.35)) * (1 - float(smoothstep((t - t_done + 0.3) / 0.3)))
        a_done = float(smoothstep((t - t_done) / 0.4)) * (1 - float(smoothstep((t - t_out - 0.3) / 0.4)))
        composite(out, hook, a_hook, 170)
        composite(out, keep, a_keep, 170)
        composite(out, done, a_done, 150)
        composite(out, credit, a_done, 1800)
        # date counter
        date = START + dt.timedelta(days=int(day)) if t < t_out + 0.6 else START   # loop back to 2026
        a_date = 1 - float(smoothstep((t - t_out) / 0.5)) + float(smoothstep((t - t_end + 0.5) / 0.4))
        im = Image.new("L", (W, 70), 0)
        txt = date.strftime("%b %Y")
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), txt, font=date_font)
        dr.text(((W - bb[2] + bb[0]) / 2 - bb[0], 8 - bb[1]), txt, font=date_font, fill=255)
        da = np.asarray(im).astype(np.float32)[..., None] / 255 * min(a_date, 1.0) * 0.75
        reg = out[1530:1600]
        reg[:] = reg * (1 - da) + da
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # audio
    ns = int(t_end * SR)
    lps = np.gradient(np.arange(len(k_time)), k_time)
    mid_x = ((E_k[:, 0] + V_k[:, 0]) / 2 - C[0]) / AU
    events = list(zip(k_time, L_k, np.clip(mid_x, -1, 1), np.clip(lps, 1, None)))
    fine = np.linspace(0, D, 40001)
    Ef, Vf = bodies(fine)
    Lf = np.hypot(*(Ef - Vf).T)
    mins = np.nonzero((Lf[1:-1] < Lf[:-2]) & (Lf[1:-1] < Lf[2:]))[0] + 1
    conj = [(T_HOOK + np.interp(fine[j], days_of, tt), (Vf[j, 0] - C[0]) / AU) for j in mins]
    print(f"{len(conj)} close passes at", [round(float(c[0]), 2) for c in conj])
    mix = synth_lines(events, conj, ZOOM, ns) + synth_pad(ns, t_done, t_end)
    wav = HERE / ("preview.wav" if PREVIEW else "venus_audio.wav")
    write_wav(wav, mix)

    silent = HERE / ("preview_silent.mp4" if PREVIEW else "venus_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    key_t = [0.2, 1.2, 1.9, 2.6, 5.0, t_done + 1.0, t_out + 0.8, t_end - 0.05]
    keys = {int(k * FPS) for k in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
            if PREVIEW and i == int((t_done + 1.0) * FPS):
                cv2.imwrite(str(HERE / "preview_done.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            if PREVIEW and i == int(0.2 * FPS):
                cv2.imwrite(str(HERE / "preview_start.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t, (270, 480), interpolation=cv2.INTER_AREA) for t in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    final = HERE / ("preview.mp4" if PREVIEW else "venus_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({t_end:.1f}s) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
