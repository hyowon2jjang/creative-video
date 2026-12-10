"""
11 · Geminids: where shooting stars come from.

Opens on the night sky (a meteor already streaking, "Where do shooting stars come from?"),
cuts to space on Earth and pulls back: asteroid 3200 Phaethon swings past the Sun and sheds
dust each lap, the dust spreads into a stream along its orbit, and every December Earth flies
through it. Time slows to 14 Dec 2026, the camera dives into Earth, and we are back under the
sky as the Geminids pour out of Gemini, with the dates on screen.

Orbits: Earth (J2000 mean elements) and Phaethon (JPL elements), viewed tilted so you can see
Phaethon's orbit is inclined. Time is compressed and the dust spread is exaggerated.

    python geminids.py --preview   # contact sheet + half-res video (with sound)
    python geminids.py             # full render
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
import venus as V  # noqa: E402  orbits, sprites, text, synth from planet pairs
from moon_mosaic import SR, note, synth_pad, ting, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SMOOTH = V.smoothstep

# ----------------------------------------------------------------------------- orbits
EARTH = V.EARTH
# 3200 Phaethon (JPL SBDB): a, e, i, node, arg. of perihelion
PH_A, PH_E, PH_I, PH_NODE, PH_W = 1.27136, 0.88993, 22.30, 265.18, 322.17
PH_P = 365.256 * PH_A ** 1.5
PEAK = dt.date(2026, 12, 14)
YEARS = 5.0                              # simulated span, ending at the peak

AU = 345.0
SUN = np.array([540.0, 1360.0])
TILT = np.radians(35)                     # view tilted 35 deg off the ecliptic pole


def kepler3(a, e, i, node, w, M):
    """Heliocentric ecliptic xyz for (arrays of) elements in degrees, mean anomaly in radians."""
    E = np.array(M, np.float64)
    for _ in range(12):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    xo, yo = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    i, node, w = np.radians(i), np.radians(node), np.radians(w)
    cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(w), np.sin(w), np.cos(i), np.sin(i)
    x = (cO * cw - sO * sw * ci) * xo + (-cO * sw - sO * cw * ci) * yo
    y = (sO * cw + cO * sw * ci) * xo + (-sO * sw + cO * cw * ci) * yo
    z = (sw * si) * xo + (cw * si) * yo
    return np.stack([x, y, z], -1)


# rotate the view so Phaethon's aphelion points straight up the screen
_aph = kepler3(PH_A, PH_E, PH_I, PH_NODE, PH_W, np.pi)
ROT = np.pi / 2 - np.arctan2(_aph[1], _aph[0])


def to_screen(p):
    p = np.asarray(p, np.float64)
    c, s = np.cos(ROT), np.sin(ROT)
    x = p[..., 0] * c - p[..., 1] * s
    y = p[..., 0] * s + p[..., 1] * c
    z = p[..., 2] if p.shape[-1] == 3 else 0.0
    v = y * np.cos(TILT) + z * np.sin(TILT)
    return np.stack([SUN[0] + x * AU, SUN[1] - v * AU], -1)


def earth_xyz(days):
    xy = V.kepler_xy(EARTH, days)
    return np.concatenate([xy, np.zeros(xy.shape[:-1] + (1,))], -1)


# ----------------------------------------------------------------------------- timeline
T_SKY = 1.7           # hook under the sky, then cut to space
X_IN = 0.4            # sky <-> space cross-fade
T_LOCK = 2.7          # Earth, sliding in from the side, reaches the centre of the close-up
T_PULL0 = 2.9         # pull back starts
T_PULL = 2.2          # pull back from Earth
T_FAST = (5.0, 9.4)   # the years go by fast in between (then slow to real days)
T_ARRIVE = 10.9       # simulation reaches 14 Dec 2026
T_DIVE = 1.4          # zoom into Earth
T_SHOWER = 5.0        # meteor shower + reveal
Z0 = 12.0
R_SUN, R_EARTH = 22, 20

# ----------------------------------------------------------------------------- sky
GEM = {  # name: (RA deg, Dec deg, mag)
    "Castor": (113.65, 31.89, 1.6), "Pollux": (116.33, 28.03, 1.1), "Alhena": (99.43, 16.40, 1.9),
    "Mebsuta": (100.98, 25.13, 3.0), "Tejat": (95.74, 22.51, 2.9), "Propus": (93.72, 22.51, 3.3),
    "Wasat": (110.03, 21.98, 3.5), "Mekbuda": (106.03, 20.57, 3.9), "Alzirr": (101.32, 12.90, 3.4),
    "kappa": (116.11, 24.40, 3.6), "iota": (111.43, 27.80, 3.8), "tau": (107.78, 30.25, 4.4),
    "theta": (103.20, 33.96, 3.6), "upsilon": (113.98, 26.90, 4.1), "lambda": (109.52, 16.54, 3.6),
}
GEM_LINES = [("Castor", "tau"), ("tau", "Mebsuta"), ("Mebsuta", "Tejat"), ("Tejat", "Propus"),
             ("tau", "theta"), ("tau", "iota"), ("iota", "upsilon"), ("upsilon", "Pollux"),
             ("upsilon", "Wasat"), ("Wasat", "Mekbuda"), ("Mekbuda", "Alhena"),
             ("Wasat", "lambda"), ("lambda", "Alzirr"), ("Pollux", "kappa")]
RADIANT = (112.0, 32.5)
SKY_C = np.array([770.0, 800.0])          # where (RA 106, Dec 24) lands on screen
SKY_SCALE = 22.0                         # px per degree


def sky_xy(ra, dec):
    """Gnomonic projection around Gemini, east to the left (as you see it looking south-east)."""
    ra0, de0 = np.radians(106.0), np.radians(24.0)
    ra, dec = np.radians(ra), np.radians(dec)
    cc = np.sin(de0) * np.sin(dec) + np.cos(de0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cc
    y = (np.cos(de0) * np.sin(dec) - np.sin(de0) * np.cos(dec) * np.cos(ra - ra0)) / cc
    k = np.degrees(1) * SKY_SCALE
    ang = np.radians(-28)                 # Gemini stands tilted in the evening east
    xs, ys = -x * k, -y * k
    return np.array([SKY_C[0] + xs * np.cos(ang) - ys * np.sin(ang),
                     SKY_C[1] + xs * np.sin(ang) + ys * np.cos(ang)])


def build_sky():
    rng = np.random.default_rng(3)
    yy = np.linspace(0, 1, H)[:, None, None]
    top, low = np.array([0.006, 0.010, 0.028]), np.array([0.030, 0.050, 0.095])
    sky = (top + (low - top) * yy ** 1.6) * np.ones((1, W, 1))
    sky = sky.astype(np.float32)
    stars = np.zeros((H, W), np.float32)
    n = 3200
    xs, ys = rng.uniform(0, W, n), rng.uniform(0, H * 0.93, n)
    b = rng.pareto(2.0, n) * 0.12 + 0.05
    for x, y, v in zip(xs, ys, b):
        stars[int(y), int(x)] += min(v, 1.2)
    lines = np.zeros((H, W), np.float32)
    for a, c in GEM_LINES:
        pa, pc = sky_xy(*GEM[a][:2]), sky_xy(*GEM[c][:2])
        cv2.line(lines, tuple(np.round(pa * 16).astype(int)), tuple(np.round(pc * 16).astype(int)), 1.0, 2,
                 cv2.LINE_AA, shift=4)
    for name, (ra, de, mag) in GEM.items():
        p = sky_xy(ra, de)
        v = 10 ** (-0.4 * (mag - 1.0))
        cv2.circle(stars, tuple(np.round(p * 16).astype(int)), int(16 * (1.2 + 2.2 * v)), 0.9 + 0.6 * v, -1,
                   cv2.LINE_AA, shift=4)
    glow = cv2.GaussianBlur(stars, (0, 0), 2.5) * 2.0
    st = np.clip(stars + glow, 0, 1.5)[..., None] * np.array([0.92, 0.95, 1.0], np.float32)
    # horizon: a soft hill line at the bottom
    x = np.arange(W)
    hill = (1785 + 28 * np.sin(x / 140 + 1.3) + 14 * np.sin(x / 47 + 0.2) + 6 * np.sin(x / 13)).astype(int)
    land = (np.arange(H)[:, None] > hill[None]).astype(np.float32)
    land = cv2.GaussianBlur(land, (0, 0), 1.0)[..., None]
    base = (sky + st) * (1 - land) + land * np.array([0.004, 0.006, 0.012], np.float32)
    star_mask = (1 - land)
    return base.astype(np.float32), (lines * 0.11)[..., None] * np.array([0.55, 0.7, 1.0], np.float32) * star_mask


def meteor_list():
    """(t0, angle, r0, length, dur, brightness). Shower thickens after the dive."""
    rng = np.random.default_rng(21)
    t_sky_end = T_SKY
    t_shower = T_ARRIVE + T_DIVE - 0.25
    first = (np.radians(115), 110, 720, 0.6, 1.3)               # big one, mid-streak at frame 0
    out = [(-0.22,) + first, (0.7, np.radians(-30), 90, 420, 0.45, 0.8)]
    t = t_shower + 0.05
    t_stop = t_shower + T_SHOWER - 0.75
    while t < t_stop:
        u = (t - t_shower) / (t_stop - t_shower)
        fire = rng.random() < 0.07
        out.append((t, rng.uniform(0, 2 * np.pi), rng.uniform(30, 300), rng.uniform(260, 700) * (1.3 if fire else 1),
                    rng.uniform(0.3, 0.6), rng.uniform(0.5, 1.0) * (1.6 if fire else 1.0)))
        rate = 4 + 14 * np.sin(np.pi * min(u * 1.15, 1.0)) ** 0.7                  # meteors per second
        t += rng.exponential(1 / rate) + 0.01
    t_end = T_ARRIVE + T_DIVE + T_SHOWER
    out.append((t_end - 0.22,) + first)                          # same meteor as frame 0: seamless loop
    return out, t_sky_end


def draw_meteors(out, t, meteors, a_scene):
    if a_scene <= 0.01:
        return []
    R = sky_xy(*RADIANT)
    lay = np.zeros((H, W), np.float32)
    live = []
    for (t0, ang, r0, L, dur, br) in meteors:
        s = (t - t0) / dur
        if s < 0 or s > 1.35:
            continue
        d = np.array([np.cos(ang), np.sin(ang)])
        head_s = min(s, 1.0)
        head = R + d * (r0 + L * head_s)
        tail = R + d * (r0 + L * max(0.0, head_s - 0.42))
        env = np.sin(np.pi * np.clip(s, 0, 1)) ** 0.7 if s <= 1 else 0.0
        trail = max(0.0, 1 - (s - 1) / 0.35) * 0.25 if s > 1 else 0.0       # brief persistent train
        ys, xs, cov, tt = V.line_pixels(tail, head)
        if len(ys):
            np.add.at(lay, (ys, xs), cov * (tt ** 1.6 * env + trail * tt) * br)
        if env > 0:
            cv2.circle(lay, tuple(np.round(head * 16).astype(int)), int(16 * 2.2), float(env * br * 0.8), -1,
                       cv2.LINE_AA, shift=4)
            live.append(head)
    glow = cv2.GaussianBlur(lay, (0, 0), 4.0)
    out += ((lay * 1.2 + glow * 2.2)[..., None] * np.array([1.0, 0.97, 0.86], np.float32)) * a_scene
    return live


# ----------------------------------------------------------------------------- main
def main():
    t0w = time.time()
    meteors, _ = meteor_list()
    t_dive = T_ARRIVE
    t_sky2 = T_ARRIVE + T_DIVE - X_IN
    t_end = T_ARRIVE + T_DIVE + T_SHOWER
    n_frames = int(round(t_end * FPS))
    d_peak = (PEAK - dt.date(2000, 1, 1)).days - 0.5 + 0.3
    D = YEARS * 365.256

    # time -> simulated day (absolute seconds): real-ish speed for Earth's entrance, fast through
    # the years, slow again for the last days before the peak
    t_sim0 = T_SKY - X_IN - 0.2
    tg = np.linspace(t_sim0, T_ARRIVE, 20001)
    lo = 10.0 - 4.0 * SMOOTH((tg - T_FAST[1]) / 1.0)                   # days per second
    hump = SMOOTH((tg - T_PULL0) / (T_FAST[0] - T_PULL0)) * (1 - SMOOTH((tg - T_FAST[1] + 0.6) / 1.2))
    integ = lambda r: np.concatenate([[0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(tg))])
    A = (D - integ(lo)[-1]) / integ(hump)[-1]
    cum = integ(lo + A * hump)
    days_g = d_peak - cum[-1] + cum
    tt, days_of = tg - t_sim0, days_g                                   # (kept for the lookups below)
    print(f"peak speed {lo.max() + A:.0f} days/s")

    def day_at(t):
        if t >= T_ARRIVE:
            return d_peak + (t - T_ARRIVE) * 0.15
        return float(np.interp(t, tg, days_g))

    # Phaethon: put a perihelion right after the pull-back so the first shed is seen
    ph_n = 2 * np.pi / PH_P
    first_peri = day_at(T_PULL0 + T_PULL * 0.9)
    M_of = lambda d: ph_n * (np.asarray(d) - first_peri)            # 0 at that perihelion
    peri_days = first_peri + PH_P * np.arange(-1, 12)
    peri_days = peri_days[(peri_days >= d_peak - D) & (peri_days <= d_peak)]

    # dust: shed around each perihelion, same perihelion distance, spread in a (so in period)
    rng = np.random.default_rng(5)
    q = PH_A * (1 - PH_E)
    parts = []
    for k, pd in enumerate(peri_days):
        n = 2800
        birth = pd + rng.normal(0, PH_P * 0.02, n)
        a = PH_A * np.exp(rng.normal(0, 0.11, n))
        e = 1 - q / a
        nm = 2 * np.pi / (365.256 * a ** 1.5)
        M0 = M_of(birth)                                             # Phaethon's anomaly at birth
        parts.append(np.stack([birth, a, e, nm, M0,
                               PH_I + rng.normal(0, 0.6, n), PH_NODE + rng.normal(0, 0.8, n),
                               PH_W + rng.normal(0, 0.8, n), rng.uniform(0.5, 1.0, n)], 1))
    P = np.concatenate(parts)
    print(f"{len(peri_days)} perihelia, {len(P)} dust grains, Phaethon period {PH_P:.0f} d")

    def dust_at(d):
        alive = P[:, 0] <= d
        Q = P[alive]
        M = Q[:, 4] + Q[:, 3] * (d - Q[:, 0])
        xyz = kepler3(Q[:, 1], Q[:, 2], Q[:, 5], Q[:, 6], Q[:, 7], M)
        age = d - Q[:, 0]
        return xyz, Q[:, 8] * np.clip(age / 25, 0, 1)

    def phaethon(d):
        return kepler3(PH_A, PH_E, PH_I, PH_NODE, PH_W, M_of(d))

    # Decembers: Earth inside the stream (3-D distance to the grains, so no false crossing)
    crossings = []
    d_first = d_peak - D
    for y in range(int(YEARS) + 1):
        dd = d_peak - 365.256 * y
        if dd < d_first + 30:
            continue
        xyz, w = dust_at(dd)
        ex = earth_xyz(dd)
        dens = float((w * (np.linalg.norm(xyz - ex, axis=1) < 0.06)).sum())
        tcross = float(np.interp(dd, days_of, tt)) + t_sim0
        crossings.append((tcross, dens, dd))
    dmax = max(c[1] for c in crossings) or 1
    crossings = [(t, d / dmax, dd) for t, d, dd in crossings]
    print("Decembers:", [(round(t, 2), round(d, 2)) for t, d, _ in crossings])

    sun = V.Body("Sun.jpg", 1.5, 0.25, base_r=200)
    earth = V.Body("Earth.jpg", 1.0, 0.06, base_r=360)
    sky_base, sky_lines = build_sky()
    srng = np.random.default_rng(8)
    space_stars = np.zeros((H, W), np.float32)
    for x, y, v in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space_stars[int(y), int(x)] += min(v, 0.5)
    space_stars = (space_stars + cv2.GaussianBlur(space_stars, (0, 0), 1.2))[..., None] * np.array([0.85, 0.9, 1.0],
                                                                                                    np.float32)

    e_lock = to_screen(earth_xyz(day_at(T_LOCK)))

    def camera(t):
        p_out = (t - T_PULL0) / T_PULL
        p_in = (t - t_dive) / (T_DIVE - 0.1)
        w = (1 - V.ease_io(p_out)) + V.ease_io(p_in)
        z = Z0 ** min(w, 1.0)
        e = to_screen(earth_xyz(day_at(t)))
        # close-up holds still while Earth slides in from the side, then picks it up
        f = float(SMOOTH((t - T_LOCK + 0.55) / 0.75))
        e = e_lock + (e - e_lock) * f
        g = float(SMOOTH(p_out)) * (1 - float(SMOOTH(p_in)))          # 1 = wide (Sun centred)
        return z, e - (e - SUN) * g / z

    def to_frame(p, z, cam):
        return (np.asarray(p) - cam) * z + SUN

    e_orbit = to_screen(earth_xyz(np.linspace(0, 365.256, 721)))
    p_orbit = to_screen(kepler3(PH_A, PH_E, PH_I, PH_NODE, PH_W, np.linspace(0, 2 * np.pi, 1441)))

    def draw_orbits(z, cam):
        m = np.zeros((H, W), np.float32)
        for pts, v in ((e_orbit, 0.20), (p_orbit, 0.13)):
            f = np.clip(to_frame(pts, z, cam), -30000, 30000)
            cv2.polylines(m, [np.round(f * 16).astype(np.int32)], True, v, 1, cv2.LINE_AA, shift=4)
        return m[..., None] * np.array([0.75, 0.85, 1.0], np.float32)

    # text
    TL = V.text_layer
    hook = TL([("Where do shooting stars", 60, (1, 1, 1)), ("come from?", 60, (1, 1, 1))])
    t1 = TL([("an asteroid, 3200 Phaethon,", 46, (1, 1, 1)),
             ("sheds dust every time", 46, (1, 1, 1)), ("it swings past the Sun", 46, (1, 1, 1))])
    t2 = TL([("every December,", 52, (1, 1, 1)), ("Earth flies through it", 52, (1, 1, 1))])
    rev = TL([("the Geminids", 74, (1, 1, 1)),
              ("night of Dec 13–14", 46, (1.0, 0.88, 0.6)),
              ("up to 120 shooting stars an hour", 38, (0.88, 0.88, 0.88)),
              ("and no Moon in the way this year", 38, (0.88, 0.88, 0.88))])
    credit = TL([("orbits: JPL  ·  time sped up, dust spread exaggerated  ·  Earth & Sun: NASA", 24,
                  (0.55, 0.55, 0.55))], 60)
    font_s = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
    font_d = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 46)

    def label(txt, font, w=420, h=70):
        im = Image.new("L", (w, h), 0)
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), txt, font=font)
        dr.text(((w - bb[2] + bb[0]) / 2 - bb[0], (h - bb[3] + bb[1]) / 2 - bb[1]), txt, font=font, fill=255)
        return np.asarray(im).astype(np.float32) / 255

    lab_ph = label("3200 Phaethon", font_s)
    lab_e = label("Earth", font_s)
    lab_gem = label("Gemini", font_s)
    date_cache = {}

    def blit(out, lab, pos, rgb, a):
        if a <= 0.01:
            return
        h, w = lab.shape
        x0, y0 = int(pos[0] - w / 2), int(pos[1] - h / 2)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if xa >= xb or ya >= yb:
            return
        m = lab[ya - y0:yb - y0, xa - x0:xb - x0][..., None] * a
        out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - m) + np.asarray(rgb, np.float32) * m

    def over(out, rgb, al, pos, add=None):
        s = rgb.shape[0]
        x0, y0 = int(round(pos[0])) - s // 2, int(round(pos[1])) - s // 2
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if xa >= xb or ya >= yb:
            return
        sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        a = al[sl][..., None]
        reg = out[ya:yb, xa:xb]
        reg[:] = reg * (1 - a) + rgb[sl] * a
        if add is not None:
            reg += add[sl]

    DUST = np.array([1.0, 0.86, 0.62], np.float32)
    SUB = 3

    def space_frame(t):
        z, cam = camera(t)
        out = draw_orbits(z, cam) + space_stars
        acc = np.zeros((H, W), np.float32)
        for k in range(SUB):
            ts = t - k / FPS * 0.33
            zs, cs = camera(ts)
            xyz, w = dust_at(day_at(ts))
            if len(w) == 0:
                continue
            p = to_frame(to_screen(xyz), zs, cs)
            ok = (p[:, 0] >= 0) & (p[:, 0] < W - 1) & (p[:, 1] >= 0) & (p[:, 1] < H - 1)
            p, w = p[ok], w[ok]
            x0, y0 = np.floor(p[:, 0]).astype(int), np.floor(p[:, 1]).astype(int)
            fx, fy = p[:, 0] - x0, p[:, 1] - y0
            for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                               (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                np.add.at(acc, (y0 + dy, x0 + dx), w * ww / SUB)
        gain = 0.7 * min(z, 10.0) ** 1.1                              # keep the stream dense on the dive
        dust = 1 - np.exp(-(acc + cv2.GaussianBlur(acc, (0, 0), 2.5) * 3.0 + cv2.GaussianBlur(acc, (0, 0), 9) * 4.0)
                          * gain)
        out += dust[..., None] * DUST

        # Earth crossing flashes
        e_now = to_frame(to_screen(earth_xyz(day_at(t))), z, cam)
        for tc, dens, _ in crossings:
            age = t - tc
            if 0 <= age < 0.6 and dens > 0.05:
                r = int(R_EARTH * z + 6 + 70 * age)
                a = (1 - age / 0.6) * dens
                cv2.circle(out, tuple(int(v) for v in e_now), r, tuple(float(v) * a for v in DUST), 2, cv2.LINE_AA)

        # Sun
        rs = R_SUN * z
        sp = to_frame(SUN, z, cam)
        if rs < 4000 and -rs * 1.5 < sp[0] < W + rs * 1.5 and -rs * 1.5 < sp[1] < H + rs * 1.5:
            rgb, disc, d = sun.at(rs)
            glow = rgb * ((1 - disc) * (1 - SMOOTH((d - rs) / (rs * 0.48))))[..., None]
            over(out, rgb, disc, sp, add=glow)
        # Phaethon: a small grey rock with a short dust tail near the Sun
        pp = to_frame(to_screen(phaethon(day_at(t))), z, cam)
        pr = max(3.0, 4.5 * min(z, 2.0))
        cv2.circle(out, (int(pp[0] * 16), int(pp[1] * 16)), int(pr * 16), (0.78, 0.74, 0.7), -1, cv2.LINE_AA, shift=4)
        # Earth (motion-blurred)
        r = R_EARTH * z
        rgb, disc, _ = earth.at(r)
        lay = np.zeros((H, W, 3), np.float32)
        la = np.zeros((H, W, 1), np.float32)
        s = rgb.shape[0]
        for k in range(5):
            ts = t - k / FPS * 0.15
            zs, cs = camera(ts)
            p = to_frame(to_screen(earth_xyz(day_at(ts))), zs, cs)
            x0, y0 = int(round(p[0])) - s // 2, int(round(p[1])) - s // 2
            xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
            if xa >= xb or ya >= yb:
                continue
            sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
            lay[ya:yb, xa:xb] += rgb[sl] * disc[sl][..., None] / 5
            la[ya:yb, xa:xb] += disc[sl][..., None] / 5
        out = out * (1 - la) + lay
        a_lab = float(SMOOTH((t - T_PULL0 - T_PULL + 0.4) / 0.4)) * (1 - float(SMOOTH((t - t_dive + 0.6) / 0.4)))
        blit(out, lab_ph, pp + np.array([0, -34]), (0.85, 0.85, 0.85), a_lab)
        blit(out, lab_e, e_now + np.array([0, R_EARTH * z + 26]), (0.6, 0.8, 1.0), a_lab)
        return out

    def sky_frame(t):
        tw = 1 + 0.0 * t
        out = sky_base * tw + sky_lines
        return out

    def frame_at(i):
        t = i / FPS
        a_sky_start = 1 - float(SMOOTH((t - (T_SKY - X_IN)) / X_IN))
        a_sky_end = float(SMOOTH((t - t_sky2) / X_IN))
        a_sky = max(a_sky_start, a_sky_end)
        if a_sky > 0.995:
            out = sky_frame(t).copy()
        elif a_sky < 0.005:
            out = space_frame(t)
        else:
            out = sky_frame(t) * a_sky + space_frame(t) * (1 - a_sky)
        draw_meteors(out, t, meteors, a_sky)
        if a_sky > 0.01:
            blit(out, lab_gem, sky_xy(*GEM["Castor"][:2]) + np.array([-40, -70]), (0.6, 0.7, 0.9), 0.55 * a_sky)

        # text
        t_rev = t_sky2 + 0.35
        a_hook = 1 - float(SMOOTH((t - T_SKY - 0.25) / 0.3))
        a_hook = max(a_hook, float(SMOOTH((t - t_end + 0.45) / 0.35)))
        a_t1 = float(SMOOTH((t - 2.4) / 0.3)) * (1 - float(SMOOTH((t - 6.7) / 0.3)))
        a_t2 = float(SMOOTH((t - 7.0) / 0.3)) * (1 - float(SMOOTH((t - t_dive - 0.3) / 0.3)))
        a_rev = float(SMOOTH((t - t_rev) / 0.35)) * (1 - float(SMOOTH((t - t_end + 0.75) / 0.35)))
        V.composite(out, hook, a_hook, 170)
        V.composite(out, t1, a_t1, 150)
        V.composite(out, t2, a_t2, 170)
        V.composite(out, rev, a_rev, 140)
        V.composite(out, credit, a_rev, 1840)
        # date counter (space part)
        d = min(day_at(t), d_peak)
        date =dt.date(2000, 1, 1) + dt.timedelta(days=int(np.floor(d + 0.5)))
        txt = f"{date:%b} {date.day}, {date.year}" if t > T_FAST[1] - 0.1 else f"{date.year}"
        a_date = float(SMOOTH((t - T_SKY - 0.3) / 0.3)) * (1 - float(SMOOTH((t - t_sky2 + 0.1) / 0.3)))
        if a_date > 0.01:
            if txt not in date_cache:
                date_cache[txt] = label(txt, font_d, 520, 80)
            hi = float(SMOOTH((t - T_FAST[1] - 0.4) / 0.5))
            col = np.array([1, 1, 1]) * (1 - hi) + np.array([1.0, 0.86, 0.6]) * hi
            blit(out, date_cache[txt], (540, 1730), col, a_date * (0.7 + 0.3 * hi))
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # ------------------------------------------------------------------ audio
    ns = int(t_end * SR)
    mix = np.zeros((ns, 2))
    arng = np.random.default_rng(11)

    def add(sig, t0, g, pan):
        i0 = int(t0 * SR)
        if i0 >= ns or i0 + len(sig) <= 0:
            return
        if i0 < 0:
            sig, i0 = sig[-i0:], 0
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig), 0] += sig * g * np.cos(pan * np.pi / 2)
        mix[i0:i0 + len(sig), 1] += sig * g * np.sin(pan * np.pi / 2)

    hi_notes = [74, 76, 78, 81, 83, 86, 88, 90, 93]                      # D major pentatonic, high
    R = sky_xy(*RADIANT)
    for (tm, ang, r0, L, dur, br) in meteors:
        hx = R[0] + np.cos(ang) * (r0 + L * 0.5)
        pan = float(np.clip(0.5 + (hx - 540) / 1100, 0.1, 0.9))
        m = hi_notes[int(arng.integers(len(hi_notes)))]
        add(ting(note(m), 1.6, arng), tm + 0.05, 0.075 * min(br, 1.2), pan)
        n = int(dur * SR)                                                  # faint air swish
        sw = np.convolve(arng.standard_normal(n), np.ones(30) / 30, "same") * np.sin(np.pi * np.arange(n) / n) ** 2
        add(sw, tm, 0.05 * br, pan)
    for pd in peri_days:                                                   # each shed: low mallet
        tp = float(np.interp(pd, days_of, tt)) + t_sim0
        if 0 < tp < t_dive:
            add(V.mallet(note(50), 1.4, arng), tp, 0.16, 0.5)
            add(V.mallet(note(57), 1.2, arng), tp + 0.02, 0.08, 0.45)
    for tc, dens, _ in crossings:                                          # each December: a chord
        if dens > 0.05:
            for k, m in enumerate((62, 66, 69, 74)):
                add(V.mallet(note(m), 1.2, arng), tc + 0.05 * k, 0.12 * dens ** 0.5, 0.35 + 0.1 * k)
    mix += V.synth_lines([], [], (T_PULL0, T_PULL0 + T_PULL - 0.6), ns)
    mix += V.synth_lines([], [], (t_dive, t_dive + T_DIVE - 0.5), ns)
    mix += synth_pad(ns, t_sky2 + 0.35, t_end)
    wav = HERE / ("preview.wav" if PREVIEW else "geminids_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "geminids_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    key_t = [0.0, 1.5, 2.1, 2.7, 4.0, 6.0, 8.5, 10.3, t_dive + 0.9, t_sky2 + 1.5, t_end - 0.05]
    keys = {int(k * FPS) for k in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t, (240, 427), interpolation=cv2.INTER_AREA) for t in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    final = HERE / ("preview.mp4" if PREVIEW else "geminids_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({t_end:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
