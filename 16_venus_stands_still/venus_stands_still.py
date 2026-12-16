"""
16 · What if Venus stood still?

Pin Venus to the centre and draw where the planets go as seen from it (planet minus Venus, real
Kepler orbits, true scale for the paths). Earth draws the same five-petal flower that Venus draws
for us (the two paths are point reflections of each other), then Mercury, Jupiter and Saturn
wrap their own loops around it.

One clock (the year at the bottom), but each planet starts its path in its own year. Mars is left
out on purpose (saved for its own reel in January 2027).

    python venus_stands_still.py --stills    # a few frames only
    python venus_stands_still.py --preview   # contact sheet + half-res video (with sound)
    python venus_stands_still.py             # full render
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
sys.path.insert(0, str(ROOT / "10_jupiter_saturn"))
import venus as V  # noqa: E402  orbits, sprites, text, synth
from jupiter_saturn import JUP, SAT, Ringed  # noqa: E402
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep
C = np.array([540.0, 1010.0])             # Venus, always
YEAR = 365.256
START = dt.date(2026, 8, 1)               # paths start here, so Earth's Oct 2026 loop is there at frame 0
D0 = (START - dt.date(2000, 1, 1)).days - 0.5

# ----------------------------------------------------------------------------- timeline (s)
T_EAR, T_MER, T_JUP, T_SAT = 6.0, 8.5, 10.4, 12.2      # each path is complete
T_OUT = T_MER + 0.5                                     # a beat on the two flowers, then pull back
T_DIVE, T_END = 14.0, 15.1
# px per AU: (time, scale); eased in log space between the stops
ZOOM = [(0.0, 560.0), (2.2, 262.0), (T_OUT, 262.0), (T_OUT + 0.9, 74.0), (T_JUP, 74.0),
        (T_JUP + 1.0, 44.5), (T_DIVE, 44.5), (T_END, 560.0)]
MER = (0.38710, 0.20563, 77.456, 252.251, 87.969)         # J2000: a, e, perihelion, mean longitude, period


def seen(el, years):
    d = D0 + np.asarray(years, np.float64) * YEAR
    return V.kepler_xy(el, d) - V.kepler_xy(V.VENUS, d)


def closing_year(el, y0, lo, hi):
    """Years until the path, started in year y0, first runs into its own beginning."""
    head = seen(el, y0 + np.linspace(0, 0.6, 600))
    ys = np.linspace(lo, hi, 3000)
    d = np.linalg.norm(seen(el, y0 + ys)[:, None] - head[None], axis=2).min(1)
    return float(ys[np.nonzero(d < 0.02)[0][0]])


PLANETS = {   # elements, first year, last year, line colour, line width
    "earth": (V.EARTH, 0.0, closing_year(V.EARTH, 0, 7.8, 8.2), (0.36, 0.68, 1.00), 3),
    "mercury": (MER, 8.0, 8.0 + closing_year(MER, 8, 5.3, 5.8), (1.00, 0.74, 0.38), 2),
    "jupiter": (JUP, 5.0, 5.0 + closing_year(JUP, 5, 11.2, 12.6), (1.00, 0.42, 0.30), 3),
    "saturn": (SAT, 5.0, 5.0 + closing_year(SAT, 5, 28.0, 30.2), (0.86, 0.80, 1.00), 2),
}
INNER = ("earth", "mercury")
Y_LAST = PLANETS["saturn"][2]
CLOCK = PchipInterpolator([0.0, 1.2, T_EAR, T_MER, T_JUP, T_SAT],
                          [0.40, 1.15] + [PLANETS[k][2] for k in ("earth", "mercury", "jupiter", "saturn")])


def year_at(t):
    return float(CLOCK(np.clip(t, 0, T_SAT)))


def scale_at(t):
    for (t0, s0), (t1, s1) in zip(ZOOM[:-1], ZOOM[1:]):
        if t <= t1:
            return s0 * (s1 / s0) ** V.ease_io((t - t0) / (t1 - t0))
    return ZOOM[-1][1]


def main():
    t0w = time.time()
    paths, loops = {}, {}
    for name, (el, y0, y1, _, _) in PLANETS.items():
        ys = np.linspace(y0, y1, int((y1 - y0) * (300 if name == "mercury" else 150)) + 1)
        p = seen(el, ys)
        paths[name] = (ys, p)
        r = np.hypot(*p.T)
        k = np.nonzero((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]))[0] + 1        # closest = middle of a loop
        loops[name] = ys[k]
        print(f"{name}: {len(k)} loops in {y1 - y0:.2f} years, {r.min():.2f}-{r.max():.2f} AU")

    earth = V.Body("Earth.jpg", 1.0, 0.06, base_r=360)
    sun = V.Body("Sun.jpg", 1.5, 0.25, base_r=200)
    venus = V.Body("Venus.jpg", 1.0, 0.06, base_r=320)
    mercury = V.Body("Mercury.jpg", 1.0, 0.06, base_r=200)
    jup = V.Body("Jupiter.jpg", 1.0, 0.06, base_r=360)
    sat = Ringed("Saturn.jpg")

    srng = np.random.default_rng(8)
    space = np.zeros((H, W), np.float32)
    for x_, y_, v_ in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space[int(y_), int(x_)] += min(v_, 0.5)
    space = (space + cv2.GaussianBlur(space, (0, 0), 1.2))[..., None] * np.float32([0.85, 0.9, 1.0])

    def scr(p, s):
        p = np.asarray(p)
        return np.stack([C[0] + p[..., 0] * s, C[1] - p[..., 1] * s], -1)

    def stroke(pts, width):
        m = np.zeros((H, W), np.uint8)
        if len(pts) > 1:
            q = np.clip(pts, -20000, 20000)
            cv2.polylines(m, [np.round(q * 16).astype(np.int32)], False, 255, width, cv2.LINE_AA, shift=4)
        return m.astype(np.float32) / 255

    def glow(m, sig):
        small = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(small, (0, 0), sig / 4), (W, H), interpolation=cv2.INTER_LINEAR)

    def paste(lay, la, rgb, al, pos, w):
        s = rgb.shape[0]
        x0, y0 = int(round(pos[0])) - s // 2, int(round(pos[1])) - s // 2
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if xa >= xb or ya >= yb:
            return
        sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        a = al[sl][..., None] * w
        lay[ya:yb, xa:xb] += rgb[sl] * a
        la[ya:yb, xa:xb] += a

    def sprite(out, rgb, al, pos_fn, t, alpha=1.0, n=8):
        """Premultiplied motion blur over half a frame."""
        if alpha <= 0.01:
            return out
        lay, la = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
        for k in range(n):
            paste(lay, la, rgb, al, pos_fn(t - k / n / FPS * 0.5), alpha / n)
        return out * (1 - la) + lay

    # text
    TL = V.text_layer
    grey = (0.82, 0.82, 0.82)
    hook = TL([("What if Venus stood still?", 66, (1, 1, 1))])
    t_e = TL([("Earth would draw a flower", 58, PLANETS["earth"][3]), ("in 8 years", 42, grey)])
    t_m = TL([("Mercury adds 14 loops", 58, PLANETS["mercury"][3])])
    t_j = TL([("then Jupiter", 58, PLANETS["jupiter"][3])])
    t_s = TL([("and Saturn", 58, PLANETS["saturn"][3])])
    rev = TL([("the planets, seen from Venus", 58, (1, 1, 1)),
              ("and from Earth, Venus draws", 40, grey), ("the very same flower", 40, grey)])
    credit = TL([("real orbits, paths to scale, planets not  ·  photos: NASA / ESA", 26, (0.55, 0.55, 0.55))], 60)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 46)
    cache = {}

    def label(txt):
        if txt not in cache:
            im = Image.new("L", (240, 70), 0)
            dr = ImageDraw.Draw(im)
            bb = dr.textbbox((0, 0), txt, font=font)
            dr.text(((240 - bb[2] + bb[0]) / 2 - bb[0], (70 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=font, fill=255)
            cache[txt] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[txt]

    def band(t, a, b, d=0.25):
        return float(SM((t - a) / d)) * (1 - float(SM((t - b + d) / d)))

    # keep the lines out from under the text
    clear_top = (0.12 + 0.88 * SM((np.arange(H) - 290) / 130))[:, None, None].astype(np.float32)

    sun_circle = -V.kepler_xy(V.VENUS, D0 + np.linspace(0, V.VENUS[4], 721))

    def scene(t):
        s, y = scale_at(t), year_at(t)
        out = space.copy()
        fade = 1 - float(SM((t - T_DIVE - 0.2) / 0.6))            # lines go as we dive back in
        # the Sun goes round too: a faint circle
        m = stroke(scr(sun_circle, s), 1)
        out += m[..., None] * np.float32([1.0, 0.75, 0.3]) * 0.35
        for name, (el, y0, yrs, col, width) in PLANETS.items():
            ys, p = paths[name]
            yy = min(y, yrs)
            if yy <= y0:
                continue
            n = int(np.searchsorted(ys, yy))
            pts = scr(np.concatenate([p[:n], seen(el, [yy])]), s)
            if np.all(np.abs(pts - C).max(1) > 1400) or fade <= 0.01:
                continue
            col = np.float32(col)
            k = 1.0 if name not in INNER else float(np.clip((s - 44.5) / (255 - 44.5), 0, 1))
            m = stroke(pts, width if k > 0.35 else 1)               # a small flower needs thinner lines
            # the newest stretch is hotter, so the eye can follow the pen
            drawing = 1 - float(SM((y - yrs + 0.05) / 0.05)) if yrs < Y_LAST else 1 - float(SM((t - T_SAT) / 0.4))
            n_tail = int(150 * (0.35 if name in INNER else 0.9))
            tail = sum(stroke(pts[-max(int(n_tail * q), 2):], width + w_) * 0.25
                       for q, w_ in ((1.0, 0), (0.75, 1), (0.5, 1), (0.25, 2))) * drawing
            line = m * 0.78 + glow(m, 10) * (0.12 + 0.78 * k)
            hot = tail * 0.8 + glow(tail, 14) * 1.3
            out += (line[..., None] * col + hot[..., None] * (0.5 * col + 0.5)) * fade * clear_top
        # the Sun and the inner planets leave once their paths are done (they would only blur)
        f = (s / 255) ** 0.5
        a_sun = 1 - float(SM((t - T_EAR) / 0.5))
        if a_sun > 0.01:
            rs = 40 * f
            rgb, disc, d = sun.at(rs)
            halo = rgb.max(2) * (1 - SM((d - rs) / (rs * 0.48)))
            al = np.clip(np.maximum(disc, halo), 0, 1)
            out = sprite(out, rgb, al, lambda q: scr(-V.kepler_xy(V.VENUS, D0 + year_at(q) * YEAR), scale_at(q)), t,
                         a_sun * (1 - 0.65 * float(SM((t - 1.6) / 1.0))))     # dimmed: follow Earth, not the Sun
        a_e = 1 - float(SM((t - T_EAR - 0.1) / 0.5))
        rgb, disc, _ = earth.at(27 * f)
        out = sprite(out, rgb, disc,
                     lambda q: scr(seen(V.EARTH, min(year_at(q), PLANETS["earth"][2])), scale_at(q)), t, a_e)
        a_m = float(SM((t - T_EAR) / 0.3)) * (1 - float(SM((t - T_MER) / 0.35)))
        rgb, disc, _ = mercury.at(17 * f)
        out = sprite(out, rgb, disc,
                     lambda q: scr(seen(MER, min(year_at(q), PLANETS["mercury"][2])), scale_at(q)), t, a_m)
        if t > T_OUT - 0.1:
            rgb, disc, _ = jup.at(34)
            out = sprite(out, rgb, disc,
                         lambda q: scr(seen(JUP, min(year_at(q), PLANETS["jupiter"][2])), scale_at(q)), t, fade)
            rgb, al = sat.at(62)
            out = sprite(out, rgb, al, lambda q: scr(seen(SAT, year_at(q)), scale_at(q)), t, fade)
        # Venus, pinned
        rgb, disc, _ = venus.at(56 * (s / 255) ** 0.75)
        out = sprite(out, rgb, disc, lambda q: C, t, n=1)
        return out, y

    frame0 = None

    def frame_at(i):
        nonlocal frame0
        t = i / FPS
        out, y = scene(t)
        if t > T_END - 0.45:                                        # loop: melt into frame 0
            if frame0 is None:
                frame0 = scene(0.0)[0]
            x = float(SM((t - T_END + 0.45) / 0.42))
            out = out * (1 - x) + frame0 * x
        a_hook = max(1 - float(SM((t - 2.5) / 0.25)), float(SM((t - T_END + 0.45) / 0.35)))
        V.composite(out, hook, a_hook, 190)
        V.composite(out, t_e, band(t, 2.7, T_EAR + 0.1), 165)
        V.composite(out, t_m, band(t, T_EAR + 0.15, T_OUT + 0.1), 190)
        V.composite(out, t_j, band(t, T_OUT + 0.15, T_JUP + 0.1), 190)
        V.composite(out, t_s, band(t, T_JUP + 0.2, T_SAT - 0.05), 190)
        a_rev = band(t, T_SAT, T_DIVE + 0.25)
        V.composite(out, rev, a_rev, 150)
        V.composite(out, credit, a_rev, 1800)
        yr = (START + dt.timedelta(days=int(y * YEAR))).year if t < T_DIVE + 0.4 else START.year
        a_yr = max(1 - float(SM((t - T_DIVE) / 0.25)), float(SM((t - T_END + 0.45) / 0.35))) * 0.75
        lab = label(str(yr)) * a_yr
        reg = out[1660:1730, 420:660]
        reg[:] = reg * (1 - lab) + lab
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    key_t = [0.0, 1.2, 3.0, 4.6, T_EAR - 0.1, 7.3, T_MER - 0.1, T_JUP - 0.1, T_JUP + 1.0, T_SAT + 0.7, 14.4, T_END - 0.04]

    def sheet(frames, name):
        ims = [cv2.resize(f, (240, 427), interpolation=cv2.INTER_AREA) for f in frames]
        cv2.imwrite(str(HERE / name), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))

    if "--stills" in sys.argv:
        sheet([frame_at(int(k * FPS)) for k in key_t], "preview_stills.png")
        for k, nm in ((0.0, "a"), (T_MER - 0.1, "b"), (T_SAT + 0.7, "c")):
            cv2.imwrite(str(HERE / f"preview_{nm}.png"), cv2.cvtColor(frame_at(int(k * FPS)), cv2.COLOR_RGB2BGR))
        print(f"stills in {time.time() - t0w:.0f}s")
        return

    # ------------------------------------------------------------------ audio
    # marimba: the pen's distance from Venus is the pitch (closer = higher), one planet at a time
    ns = int(T_END * SR)
    events = []
    for name, ta, tb, rate in (("earth", 0.0, T_EAR, 14), ("mercury", T_EAR, T_MER, 16),
                               ("jupiter", T_MER + 0.2, T_JUP, 16), ("saturn", T_JUP + 0.1, T_SAT, 24)):
        r = np.hypot(*paths[name][1].T)
        for t in np.arange(ta, tb, 1 / rate):
            p = seen(PLANETS[name][0], year_at(t))
            L = 0.27 + 1.46 * (np.hypot(*p) - r.min()) / (r.max() - r.min())
            events.append((t, float(L), float(np.clip(p[0] / r.max(), -1, 1)), rate))
    grid = np.linspace(0, T_SAT, 4001)
    g_y = np.array([year_at(t) for t in grid])
    bells = [(float(np.interp(y, g_y, grid)), 0.0) for y in loops["earth"] if y > g_y[0]]
    bells += [(T_MER, 0.0), (T_JUP, -0.3), (T_SAT, 0.3)]
    mix = V.synth_lines(events, bells, (T_OUT - 0.1, T_OUT + 0.9), ns)
    mix += V.synth_lines([], [], (T_JUP - 0.1, T_JUP + 1.0), ns)
    mix += V.synth_lines([], [], (T_DIVE, T_END - 0.4), ns)
    rng = np.random.default_rng(1)
    for j, m in enumerate((62, 69, 74, 78, 81)):                   # the chord when Saturn closes
        sig = V.mallet(note(m), 1.8, rng)
        i0 = int((T_SAT + 0.06 * j) * SR)
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.11
    mix += synth_pad(ns, T_SAT, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "venus_stands_still_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "venus_stands_still_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    keys, thumbs = {int(k * FPS) for k in key_t}, []
    for i in range(int(round(T_END * FPS))):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    if PREVIEW:
        sheet(thumbs, "preview_sheet.png")
    final = HERE / ("preview.mp4" if PREVIEW else "venus_stands_still_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
