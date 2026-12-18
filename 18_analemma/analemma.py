"""
18 · What if you photographed the Sun at noon, every day for a year?

Where the Sun stands at 12:00 by the clock (IST in New Delhi, EST in Ottawa), every day of 2027,
from the JPL DE421 ephemeris (skyfield). Looking south; angles on screen are true (one scale for
height and width). The dots draw a figure 8, the analemma. Then Ottawa's 8 joins Delhi's: the
further north, the lower it sits.

    python analemma.py --stills    # a few frames only
    python analemma.py --preview   # contact sheet + half-res video (with sound)
    python analemma.py             # full render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from skyfield.api import load, wgs84

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
import venus as V  # noqa: E402  text, synth
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep
HORIZON = 1690.0
S = 15.5                                   # px per degree, both ways

T_SNAP = 1.75                              # the morning Sun climbs; click at noon
T_DRAW, T_DONE = 2.1, 9.4
T_CMP, T_END = 11.2, 15.0
NDAYS = 365

# ----------------------------------------------------------------------------- the Sun at noon
ts = load.timescale()
eph = load(str(HERE / "de421.bsp"))
PLACES = {   # name, lat, lon, UTC hour of 12:00 local standard time, screen x of due south
    "delhi": ("New Delhi", 28.61, 77.21, 6.5),
    "ottawa": ("Ottawa", 45.42, -75.70, 17.0),
}
DAYS = np.arange(NDAYS + 1)                 # day 365 = 1 Jan 2028, for smooth motion at the end
SUN = {}
for key, (_, lat, lon, uh) in PLACES.items():
    t = ts.utc(2027, 1, 1 + DAYS, uh)
    alt, az, _ = (eph["earth"] + wgs84.latlon(lat, lon)).at(t).observe(eph["sun"]).apparent().altaz()
    SUN[key] = np.stack([(az.degrees - 180) * np.cos(alt.radians), alt.degrees], -1)   # deg east(-)/west(+), alt
    print(f"{key}: altitude {alt.degrees[:NDAYS].min():.1f}-{alt.degrees[:NDAYS].max():.1f} deg")

# 1 Jan 2027 in New Delhi, 10:40 to 12:00 IST: the Sun climbing before the first photo
_t = ts.utc(2027, 1, 1, np.linspace(5.17, 6.5, 200))
_alt, _az, _ = (eph["earth"] + wgs84.latlon(28.61, 77.21)).at(_t).observe(eph["sun"]).apparent().altaz()
MORNING = np.stack([(_az.degrees - 180) * np.cos(_alt.radians), _alt.degrees], -1)

CLOCK = PchipInterpolator([T_DRAW, T_DRAW + 1.0, T_DONE - 0.7, T_DONE], [0, 8, NDAYS - 8, NDAYS - 1])
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
MSTART = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])


def day_at(t):
    return float(np.clip(CLOCK(np.clip(t, T_DRAW, T_DONE)), 0, NDAYS - 1)) if t > T_DRAW else 0.0


def south_x(t):
    """Screen x of due south for each place: Delhi alone in the middle, then side by side."""
    x = float(V.ease_io(np.clip((t - T_CMP + 0.9) / 1.0, 0, 1))) * (1 - float(SM((t - T_END + 0.5) / 0.45)))
    return {"delhi": 610 - 290 * x, "ottawa": 1460 - 600 * x}


def scr(p, sx):
    p = np.asarray(p)
    return np.stack([sx + p[..., 0] * S, HORIZON - p[..., 1] * S], -1)


def main():
    t0w = time.time()
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    # sky: deep blue overhead to a pale glow at the horizon
    v = np.clip((HORIZON - yy) / HORIZON, 0, 1)[..., None]
    sky = (np.float32([0.30, 0.45, 0.70]) * (1 - v) ** 2.2 + np.float32([0.02, 0.05, 0.14]) * v) * 0.85
    # ground: low hills with a few trees, the same spot every day
    rng = np.random.default_rng(18)
    xs = np.arange(W, dtype=np.float32)
    ridge = HORIZON + 6 * np.sin(xs / 140 + 1.0) + 4 * np.sin(xs / 53 + 2.0)
    ground = (yy >= ridge[None, :]).astype(np.float32)
    for tx in rng.choice(np.r_[40:330, 860:1060], 6, replace=False):
        h = rng.uniform(40, 90)
        crown = ((xx - tx) / (h * 0.35)) ** 2 + ((yy - (HORIZON - h * 0.75)) / (h * 0.45)) ** 2 < 1
        trunk = (np.abs(xx - tx) < 3) & (yy > HORIZON - h * 0.4) & (yy < HORIZON + 5)
        ground = np.maximum(ground, (crown | trunk).astype(np.float32))
    ground = cv2.GaussianBlur(ground, (0, 0), 0.8)[..., None]
    soil = np.float32([0.015, 0.02, 0.03])

    def glow(m, sig):
        small = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(small, (0, 0), sig / 4), (W, H), interpolation=cv2.INTER_LINEAR)

    TL = V.text_layer
    grey = (0.85, 0.85, 0.85)
    GOLD = (1.0, 0.85, 0.5)
    hook = TL([("What if you photographed the Sun", 54, (1, 1, 1)), ("at noon, every day for a year?", 54, (1, 1, 1))])
    t_same = TL([("same spot, 12:00 by the clock", 50, (1, 1, 1)), ("New Delhi, 2027", 40, grey)])
    t_done = TL([("it draws a figure 8", 60, GOLD),
                 ("Earth's tilt makes it tall,", 40, grey), ("its oval orbit makes one loop bigger", 40, grey)])
    t_cmp = TL([("further north, lower in the sky", 54, (1, 1, 1)),
                ("try it in 2027, once a week", 40, grey)])
    credit = TL([("Sun positions: NASA JPL ephemeris  ·  looking south, true angles", 25, (0.6, 0.6, 0.6))], 60)
    fonts = {k: ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", k) for k in (30, 40, 46)}
    cache = {}

    def label(txt, size=46, w=520):
        key = (txt, size)
        if key not in cache:
            im = Image.new("L", (w, 70), 0)
            dr = ImageDraw.Draw(im)
            bb = dr.textbbox((0, 0), txt, font=fonts[size])
            dr.text(((w - bb[2] + bb[0]) / 2 - bb[0], (70 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=fonts[size], fill=255)
            cache[key] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[key]

    def put(out, lab, cx, cy, a, col=(1, 1, 1)):
        if a <= 0.01:
            return
        h, w = lab.shape[:2]
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
        xa, xb = max(x0, 0), min(x0 + w, W)
        if xa >= xb:
            return
        reg = out[y0:y0 + h, xa:xb]
        lab = lab[:, xa - x0:xb - x0] * a
        reg[:] = reg * (1 - lab) + lab * np.float32(col)

    def band(t, a, b, d=0.25):
        return float(SM((t - a) / d)) * (1 - float(SM((t - b + d) / d)))

    def sun_layer(points, sizes, bright):
        """Little suns: a hot core and a soft halo, drawn at 4x subpixel precision."""
        core = np.zeros((H, W), np.float32)
        for (x, y), r, b in zip(points, sizes, bright):
            if -50 < x < W + 50:
                cv2.circle(core, (int(round(x * 4)), int(round(y * 4))), int(r * 4), float(b), -1, cv2.LINE_AA, shift=2)
        return core

    def scene(t):
        sx = south_x(t)
        d = day_at(t)
        n = int(d)
        out = sky.copy()
        lum = np.zeros((H, W), np.float32)
        for key in ("delhi", "ottawa"):
            a_place = 1.0 if key == "delhi" else float(SM((t - T_CMP + 0.9) / 0.6))
            if a_place <= 0.01:
                continue
            nn = n if key == "delhi" else NDAYS - 1
            pts = scr(SUN[key][:nn + 1], sx[key])
            ages = (d - np.arange(nn + 1)) if key == "delhi" else np.full(nn + 1, 99.0)
            if key == "delhi" and t < T_SNAP:
                pts = pts[:0]
            core = sun_layer(pts, np.full(len(pts), 4.2), 0.75 + 0.9 * np.exp(-ages / 6))   # the Sun's true size
            lum += (core * 1.2 + glow(core, 5) * 0.55) * a_place
            # the Sun itself, between today's and tomorrow's noon
            if key == "delhi" and t < T_DONE + 0.4:
                f = d - n
                p = scr(SUN[key][n] * (1 - f) + SUN[key][min(n + 1, NDAYS)] * f, sx[key])
                if t < T_SNAP:
                    q = float(V.ease_io(np.clip(t / T_SNAP, 0, 1)) * 0.75 + 0.25 * np.clip(t / T_SNAP, 0, 1))
                    p = scr(MORNING[int(round(q * (len(MORNING) - 1)))], sx[key])
                s = sun_layer([p], [16], [1.0])
                lum += (s * 1.5 + glow(s, 14) * 2.2 + glow(s, 60) * 1.4) * (1 - float(SM((t - T_DONE) / 0.4)))
            # due south, and the name once there are two
            put(out, label("S", 40, 120), sx[key], HORIZON + 60, 0.6 * a_place, (0.8, 0.8, 0.8))
            a_name = float(SM((t - T_CMP + 0.5) / 0.4)) * (1 - float(SM((t - T_END + 0.6) / 0.3)))
            name = PLACES[key][0]
            top = scr(SUN[key][int(np.argmax(SUN[key][:NDAYS, 1]))], sx[key])
            put(out, label(name, 40, 360), sx[key], top[1] - 60, a_name * a_place, GOLD)
        out += lum[..., None] * np.float32([1.0, 0.93, 0.78])
        flash = np.exp(-max(t - T_SNAP, 0) / 0.12) * (t >= T_SNAP) + np.exp(-max(T_END - 0.0 - t, 0) * 99) * 0
        out += flash * 0.55
        out = out * (1 - ground) + soil * ground
        return out

    frame0 = None

    def frame_at(i):
        nonlocal frame0
        t = i / FPS
        out = scene(t)
        if t > T_END - 0.45:
            if frame0 is None:
                frame0 = scene(0.0)
            x = float(SM((t - T_END + 0.45) / 0.42))
            out = out * (1 - x) + frame0 * x
        a_hook = max(1 - float(SM((t - T_DRAW - 0.3) / 0.3)), float(SM((t - T_END + 0.45) / 0.35)))
        V.composite(out, hook, a_hook, 150)
        V.composite(out, t_same, band(t, T_DRAW + 0.3, T_DONE - 0.1), 150)
        V.composite(out, t_done, band(t, T_DONE, T_CMP - 0.6), 150)
        V.composite(out, t_cmp, band(t, T_CMP - 0.4, T_END - 0.35), 130)
        V.composite(out, credit, band(t, T_DRAW, T_END - 0.35), 1840)
        d = day_at(t)
        m = int(np.searchsorted(MSTART, d, "right")) - 1
        a_m = band(t, T_DRAW + 0.2, T_DONE + 0.3)
        put(out, label(MONTHS[m], 46, 520), 540, 1790 - 40, a_m * 0.85, (0.9, 0.9, 0.9))
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    key_t = [0.0, 1.5, 2.6, 4.0, 5.5, 7.0, 8.5, 9.8, 10.8, 12.0, 13.5, T_END - 0.04]

    def sheet(frames, name):
        ims = [cv2.resize(f, (240, 427), interpolation=cv2.INTER_AREA) for f in frames]
        cv2.imwrite(str(HERE / name), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))

    if "--stills" in sys.argv:
        sheet([frame_at(int(k * FPS)) for k in key_t], "preview_stills.png")
        for k, nm in ((9.8, "a"), (13.0, "b")):
            cv2.imwrite(str(HERE / f"preview_{nm}.png"), cv2.cvtColor(frame_at(int(k * FPS)), cv2.COLOR_RGB2BGR))
        print(f"stills in {time.time() - t0w:.0f}s")
        return

    # ------------------------------------------------------------------ audio
    # a marimba note every third day: the higher the Sun, the higher the note
    ns = int(T_END * SR)
    alt = SUN["delhi"][:NDAYS, 1]
    g_t = np.linspace(T_DRAW, T_DONE, 4000)
    g_d = np.array([day_at(x) for x in g_t])
    events = []
    for dd in range(0, NDAYS, 3):
        tn = float(np.interp(dd, g_d, g_t))
        L = 1.73 - 1.46 * (alt[dd] - alt.min()) / (alt.max() - alt.min())
        events.append((tn, float(L), float(np.clip(SUN["delhi"][dd, 0] / 6 + 0.8, -1, 1)), 16))
    mix = V.synth_lines(events, [(0.02, 0.0), (T_DONE, 0.0)], (T_CMP - 1.0, T_CMP), ns)
    # camera shutter at noon on day one: two clicks of filtered noise
    rng_c = np.random.default_rng(7)
    for dt_, g in ((0.0, 0.5), (0.055, 0.35)):
        L = int(0.03 * SR)
        nz = rng_c.standard_normal(L) * np.exp(-np.arange(L) / (0.006 * SR))
        nz = np.convolve(nz, np.ones(3) / 3, "same")
        i0 = int((T_SNAP + dt_) * SR)
        mix[i0:i0 + L] += nz[:, None] * g
    rng = np.random.default_rng(4)
    for j, m_ in enumerate((50, 57, 62)):                            # soft chord under the hook
        sig = V.mallet(note(m_ + 12), 2.4, rng)
        i0 = int((0.02 + 0.08 * j) * SR)
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.07
    for j, m_ in enumerate((62, 69, 74, 78, 81)):                    # the 8 closes
        sig = V.mallet(note(m_), 1.8, rng)
        i0 = int((T_DONE + 0.06 * j) * SR)
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.11
    mix += synth_pad(ns, T_DONE, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "analemma_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "analemma_reel_silent.mp4")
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
    final = HERE / ("preview.mp4" if PREVIEW else "analemma_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
