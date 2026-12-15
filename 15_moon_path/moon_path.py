"""
15 · What if Earth sped up?

Seen from a still Earth, the Moon goes round in circles. Then Earth is sped up from 0 to its real
30 km/s along its real orbit: the circles stretch into loops, the loops vanish (once Earth is
faster than the Moon's 1 km/s), and the path becomes waves, then almost a straight line. The
camera pulls back to the whole year: around the Sun the Moon's path never loops at all.

Distances and speeds are real (Earth 1 AU, 365.256 d; Moon 384,400 km, 27.32 d sidereal, its
orbit drawn as a circle in Earth's orbital plane). Earth and Moon discs are enlarged.

    python moon_path.py --stills    # a few frames only
    python moon_path.py --preview   # contact sheet + half-res video (with sound)
    python moon_path.py             # full render
"""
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
import venus as V  # noqa: E402  sprites, text, synth
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
DAY = None                                    # series tag "What if…?  Day N" in the corner; off for now
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep
C = np.array([540.0, 1010.0])
YEAR, MONTH = 365.256, 27.3217
RM = 384400 / 149597870.7                    # Moon's distance, AU
V_E, V_M = 29.78, 1.022                       # km/s
K_REAL = (1 / YEAR) / (RM / MONTH)            # Earth's speed / Moon's speed around Earth, ~29

# ----------------------------------------------------------------------------- timeline (s)
T_B, T_C = 2.6, 8.0          # Earth starts moving; at full speed, camera pulls back
T_FULL = 11.6                # one whole year drawn: the path closes round the Sun
T_DIVE, T_END = 13.0, 14.2
B_ZOOM = 2.6                 # pull back a little while the loops form, so a chain of them fits
S_NEAR, S_FAR = 230 / RM, 430.0              # px per AU: Moon's orbit 230 px / Earth's orbit 430 px
TAU0 = -20.0                                  # the path starts before frame 0, so an arc is there

# Earth's speed as a fraction of the real one: still, then up through the Moon's speed, then real
K_KNOTS = ([0.0, T_B, 3.6, 5.0, 6.4, 7.3, T_C, T_END], [0, 0, 0.25, 0.6, 1.0, 3.5, K_REAL, K_REAL])
FRAC = PchipInterpolator(K_KNOTS[0], np.array(K_KNOTS[1]) / K_REAL)

# fine time grid: clock (days), Earth's orbital progress (days of real motion)
TG = np.linspace(0, T_FULL, 40001)


def build_clock(tau_full):
    tau = PchipInterpolator([0.0, T_B, T_C, T_FULL], [-6.0, 19.0, 19.0 + 3.6 * MONTH, tau_full])(TG)
    f = np.clip(FRAC(TG), 0, 1)
    u = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(tau))])
    return tau, u


lo, hi = 150.0, 900.0
for _ in range(60):                          # the year must close exactly: u(T_FULL) = 1 year
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if build_clock(mid)[1][-1] < YEAR else (lo, mid)
TAU_G, U_G = build_clock(0.5 * (lo + hi))
PHI0 = np.radians(200.0)                     # Moon's angle around Earth at tau = 0


def earth_xy(u):
    a = -np.pi / 2 + 2 * np.pi * np.asarray(u) / YEAR      # starts below the Sun, moving right
    return np.stack([np.cos(a), np.sin(a)], -1)


def moon_rel(tau):
    a = PHI0 + 2 * np.pi * np.asarray(tau) / MONTH
    return RM * np.stack([np.cos(a), np.sin(a)], -1)


# the path: before frame 0 Earth was still too
TAU_PRE = np.linspace(TAU0, TAU_G[0], 400, endpoint=False)
PATH_T = np.concatenate([np.full(len(TAU_PRE), -1.0), TG])            # animation time of each point
PATH = np.concatenate([earth_xy(np.zeros(len(TAU_PRE))) + moon_rel(TAU_PRE),
                       earth_xy(U_G) + moon_rel(TAU_G)])


def clock(t):
    t = float(np.clip(t, 0, T_FULL))
    return float(np.interp(t, TG, TAU_G)), float(np.interp(t, TG, U_G))


def camera(t):
    """(scale px/AU, centre in AU, screen anchor). Earth sits at anchor + S_FAR*g*(its orbit position)."""
    s_b = S_NEAR / B_ZOOM
    b = float(V.ease_io(np.clip((t - T_B - 0.2) / 2.2, 0, 1)))       # Earth slides right, trail to the left
    if t <= T_C:
        g, s = 0.0, S_NEAR * (1 / B_ZOOM) ** float(V.ease_io(np.clip((t - T_B - 0.2) / 2.8, 0, 1)))
    elif t <= T_DIVE:
        x = V.ease_io(np.clip((t - T_C) / (T_FULL - T_C + 0.3), 0, 1))
        s, g = s_b * (S_FAR / s_b) ** x, x
        b *= 1 - x
    else:
        x = V.ease_io(np.clip((t - T_DIVE) / (T_END - T_DIVE - 0.05), 0, 1))
        s, g, b = S_FAR * (S_NEAR / S_FAR) ** x, 1 - x, 0.0
    e = earth_xy(clock(t)[1])
    return s, e * (1 - S_FAR * g / s), C + np.array([230.0 * b, 0.0])


def main():
    t0w = time.time()
    loops_gone = float(np.interp(1.0, np.array(K_KNOTS[1][1:6]), np.array(K_KNOTS[0][1:6])))
    v = np.diff(PATH, axis=0)
    back = PATH[:-1, 0] * v[:, 1] - PATH[:-1, 1] * v[:, 0]       # angular motion round the Sun
    print(f"K_REAL {K_REAL:.1f}, year closes at tau {TAU_G[-1]:.0f} d, loops vanish at {loops_gone:.2f}s; "
          f"after Earth reaches full speed the Moon goes backwards round the Sun: "
          f"{bool((back[PATH_T[1:] >= T_C] < 0).any())}")

    earth = V.Body("Earth.jpg", 1.0, 0.06, base_r=360)
    sun = V.Body("Sun.jpg", 1.5, 0.25, base_r=200)
    moon = V.Body("moon/fullmoon.jpg", 1.0, 0.08, base_r=300)

    srng = np.random.default_rng(15)
    space = np.zeros((H, W), np.float32)
    for x_, y_, v_ in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space[int(y_), int(x_)] += min(v_, 0.5)
    space = (space + cv2.GaussianBlur(space, (0, 0), 1.2))[..., None] * np.float32([0.85, 0.9, 1.0])

    def scr(p, cam):
        s, c, a = cam
        p = np.asarray(p)
        return np.stack([a[0] + (p[..., 0] - c[0]) * s, a[1] - (p[..., 1] - c[1]) * s], -1)

    def stroke(pts, width):
        m = np.zeros((H, W), np.uint8)
        if len(pts) > 1:
            q = np.clip(pts, -4e6, 4e6)
            ins = (q[:, 0] > -300) & (q[:, 0] < W + 300) & (q[:, 1] > -300) & (q[:, 1] < H + 300)
            keep = ins.copy()
            keep[1:] |= ins[:-1]
            keep[:-1] |= ins[1:]
            idx = np.nonzero(keep)[0]
            if len(idx) > 1:
                runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
                cv2.polylines(m, [np.round(q[r] * 16).astype(np.int32) for r in runs if len(r) > 1],
                              False, 255, width, cv2.LINE_AA, shift=4)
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
        if alpha <= 0.01:
            return out
        lay, la = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 1), np.float32)
        for k in range(n):
            paste(lay, la, rgb, al, pos_fn(t - k / n / FPS * 0.5), alpha / n)
        return out * (1 - la) + lay

    TL = V.text_layer
    grey = (0.82, 0.82, 0.82)
    MCOL = np.float32([0.95, 0.90, 0.78])
    hook = TL([("What if Earth sped up?", 66, (1, 1, 1)), ("would the Moon go backwards?", 44, grey)])
    tag_im = Image.new("RGBA", (W, 60), (0, 0, 0, 0))
    ImageDraw.Draw(tag_im).text((60, 8), f"What if…?  Day {DAY}", fill=(170, 170, 170, 255),
                                font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34))
    tag = (np.asarray(tag_im)[..., :3].astype(np.float32) / 255, np.asarray(tag_im)[..., 3].astype(np.float32) / 255)
    t_b = TL([("Now let Earth move", 58, (1, 1, 1)), ("the Moon goes 1 km/s around Earth", 40, grey)])
    rev = TL([("It never goes backwards", 58, tuple(MCOL)),
              ("Earth is 30 times faster,", 40, grey), ("so round the Sun the Moon", 40, grey),
              ("is always moving forward", 40, grey)])
    credit = TL([("real speeds and distances, Earth and Moon enlarged  ·  photos: NASA", 26,
                  (0.55, 0.55, 0.55))], 60)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 46)
    cache = {}

    def label(txt):
        if txt not in cache:
            im = Image.new("L", (600, 70), 0)
            dr = ImageDraw.Draw(im)
            bb = dr.textbbox((0, 0), txt, font=font)
            dr.text(((600 - bb[2] + bb[0]) / 2 - bb[0], (70 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=font, fill=255)
            cache[txt] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[txt]

    def band(t, a, b, d=0.25):
        return float(SM((t - a) / d)) * (1 - float(SM((t - b + d) / d)))

    clear_top = (0.15 + 0.85 * SM((np.arange(H) - 400) / 120))[:, None, None].astype(np.float32)

    def scene(t):
        cam = camera(t)
        s = cam[0]
        q = np.log(s / S_FAR) / np.log(S_NEAR / S_FAR)            # 1 near, 0 far
        out = space.copy()
        fade = 1 - float(SM((t - T_DIVE - 0.1) / 0.6))
        n = int(np.searchsorted(PATH_T, min(t, T_FULL), "right"))
        tau, u = clock(t)
        head = earth_xy(u) + moon_rel(tau)
        pts = scr(np.concatenate([PATH[:n], head[None]]), cam)
        width = 3 if q > 0.3 else 2
        m = stroke(pts, width)
        # the last 0.35 s of drawing is hotter, so the eye follows the pen
        drawing = 1 - float(SM((t - T_FULL) / 0.4))
        n_t = int(np.searchsorted(PATH_T, max(t - 0.35, -0.5)))
        tail = sum(stroke(pts[max(n - max(int((n - n_t) * qq), 2), 0):], width + w_) * 0.25
                   for qq, w_ in ((1.0, 0), (0.75, 1), (0.5, 1), (0.25, 2))) * drawing
        line = m * 0.8 + glow(m, 10) * (0.25 + 0.6 * q)
        hot = tail * 0.8 + glow(tail, 14) * 1.3
        out += (line[..., None] * MCOL + hot[..., None] * (0.5 * MCOL + 0.5)) * fade * clear_top
        # the Sun, once it can be seen
        rgb, disc, d = sun.at(30)
        halo = rgb.max(2) * (1 - SM((d - 30) / 14))
        out = sprite(out, rgb, np.clip(np.maximum(disc, halo), 0, 1), lambda x: scr((0.0, 0.0), camera(x)), t, n=1)
        # Moon, then Earth on top
        re, rm = 10 + 26 * q, 3 + 15 * q
        rgb, disc, _ = moon.at(rm)
        out = sprite(out, rgb, disc, lambda x: scr(earth_xy(clock(x)[1]) + moon_rel(clock(x)[0]), camera(x)), t,
                     float(np.clip(q * 3, 0, 1)))
        rgb, disc, _ = earth.at(re)
        out = sprite(out, rgb, disc, lambda x: scr(earth_xy(clock(x)[1]), camera(x)), t, n=4)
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
        a_hook = max(1 - float(SM((t - T_B + 0.1) / 0.25)), float(SM((t - T_END + 0.45) / 0.35)))
        if DAY:
            V.composite(out, tag, 1.0, 175)
        V.composite(out, hook, a_hook, 190)
        V.composite(out, t_b, band(t, T_B + 0.1, T_C + 0.1), 190)
        a_rev = band(t, T_C + 0.3, T_DIVE + 0.3)
        V.composite(out, rev, a_rev, 170)
        V.composite(out, credit, a_rev, 1800)
        kv = V_E * float(np.clip(FRAC(t), 0, 1)) if t < T_DIVE + 0.4 else 0.0
        kms = f"{kv:.1f}" if 0 < kv < 2.95 else f"{kv:.0f}"
        a_lab = max(1 - float(SM((t - T_DIVE) / 0.25)), float(SM((t - T_END + 0.45) / 0.35))) * 0.8
        lab = label(f"Earth: {kms} km/s") * a_lab
        reg = out[1660:1730, 240:840]
        reg[:] = reg * (1 - lab) + lab
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    key_t = [0.0, 1.3, 2.5, 3.8, 4.8, 5.8, 6.6, 7.4, 8.3, 9.3, 10.5, 12.0, 13.4, T_END - 0.04]

    def sheet(frames, name):
        ims = [cv2.resize(f, (240, 427), interpolation=cv2.INTER_AREA) for f in frames]
        cv2.imwrite(str(HERE / name), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))

    if "--stills" in sys.argv:
        sheet([frame_at(int(k * FPS)) for k in key_t], "preview_stills.png")
        print(f"stills in {time.time() - t0w:.0f}s")
        return

    # ------------------------------------------------------------------ audio
    # marimba follows the Moon round Earth: higher when it is on the Sun's side
    ns = int(T_END * SR)
    events = []
    for ta, tb, rate in ((0.0, T_C, 10), (T_C, T_FULL, 16)):
        for t in np.arange(ta, tb, 1 / rate):
            tau, _ = clock(t)
            a = PHI0 + 2 * np.pi * tau / MONTH
            events.append((t, float(1.0 - 0.72 * np.sin(a)), float(0.8 * np.cos(a)), rate))
    bells = [(loops_gone, 0.0), (T_FULL, 0.2)]
    mix = V.synth_lines(events, bells, (T_C, T_C + 2.0), ns)
    mix += V.synth_lines([], [], (T_DIVE, T_END - 0.4), ns)
    rng = np.random.default_rng(1)
    for j, m_ in enumerate((62, 69, 74, 78, 81)):                   # the chord when the year closes
        sig = V.mallet(note(m_), 1.8, rng)
        i0 = int((T_FULL + 0.06 * j) * SR)
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.11
    mix += synth_pad(ns, T_FULL, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "moon_path_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "moon_path_reel_silent.mp4")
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
    final = HERE / ("preview.mp4" if PREVIEW else "moon_path_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
