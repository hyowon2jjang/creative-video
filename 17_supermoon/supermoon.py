"""
17 · Christmas Eve supermoon (24 Dec 2026, 01:28 UTC, 356,738 km)

The Moon's path round Earth from Jan 2018 to Dec 2026, drawn in a frame where the Sun is held
still (straight down), so every full Moon happens at the top. Each full Moon leaves a dot; the
closer it is, the nearer the centre. Distances from the JPL DE421 ephemeris (skyfield), with the
differences in distance exaggerated so they can be seen. Then the 24 Dec Moon beside the year's
farthest (31 May, 406,135 km) at true relative size, and a card with when and where to look.

    python supermoon.py --stills    # a few frames only
    python supermoon.py --preview   # contact sheet + half-res video (with sound)
    python supermoon.py             # full render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from skyfield import almanac
from skyfield.api import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
import venus as V  # noqa: E402  sprites, text, synth
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep
C = np.array([540.0, 1000.0])
R0, K = 360.0, 0.0052                # px at 384,400 km; px per km of difference (exaggerated)
D_MEAN = 384400.0

# ----------------------------------------------------------------------------- timeline (s)
T_SHRINK, T_DRAW, T_LAST = 2.3, 3.3, 9.6
T_CMP, T_CARD, T_END = 10.6, 12.6, 15.6

# ----------------------------------------------------------------------------- ephemeris
ts = load.timescale()
eph = load(str(HERE / "de421.bsp"))
earth, moon_b, sun_b = eph["earth"], eph["moon"], eph["sun"]
t_fm, y_fm = almanac.find_discrete(ts.utc(2017, 12, 20), ts.utc(2026, 12, 25), almanac.moon_phases(eph))
FULL = [t for t, y in zip(t_fm, y_fm) if y == 2]
J0, J1 = FULL[0].tt, FULL[-1].tt                         # 2 Jan 2018 .. 24 Dec 2026
JD = np.linspace(J0 - 2.0, J1, 40000)
tt = ts.tt_jd(JD)
e_at = earth.at(tt)
mv = e_at.observe(moon_b).apparent()
sv = e_at.observe(sun_b).apparent()
_, m_lon, m_dist = mv.ecliptic_latlon()
_, s_lon, _ = sv.ecliptic_latlon()
ELONG = np.unwrap(np.radians(m_lon.degrees - s_lon.degrees))
DIST = m_dist.km
FD = np.array([earth.at(t).observe(moon_b).distance().km for t in FULL])
FJ = np.array([t.tt for t in FULL])
print(f"{len(FULL)} full Moons, last {FULL[-1].utc_strftime('%Y-%m-%d %H:%M')} UTC at {FD[-1]:,.0f} km; "
      f"closest before it: {FULL[int(np.argmin(FD[:-1]))].utc_strftime('%Y-%m-%d')} {FD[:-1].min():,.0f} km")


def to_xy(el, d):
    th = el - np.pi + np.pi / 2                            # full Moon (el = 180 deg) at the top
    r = R0 + K * (np.asarray(d) - D_MEAN)
    return np.stack([C[0] + r * np.cos(th), C[1] - r * np.sin(th)], -1)


PATH = to_xy(ELONG, DIST)
# clock: Julian date as a function of t; a slow first month, then faster and faster, then easing in
CLOCK = PchipInterpolator([T_DRAW, T_DRAW + 1.6, T_DRAW + 3.0, T_LAST - 0.8, T_LAST],
                          [J0, J0 + 31, J0 + 400, J1 - 120, J1])


def jd_at(t):
    if t <= T_DRAW:
        return J0
    return float(CLOCK(min(t, T_LAST)))


def main():
    t0w = time.time()
    moon = V.Body("moon/fullmoon.jpg", 1.0, 0.08, base_r=600)
    earth_s = V.Body("Earth.jpg", 1.0, 0.06, base_r=200)

    srng = np.random.default_rng(17)
    space = np.zeros((H, W), np.float32)
    for x_, y_, v_ in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space[int(y_), int(x_)] += min(v_, 0.5)
    space = (space + cv2.GaussianBlur(space, (0, 0), 1.2))[..., None] * np.float32([0.85, 0.9, 1.0])
    yy = np.arange(H, dtype=np.float32)[:, None, None]
    sun_glow = np.exp(-((yy - 1960) / 260) ** 2) * np.float32([1.0, 0.55, 0.2]) * 0.22

    def glow(m, sig):
        small = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(small, (0, 0), sig / 4), (W, H), interpolation=cv2.INTER_LINEAR)

    def paste(out, rgb, al, pos, alpha=1.0):
        s = rgb.shape[0]
        x0, y0 = int(round(pos[0])) - s // 2, int(round(pos[1])) - s // 2
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if xa >= xb or ya >= yb or alpha <= 0.01:
            return
        sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        a = al[sl][..., None] * alpha
        out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - a) + rgb[sl] * a

    # the path is drawn additively, one orbit chunk at a time, so overlaps build up
    acc = np.zeros((H, W), np.float32)
    acc_n = [0]

    def grow(n):
        if n < acc_n[0]:
            acc[:] = 0
            acc_n[0] = 0
        step = 160
        while acc_n[0] < n - 1:
            a, b = acc_n[0], min(acc_n[0] + step, n - 1)
            m = np.zeros((H, W), np.uint8)
            cv2.polylines(m, [np.round(PATH[a:b + 1] * 16).astype(np.int32)], False, 255, 1, cv2.LINE_AA, shift=4)
            acc[:] += m.astype(np.float32) / 255
            acc_n[0] = b

    TL = V.text_layer
    grey = (0.82, 0.82, 0.82)
    GOLD = (1.0, 0.86, 0.55)
    hook = TL([("Christmas Eve's full Moon", 62, (1, 1, 1)), ("is the closest since 2018", 62, GOLD)])
    t_dots = TL([("every full Moon since 2018", 54, (1, 1, 1)), ("closer to Earth = closer to the centre", 40, grey)])
    t_last = TL([("Dec 24: 356,738 km", 58, GOLD), ("the closest full Moon since Jan 2018", 40, grey)])
    t_cmp = TL([("14% wider, 30% brighter", 58, GOLD), ("than this year's farthest full Moon", 40, grey)])
    card = TL([("Christmas Eve supermoon", 60, GOLD),
               ("look northeast after sunset", 46, (1, 1, 1)),
               ("Dec 23 and Dec 24", 46, (1, 1, 1)),
               ("", 20, grey),
               ("full Moon: Dec 24, 6:58 am IST", 38, grey),
               ("Dec 23, 8:28 pm ET  ·  Dec 24, 01:28 UTC", 38, grey),
               ("next one this close: Feb 2028", 38, grey)], 560)
    credit = TL([("Moon distances: NASA JPL ephemeris, differences exaggerated  ·  photos: NASA", 25,
                  (0.55, 0.55, 0.55))], 60)
    font_s = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 34)
    font_b = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 46)
    cache = {}

    def label(txt, big=True, w=600):
        key = (txt, big)
        if key not in cache:
            im = Image.new("L", (w, 70), 0)
            dr = ImageDraw.Draw(im)
            f = font_b if big else font_s
            bb = dr.textbbox((0, 0), txt, font=f)
            dr.text(((w - bb[2] + bb[0]) / 2 - bb[0], (70 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=f, fill=255)
            cache[key] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[key]

    def put(out, lab, cx, cy, a, col=(1, 1, 1)):
        h, w = lab.shape[:2]
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
        reg = out[y0:y0 + h, x0:x0 + w]
        sh = cv2.GaussianBlur(lab, (0, 0), 6)[..., None] * a * 0.9          # dark halo, readable over lines
        reg[:] = reg * (1 - np.clip(sh * 1.6, 0, 1))
        lab = lab * a
        reg[:] = reg * (1 - lab) + lab * np.float32(col)

    def band(t, a, b, d=0.25):
        return float(SM((t - a) / d)) * (1 - float(SM((t - b + d) / d)))

    top_full = to_xy(np.pi, FD)                          # where each full Moon dot sits
    r_d = 5

    def scene(t):
        out = space.copy()
        a_dia = float(SM((t - T_SHRINK) / 0.6)) * (1 - float(SM((t - T_CMP + 0.3) / 0.5)))
        if a_dia > 0.01:
            out += sun_glow * a_dia
            jd = jd_at(t)
            n = int(np.searchsorted(JD, jd))
            grow(n)
            line = 1 - np.exp(-acc * 0.55)
            hot = np.zeros((H, W), np.uint8)
            n0 = int(np.searchsorted(JD, jd - 6))
            if n - n0 > 1:
                cv2.polylines(hot, [np.round(PATH[n0:n] * 16).astype(np.int32)], False, 255, 3, cv2.LINE_AA, shift=4)
            hot = hot.astype(np.float32) / 255
            lum = line * 0.75 + glow(line, 8) * 0.35 + hot * 0.6 + glow(hot, 12) * 0.8
            out += lum[..., None] * np.float32([0.75, 0.82, 1.0]) * a_dia
            # full-Moon dots
            k = int(np.searchsorted(FJ, jd, "right"))
            if k:
                dots = np.zeros((H, W), np.float32)
                age = jd - FJ[:k]
                for (x, y), ag, d in zip(top_full[:k], age, FD[:k]):
                    b = 0.3 + 0.4 * float(np.clip((372000 - d) / 15000, 0, 1))
                    cv2.circle(dots, (int(round(x * 4)), int(round(y * 4))), int(r_d * 4), b + 1.2 * np.exp(-ag / 20),
                               -1, cv2.LINE_AA, shift=2)
                out += (dots[..., None] * np.float32(GOLD) + glow(dots, 10)[..., None] * np.float32(GOLD) * 0.8) * a_dia
                # the two closest: Jan 2018 (first dot) and Dec 2026 (last), ringed and named
                ring = np.zeros((H, W), np.float32)
                x0, y0 = top_full[0]
                a_first = float(SM((t - T_DRAW) / 0.3)) * a_dia
                cv2.circle(ring, (int(x0 * 4), int(y0 * 4)), 15 * 4, 1.0, 3, cv2.LINE_AA, shift=2)
                out += ring[..., None] * np.float32(GOLD) * a_first * 0.9
                put(out, label("Jan 2018", False, 240), x0 - 160, y0 - 4, a_first * 0.9, GOLD)
                a_lst = float(SM((t - T_LAST) / 0.25)) * a_dia
                if a_lst > 0.01:
                    ring[:] = 0
                    x1, y1 = top_full[-1]
                    rr = 15 + 25 * (1 - float(SM((t - T_LAST) / 0.4)))
                    cv2.circle(ring, (int(x1 * 4), int(y1 * 4)), int(rr * 4), 1.0, 4, cv2.LINE_AA, shift=2)
                    out += (ring + glow(ring, 8) * 2)[..., None] * np.float32(GOLD) * a_lst
                    put(out, label("Dec 24, 2026", False, 300), x1 + 190, y1 - 4, a_lst, GOLD)
            # Earth at the centre, the Moon on its path
            rgb, disc, _ = earth_s.at(34)
            paste(out, rgb, disc, C, a_dia)
        # the Moon: the big photo, shrinking onto the path; later the size comparison
        if t < T_CMP - 0.2:
            jd = jd_at(t)
            pos = to_xy(np.interp(jd, JD, ELONG), np.interp(jd, JD, DIST))
            x = float(V.ease_io(np.clip((t - T_SHRINK) / 1.0, 0, 1)))
            r = 430 * (1 + 0.04 * t / T_SHRINK) * (1 - x) + 22 * x
            p = C * (1 - x) + pos * x
            rgb, disc, _ = moon.at(r)
            paste(out, rgb, disc, p, 1 - float(SM((t - T_LAST + 0.1) / 0.3)))
        a_cmp = float(SM((t - T_CMP + 0.3) / 0.5)) * (1 - float(SM((t - T_CARD + 0.2) / 0.4)))
        if a_cmp > 0.01:
            big = 250.0
            small = big * 356738 / 406135
            grow_x = float(V.ease_io(np.clip((t - T_CMP) / 0.8, 0, 1)))
            for r, cx, txt in ((small, 285, "May 31"), (small + (big - small) * grow_x, 795, "Dec 24")):
                rgb, disc, _ = moon.at(r)
                paste(out, rgb, disc, (cx, 1000), a_cmp)
                put(out, label(txt, False, 300), cx, 1320, a_cmp * 0.9, (0.85, 0.85, 0.85))
        a_card = float(SM((t - T_CARD + 0.2) / 0.5))
        if a_card > 0.01:
            # low over the north-eastern horizon
            sky = np.clip((yy - 1000) / 600, 0, 1) * np.float32([0.10, 0.13, 0.25])
            out += sky * a_card
            rgb, disc, d = moon.at(120)
            paste(out, rgb, disc, (650, 1330), a_card)
            ground = (yy > 1560 + 18 * np.sin(np.arange(W)[None, :, None] / 90.0)).astype(np.float32)
            out[:] = out * (1 - ground * a_card) + ground * np.float32([0.02, 0.02, 0.03]) * a_card
            put(out, label("NE", True, 200), 650, 1630, a_card * 0.85, (0.85, 0.85, 0.85))
            put(out, label("E", False, 200), 980, 1630, a_card * 0.5, (0.7, 0.7, 0.7))
            put(out, label("N", False, 200), 120, 1630, a_card * 0.5, (0.7, 0.7, 0.7))
        return out

    frame0 = None

    def frame_at(i):
        nonlocal frame0
        t = i / FPS
        out = scene(t)
        if t > T_END - 0.5:
            if frame0 is None:
                frame0 = scene(0.0)
            x = float(SM((t - T_END + 0.5) / 0.46))
            out = out * (1 - x) + frame0 * x
        a_hook = max(1 - float(SM((t - T_SHRINK - 0.1) / 0.3)), float(SM((t - T_END + 0.45) / 0.35)))
        V.composite(out, hook, a_hook, 180)
        V.composite(out, t_dots, band(t, T_DRAW - 0.3, T_LAST - 0.1), 180)
        V.composite(out, t_last, band(t, T_LAST - 0.05, T_CMP - 0.2), 180)
        V.composite(out, t_cmp, band(t, T_CMP, T_CARD - 0.1), 300)
        a_card = band(t, T_CARD, T_END - 0.3, 0.4)
        V.composite(out, card, a_card, 330)
        a_dia = float(SM((t - T_SHRINK) / 0.6)) * (1 - float(SM((t - T_CMP + 0.3) / 0.5)))
        V.composite(out, credit, band(t, T_DRAW, T_CMP + 0.2), 1830)
        if a_dia > 0.01:
            yr = FULL[0].utc_datetime().year
            jd = jd_at(t)
            yr = ts.tt_jd(jd).utc_datetime().year
            put(out, label(str(yr)), 540, 1700, a_dia * 0.8, (0.85, 0.85, 0.85))
            put(out, label("Sun this way", False, 300), 540, 1585, a_dia * 0.6, (1.0, 0.7, 0.45))
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    key_t = [0.0, 1.5, 2.8, 3.6, 4.4, 5.5, 7.0, 8.5, 9.8, 11.2, 13.5, T_END - 0.04]

    def sheet(frames, name):
        ims = [cv2.resize(f, (240, 427), interpolation=cv2.INTER_AREA) for f in frames]
        cv2.imwrite(str(HERE / name), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))

    if "--stills" in sys.argv:
        sheet([frame_at(int(k * FPS)) for k in key_t], "preview_stills.png")
        for k, nm in ((9.8, "a"), (13.5, "b")):
            cv2.imwrite(str(HERE / f"preview_{nm}.png"), cv2.cvtColor(frame_at(int(k * FPS)), cv2.COLOR_RGB2BGR))
        print(f"stills in {time.time() - t0w:.0f}s")
        return

    # ------------------------------------------------------------------ audio
    # one marimba note per full Moon: the closer, the higher; a bell for the last one
    ns = int(T_END * SR)
    g_t = np.linspace(T_DRAW, T_LAST, 6000)
    g_j = np.array([jd_at(x) for x in g_t])
    events = []
    for j, d in zip(FJ, FD):
        tn = float(np.interp(j, g_j, g_t))
        L = 0.27 + 1.46 * (d - FD.min()) / (FD.max() - FD.min())
        events.append((tn, float(L), 0.0, 8))
    mix = V.synth_lines(events, [(0.02, 0.0), (T_LAST, 0.0)], (T_SHRINK, T_SHRINK + 1.0), ns)   # a bell on frame 0 too
    rng = np.random.default_rng(3)
    for j, m_ in enumerate((62, 69, 74, 78, 81)):
        sig = V.mallet(note(m_), 1.8, rng)
        i0 = int((T_LAST + 0.05 * j) * SR)
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.11
    mix += synth_pad(ns, T_LAST, T_END)
    for j, m_ in enumerate((50, 57, 62)):                          # soft chord under the hook
        sig = V.mallet(note(m_ + 12), 2.4, rng)
        i0 = int((0.02 + 0.08 * j) * SR)
        mix[i0:i0 + len(sig)] += sig[:, None] * 0.07
    wav = HERE / ("preview.wav" if PREVIEW else "supermoon_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "supermoon_reel_silent.mp4")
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
    final = HERE / ("preview.mp4" if PREVIEW else "supermoon_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
