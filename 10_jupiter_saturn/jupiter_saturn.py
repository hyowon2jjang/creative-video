"""
10 · Jupiter + Saturn (planet pairs, part 2): a line between them every month for 60 years.

Jupiter laps Saturn every 19.86 years, about a third of the way round, so their meetings
("great conjunctions") step around the sky in a triangle, and the lines draw a three-lobed shape.
Same engine as 09 (real Kepler orbits, NASA photos, planets not to scale). Changes from 09's
analytics: motion from frame 0, a shorter hold after the reveal, and on-screen dates for the
three meetings (2040, 2060, 2080) as the shareable fact.

    python jupiter_saturn.py --preview   # contact sheet + half-res video (with sound)
    python jupiter_saturn.py             # full render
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
import venus as V  # noqa: E402  orbits, sprites, lines, synth from part 1
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
C = np.array([540.0, 990.0])
JUP = (5.20289, 0.04839, 14.331, 34.396, 4332.59)
SAT = (9.53668, 0.05386, 93.057, 49.954, 10759.22)
AU = 445.0 / (SAT[0] * (1 + SAT[1]))     # Saturn's aphelion at 445 px
R_SUN, R_JUP, HALF_SAT = 20, 30, 62       # Saturn's size is half the ring width
D = 5 * JUP[4]                            # exactly 5 Jupiter years (59.3 yr): Jupiter ends where it began
N_LINES = 731
START = dt.date(2026, 12, 7)
T_HOOK = 0.15                             # first line (camera is already moving at frame 0)
T_BUILD = 8.4
T_HOLD = 1.7
T_OUT = 1.3
Z0 = 11.0
ZOOM = (-0.25, 2.7)                       # starts before frame 0, so frame 0 is already moving
LINE_W, GAIN, HOT = 0.22, 1.7, 0.72
GOLD = np.array([1.0, 0.82, 0.42], np.float32)


def to_screen(p):
    return np.stack([C[0] + p[..., 0] * AU, C[1] - p[..., 1] * AU], -1)


class Ringed:
    """Saturn: cut out planet + rings with a mask from the photo (not a disc)."""

    def __init__(self, name, thr=0.035, base_half=360):
        im = np.asarray(Image.open(V.ASSETS / name).convert("RGB")).astype(np.float32) / 255
        g = cv2.GaussianBlur(im.mean(2), (0, 0), 3)
        m = (g > thr).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        big = max(cv2.contourArea(c) for c in cs)
        fill = np.zeros_like(m)
        cv2.drawContours(fill, [c for c in cs if cv2.contourArea(c) > 0.01 * big], -1, 1, -1)
        x, y, w, h = cv2.boundingRect(fill)
        cx, cy = x + w // 2, y + h // 2
        half = int(max(w, h) / 2 * 1.03)
        pad = lambda a: cv2.copyMakeBorder(a, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
        rgb = pad(im)[cy:cy + 2 * half + 1, cx:cx + 2 * half + 1]
        # shadows (ring shadow, gaps) see-through, so they don't paint black streaks over the lines
        lit = np.clip(g / 0.08, 0, 1) ** 0.6
        al = pad((fill * lit).astype(np.float32))[cy:cy + 2 * half + 1, cx:cx + 2 * half + 1]
        s = 2 * base_half + 1
        self.rgb = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)
        self.al = cv2.GaussianBlur(cv2.resize(al, (s, s), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        self.base_half = base_half * w / (2 * half)          # px of ring half-width in the base image
        self.col = (self.rgb * self.al[..., None]).sum((0, 1)) / self.al.sum()

    def at(self, ring_half):
        s = max(int(2 * round(ring_half * self.rgb.shape[0] / 2 / self.base_half) + 1), 3)
        interp = cv2.INTER_AREA if s < self.rgb.shape[0] else cv2.INTER_LINEAR
        return cv2.resize(self.rgb, (s, s), interpolation=interp), cv2.resize(self.al, (s, s), interpolation=interp)


def main():
    t0 = time.time()
    d0 = (START - dt.date(2000, 1, 1)).days - 0.5
    tt = np.linspace(0, T_BUILD, 20001)
    u = tt / T_BUILD
    rate = (0.2 + 1.8 * u) * V.smoothstep(u / 0.06) * V.smoothstep((1 - u) / 0.12)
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
        return to_screen(V.kepler_xy(JUP, day)), to_screen(V.kepler_xy(SAT, day))

    def camera(t):
        p1 = (t - ZOOM[0]) / (ZOOM[1] - ZOOM[0])
        p2 = (t - t_out - 0.05) / (T_OUT - 0.05)
        w = V.ease_io(p1) * (1 - V.ease_io(p2))
        z = Z0 ** (1 - w)
        j, _ = bodies(day_at(t))
        g = float(V.smoothstep(p1)) * (1 - float(V.smoothstep(p2)))
        return z, j - (j - C) * g / z

    def to_frame(P, z, cam):
        return (np.asarray(P) - cam) * z + C

    k_days = np.linspace(0, D, N_LINES)
    k_time = T_HOOK + np.interp(k_days, days_of, tt)
    J_k, S_k = bodies(k_days)
    L_k = np.hypot(*(J_k - S_k).T)
    print(f"{N_LINES} lines, one per {D / (N_LINES - 1):.1f} days; Saturn orbits {D / SAT[4]:.3f}")

    # great conjunctions: heliocentric longitudes equal (Jupiter catching Saturn)
    fine = np.linspace(0, D, 200001)
    Jf, Sf = V.kepler_xy(JUP, d0 + fine), V.kepler_xy(SAT, d0 + fine)
    dlon = np.angle(np.exp(1j * (np.arctan2(Jf[:, 1], Jf[:, 0]) - np.arctan2(Sf[:, 1], Sf[:, 0]))))
    idx = np.nonzero((dlon[:-1] < 0) & (dlon[1:] >= 0))[0]
    conj = []
    for j in idx:
        day = fine[j]
        jp, sp = to_screen(Jf[j]), to_screen(Sf[j])
        date = START + dt.timedelta(days=int(day))
        conj.append(dict(day=day, t=T_HOOK + float(np.interp(day, days_of, tt)), p=(jp + sp) / 2,
                         dir=(sp - C) / np.linalg.norm(sp - C), year=date.year))
    print("great conjunctions:", [(c["year"], round(c["t"], 2)) for c in conj])

    sun = V.Body("Sun.jpg", 1.5, 0.25, base_r=200)
    jup = V.Body("Jupiter.jpg", 1.0, 0.06, base_r=360)
    sat = Ringed("Saturn.jpg")
    col_j, col_s = V.vivid(jup.col, 2.4), V.vivid(sat.col, 1.4)
    col_j = np.array([1.0, 0.45, 0.25], np.float32) * 0.5 + col_j * 0.5      # lean on the red spot
    col_s = np.array([0.95, 0.9, 0.7], np.float32) * 0.5 + col_s * 0.5
    print("line colours", np.round(col_j, 2), np.round(col_s, 2))

    orbit_pts = [to_screen(V.kepler_xy(el, np.linspace(0, el[4], 1441))) for el in (JUP, SAT)]

    def draw_orbits(z, cam):
        m = np.zeros((H, W), np.uint8)
        for pts in orbit_pts:
            f = np.clip(to_frame(pts, z, cam), -30000, 30000)
            cv2.polylines(m, [np.round(f * 16).astype(np.int32)], True, 255, 1, cv2.LINE_AA, shift=4)
        return (m.astype(np.float32) / 255 * 0.16)[..., None]

    orb1 = draw_orbits(1.0, C)
    hook = V.text_layer([("Venus drew a flower.", 40, (0.8, 0.8, 0.8)),
                         ("What does Jupiter draw?", 60, (1, 1, 1))])
    keep = V.text_layer([("a line to Saturn every month…", 48, (1, 1, 1)),
                         ("…for 60 years", 48, (1, 1, 1))])
    done = V.text_layer([("Jupiter draws a triangle", 62, (1, 1, 1)),
                         ("they meet every 20 years,", 38, (0.85, 0.85, 0.85)),
                         ("a third of the way round", 38, (0.85, 0.85, 0.85))])
    credit = V.text_layer([("photos: NASA / ESA Hubble, Cassini  ·  planets not to scale", 26,
                            (0.55, 0.55, 0.55))], 60)
    part = V.text_layer([("planet pairs · part 2", 30, GOLD * 0.9)], 60)
    year_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 36)
    date_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 44)

    def label(txt, font):
        im = Image.new("L", (200, 60), 0)
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), txt, font=font)
        dr.text(((200 - bb[2] + bb[0]) / 2 - bb[0], (60 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=font, fill=255)
        return np.asarray(im).astype(np.float32) / 255

    for c in conj:
        c["lab"] = label(str(c["year"]), year_font)

    acc = np.zeros((H, W, 3), np.float32)
    hot = np.zeros((H, W, 3), np.float32)
    drawn = 0

    def splat(buf, p0, p1, w_col, w_hot=0.0, hot_buf=None):
        ys, xs, cov, s = V.line_pixels(p0, p1)
        if len(ys) == 0:
            return
        c = col_j[None] * (1 - s[:, None]) + col_s[None] * s[:, None]
        np.add.at(buf, (ys, xs), (cov * w_col)[:, None] * c)
        if w_hot > 0:
            np.add.at(hot_buf if hot_buf is not None else buf, (ys, xs), (cov * w_hot)[:, None] * (0.5 + 0.5 * c))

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

    def blit_label(out, lab, pos, rgb, a):
        h, w = lab.shape
        x0, y0 = int(pos[0] - w / 2), int(pos[1] - h / 2)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if xa >= xb or ya >= yb:
            return
        m = lab[ya - y0:yb - y0, xa - x0:xb - x0][..., None] * a
        out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - m) + rgb * m

    def frame_at(i):
        nonlocal drawn
        t = i / FPS
        day = day_at(t)
        z, cam = camera(t)
        while drawn < N_LINES and k_time[drawn] <= t + 1e-9:
            splat(acc, J_k[drawn], S_k[drawn], LINE_W, 0.9, hot)
            drawn += 1
        fade = 1 - float(V.smoothstep((t - t_out) / T_OUT))
        if z > 1.0005:
            lay = np.zeros((H, W, 3), np.float32)
            for j in range(drawn if fade > 0.01 else 0):
                splat(lay, to_frame(J_k[j], z, cam), to_frame(S_k[j], z, cam),
                      LINE_W, 0.9 * HOT ** ((t - k_time[j]) * FPS))
            out = draw_orbits(z, cam) * (0.6 + 0.4 * fade) + (1 - np.exp(-lay * GAIN)) * fade
        else:
            out = orb1 * (0.6 + 0.4 * fade) + (1 - np.exp(-acc * GAIN)) * fade + hot
        hot[:] *= HOT

        # the meetings: a gold dot + year where they lined up; at the reveal, the triangle
        for c in conj:
            age = t - c["t"]
            if age < 0:
                continue
            a = min(1.0, age / 0.15) * fade
            p = to_frame(c["p"], z, cam)
            ring = max(0.0, 1 - age / 0.6)
            if ring > 0:
                cv2.circle(out, tuple(int(v) for v in p), int(8 + 50 * (1 - ring)), tuple(float(v) * ring for v in GOLD),
                           2, cv2.LINE_AA)
            cv2.circle(out, tuple(int(v) for v in p), 7, tuple(float(v) * a for v in GOLD), -1, cv2.LINE_AA)
            blit_label(out, c["lab"], p + c["dir"] * 52 * min(z, 1.5), GOLD, a)
        tri = float(V.smoothstep((t - t_done + 0.1) / 0.6)) * fade
        if tri > 0 and len(conj) >= 3:
            pts = [to_frame(c["p"], z, cam) for c in conj[:3]]
            layer = np.zeros((H, W), np.float32)
            for k in range(3):
                a, b = pts[k], pts[(k + 1) % 3]
                e = a + (b - a) * min(1.0, tri * 1.0)
                cv2.line(layer, (int(a[0] * 16), int(a[1] * 16)), (int(e[0] * 16), int(e[1] * 16)), 1.0, 3,
                         cv2.LINE_AA, shift=4)
            out += layer[..., None] * GOLD * 0.9 * tri

        # live line (sub-frame motion blur) and bodies
        P_j, P_s = [], []
        for k in range(5):
            ts = t - k / FPS * 0.12
            zs, cs_ = camera(ts)
            jj, ss = bodies(day_at(ts))
            P_j.append(to_frame(jj, zs, cs_))
            P_s.append(to_frame(ss, zs, cs_))
        live = np.zeros((H, W), np.float32)
        for k in range(5):
            ys, xs, cov, _ = V.line_pixels(P_j[k], P_s[k])
            live[ys, xs] = np.maximum(live[ys, xs], cov)
        live_a = 0.5 * (1 - float(V.smoothstep((t - t_done) / 0.5)) + float(V.smoothstep((t - t_end + 0.6) / 0.5)))
        out += live[..., None] * live_a * 0.8

        rs = R_SUN * z
        sp = to_frame(C, z, cam)
        if rs * 1.5 < 4000 and -rs * 1.5 < sp[0] < W + rs * 1.5 and -rs * 1.5 < sp[1] < H + rs * 1.5:
            rgb, disc, d = sun.at(rs)
            glow = rgb * ((1 - disc) * (1 - V.smoothstep((d - rs) / (rs * 0.48))))[..., None]
            over(out, rgb, disc, sp, add=glow)
        for kind, P in (("jup", P_j), ("sat", P_s)):
            if kind == "jup":
                r = R_JUP * z
                rgb, al, _ = jup.at(r)
            else:
                r = HALF_SAT * z
                rgb, al = sat.at(r)
            if not any(-r < p[0] < W + r and -r < p[1] < H + r for p in P):
                continue
            lay = np.zeros((H, W, 3), np.float32)
            la = np.zeros((H, W, 3), np.float32)
            s = rgb.shape[0]
            for p in P:
                x0, y0 = int(round(p[0])) - s // 2, int(round(p[1])) - s // 2
                xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
                if xa >= xb or ya >= yb:
                    continue
                sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
                lay[ya:yb, xa:xb] += rgb[sl] * al[sl][..., None] / len(P)
                la[ya:yb, xa:xb] += al[sl][..., None] / len(P)
            out = out * (1 - la) + lay

        # text
        a_hook = 1 - float(V.smoothstep((t - 2.2) / 0.3))
        a_hook = max(a_hook, float(V.smoothstep((t - t_end + 0.45) / 0.35)))
        a_keep = float(V.smoothstep((t - 2.5) / 0.3)) * (1 - float(V.smoothstep((t - t_done + 0.2) / 0.3)))
        a_done = float(V.smoothstep((t - t_done) / 0.35)) * (1 - float(V.smoothstep((t - t_out - 0.15) / 0.35)))
        composite = V.composite
        composite(out, part, a_hook, 110)
        composite(out, hook, a_hook, 170)
        composite(out, keep, a_keep, 170)
        composite(out, done, a_done, 150)
        composite(out, credit, a_done, 1800)
        year = (START + dt.timedelta(days=int(day))).year if t < t_out + 0.5 else START.year
        a_date = 1 - float(V.smoothstep((t - t_out) / 0.4)) + float(V.smoothstep((t - t_end + 0.45) / 0.35))
        da = label(str(year), date_font)[..., None] * min(a_date, 1.0) * 0.75
        reg = out[1535:1595, 440:640]
        reg[:] = reg * (1 - da) + da
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # audio: part 1's mallets (pitch from distance, normalised to the same range), a bell at
    # each great conjunction, whoosh out and whoosh back in, the same pad
    ns = int(t_end * SR)
    lps = np.gradient(np.arange(N_LINES), k_time)
    Ln = 0.27 + 1.46 * (L_k - L_k.min()) / (L_k.max() - L_k.min())
    mid_x = np.clip(((J_k[:, 0] + S_k[:, 0]) / 2 - C[0]) / 450, -1, 1)
    events = list(zip(k_time, Ln, mid_x, np.clip(lps, 1, None)))
    bells = [(c["t"], float((c["p"][0] - C[0]) / 450)) for c in conj]
    mix = V.synth_lines(events, bells, (0.0, 2.4), ns)
    mix += V.synth_lines([], [], (t_out, t_end - 0.4), ns)
    mix += synth_pad(ns, t_done, t_end)
    wav = HERE / ("preview.wav" if PREVIEW else "jupiter_saturn_audio.wav")
    write_wav(wav, mix)

    silent = HERE / ("preview_silent.mp4" if PREVIEW else "jupiter_saturn_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "17", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    key_t = [0.0, 0.8, 1.6, 2.6, 5.0, t_done - 0.3, t_done + 0.9, t_end - 0.05]
    keys = {int(k * FPS) for k in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
            if PREVIEW and i == int((t_done + 0.9) * FPS):
                cv2.imwrite(str(HERE / "preview_done.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t, (270, 480), interpolation=cv2.INTER_AREA) for t in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    final = HERE / ("preview.mp4" if PREVIEW else "jupiter_saturn_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({t_end:.1f}s) in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
