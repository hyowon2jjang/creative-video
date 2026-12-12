"""
13 · Can every planet fit between Earth and the Moon?

The famous claim adds up the planets' diameters (380,010 km) against the average Earth-Moon
distance (384,400 km). But that distance is centre to centre: surface to surface the gap is only
376,292 km, so at the average distance they are 3,718 km short. The Moon's orbit is an oval,
though: at its farthest (apogee, ~405,500 km) the gap is 397,392 km and they fit with ~17,400 km
to spare, which is true for roughly half of every month.

Opens on a bright close-up of Earth and pulls back. The seven planets slide into a line under
Earth, to scale (mean diameters, NASA photos). Neptune jams against the Moon and is pushed out of
line; the Moon drifts out to apogee and Neptune clicks into place. Dives back into Earth to loop.

    python planets_fit.py --preview   # contact sheet + half-res video (with sound)
    python planets_fit.py --stills    # a few frames only
    python planets_fit.py             # full render
"""
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "09_venus_flower"))
sys.path.insert(0, str(ROOT / "10_jupiter_saturn"))
import venus as V  # noqa: E402  sprites, text, mallet
from jupiter_saturn import Ringed  # noqa: E402  Saturn cut-out with rings
from moon_mosaic import SR, note, synth_pad, write_wav  # noqa: E402

PREVIEW = "--preview" in sys.argv
FFMPEG = V.FFMPEG
W, H, FPS = 1080, 1920, 30
SM = V.smoothstep

# ----------------------------------------------------------------------------- numbers (km)
R_EARTH, R_MOON = 6371.0, 1737.4
PLANETS = [  # name, file, mean radius km, sprite threshold
    ("Mercury", "Mercury.jpg", 2439.7, 0.06),
    ("Venus", "Venus.jpg", 6051.8, 0.06),
    ("Mars", "Mars.jpg", 3389.5, 0.06),
    ("Jupiter", "Jupiter.jpg", 69911.0, 0.06),
    ("Saturn", "Saturn.jpg", 58232.0, 0.035),
    ("Uranus", "Uranus.jpg", 25362.0, 0.06),
    ("Neptune", "Neptune.jpg", 24622.0, 0.06),
]
SAT_RING = 2.35                      # outer A ring / Saturn's radius
D_AVG, D_FAR = 384400.0, 405500.0    # Moon centre distance: average, apogee
SUM = 2 * sum(p[2] for p in PLANETS)
GAP_AVG = D_AVG - R_EARTH - R_MOON
GAP_FAR = D_FAR - R_EARTH - R_MOON

K = 0.0034                           # px per km
EX, EY = 540.0, 385.0                # Earth centre on screen (zoomed out)

# ----------------------------------------------------------------------------- timeline
Z0 = 20.0
PULL = (0.25, 2.3)
ARRIVE = [2.45, 2.95, 3.45, 4.1, 4.85, 5.6, 6.35]   # each planet settles
SLIDE = 0.55
T_JAM = ARRIVE[-1]
MOON_OUT = (7.7, 8.9)
T_FIT = 9.0
JAM_ZOOM = (6.45, 7.05, 9.1, 9.9)   # zoom onto Neptune and the Moon, and back out
DIVE = (11.9, 13.1)
EXIT0, EXIT_DUR = 11.55, 0.55        # planets fly back out to the sides
T_END = 13.2


def ease_out_back(x):
    x = np.clip(x, 0, 1)
    c = 1.4
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def main():
    t0w = time.time()
    print(f"planets {SUM:,.0f} km; gap at average {GAP_AVG:,.0f} ({GAP_AVG - SUM:+,.0f}); "
          f"at apogee {GAP_FAR:,.0f} ({GAP_FAR - SUM:+,.0f})")

    # slots along the line (km below Earth's centre), touching
    y_c = []
    y = R_EARTH
    for _, _, r, _ in PLANETS:
        y_c.append(y + r)
        y += 2 * r
    r_n = PLANETS[-1][2]
    r_u = PLANETS[-2][2]

    def moon_dist(t):
        out = V.ease_io((t - MOON_OUT[0]) / (MOON_OUT[1] - MOON_OUT[0]))
        back = V.ease_io((t - EXIT0 - 0.5) / 0.8)                  # drifts back for the loop
        return D_AVG + (D_FAR - D_AVG) * out * (1 - back)

    def exit_t(i):
        return EXIT0 + (len(PLANETS) - 1 - i) * 0.07

    def neptune_wedge(D):
        """Neptune resting against Uranus and the Moon: (along-line km, sideways km)."""
        U = y_c[-2]
        L = D - U
        a, b = r_u + r_n, r_n + R_MOON
        if L >= a + b:
            return U + a, 0.0
        x = (a * a - b * b + L * L) / (2 * L)
        return U + x, float(np.sqrt(max(a * a - x * x, 0)))

    sprites = []
    for name, f, r, thr in PLANETS:
        if name == "Saturn":
            sprites.append(Ringed(f))
        else:
            sprites.append(V.Body(f, 1.0, thr, base_r=360))
    earth = V.Body("Earth.jpg", 1.0, 0.06, base_r=360)
    moon = V.Body("moon/fullmoon.jpg", 1.0, 0.08, base_r=300)

    srng = np.random.default_rng(8)
    space = np.zeros((H, W), np.float32)
    for x_, y_, v_ in zip(srng.uniform(0, W, 900), srng.uniform(0, H, 900), srng.pareto(2.5, 900) * 0.05 + 0.03):
        space[int(y_), int(x_)] += min(v_, 0.5)
    space = (space + cv2.GaussianBlur(space, (0, 0), 1.2))[..., None] * np.float32([0.85, 0.9, 1.0])

    MID = np.array([540.0, 960.0])
    F_EARTH = np.array([EX, EY])
    F_JAM = np.array([EX, EY + (D_AVG - R_MOON) * K])               # where Neptune meets the Moon
    S_JAM = np.array([540.0, 1300.0])
    Z_JAM = 3.0

    def camera(t):
        """(zoom, focus in zoomed-out screen px, where the focus sits on screen)."""
        w_e = 1 - V.ease_io((t - PULL[0]) / (PULL[1] - PULL[0])) + V.ease_io((t - DIVE[0]) / (DIVE[1] - DIVE[0]))
        w_j = V.ease_io((t - JAM_ZOOM[0]) / (JAM_ZOOM[1] - JAM_ZOOM[0])) * \
            (1 - V.ease_io((t - JAM_ZOOM[2]) / (JAM_ZOOM[3] - JAM_ZOOM[2])))
        w_e, w_j = min(w_e, 1.0), min(w_j, 1.0)
        # one anchor at a time; it glides linearly on screen while the zoom is exponential
        anchor, target, w, zf = (F_EARTH, MID, w_e, Z0) if w_e >= w_j else (F_JAM, S_JAM, w_j, Z_JAM)
        z = zf ** w
        desired = anchor + (target - anchor) * w
        return z, anchor - (desired - MID) / z, MID

    def to_screen(x_px, y_km, cam):
        """x offset (px, zoomed-out) and km below Earth's centre -> screen."""
        z, f, s = cam
        return s[0] + (EX + x_px - f[0]) * z, s[1] + (EY + y_km * K - f[1]) * z

    def paste(out, rgb, al, pos):
        s = rgb.shape[0]
        x0, y0 = int(round(pos[0])) - s // 2, int(round(pos[1])) - s // 2
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if xa >= xb or ya >= yb:
            return
        sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        a = al[sl][..., None]
        out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - a) + rgb[sl] * a

    def body_at(sp, r_px, ringed=False):
        if ringed:
            return sp.at(max(r_px * SAT_RING, 1.5))
        rgb, disc, _ = sp.at(max(r_px, 1.0))
        return rgb, disc

    def planet_state(i, t):
        """(x offset px, km along line, visible) for planet i at time t."""
        t_arr = ARRIVE[i]
        side = 1 if i % 2 == 0 else -1
        r_px = PLANETS[i][2] * K
        start = side * (W / 2 + r_px * (SAT_RING if PLANETS[i][0] == "Saturn" else 1) + 30)
        s = (t - (t_arr - SLIDE)) / SLIDE
        if s < 0:
            return None
        # at the end they fly back out the way they came (Neptune first), for the loop
        u = np.clip((t - exit_t(i)) / EXIT_DUR, 0, 1)
        if u >= 1:
            return None
        out_x = start * u ** 2.2
        if i < len(PLANETS) - 1:
            return start * (1 - ease_out_back(s)) + out_x, y_c[i]
        # Neptune: slides in, jams against the Moon, then settles when the Moon has moved out
        yk, xk = neptune_wedge(moon_dist(t))
        jam_x = xk * K
        x = start + (jam_x - start) * min(1.0, float(V.ease_io(s)) * 1.0)
        if s >= 1:
            x = jam_x
            # bump: a little bounce on impact
            age = t - t_arr
            x += 9 * np.exp(-age * 7) * np.sin(age * 40)
        return x + out_x, yk

    TL = V.text_layer
    hook = TL([("Can every planet fit between", 54, (1, 1, 1)), ("Earth and the Moon?", 54, (1, 1, 1))])
    t1 = TL([("all 7 planets, to scale…", 50, (1, 1, 1))])
    t2 = TL([("at the Moon's average distance,", 44, (1, 1, 1)),
             ("they're 3,700 km short", 54, (1.0, 0.55, 0.45))])
    t3 = TL([("but when the Moon is farthest,", 44, (1, 1, 1)),
             ("they fit", 66, (0.6, 1.0, 0.7)),
             ("(about half of every month)", 36, (0.8, 0.8, 0.8))])
    credit = TL([("mean diameters, rings not counted  ·  photos: NASA (MESSENGER, Magellan, Viking,", 22,
                  (0.55, 0.55, 0.55)),
                 ("Hubble, Cassini, Voyager 2, Apollo)", 22, (0.55, 0.55, 0.55))], 80)
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
    cache = {}

    def label(txt, rgb=(1, 1, 1)):
        if txt not in cache:
            im = Image.new("L", (460, 50), 0)
            dr = ImageDraw.Draw(im)
            bb = dr.textbbox((0, 0), txt, font=font)
            dr.text((0 - bb[0], (50 - bb[3] + bb[1]) / 2 - bb[1]), txt, font=font, fill=255)
            cache[txt] = np.asarray(im).astype(np.float32)[..., None] / 255
        return cache[txt]

    def blit(out, lab, x, y, rgb, a):
        if a <= 0.01:
            return
        h, w = lab.shape[:2]
        x0, y0 = int(x), int(y - h / 2)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if xa >= xb or ya >= yb:
            return
        m = lab[ya - y0:yb - y0, xa - x0:xb - x0] * a
        out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - m) + np.float32(rgb) * m

    def frame_at(i):
        t = i / FPS
        cam = camera(t)
        z = cam[0]
        out = space.copy()
        # Earth
        ex, ey = to_screen(0, 0, cam)
        rgb, disc = body_at(earth, R_EARTH * K * z)
        paste(out, rgb, disc, (ex, ey))
        # planets
        for k_, sp in enumerate(sprites):
            st = planet_state(k_, t)
            if st is None:
                continue
            x, yk = st
            px, py = to_screen(x, yk, cam)
            r = PLANETS[k_][2] * K * z
            if py - r * 3 > H or py + r * 3 < 0:
                continue
            rgb, al = body_at(sp, r, PLANETS[k_][0] == "Saturn")
            paste(out, rgb, al, (px, py))
        # Moon
        D = moon_dist(t)
        mx, my = to_screen(0, D, cam)
        shake = 3 * z * np.exp(-max(t - T_JAM, 0) * 8) * np.sin((t - T_JAM) * 55) if t > T_JAM else 0.0
        r_m = R_MOON * K * z
        rgb, disc = body_at(moon, r_m)
        paste(out, rgb, disc, (mx + shake, my))

        # the jam: a red pulse where Neptune presses on the Moon
        age = t - T_JAM
        if 0 < age < MOON_OUT[0] - T_JAM + 0.3:
            nyk, nxk = neptune_wedge(moon_dist(t))
            npx, npy = to_screen(nxk * K, nyk, cam)
            v = np.array([mx - npx, my - npy])
            cpt = np.array([npx, npy]) + v / max(np.linalg.norm(v), 1e-6) * r_n * K * z
            a = (0.55 + 0.45 * np.cos(age * 9)) * float(SM(age / 0.15)) * (1 - float(SM((t - MOON_OUT[0]) / 0.4)))
            ring = np.zeros((H, W), np.float32)
            cv2.circle(ring, (int(cpt[0]), int(cpt[1])), int(12 + 5 * z), 1.0, 4, cv2.LINE_AA)
            ring = ring[..., None] * a
            out[:] = out * (1 - ring) + np.float32([1.0, 0.3, 0.25]) * ring

        # distance readout next to the Moon, and the spare gap once it fits
        a_d = float(SM((t - T_JAM - 0.3) / 0.3)) * (1 - float(SM((t - EXIT0) / 0.25)))
        if a_d > 0.01:
            txt = f"Moon: {int(round(D / 100) * 100):,} km"
            blit(out, label(txt), mx + r_m + 24, my, (0.85, 0.85, 0.85), a_d)
        a_g = float(SM((t - T_FIT) / 0.3)) * (1 - float(SM((t - EXIT0) / 0.25)))
        if a_g > 0.01:
            ny = to_screen(0, neptune_wedge(D)[0] + r_n, cam)[1]
            gy = my - r_m
            x_l = int(mx - 70)
            cv2.line(out, (x_l, int(ny)), (x_l, int(gy)), (0.6 * a_g, 1.0 * a_g, 0.7 * a_g), 2, cv2.LINE_AA)
            for yy in (ny, gy):
                cv2.line(out, (x_l - 8, int(yy)), (x_l + 8, int(yy)), (0.6 * a_g, 1.0 * a_g, 0.7 * a_g), 2, cv2.LINE_AA)
            spare = GAP_FAR - SUM
            lab = label(f"{int(round(spare / 100) * 100):,} km to spare")
            blit(out, lab, x_l - 290, (ny + gy) / 2, (0.6, 1.0, 0.7), a_g)

        # text
        a_hook = 1 - float(SM((t - 2.2) / 0.3))
        a_hook = max(a_hook, float(SM((t - T_END + 0.5) / 0.35)))
        a_t1 = float(SM((t - 2.5) / 0.3)) * (1 - float(SM((t - T_JAM + 0.1) / 0.3)))
        a_t2 = float(SM((t - T_JAM + 0.05) / 0.3)) * (1 - float(SM((t - MOON_OUT[0] - 0.3) / 0.3)))
        a_t3 = float(SM((t - T_FIT + 0.15) / 0.3)) * (1 - float(SM((t - DIVE[0] - 0.1) / 0.3)))
        V.composite(out, hook, a_hook, 110)
        V.composite(out, t1, a_t1, 140)
        V.composite(out, t2, a_t2, 120)
        V.composite(out, t3, a_t3, 100)
        V.composite(out, credit, a_t3, 1830)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    if "--stills" in sys.argv:
        ts = [0.0, 1.2, 2.6, 4.4, 6.5, 7.4, 8.6, 9.3, 10.5, 12.4]
        ims = [cv2.resize(frame_at(int(t_ * FPS)), (240, 427), interpolation=cv2.INTER_AREA) for t_ in ts]
        cv2.imwrite(str(HERE / "preview_stills.png"), cv2.cvtColor(np.concatenate(ims, 1), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_fit.png"), cv2.cvtColor(frame_at(int(10.5 * FPS)), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(HERE / "preview_jam.png"), cv2.cvtColor(frame_at(int(7.4 * FPS)), cv2.COLOR_RGB2BGR))
        return

    # ------------------------------------------------------------------ audio
    ns = int(T_END * SR)
    mix = np.zeros((ns, 2))
    arng = np.random.default_rng(3)

    def add(sig, t0, g, pan=0.5):
        i0 = int(t0 * SR)
        if i0 >= ns or i0 < 0:
            return
        sig = sig[: ns - i0]
        mix[i0:i0 + len(sig), 0] += sig * g * np.cos(pan * np.pi / 2)
        mix[i0:i0 + len(sig), 1] += sig * g * np.sin(pan * np.pi / 2)

    def thud(f, dur=0.5):
        L = int(dur * SR)
        tt = np.arange(L) / SR
        s = np.sin(2 * np.pi * f * tt * (1 + 0.6 * np.exp(-tt * 30))) * np.exp(-tt * 9)
        nz = np.convolve(arng.standard_normal(L), np.ones(40) / 40, "same") * np.exp(-tt * 40)
        return s + 0.5 * nz

    # each planet: a soft thud (lower for bigger planets) + a marimba note up the scale
    notes = [74, 76, 78, 62, 64, 69, 71]
    for k_, (name, _, r, _) in enumerate(PLANETS):
        f = 110 * (r / 2439.7) ** -0.25 * 2
        pan = 0.65 if k_ % 2 == 0 else 0.35
        add(thud(f), ARRIVE[k_] - 0.04, 0.25 * (r / 70000) ** 0.3 + 0.08, pan)
        if k_ < len(PLANETS) - 1:
            add(V.mallet(note(notes[k_]), 1.0, arng), ARRIVE[k_] - 0.02, 0.12, pan)
    # Neptune jams: a dull clunk and a sour note
    add(thud(70, 0.8), T_JAM - 0.03, 0.4)
    add(V.mallet(note(70), 1.2, arng) + V.mallet(note(71), 1.2, arng), T_JAM, 0.08)
    # the Moon drifts out: a rising glide; Neptune clicks in: a bright chord
    L = int((MOON_OUT[1] - MOON_OUT[0]) * SR)
    tt = np.arange(L) / SR
    fr = 220 * 2 ** (tt / tt[-1] * 1.0)
    glide = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.sin(np.pi * tt / tt[-1]) ** 2
    add(glide, MOON_OUT[0], 0.06)
    for j, m in enumerate((74, 78, 81, 86)):
        add(V.mallet(note(m), 1.4, arng), T_FIT - 0.1 + 0.06 * j, 0.11, 0.3 + 0.13 * j)
    # fly-out: a short swish per planet, panned to the side it leaves by
    for k_, (_, _, r, _) in enumerate(PLANETS):
        L = int(0.45 * SR)
        tt = np.arange(L) / SR
        sw = np.convolve(arng.standard_normal(L), np.ones(12) / 12, "same") * (tt / tt[-1]) ** 2 * np.exp(-tt * 2)
        add(sw, exit_t(k_), 0.18 * (r / 70000) ** 0.2, 0.8 if k_ % 2 == 0 else 0.2)
    mix += V.synth_lines([], [], (PULL[0], PULL[1] - 0.6), ns)
    mix += V.synth_lines([], [], (DIVE[0], DIVE[1] - 0.5), ns)
    mix += synth_pad(ns, T_FIT, T_END)
    wav = HERE / ("preview.wav" if PREVIEW else "planets_fit_audio.wav")
    write_wav(wav, mix)

    # ------------------------------------------------------------------ video
    silent = HERE / ("preview_silent.mp4" if PREVIEW else "planets_fit_reel_silent.mp4")
    vf = ["-vf", "scale=540:960"] if PREVIEW else []
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           *vf, "-c:v", "libx264", "-crf", "23" if PREVIEW else "18", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n_frames = int(round(T_END * FPS))
    key_t = [0.0, 1.2, 2.6, 4.4, 6.5, 7.4, 8.6, 10.2, 12.2]
    keys = {int(k_ * FPS) for k_ in key_t}
    thumbs = []
    for i in range(n_frames):
        fr = frame_at(i)
        proc.stdin.write(fr.tobytes())
        if i in keys:
            thumbs.append(fr)
    proc.stdin.close()
    proc.wait()
    if PREVIEW:
        sheet = np.concatenate([cv2.resize(t_, (240, 427), interpolation=cv2.INTER_AREA) for t_ in thumbs], 1)
        cv2.imwrite(str(HERE / "preview_sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    final = HERE / ("preview.mp4" if PREVIEW else "planets_fit_reel.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", str(final)], check=True)
    print(f"wrote {final.name} ({T_END:.1f}s) in {time.time() - t0w:.0f}s")


if __name__ == "__main__":
    main()
